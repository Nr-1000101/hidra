"""Training loop: AdamW + linear warmup / cosine decay, bf16 autocast, gradient clipping,
optional DistributedDataParallel (launch with torchrun, or srun with one task per GPU),
checkpointing with resume, an exponential moving average (EMA) of the weights and optional
patience-based early stopping. Runs on NVIDIA (CUDA) and AMD (ROCm) builds of PyTorch without changes.

With EMA on (`--ema_decay`, e.g. 0.9999; off by default since 2026-10-13 because the raw weights generate better
with the von Mises head, results/ema_vs_raw_*), validation, the generation metrics and the checkpoint selection
use the EMA weights; both sets stay in the checkpoint, and `load_model_from_checkpoint` loads the raw ones unless
asked for EMA. EMA removes most of the epoch-to-epoch noise of the validation loss, which made patience-based
early stopping fire on noise (2026-10-07 graph-bias runs, results/calibration_study/report.md).
Early stopping is therefore off by default: a cosine schedule defines the run length.

Evaluation reports teacher-forced loss/MAE on the validation split (plus NLL, HPD coverage
and mixture diagnostics for distributional heads) and, on a small fixed subset, fully
autoregressive generation quality: MAE of the generated Z-matrix and the Kabsch RMSD of the
reconstructed Cartesian geometry against the reference. For multimodal phi a single point
decoding can be far from the reference although the model knows the right mode, so a second
subset is decoded `sample_eval_n` times by sampling: best-of-N RMSD is the primary
generation metric for distributional heads.

Checkpoints: `last_checkpoint.pt` every epoch, `checkpoint_epoch<N>.pt` when a job stops for --max_hours, and
`best_generation.pt` at the lowest generation metric
(`generation_selection_metric`); `best_model.pt` (lowest validation loss) only in runs without generation
metrics (`--generate_eval_molecules 0 --sample_eval_molecules 0`), since 2026-10-13. The two minima are far
apart: teacher-forced loss keeps improving while generation stays flat, and prefix noise trades loss for
generation (RUN_LOG 2026-10-13). The selection uses validation molecules, so re-score on the test split.

Fine-tuning on conformer ensembles (DESIGN_finetuning.md): train.py passes a `ConformerGroupSampler` for the training
rows, validation subsets per data set (keys `val_<label>_<metric>`; `val_<metric>` is then the unweighted mean over the
data sets), and ensemble evaluation sets (keys
`ens_<label>_<metric>`, ensembles.py). A conditioned model sees the null condition for a fraction
`condition_dropout` of the training items (ideas/10 §1: "unknown medium" input, classifier-free guidance).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler, Subset

from dataset import CollateWithPad, InternalCoordsDataset
from ensembles import ensemble_record, ensemble_sums, finalize_ensemble_sums
from losses import LossConfig, distribution_metrics, finalize_metrics, zmatrix_loss, zmatrix_metrics
from model import LORA_PARAMETER_SUFFIXES, InternalCoordsTransformer, ModelConfig, build_model
from output_heads import RegressionHead, point_estimate_in_chunks
from zmatrix import internal_to_cartesian, kabsch_rmsd


@dataclass
class TrainConfig:
    output_dir: str = "results/run"
    epochs: int = 50
    batch_size: int = 128  # per GPU
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 2000
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    bf16: bool = True
    compile: bool = False
    num_workers: int = 4
    early_stop_patience: int = 0  # epochs without improvement before stopping; <= 0: off
    ema_decay: float = 0.0  # EMA of the weights used for evaluation and checkpoint selection; 0: off (default since 2026-10-13)
    log_every: int = 100
    generate_eval_molecules: int = 1000  # fixed first validation molecules, point decoding
    sample_eval_molecules: int = 256  # molecules decoded by sampling (0 disables best-of-N)
    sample_eval_n: int = 8  # samples per molecule
    max_hours: float = 0.0  # stop cleanly after the epoch that would overrun this budget (0: no limit)
    seed: int = 42
    # exposure-bias training: Gaussian noise on the decoder inputs of training steps (model.perturb_prefix); 0: off
    prefix_noise_r: float = 0.0  # A
    prefix_noise_theta_deg: float = 0.0
    prefix_noise_phi_deg: float = 0.0
    # fine-tuning on conformer ensembles (used only when the data holds ensemble files / the model is conditioned)
    external_fraction: float = 0.5  # share of every batch drawn from ensemble molecules (D4), rest mol3d
    condition_dropout: float = 0.1  # null condition for this fraction of training items (medium and source separately)
    val_rows_per_dataset: int = 20000  # validation rows per data set (fixed random subset; 0: all)
    ensemble_eval_molecules: int = 64  # molecules per ensemble data set for COV / MAT / TV per epoch (0: off)
    snapshot_every: int = 0  # weights-only snapshot_epoch<N>.pt every N epochs (0: off), to score a long run's course
    trainable: str = "all"  # TRAINABLE_SCHEMES: which parameters train (partial fine-tuning); the rest stay frozen

    def to_dict(self) -> dict:
        return asdict(self)


# Config fields that may differ between the jobs of one run (Trainer.resume). Every other field of the model, loss,
# train and data configs must equal the checkpoint's: the configs come from the CLI, so a resubmission with a
# forgotten flag would silently continue another experiment (another split or atom order trains on other molecules
# with weights of identical shapes; a larger --epochs rebuilds the cosine and re-warms the LR).
RESUME_FREE_FIELDS = {"train": ("max_hours", "num_workers", "log_every", "compile", "ema_decay", "output_dir", "snapshot_every"),
                      "data": ("vocabulary_check",)}
LOADER_TIMEOUT_S = 600  # seconds for one batch from the loader workers (normal: milliseconds)
RESUME_BASENAME_FIELDS = ("data_files", "vocab_file")  # compared by file name, so the project directory may move


def resume_config_differences(saved: dict, current: dict) -> List[str]:
    """Fields of the model / loss / train / data configs in which a resumed run differs from its checkpoint.

    Args:
        saved: `configs` stored in the checkpoint.
        current: `configs` built from the resuming job's command line.
    Returns:
        "section.field=<checkpoint value> (now <value>)" per differing field, ignoring RESUME_FREE_FIELDS.
        Fields missing from older checkpoints count as their dataclass defaults (data: not compared).
    """
    with_defaults = {
        "model": lambda d: ModelConfig.from_dict(d).to_dict() if d else {},
        "loss": lambda d: {**asdict(LossConfig()), **d},
        "train": lambda d: {**TrainConfig().to_dict(), **d},
        "data": lambda d: d,
    }
    canonical = lambda value: json.dumps(value, sort_keys=True, default=str)  # noqa: E731  tuple == list, as in config.json
    differences = []
    for section, fill in with_defaults.items():
        old, new = fill(dict(saved.get(section, {}))), current.get(section, {})
        for key in sorted(set(old) | set(new)):
            if key in RESUME_FREE_FIELDS.get(section, ()) or (section == "data" and key not in old):
                continue
            before, after = old.get(key), new.get(key)
            if key in RESUME_BASENAME_FIELDS:
                before, after = [[os.path.basename(f) for f in (v if isinstance(v, list) else [v])] for v in (before, after)]
            if canonical(before) != canonical(after):
                differences.append(f"{section}.{key}={old.get(key)!r} (now {new.get(key)!r})")
    claimed = current.get("init", {}).get("init_from")  # --init_from repeated in a resumed job: must be the run's own
    if claimed and claimed != saved.get("init", {}).get("init_from"):
        differences.append(f"init.init_from={saved.get('init', {}).get('init_from')!r} (now {claimed!r})")
    return differences


def code_version(directory: Optional[str] = None) -> Dict[str, object]:
    """{"git_commit", "dirty"} of the code in `directory` (default: this module's), None where git or the repository is
    missing. Recorded per job (config.json "code" and every "resumes" entry): chain links import the code on disk."""
    directory = directory or os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=directory, capture_output=True, text=True, check=True, timeout=30)
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=directory, capture_output=True,
                                text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "dirty": None}
    return {"git_commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


# --- distributed helpers ---
# Works unchanged on NVIDIA (CUDA/NCCL) and AMD (ROCm/HIP/RCCL): on ROCm builds of PyTorch,
# torch.cuda.* drives HIP devices and the "nccl" backend is RCCL.

def slurm_to_torch_env(env: Dict[str, str]) -> Dict[str, str]:
    """Translate srun task variables into the torch.distributed env:// variables.

    torchrun sets RANK / WORLD_SIZE / LOCAL_RANK itself. When processes are started directly
    by `srun` with one task per GPU (the launch style LUMI recommends), only SLURM_PROCID,
    SLURM_STEP_NUM_TASKS and SLURM_LOCALID exist. SLURM_STEP_NUM_TASKS (set for srun job steps)
    is used rather than SLURM_NTASKS so that a single `python train.py` inside a multi-task
    allocation is not mistaken for a distributed run. MASTER_ADDR / MASTER_PORT must still be
    exported by the job script.

    Returns:
        the variables to add (empty if torchrun already set them or this is not an srun step).
    """
    if "RANK" in env or int(env.get("SLURM_STEP_NUM_TASKS", "1")) <= 1:
        return {}
    return {
        "RANK": env["SLURM_PROCID"],
        "WORLD_SIZE": env["SLURM_STEP_NUM_TASKS"],
        "LOCAL_RANK": env.get("SLURM_LOCALID", "0"),
    }


def select_device_index(local_rank: int, n_visible: int) -> int:
    """GPU index for this process.

    If the launcher exposes a single GPU per process (ROCR_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES
    set to the local task id, as in LUMI's job scripts), that GPU is index 0 whatever the local
    rank. If all GPUs of the node are visible (torchrun), use the local rank.

    Raises:
        RuntimeError: several GPUs visible but fewer than local_rank + 1.
    """
    if n_visible == 1:
        return 0
    if local_rank >= n_visible:
        raise RuntimeError(f"LOCAL_RANK={local_rank} but only {n_visible} GPUs are visible to this process")
    return local_rank


def distributed_init() -> tuple[int, int, torch.device]:
    """Initialise torch.distributed under torchrun or srun; returns (rank, world, device)."""
    os.environ.update(slurm_to_torch_env(dict(os.environ)))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device("cuda", select_device_index(local_rank, torch.cuda.device_count()))
        torch.cuda.set_device(device)  # before init_process_group so NCCL/RCCL binds the right GPU
    else:
        device = torch.device("cpu")
    if world <= 1:
        return 0, 1, device
    for required in ("MASTER_ADDR", "MASTER_PORT"):
        if required not in os.environ:
            raise RuntimeError(f"{required} must be exported by the job script for a {world}-process run")
    # rank 0 alone runs the generation metrics after each epoch while the others wait in the next
    # collective: allow far more than the default 10 min before a waiting rank aborts
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo", timeout=datetime.timedelta(minutes=60))
    return dist.get_rank(), dist.get_world_size(), device


def all_reduce_sum(values: Dict[str, float], device: torch.device) -> Dict[str, float]:
    """Sum a dict of floats over all processes (no-op without distributed)."""
    if not dist.is_initialized():
        return values
    keys = sorted(values)
    tensor = torch.tensor([values[k] for k in keys], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return dict(zip(keys, tensor.tolist()))


def all_reduce_sum_union(values: Dict[str, float], device: torch.device) -> Dict[str, float]:
    """`all_reduce_sum` for dicts whose keys may differ between processes (missing keys count as 0)."""
    if not dist.is_initialized():
        return values
    gathered: List[Optional[List[str]]] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, sorted(values))
    keys = sorted(set().union(*gathered))
    return all_reduce_sum({k: values.get(k, 0.0) for k in keys}, device)


# --- optimisation ---

# Partial fine-tuning (DESIGN_finetuning.md §3.7). The output head and the conditioning (new parameters on a warm start)
# train in every scheme; "lora" needs a model with adapters (ModelConfig.lora_rank > 0), the others one without.
TRAINABLE_SCHEMES = {
    "all": "every parameter",
    "decoder": "everything except the token encoder (encoder.*)",
    "lora": "the decoder's low-rank adapters, the output head and the conditioning",
    "heads": "the output head and the conditioning",
}
ALWAYS_TRAINABLE = ("head.", "conditioning.")


def is_trainable(name: str, scheme: str) -> bool:
    """Whether parameter `name` (as in model.named_parameters()) trains under `scheme`."""
    if scheme == "all" or name.startswith(ALWAYS_TRAINABLE):
        return True
    if scheme == "decoder":
        return not name.startswith("encoder.")
    if scheme == "lora":
        return name.endswith(LORA_PARAMETER_SUFFIXES)
    return False  # heads


def set_trainable(model: InternalCoordsTransformer, scheme: str) -> Tuple[int, int]:
    """Freeze every parameter outside `scheme` (requires_grad False); returns (trainable, total) parameter counts.

    Frozen parameters get no gradient and are left out of the optimizer (build_optimizer), so neither the update nor
    the weight decay touches them; dropout in frozen modules stays active. Call before wrapping in DDP.

    Raises:
        ValueError: unknown scheme, "lora" without adapters, or adapters with another scheme (the adapted matrices would
            train under the adapters).
    """
    if scheme not in TRAINABLE_SCHEMES:
        raise ValueError(f"trainable must be one of {tuple(TRAINABLE_SCHEMES)}, got {scheme!r}")
    if (scheme == "lora") != (model.cfg.lora_rank > 0):
        raise ValueError(f"trainable {scheme!r} with lora_rank {model.cfg.lora_rank}: 'lora' needs adapters (lora_rank > 0) "
                         "and adapters need 'lora'")
    n_trainable = n_total = 0
    for name, param in model.named_parameters():
        param.requires_grad_(is_trainable(name, scheme))
        n_trainable += param.numel() if param.requires_grad else 0
        n_total += param.numel()
    return n_trainable, n_total


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay applied to matrices only (not biases/norms/embeddings)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # graph-bias tables hold one scalar per (layer, head, class) like an embedding: not decayed either
        (decay if param.ndim >= 2 and "embedding" not in name and "graph_bias" not in name else no_decay).append(param)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    # Fused kernel where the build supports it (CUDA, recent ROCm); otherwise the multi-tensor
    # "foreach" implementation, which every backend has. Numerically equivalent.
    try:
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=tuple(cfg.betas), fused=True)
    except (RuntimeError, ValueError, TypeError):
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=tuple(cfg.betas), foreach=True)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup to lr, then cosine decay to lr * min_lr_ratio at total_steps."""
    warmup = max(1, min(cfg.warmup_steps, total_steps // 2))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def unwrap_model(model: nn.Module) -> InternalCoordsTransformer:
    """The plain model inside DistributedDataParallel and/or torch.compile wrappers."""
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(raw, "_orig_mod", raw)


# --- weight averaging ---

class WeightEMA:
    """Exponential moving average of a model's parameters (buffers are taken from the model as they are).

    decay_t = min(decay, (1 + t) / (10 + t)) at update t: the average follows the weights closely early
    on, when they change fast, and averages over ~1 / (1 - decay) steps later.

    Args:
        model: the plain model (not a DDP / compile wrapper); every rank holds identical weights after
            each optimizer step, so every rank keeps an identical average without communication.
        decay: in (0, 1).
    Raises:
        ValueError: decay outside (0, 1).
    """

    def __init__(self, model: nn.Module, decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = decay
        self.updates = 0
        self.names = [name for name, _ in model.named_parameters()]
        self.shadow = [param.detach().clone() for _, param in model.named_parameters()]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        torch._foreach_lerp_(self.shadow, [param.detach() for param in model.parameters()], 1.0 - decay)

    def state_dict(self, model: nn.Module) -> dict:
        """A full model state dict (loadable by `model.load_state_dict`) with the averaged parameters."""
        weights = model.state_dict()
        weights.update(zip(self.names, self.shadow))
        return weights

    @torch.no_grad()
    def load_state_dict(self, weights: dict, updates: int) -> None:
        for name, shadow in zip(self.names, self.shadow):
            shadow.copy_(weights[name])
        self.updates = updates

    @contextmanager
    def applied(self, model: nn.Module):
        """Temporarily swap the averaged parameters into `model` (restored on exit, also on error)."""
        params = list(model.parameters())
        backup = [param.detach().clone() for param in params]
        with torch.no_grad():
            for param, shadow in zip(params, self.shadow):
                param.copy_(shadow)
        try:
            yield
        finally:
            with torch.no_grad():
                for param, saved in zip(params, backup):
                    param.copy_(saved)


# --- checkpoints ---

def save_checkpoint(path: str, model: nn.Module, optimizer, scheduler, state: dict, configs: dict, ema: Optional[WeightEMA] = None):
    """Write a resumable checkpoint atomically.

    The file is written next to `path` and then renamed (atomic on POSIX file systems, Lustre
    included): a job killed at its time limit while saving keeps the previous complete checkpoint
    instead of a truncated one. With `ema`, the averaged weights are stored under "ema" next to the
    raw weights ("model", used for resuming).
    """
    raw = unwrap_model(model)
    payload = {"model": raw.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": state}
    if ema is not None:
        payload["ema"] = ema.state_dict(raw)
        payload["ema_updates"] = ema.updates
    payload["configs"] = configs
    partial = f"{path}.partial"
    torch.save(payload, partial)
    os.replace(partial, path)


def save_snapshot(path: str, model: nn.Module, state: dict, configs: dict, ema: Optional[WeightEMA] = None):
    """Weights-only copy (raw, and EMA if kept) with state and configs, written atomically: loadable by
    `load_model_from_checkpoint` (evaluation), not resumable (no optimizer / scheduler), ~1/3 of a checkpoint."""
    raw = unwrap_model(model)
    payload = {"model": raw.state_dict(), "state": {k: v for k, v in state.items() if k != "history"}, "configs": configs}
    if ema is not None:
        payload["ema"] = ema.state_dict(raw)
        payload["ema_updates"] = ema.updates
    partial = f"{path}.partial"
    torch.save(payload, partial)
    os.replace(partial, path)


WEIGHT_SETS = ("ema", "raw")


def load_model_from_checkpoint(
    path: str, device: torch.device, use_ema: bool = False, weights: Optional[str] = None
) -> tuple[InternalCoordsTransformer, dict]:
    """Rebuild the model from the configs stored in a checkpoint; returns (model, configs).

    `configs["loaded"]` records what was loaded: {"weights": "ema"|"raw", "epoch", "ema_updates"}.

    Args:
        path: checkpoint written by `save_checkpoint`.
        device: target device.
        use_ema: without `weights`: the EMA weights when the checkpoint has them, else raw (default: raw, since
            2026-10-13; before, EMA when saved).
        weights: "ema" (the checkpoint must have EMA weights) or "raw"; overrides `use_ema`.
    Raises:
        ValueError: unknown `weights`, or "ema" requested from a checkpoint saved without EMA weights.
    """
    if weights is not None and weights not in WEIGHT_SETS:
        raise ValueError(f"weights must be one of {WEIGHT_SETS}, got {weights!r}")
    # Load on the CPU: the file also holds the other weight set and the optimizer state (~4x the weights), which
    # must not occupy the inference GPU; only the chosen weights move to `device`.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if weights == "ema" and "ema" not in checkpoint:
        raise ValueError(f"{path} has no EMA weights (saved with EMA off); use weights='raw'")
    chosen = weights or ("ema" if use_ema and "ema" in checkpoint else "raw")
    model = build_model(ModelConfig.from_dict(checkpoint["configs"]["model"]))
    model.load_state_dict(checkpoint["ema"] if chosen == "ema" else checkpoint["model"])
    loaded = {
        "weights": chosen,
        "epoch": int(checkpoint.get("state", {}).get("epoch", -1)),
        "ema_updates": int(checkpoint.get("ema_updates", 0)) if chosen == "ema" else 0,
    }
    configs = {**checkpoint["configs"], "loaded": loaded}
    del checkpoint
    return model.to(device), configs


WARM_START_FIXED_FIELDS = ("atom_order", "decoder_inputs", "rtheta_head", "phi_head", "vocab_size", "pad_id")


def parametrized_names(model: nn.Module, weights: dict) -> dict:
    """`weights` of a model without adapters, renamed for `model`'s parametrized tensors (model.LowRankDelta):
    `<module>.<name>` -> `<module>.parametrizations.<name>.original`; other keys unchanged."""
    renamed = dict(weights)
    for key in model.state_dict():
        if key.endswith(".original") and ".parametrizations." in key:
            module, name = key[: -len(".original")].split(".parametrizations.")
            if f"{module}.{name}" in renamed:
                renamed[key] = renamed.pop(f"{module}.{name}")
    return renamed


def load_initial_weights(model: InternalCoordsTransformer, path: str, weights: str = "raw",
                         loss_config: Optional[dict] = None) -> dict:
    """Warm start: copy one weight set of a checkpoint into `model` (optimizer, scheduler and epoch start fresh).

    Args:
        model: built from the new run's ModelConfig.
        path: checkpoint written by `save_checkpoint`.
        weights: "raw" or "ema".
        loss_config: the new run's LossConfig as a dict, compared with the checkpoint's (informational: a fine-tune
            may change the loss on purpose, but a forgotten flag such as --phi_smoothing_deg changes it silently).
    A conditioned model may start from an unconditioned checkpoint (fine-tuning from pretraining): exactly the
    `conditioning.*` parameters are then missing and keep their initialisation (zero projections: the model starts as
    the checkpoint). Likewise a model with low-rank adapters from a checkpoint without them: its decoder matrices load
    into the parametrized originals and only the `lora_A` / `lora_B` parameters are new (B = 0: the model starts as the
    checkpoint). Everything else must match.

    Returns:
        {"differing_model_fields": ModelConfig fields whose values differ from the checkpoint's (non-structural
        settings such as head precision may legitimately change; structural ones fail the state-dict load),
        "epoch", "ema_updates": the state that was loaded (None if not stored), since `path` may be a checkpoint
        that a running job rewrites every epoch, "new_parameters": names left at their initialisation,
        "differing_loss_fields": {field: [checkpoint value, new value]} (empty without `loss_config`)}.
    Raises:
        ValueError: unknown `weights`, "ema" requested from a checkpoint saved without EMA weights, a
            `WARM_START_FIXED_FIELDS` value differs (e.g. a string-order checkpoint onto dfs data), or a conditioned
            checkpoint's media / sources differ from the model's (the ids would change meaning), or a checkpoint with
            adapters has another lora_rank / lora_alpha than the model.
        RuntimeError: the parameters do not match (different architecture, or missing parameters other than
            `conditioning.*` and adapters).
    """
    if weights not in WEIGHT_SETS:
        raise ValueError(f"weights must be one of {WEIGHT_SETS}, got {weights!r}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if weights == "ema" and "ema" not in checkpoint:
        raise ValueError(f"{path} has no EMA weights (saved with EMA off); use weights='raw'")
    saved = ModelConfig.from_dict(checkpoint["configs"]["model"]).to_dict()
    differing = sorted(k for k, v in model.cfg.to_dict().items() if saved.get(k) != v)
    # same tensor shapes, different meaning: these would load silently and train nonsense
    semantic = [k for k in differing if k in WARM_START_FIXED_FIELDS]
    if saved.get("condition_media"):  # a conditioned checkpoint: its ids must keep their names
        semantic += [k for k in differing if k in ("condition_media", "condition_sources")]
    if saved.get("lora_rank"):  # adapters of another scale would load silently and change the starting model
        semantic += [k for k in differing if k in ("lora_rank", "lora_alpha")]
    if semantic:
        raise ValueError(f"{path}: {', '.join(f'{k} {saved[k]!r} vs {getattr(model.cfg, k)!r}' for k in semantic)}; "
                         "a warm start needs the same values")
    state = checkpoint["ema"] if weights == "ema" else checkpoint["model"]
    if not saved.get("lora_rank"):  # plain decoder matrices onto adapted ones (a no-op for a model without adapters)
        state = parametrized_names(model, state)
    result = model.load_state_dict(state, strict=False)
    missing = list(result.missing_keys)
    unexpected_missing = [k for k in missing if not ((k.startswith("conditioning.") and not saved.get("condition_media"))
                                                     or (k.endswith(LORA_PARAMETER_SUFFIXES) and not saved.get("lora_rank")))]
    if unexpected_missing or result.unexpected_keys:
        raise RuntimeError(f"{path}: parameters do not match the model: missing {unexpected_missing}, unexpected "
                           f"{list(result.unexpected_keys)}")
    saved_loss = {**asdict(LossConfig()), **checkpoint["configs"].get("loss", {})}
    differing_loss = {k: [saved_loss.get(k), v] for k, v in (loss_config or {}).items() if saved_loss.get(k) != v}
    return {"differing_model_fields": differing, "epoch": checkpoint.get("state", {}).get("epoch"),
            "ema_updates": checkpoint.get("ema_updates"), "new_parameters": missing, "differing_loss_fields": differing_loss}


# --- evaluation ---

LOSS_KEYS = ("loss", "loss_r", "loss_theta", "loss_phi")
Groupings = Dict[str, Tuple[np.ndarray, List[str]]]  # grouping name -> (group code per data row, -1 = none; group names)


def _metric_sums(head, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
                 point: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
    """MAE / NLL / HPD sums and counts of one (sub-)batch (losses.zmatrix_metrics, distribution_metrics); `point`: the
    head's point estimate of `out` if already computed."""
    is_hydrogen = batch["atomic_numbers"] == 1
    point = point_estimate_in_chunks(head, out) if point is None else point
    target, coord_mask = batch["internal_coords"], batch["coord_mask"]
    sums = zmatrix_metrics(point["r"], point["theta"], point["phi"], target, coord_mask, is_hydrogen)
    sums.update(distribution_metrics(out, target, coord_mask, is_hydrogen))
    return sums


@torch.no_grad()
def evaluate_teacher_forced(model: nn.Module, loader: Iterable, loss_cfg: LossConfig, device: torch.device, bf16: bool,
                            groupings: Optional[Groupings] = None):
    """Validation loss, point-estimate MAE and (distributional heads) NLL / HPD / mixture metrics.

    Args:
        groupings: optional row groups (e.g. data set), looked up by each batch's `index`
            (data rows); every group's metrics come from the same forward passes. A group's losses are the row-weighted
            means of its sub-batch losses (the overall ones: the mean over batches).
    Returns:
        the metrics, or with `groupings` only {grouping: {group name: metrics}} (no overall pass).
    """
    model.eval()
    head = unwrap_model(model).head
    sums: Dict[str, float] = {"loss": 0.0, "loss_r": 0.0, "loss_theta": 0.0, "loss_phi": 0.0, "n_batches": 0.0}
    group_sums: Dict[str, float] = {}  # "<grouping>|<group>|<key>"
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            out = model(batch)
        if groupings is None:
            losses = zmatrix_loss(out, batch["internal_coords"], batch["coord_mask"], loss_cfg)
            for k in LOSS_KEYS:
                sums[k] += float(losses[k])
            sums["n_batches"] += 1
            for k, v in _metric_sums(head, out, batch).items():
                sums[k] = sums.get(k, 0.0) + v
            continue
        point = point_estimate_in_chunks(head, out)  # once per batch, sliced per group
        rows = batch["index"].cpu().numpy()
        for grouping, (codes, names) in groupings.items():
            batch_codes = codes[rows]
            for code in np.unique(batch_codes[batch_codes >= 0]):
                selected = torch.from_numpy(np.flatnonzero(batch_codes == code)).to(device)
                sub_out = {k: v[selected] for k, v in out.items()}
                sub_batch = {k: batch[k][selected] for k in ("internal_coords", "coord_mask", "atomic_numbers")}
                sub_losses = zmatrix_loss(sub_out, sub_batch["internal_coords"], sub_batch["coord_mask"], loss_cfg)
                values = {k: float(sub_losses[k]) * len(selected) for k in LOSS_KEYS}
                sub_point = {k: v[selected] for k, v in point.items()}
                values.update(_metric_sums(head, sub_out, sub_batch, sub_point), n_rows=float(len(selected)))
                prefix = f"{grouping}|{names[code]}|"
                for k, v in values.items():
                    group_sums[prefix + k] = group_sums.get(prefix + k, 0.0) + v
    if groupings is None:
        sums = all_reduce_sum(sums, device)
        result = {k: sums[k] / max(sums["n_batches"], 1.0) for k in LOSS_KEYS}
        result.update(finalize_metrics(sums))
        return result
    group_sums = all_reduce_sum_union(group_sums, device)  # a rank may not see every group
    grouped: Dict[str, Dict[str, Dict[str, float]]] = {grouping: {} for grouping in groupings}
    collected: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key, value in group_sums.items():
        grouping, name, metric = key.split("|", 2)
        collected.setdefault((grouping, name), {})[metric] = value
    for (grouping, name), values in collected.items():
        metrics = {k: values[k] / max(values["n_rows"], 1.0) for k in LOSS_KEYS}
        metrics.update(finalize_metrics(values))
        grouped[grouping][name] = metrics
    return grouped


def _molecule_rmsds(generated: torch.Tensor, batch: dict[str, torch.Tensor]) -> tuple[list[float], list[float]]:
    """Kabsch RMSD (A) per molecule between generated and reference Z-matrices, via Cartesians.

    Returns:
        (all-atom RMSDs, heavy-atom RMSDs), both in the fixed atom order of the data (no symmetry
        matching). The heavy-atom value is not affected by rotations of equivalent hydrogens (methyl
        groups), which dominate the all-atom value for many molecules.
    """
    refs = torch.where(batch["reference_mask"], batch["references"], torch.full_like(batch["references"], -1)).cpu().numpy()
    generated_np = generated.float().cpu().numpy().astype(np.float64)
    reference_np = batch["internal_coords"].float().cpu().numpy().astype(np.float64)
    heavy_np = (batch["atomic_numbers"] != 1).cpu().numpy()
    rmsds, heavy_rmsds = [], []
    for b in range(generated.shape[0]):
        n = int(batch["n_atoms"][b])
        predicted = internal_to_cartesian(generated_np[b, :n], refs[b, :n])
        reference = internal_to_cartesian(reference_np[b, :n], refs[b, :n])
        heavy = heavy_np[b, :n]
        rmsds.append(kabsch_rmsd(predicted, reference))
        heavy_rmsds.append(kabsch_rmsd(predicted[heavy], reference[heavy]))
    return rmsds, heavy_rmsds


def repeat_batch(batch: dict[str, torch.Tensor], n: int) -> dict[str, torch.Tensor]:
    """Repeat every molecule n times, consecutively (rows b*n .. b*n+n-1 are molecule b)."""
    return {k: v.repeat_interleave(n, dim=0) for k, v in batch.items()}


@torch.no_grad()
def evaluate_generation(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    bf16: bool,
    sample_loader: Iterable | None = None,
    sample_n: int = 0,
    seed: int = 0,
) -> Dict[str, float]:
    """Autoregressive generation quality.

    Point decoding on `loader`: MAE of the generated Z-matrix and mean Kabsch RMSD (A) of the
    reconstructed Cartesian geometry. If `sample_loader` and sample_n > 0: every molecule is
    also decoded sample_n times by sampling (T = 1, generator seeded with `seed` so epochs are
    comparable) -> `gen_best_of_{n}_rmsd` (best sample per molecule) and `gen_sampled_mean_rmsd`.
    Every RMSD also as heavy-atom RMSD (`*_rmsd_heavy`). Runs on the main process only (no
    all-reduce): the subsets are fixed and small.
    """
    model.eval()
    raw = unwrap_model(model)
    sums: Dict[str, float] = {"rmsd_sum": 0.0, "rmsd_heavy_sum": 0.0, "n_molecules": 0.0}
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            generated = raw.generate(batch)
        generated = generated.float()
        for k, v in zmatrix_metrics(generated[..., 0], generated[..., 1], generated[..., 2], batch["internal_coords"], batch["coord_mask"], batch["atomic_numbers"] == 1).items():
            sums[k] = sums.get(k, 0.0) + v
        rmsds, heavy_rmsds = _molecule_rmsds(generated, batch)
        for rmsd, heavy_rmsd in zip(rmsds, heavy_rmsds):  # one at a time: same summation order as before
            sums["rmsd_sum"] += rmsd
            sums["rmsd_heavy_sum"] += heavy_rmsd
            sums["n_molecules"] += 1
    result = {f"gen_{k}": v for k, v in finalize_metrics(sums).items()}
    result["gen_rmsd"] = sums["rmsd_sum"] / max(sums["n_molecules"], 1.0)
    result["gen_rmsd_heavy"] = sums["rmsd_heavy_sum"] / max(sums["n_molecules"], 1.0)
    if sample_loader is not None and sample_n > 0:
        generator = torch.Generator(device=device).manual_seed(seed)
        totals = {"best": 0.0, "mean": 0.0, "best_heavy": 0.0, "mean_heavy": 0.0}
        count = 0
        for batch in sample_loader:
            batch = repeat_batch(move_batch(batch, device), sample_n)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                generated = raw.generate(batch, decoding="sample", generator=generator)
            for suffix, values in zip(("", "_heavy"), _molecule_rmsds(generated, batch)):
                per_molecule = np.asarray(values).reshape(-1, sample_n)
                totals[f"best{suffix}"] += float(per_molecule.min(axis=1).sum())
                totals[f"mean{suffix}"] += float(per_molecule.mean(axis=1).sum())
            count += len(values) // sample_n
        for suffix in ("", "_heavy"):
            result[f"gen_best_of_{sample_n}_rmsd{suffix}"] = totals[f"best{suffix}"] / max(count, 1)
            result[f"gen_sampled_mean_rmsd{suffix}"] = totals[f"mean{suffix}"] / max(count, 1)
    return result


def generation_selection_metric(gen_metrics: Dict[str, float], sample_n: int) -> Optional[tuple[str, float]]:
    """The metric `best_generation.pt` minimises: heavy-atom best-of-N RMSD if sampled, else point RMSD.

    Args:
        gen_metrics: output of `evaluate_generation` (empty on ranks other than 0).
        sample_n: N of the best-of-N key.
    Returns:
        (key, value), or None when no generation metric was computed.
    """
    for key in (f"gen_best_of_{sample_n}_rmsd_heavy", "gen_rmsd_heavy"):
        if key in gen_metrics:
            return key, float(gen_metrics[key])
    return None


# --- training ---

def drop_condition(batch: Dict[str, torch.Tensor], p: float) -> Dict[str, torch.Tensor]:
    """Replace `medium` and `source` by the null id 0, each independently with probability p (conditioned batches)."""
    out = dict(batch)
    for key in ("medium", "source"):
        if key in batch and p > 0:
            keep = torch.rand(batch[key].shape, device=batch[key].device) >= p
            out[key] = torch.where(keep, batch[key], torch.zeros_like(batch[key]))
    return out


VAL_DATASET_METRICS = ("loss", "loss_r", "loss_theta", "loss_phi", "mae_r", "mae_theta", "mae_phi", "mae_r_heavy",
                       "mae_theta_heavy", "mae_phi_heavy", "nll_r", "nll_theta", "nll_phi", "hpd50_phi", "hpd90_phi",
                       "phi_effective_components", "phi_width_deg")  # φ mode count and width per set (round 14 C3)

class Trainer:
    """Owns model/optimizer/loaders and runs the epoch loop (see module docstring)."""

    def __init__(
        self,
        model: InternalCoordsTransformer,
        train_set: InternalCoordsDataset,
        val_set: InternalCoordsDataset,
        train_cfg: TrainConfig,
        loss_cfg: LossConfig,
        configs: dict,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
        train_sampler: Optional[Sampler] = None,
        val_groups: Optional[Groupings] = None,
        generation_set: Optional[Dataset] = None,
        ensemble_sets: Optional[Dict[str, tuple]] = None,
    ):
        """Args beyond the configs (fine-tuning; module docstring):
            train_sampler: yields training items (ConformerGroupSampler, with its own DDP striding); default shuffling.
            val_groups: {"dataset": (code per data row, labels)}: validation metrics per data set from one pass over
                `val_set`.
            generation_set: validation molecules for the per-epoch generation metrics (default `val_set`).
            ensemble_sets: label -> (dataset, cases, delta) for ensembles.ensemble_sums (every rank, same sets).
        """
        self.cfg, self.loss_cfg, self.configs = train_cfg, loss_cfg, configs
        self.device, self.rank, self.world_size = device, rank, world_size
        self.bf16 = train_cfg.bf16
        sigma = (train_cfg.prefix_noise_r, train_cfg.prefix_noise_theta_deg, train_cfg.prefix_noise_phi_deg)
        self.prefix_noise = sigma if any(s > 0 for s in sigma) else None  # None: the exact teacher-forcing path
        self.pad_id = train_set.tokenizer.pad_id
        self.train_loader = self._loader(train_set, shuffle=True, sampler=train_sampler)
        # one loader: per-data-set and per-cell metrics come from row groups of the same pass (one loader per group,
        # ~50 with ConfSolv, exhausted the node's memory with persistent workers, OOM of smoke 22884925, and took 177 s
        # per epoch without them, smoke 22885089)
        self.val_loader = self._loader(val_set, shuffle=False)
        self.val_groups = val_groups
        self.ensemble_sets = ensemble_sets or {}
        generation_set = val_set if generation_set is None else generation_set
        gen_subset = Subset(generation_set, list(range(min(train_cfg.generate_eval_molecules, len(generation_set)))))
        self.generation_loader = self._loader(gen_subset, shuffle=False, distributed=False) if rank == 0 else None
        self.sample_loader = None
        # regression heads are deterministic (a sample is the point estimate): no best-of-N
        stochastic = not isinstance(model.head, RegressionHead)
        if rank == 0 and stochastic and train_cfg.sample_eval_molecules > 0 and train_cfg.sample_eval_n > 0:
            sample_subset = Subset(generation_set, list(range(min(train_cfg.sample_eval_molecules, len(generation_set)))))
            # each batch is repeated sample_eval_n times, so shrink it to keep the generate batch size
            sample_batch = max(1, train_cfg.batch_size // train_cfg.sample_eval_n)
            self.sample_loader = self._loader(sample_subset, shuffle=False, distributed=False, batch_size=sample_batch)

        model = model.to(device)
        self.raw_model = model
        n_trainable, n_total = set_trainable(model, train_cfg.trainable)  # before DDP, which registers the trainable ones
        self.log(f"Trainable parameters ({train_cfg.trainable}: {TRAINABLE_SCHEMES[train_cfg.trainable]}): "
                 f"{n_trainable:,} of {n_total:,} ({100.0 * n_trainable / n_total:.1f} %)")
        if train_cfg.compile:
            model = torch.compile(model)
        if world_size > 1:
            model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
        self.model = model
        self.optimizer = build_optimizer(self.raw_model, train_cfg)
        self.total_steps = train_cfg.epochs * len(self.train_loader)
        self.scheduler = build_scheduler(self.optimizer, train_cfg, self.total_steps)
        self.ema = WeightEMA(self.raw_model, train_cfg.ema_decay) if train_cfg.ema_decay > 0 else None
        self.state = {"epoch": 0, "step": 0, "best_val_loss": float("inf"), "epochs_without_improvement": 0, "history": []}
        os.makedirs(train_cfg.output_dir, exist_ok=True)

    def _loader(self, dataset, shuffle: bool, distributed: Optional[bool] = None, batch_size: int | None = None,
                sampler: Optional[Sampler] = None) -> DataLoader:
        """DataLoader over `dataset`; `sampler` (already rank-aware) replaces shuffling and the DistributedSampler."""
        distributed = self.world_size > 1 if distributed is None else distributed
        if sampler is None and distributed:
            sampler = DistributedSampler(dataset, shuffle=shuffle, seed=self.cfg.seed)
        return DataLoader(
            dataset,
            batch_size=batch_size or self.cfg.batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            collate_fn=CollateWithPad(self.pad_id),
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=shuffle,
            persistent_workers=self.cfg.num_workers > 0,
            # a stuck worker becomes an error (the next job of a chain resumes) instead of a silent hang that runs out
            # the job's time limit (smoke 22993764 stalled for 28 min; not reproducible, 22995936)
            timeout=LOADER_TIMEOUT_S if self.cfg.num_workers > 0 else 0,
        )

    def resume(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        # the configs come from the CLI, not the checkpoint: a resume without the original flags would silently
        # continue a different experiment
        saved_configs = checkpoint.get("configs", {})
        changed = resume_config_differences(saved_configs, self.configs)
        if changed:
            free = ", ".join(f for fields in RESUME_FREE_FIELDS.values() for f in fields)
            raise ValueError(f"{checkpoint_path} was trained with {'; '.join(changed)}. Pass the run's original flags to resume "
                             f"(only {free} may change); to train longer or change the experiment, start a new run with --init_from")
        # lineage: where the weights came from, the first job's command line, and every job that continued the run
        self.configs["resumes"] = [*saved_configs.get("resumes", []),
                                   {"epoch": checkpoint["state"]["epoch"], "argv": self.configs.get("argv"),
                                    "code": self.configs.get("code")}]
        self.configs["argv"] = saved_configs.get("argv", self.configs.get("argv"))
        self.configs["code"] = saved_configs.get("code")  # the first job's; later jobs' in "resumes"
        self.configs.pop("init", None)
        if "init" in saved_configs:
            self.configs["init"] = saved_configs["init"]
        self.raw_model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.state = checkpoint["state"]
        if self.ema is not None:
            if "ema" in checkpoint:
                self.ema.load_state_dict(checkpoint["ema"], checkpoint["ema_updates"])
            else:  # checkpoint written without EMA: start the average at the resumed weights
                self.ema = WeightEMA(self.raw_model, self.cfg.ema_decay)
        self.log(f"Resumed from {checkpoint_path} at epoch {self.state['epoch']}, step {self.state['step']}")

    def log(self, message: str):
        if self.rank == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    def _record(self, record: dict):
        if self.rank == 0:
            self.state["history"].append(record)
            with open(os.path.join(self.cfg.output_dir, "training_log.jsonl"), "a") as f:
                f.write(json.dumps(record) + "\n")

    def _save(self, name: str):
        if self.rank == 0:
            save_checkpoint(os.path.join(self.cfg.output_dir, name), self.model, self.optimizer, self.scheduler, self.state, self.configs, self.ema)

    def train_one_epoch(self) -> Dict[str, float]:
        self.model.train()
        if hasattr(self.train_loader.sampler, "set_epoch"):  # DistributedSampler, ConformerGroupSampler
            self.train_loader.sampler.set_epoch(self.state["epoch"])
        condition_dropout = self.cfg.condition_dropout if self.raw_model.conditioning is not None else 0.0
        sums = {"loss": 0.0, "loss_r": 0.0, "loss_theta": 0.0, "loss_phi": 0.0, "n_batches": 0.0}
        start = time.time()
        for batch_idx, batch in enumerate(self.train_loader, start=1):
            batch = move_batch(batch, self.device)
            if condition_dropout > 0:
                batch = drop_condition(batch, condition_dropout)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                out = self.model(batch) if self.prefix_noise is None else self.model(batch, prefix_noise=self.prefix_noise)
            losses = zmatrix_loss(out, batch["internal_coords"], batch["coord_mask"], self.loss_cfg)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"non-finite loss at step {self.state['step']}")
            self.optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.raw_model)
            self.state["step"] += 1
            for k in sums:
                sums[k] += float(losses[k].detach()) if k != "n_batches" else 1.0
            if batch_idx % self.cfg.log_every == 0:
                self.log(
                    f"epoch {self.state['epoch'] + 1} step {batch_idx}/{len(self.train_loader)} "
                    f"loss {float(losses['loss'].detach()):.4f} "
                    f"(r {float(losses['loss_r']):.3f} theta {float(losses['loss_theta']):.3f} "
                    f"phi {float(losses['loss_phi']):.3f}) grad {float(grad_norm):.2f} lr {self.scheduler.get_last_lr()[0]:.2e} "
                    f"{(time.time() - start) / batch_idx:.2f}s/it"
                )
        sums = all_reduce_sum(sums, self.device)
        return {k: sums[k] / max(sums["n_batches"], 1.0) for k in ("loss", "loss_r", "loss_theta", "loss_phi")}

    def _distribution_summary(self, val_metrics: dict[str, float], gen_metrics: dict[str, float]) -> str:
        """Log-line suffix with phi NLL / calibration and best-of-N RMSD (empty for regression)."""
        parts = []
        if "nll_phi" in val_metrics:
            coverage = f"{val_metrics['hpd50_phi']:.2f}/{val_metrics['hpd90_phi']:.2f}"
            parts.append(f"NLL phi {val_metrics['nll_phi']:.3f} hpd50/90 {coverage}")
        best_key = f"gen_best_of_{self.cfg.sample_eval_n}_rmsd"
        if best_key in gen_metrics:
            parts.append(f"best-of-{self.cfg.sample_eval_n} RMSD {gen_metrics[best_key]:.3f} A")
        return "".join(f" | {part}" for part in parts)

    def _out_of_time(self, fit_start: float, epochs_this_job: int) -> bool:
        """True if another epoch would exceed `max_hours` (projected from this job's mean epoch time + 10 %).

        The decision is summed over ranks: a rank that stopped alone would leave the others waiting
        forever in the next collective.
        """
        if self.cfg.max_hours <= 0:
            return False
        elapsed = time.time() - fit_start
        projected = elapsed + 1.1 * elapsed / max(epochs_this_job, 1)
        votes = all_reduce_sum({"stop": float(projected > self.cfg.max_hours * 3600.0)}, self.device)
        return votes["stop"] > 0

    def validate(self) -> tuple[Dict[str, float], dict]:
        """Teacher-forced validation: (metrics, extra record keys).

        Without `val_groups`: the metrics of `val_set` and no extra keys. With them: per data set
        `val_<label>_<metric>` (VAL_DATASET_METRICS) and the metrics averaged over the data sets with equal weight.
        """
        if self.val_groups is None:
            return evaluate_teacher_forced(self.model, self.val_loader, self.loss_cfg, self.device, self.bf16), {}
        grouped = evaluate_teacher_forced(self.model, self.val_loader, self.loss_cfg, self.device, self.bf16, self.val_groups)
        datasets = grouped.get("dataset", {})
        keys = set.intersection(*(set(m) for m in datasets.values()))
        averaged = {k: float(np.mean([m[k] for m in datasets.values()])) for k in sorted(keys)}
        extra = {f"val_{label}_{k}": m[k] for label, m in datasets.items() for k in VAL_DATASET_METRICS if k in m}
        return averaged, extra

    def fit(self) -> dict:
        self.log(f"Training {self.raw_model.n_parameters() / 1e6:.1f}M parameters for {self.cfg.epochs} epochs, "
                 f"{len(self.train_loader)} steps/epoch, world size {self.world_size}, device {self.device}")
        fit_start, epochs_this_job = time.time(), 0
        while self.state["epoch"] < self.cfg.epochs:
            epoch_start, step_start = time.time(), self.state["step"]
            train_metrics = self.train_one_epoch()
            timing = {"time_train_s": time.time() - epoch_start, "train_steps": self.state["step"] - step_start}
            timing["train_s_per_step"] = timing["time_train_s"] / max(timing["train_steps"], 1)  # incl. loader stalls
            with self.ema.applied(self.raw_model) if self.ema is not None else nullcontext():
                phase_start = time.time()
                val_metrics, per_dataset = self.validate()
                timing["time_validate_s"] = time.time() - phase_start
                gen_metrics = {}
                if self.generation_loader:
                    phase_start = time.time()
                    gen_metrics = evaluate_generation(
                        self.model, self.generation_loader, self.device, self.bf16,
                        self.sample_loader, self.cfg.sample_eval_n, self.cfg.seed,
                    )
                    timing["time_generate_s"] = time.time() - phase_start
                if self.ensemble_sets:  # every rank samples its share of the molecules
                    phase_start = time.time()
                    results = {}
                    for label, (dataset, cases, delta) in self.ensemble_sets.items():
                        sums = ensemble_sums(self.raw_model, dataset, cases, delta, self.device, self.bf16, self.cfg.seed,
                                             self.rank, self.world_size)
                        results[label] = finalize_ensemble_sums(all_reduce_sum(sums, self.device))
                    if self.rank == 0:
                        gen_metrics.update(ensemble_record(results))
                    timing["time_ensemble_s"] = time.time() - phase_start
            self.state["epoch"] += 1
            record = {
                "epoch": self.state["epoch"], "step": self.state["step"], "lr": self.scheduler.get_last_lr()[0],
                "time_s": time.time() - epoch_start, **timing,
                **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()},
                **per_dataset, **gen_metrics,
            }
            self._record(record)
            self.log(
                f"epoch {self.state['epoch']}: train {train_metrics['loss']:.4f} val {val_metrics['loss']:.4f} | "
                f"val MAE r {val_metrics['mae_r']:.4f} A, theta {val_metrics['mae_theta']:.2f} deg, phi {val_metrics['mae_phi']:.2f} deg"
                + (f" | AR MAE r {gen_metrics['gen_mae_r']:.4f} theta {gen_metrics['gen_mae_theta']:.2f} phi {gen_metrics['gen_mae_phi']:.2f} RMSD {gen_metrics['gen_rmsd']:.3f} A"
                   if "gen_mae_r" in gen_metrics else "")  # gen_metrics may hold only ensemble metrics (generation readout off)
                + self._distribution_summary(val_metrics, gen_metrics)
            )
            selection = generation_selection_metric(gen_metrics, self.cfg.sample_eval_n)
            improved = val_metrics["loss"] < self.state["best_val_loss"]
            if improved:
                self.state["best_val_loss"] = val_metrics["loss"]
                self.state["epochs_without_improvement"] = 0
                if selection is None:  # best_model.pt only when no generation metric selects best_generation.pt
                    self._save("best_model.pt")
            else:
                self.state["epochs_without_improvement"] += 1
            if selection is not None and selection[1] < self.state.get("best_generation", float("inf")):  # absent in older checkpoints
                self.state["best_generation"] = selection[1]
                self._save("best_generation.pt")
                self.log(f"best_generation.pt: {selection[0]} {selection[1]:.4f} A")
            self._save("last_checkpoint.pt")
            if self.rank == 0 and self.cfg.snapshot_every > 0 and self.state["epoch"] % self.cfg.snapshot_every == 0:
                save_snapshot(os.path.join(self.cfg.output_dir, f"snapshot_epoch{self.state['epoch']}.pt"), self.model,
                              self.state, self.configs, self.ema)
            epochs_this_job += 1
            if 0 < self.cfg.early_stop_patience <= self.state["epochs_without_improvement"]:
                self.log(f"Early stopping: no improvement for {self.cfg.early_stop_patience} epochs")
                break
            if self.state["epoch"] < self.cfg.epochs and self._out_of_time(fit_start, epochs_this_job):
                # a fixed copy per job of a chain: the state to branch from (e.g. fine-tuning after day 1)
                self._save(f"checkpoint_epoch{self.state['epoch']}.pt")
                self.log(f"Stopping after epoch {self.state['epoch']}: the next epoch would exceed --max_hours "
                         f"{self.cfg.max_hours}; resume from last_checkpoint.pt to continue "
                         f"(this state is kept as checkpoint_epoch{self.state['epoch']}.pt)")
                break
        return self.state
