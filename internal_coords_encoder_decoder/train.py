#!/usr/bin/env python
"""Command-line entry point for training (single GPU/CPU, or multi-GPU via torchrun or srun).

Examples:
    # toy run on a laptop
    python train.py --data_files ic/mol3d_sample_2k_smiles_internal_coords.h5 \\
        --vocab_file ../mol3d_data/smiles_vocab_v2.json --epochs 3 --batch_size 16 \\
        --d_model 128 --n_encoder_layers 2 --n_decoder_layers 2 --output_dir results/toy

    # one node, several GPUs (torchrun; on LUMI prefer srun with one task per GCD, see train.sh)
    torchrun --nproc_per_node 8 train.py --data_files ic/*_smiles_internal_coords.h5 \\
        --vocab_file ../mol3d_data/smiles_vocab_v2.json --output_dir results/full

    # distributional heads (ablations: any combination of the two switches)
    python train.py ... --rtheta_head gaussian --phi_head von_mises
    python train.py ... --rtheta_head gaussian --phi_head binned

    # fine-tuning on conformer ensembles (DESIGN_finetuning.md): mol3d + external files, medium / source condition,
    # warm start from a pretraining checkpoint; ensemble files are sampled by molecule (sampling.py), 50 % per batch
    python train.py --data_files ic/mol3d_mil*_smiles_internal_coords.h5 ic/external/*_smiles_internal_coords.h5 \\
        --vocab_file ../mol3d_data/smiles_vocab_v2.json --split scaffold --condition \\
        --init_from results/pretrain_smiles_1014/checkpoint_epoch191.pt --lr 1e-4 --warmup_steps 500 ...

    # partial fine-tuning (DESIGN_finetuning.md §3.7): freeze the encoder, train decoder adapters only, or the head only
    python train.py ... --init_from <checkpoint> --trainable decoder | lora [--lora_rank 16 --lora_alpha 32] | heads

    # resume (same flags; only --max_hours, --num_workers, --log_every, --compile, --ema_decay, --snapshot_every may change;
    # a repeated --init_from must be the run's own, so every job of a chain can run the same command)
    python train.py ... --resume_from results/full/last_checkpoint.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import (  # noqa: E402
    SPLIT_METHODS, InternalCoordsDataset, RaggedInternalCoords, check_split_leaks, describe, splits_for_config,
)
from ensembles import ensemble_eval_sets  # noqa: E402
from losses import LossConfig, validate_loss_config  # noqa: E402
from model import GRAPH_BIAS_TYPES, ModelConfig, build_model  # noqa: E402
from output_heads import PHI_HEADS, RTHETA_HEADS, TargetMarginals  # noqa: E402
from molecule_graph import largest_ring_sizes  # noqa: E402
from sampling import ConformerGroupSampler, RepeatedRowSampler  # noqa: E402
from tokenizers import MODES, SequenceTokenizer  # noqa: E402
from training import TRAINABLE_SCHEMES, TrainConfig, Trainer, code_version, distributed_init, load_initial_weights  # noqa: E402

RING_OVERSAMPLE_MIN_SIZE = 9  # = the "macrocycle" chemistry tag of evaluate.py (any ring of more than 8 atoms)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--data_files", nargs="+", required=True, help="Preprocessed *_internal_coords.h5 files")
    g.add_argument("--vocab_file", required=True)
    g.add_argument("--mode", choices=MODES, default=None, help="Defaults to the mode stored in the data files")
    g.add_argument("--exclude_hydrogens", action="store_true", help="Train on heavy atoms only")
    g.add_argument("--max_atoms", type=int, default=128, help="Drop molecules with more atoms (also sets the model limit)")
    g.add_argument("--max_tokens", type=int, default=192, help="Drop molecules with longer token sequences (incl. bos/eos)")
    g.add_argument("--train_ratio", type=float, default=0.9)
    g.add_argument("--val_ratio", type=float, default=0.05)
    g.add_argument("--split", choices=SPLIT_METHODS, default="source",
                   help="source: by a hash of each molecule's source row (same split for SMILES / SELFIES / atom orders); "
                        "position: by row position (runs before 2026-10-09); scaffold: Bemis-Murcko scaffold split of "
                        "external_data/make_splits.py (mol3d <source>_split.h5 files, external metadata/split; its own "
                        "80/10/10 fractions, --train_ratio/--val_ratio ignored), aborts if a string is in train and val/test")
    g.add_argument("--randomize_smiles", type=float, default=0.0,
                   help="Probability per training molecule of a random SMILES of it (augmentation.py; SMILES, no graph bias)")
    g.add_argument("--ring_oversample", type=int, default=1,
                   help=f"Visits per epoch of the training molecules whose largest ring has >= {RING_OVERSAMPLE_MIN_SIZE} atoms "
                        "(sampling.RepeatedRowSampler; with conformer ensembles sampling.ConformerGroupSampler: such "
                        "mol3d rows and ensemble molecules are drawn k times per epoch; 1: off; round 20, round 27)")
    g.add_argument("--max_molecules", type=int, default=None, help="Use only the first N molecules (debugging)")
    g.add_argument("--train_fraction", type=float, default=1.0,
                   help="Train on a seeded random fraction of the training split (validation / test unchanged; fractions of one "
                        "seed are nested; single-structure data only; data-scaling study E22, round 21); 1.0: all")

    g = p.add_argument_group("model")
    g.add_argument("--d_model", type=int, default=512)
    g.add_argument("--n_heads", type=int, default=8)
    g.add_argument("--n_encoder_layers", type=int, default=6)
    g.add_argument("--n_decoder_layers", type=int, default=6)
    g.add_argument("--d_feedforward", type=int, default=2048)
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--r_min", type=float, default=0.6)
    g.add_argument("--r_max", type=float, default=3.0)
    g.add_argument("--rtheta_head", choices=RTHETA_HEADS, default="gaussian", help="r, theta: Gaussian, binned (+ in-bin offset) or regression")
    g.add_argument("--phi_head", choices=PHI_HEADS, default="von_mises", help="phi: von Mises mixture, bins, or (sin, cos) regression")
    g.add_argument("--n_components_phi", type=int, default=6)
    g.add_argument("--kappa_min", type=float, default=0.1)
    g.add_argument("--kappa_max", type=float, default=1e6, help="von Mises: width floor 1/sqrt(kappa_max) (1e6: 0.057 deg)")
    g.add_argument("--sigma_min_r", type=float, default=3e-4, help="Angstrom")
    g.add_argument("--sigma_min_theta_deg", type=float, default=0.02)
    g.add_argument("--n_phi_bins", type=int, default=72)
    g.add_argument("--n_r_bins", type=int, default=960, help="Binned r: bins over [r_min, r_max] (960: 2.5 mA)")
    g.add_argument("--n_theta_bins", type=int, default=360, help="Binned theta: bins over [0, 180] deg (360: 0.5 deg)")
    g.add_argument("--no_head_fp32", action="store_true",
                   help="Head output projections in bf16 under autocast, as runs before 2026-10-12 (quantises r/theta/phi)")
    g.add_argument("--decoder_inputs", type=int, choices=(1, 2, 3), default=2,
                   help="Decoder step inputs: 1 original; 2 adds hydrogen counts and the full record of the placed atom; "
                        "3 adds the ring-closure target (position of the ring atom to close onto, bonds left; round 20)")
    g.add_argument("--phi_scan_bins", type=int, default=0,
                   help="Phi scan decoder input with this many probe dihedrals (nearest earlier atom and N/O around each "
                        "possible position of the atom; round 21, arm A10); 0 = off")
    g.add_argument("--graph_bias", action="store_true",
                   help="Learned self-attention bias per layer, head and graph hop distance (encoder and decoder)")
    g.add_argument("--graph_max_hop", type=int, default=5, help="Graph bias: largest hop distance with its own class")
    g.add_argument("--graph_bias_type", choices=GRAPH_BIAS_TYPES, default="hops",
                   help="Graph bias: one weight per hop-distance class (hops) or per adjacency power A, A^2, ... (adjacency)")
    g.add_argument("--graph_adjacency_powers", type=int, default=3, help="Graph bias type adjacency: highest power of A")
    g.add_argument("--init_marginal_molecules", type=int, default=20000,
                   help="Training molecules whose pooled targets initialise distributional heads (0: built-in mol3d statistics)")
    g.add_argument("--condition", action="store_true",
                   help="Medium / source conditioning (fine-tuning on conformer ensembles): names from the data files, or "
                        "from a conditioned --init_from checkpoint")
    g.add_argument("--holdout_media", default="",
                   help="--condition: comma-separated media left out of the model (no id: they map to the null id) and never "
                        "drawn for training; validation and ensemble metrics still score them, under null (round 28: unseen-"
                        "solvent test for descriptor conditioning)")

    g = p.add_argument_group("loss")
    g.add_argument("--weight_r", type=float, default=1.0)
    g.add_argument("--weight_theta", type=float, default=1.0)
    g.add_argument("--weight_phi", type=float, default=1.0)
    g.add_argument("--beta_nll", type=float, default=0.5, help="Gaussian heads: beta-NLL exponent (0: plain NLL, required for K > 1)")
    g.add_argument("--phi_smoothing_deg", type=float, default=2.5, help="Binned phi: circular label-smoothing width (>= half a bin)")
    g.add_argument("--offset_loss_weight", type=float, default=1.0, help="Binned heads: weight of the in-bin offset term")
    g.add_argument("--r_smoothing", type=float, default=0.005, help="Binned r: Gaussian label-smoothing width (A; >= 2 bins above 180 bins)")
    g.add_argument("--theta_smoothing_deg", type=float, default=1.0, help="Binned theta: Gaussian label-smoothing width")

    g = p.add_argument_group("training")
    g.add_argument("--output_dir", default=None, help="Default: results/<mode>_<timestamp>")
    g.add_argument("--epochs", type=int, default=50)
    g.add_argument("--batch_size", type=int, default=128, help="Per process")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--min_lr_ratio", type=float, default=0.05)
    g.add_argument("--warmup_steps", type=int, default=2000)
    g.add_argument("--weight_decay", type=float, default=0.05)
    g.add_argument("--grad_clip", type=float, default=1.0)
    g.add_argument("--no_bf16", action="store_true")
    g.add_argument("--compile", action="store_true", help="torch.compile the model (GPU; first compile is slow, set TRITON_CACHE_DIR/TORCHINDUCTOR_CACHE_DIR to node-local /tmp)")
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--early_stop_patience", type=int, default=0,
                   help="Stop after this many epochs without a better validation loss (<= 0: off; the cosine schedule sets the length)")
    g.add_argument("--ema_decay", type=float, default=0.0,
                   help="EMA of the weights for validation, generation metrics and checkpoint selection (0: off, the default "
                        "since 2026-10-13: raw weights generate better with the von Mises head; runs before used 0.9999)")
    g.add_argument("--log_every", type=int, default=100)
    g.add_argument("--generate_eval_molecules", type=int, default=1000,
                   help="Fixed first validation molecules decoded per epoch (point; rank 0 only, ~10 %% of a run's node time). "
                        "Selects best_generation.pt, a noisy smoke metric; 0 together with --sample_eval_molecules 0 saves "
                        "best_model.pt at the lowest validation loss instead")
    g.add_argument("--sample_eval_molecules", type=int, default=256, help="Distributional heads: molecules decoded by sampling (0: off)")
    g.add_argument("--sample_eval_n", type=int, default=8, help="Samples per molecule for best-of-N RMSD")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--resume_from", default=None)
    g.add_argument("--init_from", default=None,
                   help="Warm start: weights of this checkpoint, fresh optimizer / LR schedule / epoch count (fine-tuning)")
    g.add_argument("--init_weights", choices=("raw", "ema"), default="raw", help="Weight set taken by --init_from")
    g.add_argument("--prefix_noise_r", type=float, default=0.0,
                   help="Exposure-bias training: std of Gaussian noise on the decoder-input bond lengths, A (0: off)")
    g.add_argument("--prefix_noise_theta_deg", type=float, default=0.0, help="Same for the input angles, degrees")
    g.add_argument("--prefix_noise_phi_deg", type=float, default=0.0, help="Same for the input dihedrals, degrees")
    g.add_argument("--snapshot_every", type=int, default=0,
                   help="Weights-only snapshot_epoch<N>.pt every N epochs for scoring a long run's course (0: off; may change on resume)")
    g.add_argument("--max_hours", type=float, default=0.0,
                   help="Stop cleanly before an epoch that would exceed this many hours of training (0: no limit)")

    g = p.add_argument_group("fine-tuning on conformer ensembles (only with files that carry metadata/weights)")
    g.add_argument("--external_fraction", type=float, default=0.5,
                   help="Share of every batch drawn from ensemble molecules (one per molecule and epoch), the rest mol3d rows")
    g.add_argument("--condition_dropout", type=float, default=0.1, help="Null condition for this fraction of items (--condition)")
    g.add_argument("--val_rows_per_dataset", type=int, default=20000,
                   help="Several data sets: validation rows per data set, a fixed random subset (0: all)")
    g.add_argument("--ensemble_eval_molecules", type=int, default=64,
                   help="Validation molecules per ensemble data set for COV / MAT / population TV / medium shift per epoch (0: off)")
    g.add_argument("--trainable", choices=tuple(TRAINABLE_SCHEMES), default="all",
                   help="Parameters that train, the rest frozen (needs --init_from unless 'all'): "
                        + "; ".join(f"{k}: {v}" for k, v in TRAINABLE_SCHEMES.items()))
    g.add_argument("--lora_rank", type=int, default=16, help="--trainable lora: adapter rank per decoder matrix")
    g.add_argument("--lora_alpha", type=float, default=32.0, help="--trainable lora: adapter scale alpha / rank")
    return p.parse_args(argv)


HEAD_ARGUMENTS = (
    "rtheta_head", "phi_head", "n_components_phi",
    "kappa_min", "kappa_max", "sigma_min_r", "sigma_min_theta_deg", "n_phi_bins", "n_r_bins", "n_theta_bins",
)  # plus head_fp32 = not --no_head_fp32


def holdout_media(args, data: RaggedInternalCoords) -> list:
    """The `--holdout_media` names (empty without the flag).

    Raises:
        ValueError: without --condition, vacuum, or a name that no data file has.
    """
    names = [name.strip() for name in args.holdout_media.split(",") if name.strip()]
    if names and not args.condition:
        raise ValueError("--holdout_media needs --condition")
    if "vacuum" in names:
        raise ValueError("vacuum cannot be held out (the single-structure data have no other medium)")
    unknown = [name for name in names if name not in data.media_names()]
    if unknown:
        raise ValueError(f"--holdout_media {unknown} not in the data media {data.media_names()}")
    return names


def condition_names(args, data: RaggedInternalCoords, held_out: Sequence[str] = ()) -> tuple[list, list]:
    """(media, sources) of the condition: a conditioned --init_from checkpoint's (ids keep their meaning; names it lacks
    get the null id), else the data's without the `held_out` media. Empty lists without --condition.

    Raises:
        ValueError: a held-out medium that the --init_from checkpoint already has an id for.
    """
    if not args.condition:
        return [], []
    if args.init_from:
        saved = torch.load(args.init_from, map_location="cpu", weights_only=False)["configs"]["model"]
        if saved.get("condition_media"):
            known = [name for name in held_out if name in saved["condition_media"]]
            if known:
                raise ValueError(f"--holdout_media {known}: the --init_from checkpoint was trained with them")
            return list(saved["condition_media"]), list(saved["condition_sources"])
    return [m for m in data.media_names() if m not in held_out], data.source_names()


def validation_rows(dataset_groups: tuple, val_rows: np.ndarray, per_dataset: int, seed: int) -> dict:
    """Data set label -> validation rows (ascending), at most `per_dataset` per label (fixed random subset; 0: all).

    Args:
        dataset_groups: `validation_groups(data)["dataset"]` (label code per data row, labels).
    """
    codes, labels = dataset_groups
    rng = np.random.default_rng(seed)
    out = {}
    for code, label in enumerate(labels):
        rows = val_rows[codes[val_rows] == code]
        if 0 < per_dataset < len(rows):
            rows = np.sort(rng.choice(rows, size=per_dataset, replace=False))
        out[label] = rows
    return out


def validation_groups(data: RaggedInternalCoords) -> dict:
    """Row groups for per-set validation metrics: {"dataset": (label code per data row, labels)}."""
    labels = data.dataset_labels()
    table_label = np.array([labels.index(t.label) for t in data.tables], dtype=np.int16)
    return {"dataset": (table_label[data.row_table()], labels)}


def train_subset(train_indices: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """A seeded random fraction of the training rows, in their original order (data-scaling study E22).

    The rows are the first round(fraction * n) of one permutation drawn from `seed`, so the subsets of one seed are nested
    (12.5 % within 25 % within 50 %) and a scaling curve differs only in how many molecules it adds.

    Args:
        train_indices: (n,) training rows (splits["train"]).
        fraction: share to keep, in (0, 1].
        seed: permutation seed (--seed).
    Returns:
        sorted (k,) int64 rows, k = max(1, round(fraction * n)).
    Raises:
        ValueError: fraction outside (0, 1].
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"--train_fraction must be in (0, 1], got {fraction}")
    order = np.random.default_rng(seed).permutation(len(train_indices))
    keep = order[: max(1, int(round(fraction * len(train_indices))))]
    return np.sort(np.asarray(train_indices)[keep]).astype(np.int64)


def main(argv=None):
    args = parse_args(argv)
    if args.trainable != "all" and not args.init_from:
        raise ValueError(f"--trainable {args.trainable} freezes pretrained weights: it needs --init_from")
    if args.trainable == "lora" and args.lora_rank < 1:
        raise ValueError(f"--trainable lora needs --lora_rank >= 1, got {args.lora_rank}")
    head_kwargs = {name: getattr(args, name) for name in HEAD_ARGUMENTS}
    head_kwargs["head_fp32"] = not args.no_head_fp32
    loss_cfg = LossConfig(
        weight_r=args.weight_r, weight_theta=args.weight_theta, weight_phi=args.weight_phi,
        beta_nll=args.beta_nll, phi_smoothing_deg=args.phi_smoothing_deg, offset_loss_weight=args.offset_loss_weight,
        r_smoothing=args.r_smoothing, theta_smoothing_deg=args.theta_smoothing_deg,
    )
    # fail on invalid head/loss combinations before the (slow) data loading
    validate_loss_config(loss_cfg, ModelConfig(vocab_size=1, pad_id=0, r_min=args.r_min, r_max=args.r_max, **head_kwargs))
    rank, world_size, device = distributed_init()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = RaggedInternalCoords.load(args.data_files, with_cartesian=args.randomize_smiles > 0)
    mode = args.mode or data.mode
    tokenizer = SequenceTokenizer(args.vocab_file, mode)
    n_total = len(data) if args.max_molecules is None else min(args.max_molecules, len(data))
    split_cfg = {"data_files": [os.path.abspath(f) for f in args.data_files], "split": args.split, "split_seed": args.seed,
                 "train_ratio": args.train_ratio, "val_ratio": args.val_ratio, "n_total": n_total}
    splits = splits_for_config(data, split_cfg)
    if args.split == "scaffold":
        check_split_leaks(data.strings, splits)
    if args.train_fraction != 1.0:
        if data.has_ensembles or len(data.dataset_labels()) > 1:
            raise ValueError("--train_fraction is for single-structure data (one data set, no conformer ensembles)")
        splits["train"] = train_subset(splits["train"], args.train_fraction, args.seed)
    graph_max_hop = args.graph_max_hop if args.graph_bias else None
    held_out = holdout_media(args, data)
    media, sources = condition_names(args, data, held_out)
    condition = (media, sources) if media else None
    make = lambda idx, randomize=0.0: InternalCoordsDataset(data, tokenizer, idx, args.exclude_hydrogens, args.max_atoms,  # noqa: E731
                                                          args.max_tokens, graph_max_hop, condition, randomize,
                                                          ring_targets=args.decoder_inputs >= 3)
    # several data sets (fine-tuning): capped validation rows per data set, evaluated per set
    multi = len(data.dataset_labels()) > 1 or data.has_ensembles
    val_groups = validation_groups(data) if multi else None
    val_by_label = validation_rows(val_groups["dataset"], splits["val"], args.val_rows_per_dataset, args.seed) if multi else {}
    train_set = make(splits["train"], args.randomize_smiles)  # validation, generation and ensembles: stored strings
    val_set = make(np.sort(np.concatenate(list(val_by_label.values())))) if multi else make(splits["val"])
    generation_set, ensemble_sets, train_sampler = None, None, None
    if multi:
        labels = val_groups["dataset"][1]
        row_label = val_groups["dataset"][0][val_set.indices]
        # per-epoch generation metrics on mol3d molecules (comparable with pretraining), else the first data set
        first = labels.index("mol3d") if "mol3d" in labels else int(row_label.min())
        generation_set = Subset(val_set, np.flatnonzero(row_label == first).tolist())
    large = np.zeros(0, dtype=np.int64)
    if args.ring_oversample > 1:  # each distinct string parsed once (an ensemble molecule's conformers share it)
        strings = [data.strings[int(i)] for i in train_set.indices]
        distinct = dict.fromkeys(strings)
        for string, size in zip(distinct, largest_ring_sizes(list(distinct), mode, max(1, args.num_workers))):
            distinct[string] = size
        large = np.flatnonzero(np.array([distinct[string] for string in strings], dtype=np.int64) >= RING_OVERSAMPLE_MIN_SIZE)
        del strings, distinct
    if data.has_ensembles:  # implies multi
        train_sampler = ConformerGroupSampler(train_set, args.external_fraction, args.seed, rank, world_size,
                                              large, args.ring_oversample, held_out)
        ensemble_sets = ensemble_eval_sets(data, splits["val"], args.ensemble_eval_molecules, args.seed, make, held_out)
        if not args.condition and rank == 0:
            print("Warning: the data carry conformer ensembles per medium but --condition is off: the model learns the "
                  "media-pooled distribution and cannot be asked for a medium (DESIGN_finetuning.md §3.3)", flush=True)
    elif args.ring_oversample > 1:
        train_sampler = RepeatedRowSampler(len(train_set), large, args.ring_oversample, args.seed, rank, world_size)
    if args.ring_oversample > 1 and rank == 0:
        print(f"Ring oversampling: {len(large)} of {len(train_set)} training rows with a ring of >= "
              f"{RING_OVERSAMPLE_MIN_SIZE} atoms, {args.ring_oversample} visits per epoch ({len(train_sampler)} items per rank)",
              flush=True)
    # silent <unk> tokens hide input information (the v1 SMILES vocabulary lacked '#', '/', '\\')
    check_ids = np.random.default_rng(args.seed).choice(train_set.indices, size=min(20000, len(train_set)), replace=False)
    vocabulary_check = tokenizer.coverage([data.strings[int(i)] for i in check_ids])
    if rank == 0:
        print(f"Data: {describe(data)}; train {len(train_set)} val {len(val_set)} test {len(splits['test'])} "
              f"(dropped {train_set.n_dropped + val_set.n_dropped} over max_atoms/max_tokens)", flush=True)
        if multi:
            print(f"Data sets: {data.dataset_labels()}; validation rows per set "
                  f"{ {label: len(rows) for label, rows in val_by_label.items()} }; condition media {media or 'off'} "
                  f"sources {sources or 'off'}{f'; held out {held_out}' if held_out else ''}", flush=True)
        if media:  # names a conditioned --init_from checkpoint lacks become the null id (dataset.py), held-out ones by design
            unmapped = ([m for m in data.media_names() if m not in media and m not in held_out]
                        + [name for name in data.source_names() if name not in sources])
            if unmapped:
                print(f"Warning: the model has no id for {unmapped}: their items train under the null id", flush=True)
        if isinstance(train_sampler, ConformerGroupSampler):
            print(f"Conformer sampling: {train_sampler.n_ensemble} ensemble molecules + {train_sampler.n_single} single "
                  f"structures per epoch ({len(train_sampler)} items per rank); ensemble evaluation "
                  f"{ {label: len(cases) for label, (_, cases, _) in (ensemble_sets or {}).items()} }", flush=True)
        level = "WARNING" if vocabulary_check["n_with_unknown"] else "OK"
        print(f"Vocabulary {level}: {vocabulary_check['n_with_unknown']} of {vocabulary_check['n_strings']} sampled training "
              f"molecules contain tokens outside {args.vocab_file} {vocabulary_check['unknown_tokens']}", flush=True)

    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id, d_model=args.d_model, n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers, n_decoder_layers=args.n_decoder_layers, d_feedforward=args.d_feedforward,
        dropout=args.dropout, max_tokens=args.max_tokens, max_atoms=args.max_atoms, r_min=args.r_min, r_max=args.r_max,
        graph_bias=args.graph_bias, graph_max_hop=args.graph_max_hop, graph_bias_type=args.graph_bias_type,
        graph_adjacency_powers=args.graph_adjacency_powers, decoder_inputs=args.decoder_inputs,
        phi_scan_bins=args.phi_scan_bins,
        atom_order=data.atom_order, condition_media=media, condition_sources=sources,
        lora_rank=args.lora_rank if args.trainable == "lora" else 0, lora_alpha=args.lora_alpha if args.trainable == "lora" else 0.0,
        **head_kwargs,
    )
    output_dir = args.output_dir or os.path.join("results", f"{mode}_{time.strftime('%Y%m%d_%H%M%S')}")
    train_cfg = TrainConfig(
        output_dir=output_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps, weight_decay=args.weight_decay, grad_clip=args.grad_clip, bf16=not args.no_bf16,
        compile=args.compile, num_workers=args.num_workers, early_stop_patience=args.early_stop_patience, ema_decay=args.ema_decay,
        log_every=args.log_every, generate_eval_molecules=args.generate_eval_molecules,
        sample_eval_molecules=args.sample_eval_molecules, sample_eval_n=args.sample_eval_n, max_hours=args.max_hours, seed=args.seed,
        prefix_noise_r=args.prefix_noise_r, prefix_noise_theta_deg=args.prefix_noise_theta_deg,
        prefix_noise_phi_deg=args.prefix_noise_phi_deg, external_fraction=args.external_fraction,
        condition_dropout=args.condition_dropout, val_rows_per_dataset=args.val_rows_per_dataset,
        ensemble_eval_molecules=args.ensemble_eval_molecules, snapshot_every=args.snapshot_every, trainable=args.trainable,
    )
    configs = {
        "model": model_cfg.to_dict(), "loss": loss_cfg.__dict__, "train": train_cfg.to_dict(),
        "data": {"mode": mode, "atom_order": data.atom_order, "vocab_file": os.path.abspath(args.vocab_file), "exclude_hydrogens": args.exclude_hydrogens,
                 "randomize_smiles": args.randomize_smiles, "ring_oversample": args.ring_oversample,
                 "train_fraction": args.train_fraction, "holdout_media": held_out,
                 **split_cfg, "split_sizes": {name: len(indices) for name, indices in splits.items()},
                 "vocabulary_check": vocabulary_check},
        "argv": sys.argv,
        "code": code_version(),
    }
    # data-dependent init of distributional heads (Bishop's MDN recipe, see output_heads.py);
    # every rank computes the same seeded subset, and a resumed run overwrites the weights anyway
    marginals = None
    distributional = (args.rtheta_head, args.phi_head) != ("regression", "regression")
    if distributional and args.init_marginal_molecules > 0 and not args.resume_from and not args.init_from:
        marginals = TargetMarginals.from_dataset(train_set, args.init_marginal_molecules, seed=args.seed)
        n_init = min(args.init_marginal_molecules, len(train_set))
        configs["init"] = {"marginal_molecules": n_init, "n_phi_targets": int(marginals.phi.numel())}
        if rank == 0:
            print(f"Head init from {configs['init']['marginal_molecules']} training molecules: r {marginals.r.mean():.3f} "
                  f"+- {marginals.r.std():.3f} A, theta {torch.rad2deg(marginals.theta).mean():.1f} "
                  f"+- {torch.rad2deg(marginals.theta).std():.1f} deg, {marginals.phi.numel()} phi targets", flush=True)
    def write_config() -> None:
        if rank == 0:
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "config.json"), "w") as f:
                json.dump(configs, f, indent=2)

    if not args.resume_from:  # a new run records its config before anything can fail; a resume keeps the run's file
        write_config()
    model = build_model(model_cfg, marginals)
    configs["n_parameters"] = model.parameter_counts()  # arms compare at known size (EXPERIMENTS.md)
    if args.init_from and args.resume_from:  # a later job of a chain: the resume checks that this is the run's own start
        configs["init"] = {"init_from": os.path.abspath(args.init_from)}
    elif args.init_from:
        loaded = load_initial_weights(model, args.init_from, args.init_weights, loss_cfg.__dict__)
        configs["init"] = {"init_from": os.path.abspath(args.init_from), "init_weights": args.init_weights, **loaded}
        if rank == 0:
            print(f"Initial weights: {args.init_weights} of {args.init_from} (epoch {loaded['epoch']}); model fields differing "
                  f"from it: {loaded['differing_model_fields'] or 'none'}; new parameters: {loaded['new_parameters'] or 'none'}",
                  flush=True)
            if loaded["differing_loss_fields"]:
                print("Warning: loss settings differ from the initial checkpoint's (checkpoint -> this run): "
                      + ", ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in loaded["differing_loss_fields"].items()), flush=True)
    trainer = Trainer(model, train_set, val_set, train_cfg, loss_cfg, configs, device, rank, world_size,
                      train_sampler, val_groups, generation_set, ensemble_sets)
    if args.resume_from:
        trainer.resume(args.resume_from)  # refuses changed configs; restores the run's lineage in `configs`
    write_config()  # with the warm-start record or the resumed lineage
    state = trainer.fit()
    if rank == 0:
        print(f"Done. Best validation loss {state['best_val_loss']:.4f}; checkpoints in {output_dir}", flush=True)
    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
