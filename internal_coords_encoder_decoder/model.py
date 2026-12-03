"""Encoder-decoder transformer that predicts Z-matrix internal coordinates atom by atom.

    tokens (SMILES/SELFIES) --TokenEncoder--> memory (B, L, d)
    for atom i:  step input = AtomStepEmbedding(i)  (see below)
                 decoder state = causal self-attention over steps 0..i + cross-attention to memory
                 [r_i, theta_i, phi_i] or their distribution parameters = head(state_i)

The decoder sequence has one step per atom (heavy atoms in the data's placement order, then hydrogens).
`AtomStepEmbedding` for step i sums, all projected to d_model:
    * the encoder state of the token that introduces atom i (heavy atoms: own token,
      hydrogens: parent's token) — the explicit "which atom am I placing" signal;
    * element and hydrogen-rank embeddings (rank distinguishes the k-th hydrogen of a
      parent, whose dihedral slot is deterministic after preprocessing);
    * a learned atom-position embedding;
    * the internal coordinates of atom i-1 (teacher forcing) — a learned start vector
      at i = 0;
    * for each Z-matrix reference ref_k (k = 1..3): an embedding of the sequence offset
      i - ref_k and of the reference's element, so the model knows the frame the
      coordinates are expressed in.
  with `decoder_inputs = 2` (2026-10-07) also
    * the hydrogen count of atom i (for a hydrogen: of its parent);
    * the complete record of the atom placed at step i-1 next to its coordinates: element, hydrogen
      count and rank, and the offsets of its own references (the frame its coordinates are in).
  Step i therefore holds the identity of the atom to place and the full record of the last placed
  atom, so causal self-attention over steps 0..i sees every earlier atom with its coordinates.
  with `decoder_inputs = 3` (round 20, ring closure) also
    * the ring target of atom i (molecule_graph.ring_closure_targets: the earlier-placed ring atom its ring has to
      close onto and the number of bonds left), as the target's position in atom i's local frame (ref1 origin,
      ref1-ref2 axis, ref1-ref2-ref3 plane: distance RBF + unit vector) and an embedding of the bond count. The
      positions come from the decoder's own coordinate inputs by NeRF (`zmatrix_positions`: the teacher-forced,
      prefix-noised Z-matrix in training, the generated one in `generate`), so training sees what generation sees.
      Zero-initialised: a decoder_inputs = 3 model starts out identical to the same model with decoder_inputs = 2.
  with `phi_scan_bins = K > 0` (round 21, arm A10; independent of decoder_inputs) also
    * the phi scan of atom i (`phi_scan_features`): K probe positions where atom i would sit for dihedrals
      phi_k = k * 360 / K (r 1.5 A, theta 110 deg in atom i's own Z-matrix frame) and, per probe, a distance RBF of the
      nearest earlier-placed atom and of the nearest earlier-placed N / O (ref1 and ref2 excluded: their distances do not
      depend on phi). It shows the decoder which dihedrals clash with, or approach a hydrogen-bond partner in, the part of
      the molecule already built. Positions of all earlier atoms (hydrogens included) come from the decoder's own
      coordinate inputs as for the ring targets (`level_positions`). Zero-initialised: the model starts out identical to
      the same model without it.
Everything the decoder consumes is derivable from the string alone at inference time
(see molecule_graph.py), so `generate` needs no coordinates.

The head (output_heads.py) predicts distributions (Gaussian r/theta, von Mises mixture or binned phi; train.py
default Gaussian + von Mises) or is the original regression head (the ModelConfig default, for old checkpoints).

Optional graph attention bias (`ModelConfig.graph_bias`, off by default): the encoder and decoder
self-attention scores get a learned bias per layer, head and atom pair, from the hop-distance matrices of
graph_distances.py (batch keys `token_hops` (B, L, L) and `atom_hops` (B, N, N)), of one of two types
(`graph_bias_type`):
    hops       w[layer, head, hop class]: one value per shortest-path class (self, 1 .. max_hop bonds,
               farther, disconnected, not an atom);
    adjacency  sum_k w[layer, head, k] * (A^k)_ij, k = 1 .. graph_adjacency_powers, with A = (hops == 1) the
               bond adjacency: walk counts (A^2 holds the degree on its diagonal, A^3 links bonded pairs and
               3-rings); pairs involving non-atom tokens or padding get 0.
Adding the bias to the logits multiplies the unnormalised attention by exp(bias). Zero-initialised, so a new
model starts out identical to one without it. Cross-attention is unbiased.

Optional medium / source conditioning (`ModelConfig.condition_media` non-empty; fine-tuning on conformer ensembles,
DESIGN_finetuning.md §3.3, ideas/10 §1-2): c = E_medium[medium] + E_source[source] (index 0 = null, "unknown") is
added to every encoder token embedding and every decoder step input through zero-initialised projections, so a
conditioned model starts out identical to its unconditioned checkpoint and token positions are unchanged. Batches
without `medium` / `source` get the null condition.

Optional low-rank adapters (`ModelConfig.lora_rank` > 0; partial fine-tuning, DESIGN_finetuning.md §3.7): every
decoder-layer matrix (self- and cross-attention in/out projections, both feed-forward matrices) becomes
W + (lora_alpha / lora_rank) * B A through torch.nn.utils.parametrize, with B zero-initialised, so the model starts
out identical to its checkpoint. Parameter names gain `parametrizations.<name>.original` / `.0.lora_A` / `.0.lora_B`
(training.load_initial_weights maps plain checkpoints onto them).

Architecture choices: pre-LayerNorm blocks (stable without warmup tricks), GELU, learned
positions, PyTorch's fused scaled-dot-product attention through nn.Transformer*Layer.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from output_heads import PHI_HEADS, RTHETA_HEADS, OutputHead, TargetMarginals, build_output_head

ATOM_ORDERS = ("string", "dfs", "bfs")  # = molecule_graph.ATOM_ORDERS (not imported: keeps RDKit out of the model)

MAX_ATOMIC_NUMBER = 118
RING_BONDS_LEFT_MAX = 16  # = molecule_graph.MAX_RING_BONDS_LEFT (not imported: keeps RDKit out of the model)
RING_RBF_CENTERS = 16  # distance RBF of the ring-target feature, centres 0 .. RING_RBF_MAX_DISTANCE
RING_RBF_MAX_DISTANCE = 12.0  # Angstrom
# phi scan (phi_scan_features): probe geometry (a C-C bond at a tetrahedral angle) and the distance RBF per probe
PHI_SCAN_RADIUS = 1.5  # Angstrom
PHI_SCAN_ANGLE = 110.0  # deg
PHI_SCAN_RBF_CENTERS = 8  # centres PHI_SCAN_RBF_MIN .. PHI_SCAN_RBF_MAX: below 1 A a clash, beyond 5 A free
PHI_SCAN_RBF_MIN, PHI_SCAN_RBF_MAX = 1.0, 5.0  # Angstrom
PHI_SCAN_POLAR = (7, 8)  # N, O: the hydrogen-bond partners of the second distance channel
PHI_SCAN_MAX_BINS = 72
HOP_CODE_OFFSET = 2  # graph_distances codes -2 (not an atom), -1 (disconnected), 0.. -> bias index 0, 1, 2..
MAX_GRAPH_HOP = 126  # graph_distances int8 limit
GRAPH_BIAS_TYPES = ("hops", "adjacency")  # GraphAttentionBias kinds
# decoder-layer matrices that get low-rank adapters (module path inside nn.TransformerDecoderLayer, tensor name)
LORA_TARGETS = (("self_attn", "in_proj_weight"), ("self_attn.out_proj", "weight"), ("multihead_attn", "in_proj_weight"),
                ("multihead_attn.out_proj", "weight"), ("linear1", "weight"), ("linear2", "weight"))
LORA_PARAMETER_SUFFIXES = (".lora_A", ".lora_B")  # names of the LowRankDelta parameters


@dataclass
class ModelConfig:
    # Defaults are the values old checkpoint configs load with (from_dict); new runs get train.py's CLI
    # defaults, which differ for max_tokens, max_atoms and decoder_inputs. Both pinned by tests.TestDefaults.
    vocab_size: int
    pad_id: int
    d_model: int = 512
    n_heads: int = 8
    n_encoder_layers: int = 6
    n_decoder_layers: int = 6
    d_feedforward: int = 2048
    dropout: float = 0.1
    max_tokens: int = 256
    max_atoms: int = 160
    max_hydrogen_rank: int = 8
    max_reference_offset: int = 64
    r_min: float = 0.6
    r_max: float = 3.0
    r_center: float = 1.3  # normalisation of the previous-atom coordinate features
    r_scale: float = 0.3
    # output heads (output_heads.py); the defaults reproduce the original regression model, and
    # configs saved before these fields existed load as that model
    rtheta_head: str = "regression"  # regression | gaussian | binned
    phi_head: str = "regression"  # regression | von_mises | binned
    n_components_r: int = 1
    n_components_theta: int = 1
    n_components_phi: int = 6
    kappa_min: float = 0.1
    # width floors (2026-10-09): 3000 / 0.002 A / 0.2 deg bound 86 % of phi and 39 % of r predictions, whose errors
    # are 5-10x smaller (results/calibration_study/report.md); now near the 1e-4 A precision of the source coordinates
    kappa_max: float = 1e6  # phi width >= 1 / sqrt(kappa_max) = 0.057 deg
    sigma_min_r: float = 3e-4  # Angstrom
    sigma_min_theta_deg: float = 0.02
    n_phi_bins: int = 72
    # binned r / theta (rtheta_head = "binned", round 16): bins over [r_min, r_max] and [0, 180] deg; the defaults match
    # roughly the median predicted widths of the Gaussian heads (2.3 mA, 0.43 deg; EXPERIMENTS.md E17)
    n_r_bins: int = 960
    n_theta_bins: int = 360
    # output projections of the heads in float32 under bf16 autocast (2026-10-12); bf16 quantised r / theta / phi by
    # ~2.9 mA / 0.15 / 0.29 deg (RUN_LOG 2026-10-11). Configs saved before the field existed load as False.
    head_fp32: bool = False
    # graph attention bias (GraphAttentionBias); configs saved before these fields existed load without it
    graph_bias: bool = False
    graph_max_hop: int = 5
    graph_bias_type: str = "hops"  # GRAPH_BIAS_TYPES; configs saved before the field existed are "hops"
    graph_adjacency_powers: int = 3  # adjacency type: A, A^2, ..., A^k
    # decoder inputs (AtomStepEmbedding): 1 original, 2 adds hydrogen counts and the placed atom's record, 3 adds the
    # ring-closure target (round 20)
    decoder_inputs: int = 1
    # heavy-atom placement order of the training data (molecule_graph.ATOM_ORDERS); inference builds its
    # atom sequences with it
    atom_order: str = "string"
    # medium / source conditioning (Conditioning): the names behind ids 1.. (0 = null); empty = no conditioning,
    # as every model before fine-tuning
    condition_media: Sequence[str] = ()
    condition_sources: Sequence[str] = ()
    # low-rank adapters on the decoder matrices (LowRankDelta); 0 = none, as every model before 2026-10-17
    lora_rank: int = 0
    lora_alpha: float = 0.0
    # phi scan decoder input (phi_scan_features): number of probe dihedrals K; 0 = off, as every model before round 21
    phi_scan_bins: int = 0

    def __post_init__(self):
        """Raises ValueError for unknown head names or invalid head hyperparameters."""
        self.condition_media, self.condition_sources = tuple(self.condition_media), tuple(self.condition_sources)
        if self.rtheta_head not in RTHETA_HEADS:
            raise ValueError(f"rtheta_head must be one of {RTHETA_HEADS}, got {self.rtheta_head!r}")
        if self.phi_head not in PHI_HEADS:
            raise ValueError(f"phi_head must be one of {PHI_HEADS}, got {self.phi_head!r}")
        if self.n_components_phi < 1:
            raise ValueError("n_components_phi must be >= 1")
        if (self.n_components_r, self.n_components_theta) != (1, 1):  # r/theta mixtures removed 2026-10-13 (never trained)
            raise ValueError("r and theta are single Gaussians: n_components_r and n_components_theta must be 1")
        if not 0 < self.kappa_min < self.kappa_max:
            raise ValueError(f"need 0 < kappa_min < kappa_max, got {self.kappa_min}, {self.kappa_max}")
        if self.sigma_min_r <= 0 or self.sigma_min_theta_deg <= 0:
            raise ValueError("sigma_min_r and sigma_min_theta_deg must be > 0")
        if self.n_phi_bins < 2:
            raise ValueError(f"n_phi_bins must be >= 2, got {self.n_phi_bins}")
        if self.n_r_bins < 2 or self.n_theta_bins < 2:
            raise ValueError(f"n_r_bins and n_theta_bins must be >= 2, got {self.n_r_bins}, {self.n_theta_bins}")
        if not 1 <= self.graph_max_hop <= MAX_GRAPH_HOP:
            raise ValueError(f"graph_max_hop must be in 1..{MAX_GRAPH_HOP}, got {self.graph_max_hop}")
        if self.graph_bias_type not in GRAPH_BIAS_TYPES:
            raise ValueError(f"graph_bias_type must be one of {GRAPH_BIAS_TYPES}, got {self.graph_bias_type!r}")
        if not 1 <= self.graph_adjacency_powers <= 8:
            raise ValueError(f"graph_adjacency_powers must be in 1..8, got {self.graph_adjacency_powers}")
        if self.decoder_inputs not in (1, 2, 3):
            raise ValueError(f"decoder_inputs must be 1, 2 or 3, got {self.decoder_inputs}")
        if self.atom_order not in ATOM_ORDERS:
            raise ValueError(f"atom_order must be one of {ATOM_ORDERS}, got {self.atom_order!r}")
        if bool(self.condition_media) != bool(self.condition_sources):
            raise ValueError("condition_media and condition_sources must both be set or both be empty")
        for names in (self.condition_media, self.condition_sources):
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate condition names in {names}")
        if self.lora_rank < 0 or (self.lora_rank > 0 and self.lora_alpha <= 0):
            raise ValueError(f"need lora_rank >= 0 and lora_alpha > 0 with adapters, got {self.lora_rank}, {self.lora_alpha}")
        if self.phi_scan_bins != 0 and not 2 <= self.phi_scan_bins <= PHI_SCAN_MAX_BINS:
            raise ValueError(f"phi_scan_bins must be 0 (off) or in 2..{PHI_SCAN_MAX_BINS}, got {self.phi_scan_bins}")

    @property
    def conditioned(self) -> bool:
        return bool(self.condition_media)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


def adjacency_power_features(hops: torch.Tensor, n_powers: int) -> torch.Tensor:
    """Walk-count features [A, A^2, ..., A^n_powers] of hop-code matrices, A = (hops == 1).

    Rows and columns of non-atom tokens and padding are all-zero in A (their codes are negative), so
    they stay zero in every power. Computed in float32 with autocast off: walk counts are integers
    (exact in float32), and bfloat16 would round counts above 256.

    Args:
        hops: (B, M, M) integer hop codes (graph_distances.py).
        n_powers: highest power.
    Returns:
        (B, M, M, n_powers) float32.
    """
    with torch.autocast(device_type=hops.device.type, enabled=False):
        adjacency = (hops == 1).float()
        powers = [adjacency]
        for _ in range(1, n_powers):
            powers.append(torch.bmm(powers[-1], adjacency))
    return torch.stack(powers, dim=-1)


class GraphAttentionBias(nn.Module):
    """Learned additive self-attention bias per layer and head from the molecular graph.

    kind "hops": one weight per hop class. Hop codes (graph_distances.py) map to classes: not an atom,
    disconnected, self, 1 .. max_hop bonds, farther (distances above max_hop are clamped into it, so data
    computed with a larger max_hop works).
    kind "adjacency": bias = sum_k weight[k] * (A^k)_ij (adjacency_power_features).
    The bias is returned as one float attention mask per layer with key padding (and causality) folded
    in as -inf, in the (B * n_heads, M, M) layout of nn.MultiheadAttention (batch-major).

    Both kinds are a matmul of per-pair features (built once per batch, shared by all layers) with the
    layer's (H, C) table. For hops the features are a one-hot encoding of the classes rather than an index
    lookup `weight[:, index]`: the backward of an index lookup scatters B * H * M^2 gradients into a
    handful of entries with atomic adds, which took half of a training step on MI250X (job 22591824);
    the one-hot form turns it into a GEMM.

    Args:
        n_layers: attention layers biased (one weight table each).
        n_heads: heads per layer.
        max_hop: largest distance with its own class (kind "hops").
        kind: GRAPH_BIAS_TYPES.
        adjacency_powers: highest adjacency power (kind "adjacency").
    Raises:
        ValueError: unknown kind.
    """

    def __init__(self, n_layers: int, n_heads: int, max_hop: int, kind: str = "hops", adjacency_powers: int = 3):
        super().__init__()
        if kind not in GRAPH_BIAS_TYPES:
            raise ValueError(f"kind must be one of {GRAPH_BIAS_TYPES}, got {kind!r}")
        self.n_heads = n_heads
        self.max_hop = max_hop
        self.kind = kind
        self.adjacency_powers = adjacency_powers
        n_features = max_hop + 2 + HOP_CODE_OFFSET if kind == "hops" else adjacency_powers
        self.weight = nn.Parameter(torch.zeros(n_layers, n_heads, n_features))

    def pair_features(self, hops: torch.Tensor) -> torch.Tensor:
        """(B, M, M) hop codes -> (B, M, M, C) features in the weight dtype."""
        if self.kind == "adjacency":
            return adjacency_power_features(hops, self.adjacency_powers).to(self.weight.dtype)
        index = hops.long().clamp(min=-HOP_CODE_OFFSET, max=self.max_hop + 1) + HOP_CODE_OFFSET
        return nn.functional.one_hot(index, self.weight.shape[-1]).to(self.weight.dtype)

    def forward(self, hops: torch.Tensor, key_mask: torch.Tensor, causal: bool = False) -> List[torch.Tensor]:
        """Args:
            hops: (B, M, M) integer hop codes.
            key_mask: (B, M) bool, True at real positions; other keys are blocked.
            causal: also block keys after the query (decoder self-attention).
        Returns:
            n_layers float tensors (B * n_heads, M, M).
        """
        batch, m, _ = hops.shape
        blocked = ~key_mask[:, None, None, :]  # (B, 1, 1, M)
        if causal:
            blocked = blocked | torch.triu(torch.ones(m, m, dtype=torch.bool, device=hops.device), diagonal=1)
        blocking = torch.zeros(blocked.shape, dtype=self.weight.dtype, device=hops.device).masked_fill(blocked, float("-inf"))
        features = self.pair_features(hops)  # (B, M, M, C)
        masks = []
        for layer_weight in self.weight:  # (H, C)
            if self.kind == "adjacency":
                # a few powers: weighted sum of the power matrices. As a GEMM with inner size C = 3 (and its weight
                # gradient, a reduction over B * M^2) rocBLAS picked a kernel that took 47 % of a training step
                # (146 vs 81 ms, job 22601259)
                bias = sum(features[..., k, None] * layer_weight[:, k] for k in range(features.shape[-1]))
                bias = bias.permute(0, 3, 1, 2)  # (B, H, M, M)
            else:
                bias = (features @ layer_weight.T).permute(0, 3, 1, 2)  # (B, H, M, M)
            masks.append((bias + blocking).reshape(batch * self.n_heads, m, m))
        return masks


def graph_attention_bias(cfg: ModelConfig, n_layers: int) -> Optional[GraphAttentionBias]:
    """The configured GraphAttentionBias for `n_layers` layers, or None without a graph bias."""
    if not cfg.graph_bias:
        return None
    return GraphAttentionBias(n_layers, cfg.n_heads, cfg.graph_max_hop, cfg.graph_bias_type, cfg.graph_adjacency_powers)


class Conditioning(nn.Module):
    """Medium / source condition vector and its zero-initialised projections into the encoder and decoder.

    c = medium_embedding[medium] + source_embedding[source], with id 0 the learned null ("unknown") entry of each
    table. `encoder_projection(c)` is added to every token embedding and `decoder_projection(c)` to every decoder step
    input; both projections start at zero (`reset_projections`), so the conditioned model initially reproduces the
    unconditioned one exactly.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.medium_embedding = nn.Embedding(len(cfg.condition_media) + 1, d)
        self.source_embedding = nn.Embedding(len(cfg.condition_sources) + 1, d)
        self.encoder_projection = nn.Linear(d, d)
        self.decoder_projection = nn.Linear(d, d)

    def reset_projections(self) -> None:
        for projection in (self.encoder_projection, self.decoder_projection):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """(B, d) encoder and decoder terms; `batch["medium"]` / `batch["source"]` (B,) ids, null where absent."""
        batch_size = batch["token_ids"].shape[0]
        null = torch.zeros(batch_size, dtype=torch.long, device=batch["token_ids"].device)
        c = self.medium_embedding(batch.get("medium", null)) + self.source_embedding(batch.get("source", null))
        return self.encoder_projection(c), self.decoder_projection(c)


class LowRankDelta(nn.Module):
    """Parametrization W -> W + scale * B A of a frozen (out, in) matrix (LoRA, Hu et al. 2021).

    A (rank, in) is initialised like an nn.Linear weight, B (out, rank) at zero: the adapted matrix equals W until
    B is trained. With W frozen, only rank * (in + out) parameters per matrix train.

    Args:
        out_features, in_features: shape of W.
        rank: adapter rank (>= 1).
        alpha: scale = alpha / rank, so the update size does not change with the rank at a fixed learning rate.
    """

    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.scale * (self.lora_B @ self.lora_A).to(weight.dtype)


def add_low_rank_adapters(decoder: nn.TransformerDecoder, rank: int, alpha: float) -> None:
    """Register a LowRankDelta on every LORA_TARGETS matrix of every decoder layer (in place)."""
    for layer in decoder.layers:
        for path, name in LORA_TARGETS:
            module = layer.get_submodule(path)
            parametrize.register_parametrization(module, name, LowRankDelta(*getattr(module, name).shape, rank, alpha))


def pre_ln_encoder_layer(layer: nn.TransformerEncoderLayer, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    """`layer(x, src_mask=attn_mask)` for a norm_first layer, computed from its submodules.

    nn.TransformerEncoderLayer's inference fast path (eval + no_grad, torch._transformer_encoder_layer_fwd)
    returns NaN for a (B * n_heads, L, L) float mask, even a finite one (torch 2.10); calling the
    submodules avoids that path. Same parameters, same result as the layer's regular path.
    """
    h = layer.norm1(x)
    x = x + layer.dropout1(layer.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)[0])
    h = layer.norm2(x)
    return x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(h)))))


class TokenEncoder(nn.Module):
    """Token + learned position embedding followed by a pre-LN transformer encoder."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.position_embedding = nn.Embedding(cfg.max_tokens, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.n_heads, cfg.d_feedforward, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_encoder_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.scale = math.sqrt(cfg.d_model)
        self.graph_bias = graph_attention_bias(cfg, cfg.n_encoder_layers)

    def forward(self, token_ids: torch.Tensor, token_mask: torch.Tensor, token_hops: Optional[torch.Tensor] = None,
                condition: Optional[torch.Tensor] = None) -> torch.Tensor:
        """token_ids (B, L), token_mask (B, L) True at real tokens, token_hops (B, L, L) (graph bias
        only), condition (B, d) added to every token embedding (Conditioning) -> memory (B, L, d).

        Raises:
            ValueError: graph bias enabled but token_hops missing.
        """
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        x = self.token_embedding(token_ids) * self.scale + self.position_embedding(positions)[None]
        if condition is not None:
            x = x + condition[:, None]
        x = self.dropout(x)
        if self.graph_bias is None:
            x = self.encoder(x, src_key_padding_mask=~token_mask)
        else:
            if token_hops is None:
                raise ValueError("graph_bias needs batch['token_hops'] (dataset graph_max_hop)")
            # per-layer masks: loop over the layers instead of nn.TransformerEncoder (same submodule names)
            for layer, mask in zip(self.encoder.layers, self.graph_bias(token_hops, token_mask)):
                x = pre_ln_encoder_layer(layer, x, mask)
        return self.final_norm(x)


def coordinate_features(internal_coords: torch.Tensor, coord_mask: torch.Tensor, cfg: ModelConfig) -> torch.Tensor:
    """Map raw [r, theta_deg, phi_deg] (..., 3) to normalised features (..., 7):
    [(r - r_center)/r_scale, theta/90 - 1, sin phi, cos phi, mask_r, mask_theta, mask_phi]
    with undefined entries zeroed."""
    r, theta, phi = internal_coords.unbind(-1)
    mask = coord_mask.to(internal_coords.dtype)
    phi_rad = torch.deg2rad(phi)
    features = torch.stack(
        [
            (r - cfg.r_center) / cfg.r_scale * mask[..., 0],
            (theta / 90.0 - 1.0) * mask[..., 1],
            torch.sin(phi_rad) * mask[..., 2],
            torch.cos(phi_rad) * mask[..., 2],
        ],
        dim=-1,
    )
    return torch.cat([features, mask], dim=-1)


_NERF_EPS = 1e-8
_COLLINEAR_RELATIVE = 1e-9  # = zmatrix._COLLINEAR_RELATIVE


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=_NERF_EPS)


def place_atoms(ref1: torch.Tensor, ref2: torch.Tensor, ref3: torch.Tensor, internal: torch.Tensor) -> torch.Tensor:
    """Batched NeRF placement (B, 3) of zmatrix._place_atom: distance r from ref1, angle theta at ref1 to ref2, dihedral phi
    to ref3, with the same collinear fallback (any normal perpendicular to ref1 - ref2)."""
    theta, phi = torch.deg2rad(internal[:, 1]), torch.deg2rad(internal[:, 2])
    bc = _unit(ref1 - ref2)
    normal = torch.cross(ref2 - ref3, bc, dim=-1)
    collinear = normal.norm(dim=-1) <= _COLLINEAR_RELATIVE * (ref2 - ref3).norm(dim=-1).clamp(min=_NERF_EPS)
    helper = torch.eye(3, device=bc.device, dtype=bc.dtype)[bc.abs().argmin(dim=-1)]
    normal = torch.where(collinear[:, None], torch.cross(bc, helper, dim=-1), normal)
    normal = _unit(normal)
    m = torch.cross(normal, bc, dim=-1)
    r = internal[:, 0]
    local = torch.stack([-r * torch.cos(theta), r * torch.sin(theta) * torch.cos(phi), -r * torch.sin(theta) * torch.sin(phi)], -1)
    return ref1 + local[:, :1] * bc + local[:, 1:2] * m + local[:, 2:] * normal


def place_step(positions: torch.Tensor, internal: torch.Tensor, references: torch.Tensor, i: int) -> torch.Tensor:
    """Position (B, 3) of atom i from its Z-matrix row and the positions of atoms < i (zmatrix.internal_to_cartesian rules:
    atom 0 at the origin, atom 1 on +x, atom 2 in the xy half-plane with y >= 0)."""
    batch = positions.shape[0]
    rows = torch.arange(batch, device=positions.device)
    if i == 0:
        return torch.zeros(batch, 3, device=positions.device, dtype=positions.dtype)
    ref1 = positions[rows, references[:, i, 0]]
    if i == 1:
        return ref1 + internal[:, i, :1] * torch.tensor([1.0, 0.0, 0.0], device=positions.device, dtype=positions.dtype)
    ref2 = positions[rows, references[:, i, 1]]
    if i == 2:
        virtual = ref2 + torch.tensor([0.0, -1.0, 0.0], device=positions.device, dtype=positions.dtype)
        row = torch.stack([internal[:, i, 0], internal[:, i, 1], torch.full_like(internal[:, i, 0], 180.0)], dim=-1)
        return place_atoms(ref1, ref2, virtual, row)
    return place_atoms(ref1, ref2, positions[rows, references[:, i, 2]], internal[:, i])


@torch.no_grad()
def zmatrix_positions(internal: torch.Tensor, references: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Cartesian positions (B, N, 3) float32 of the first `n_steps` atoms of a batch of Z-matrices (rows after stay 0).

    Torch counterpart of zmatrix.internal_to_cartesian (tests check they agree), computed without gradients and in
    float32 with autocast off: the positions are decoder inputs, not a training target.
    """
    with torch.autocast(device_type=internal.device.type, enabled=False):
        internal = internal.float()
        positions = torch.zeros(internal.shape, device=internal.device)
        for i in range(min(n_steps, internal.shape[1])):
            positions[:, i] = place_step(positions, internal, references, i)
    return positions


def placement_levels(references: torch.Tensor, reference_mask: torch.Tensor, atom_mask: torch.Tensor) -> np.ndarray:
    """Placement level (B, N) of every atom: 0 for atom 0, else 1 + the highest level among its defined references.

    An atom depends only on atoms of lower levels, so all atoms of one level can be placed together (`level_positions`).
    Computed with numpy on the CPU (a loop over the N columns, vectorised over the batch; torch's per-op overhead on tiny
    CPU tensors made this 10 ms per batch, numpy 0.5 ms); padding gets -1.

    Args:
        references, reference_mask: (B, N, 3) Z-matrix references and their validity.
        atom_mask: (B, N) bool, real atoms.
    Returns:
        (B, N) int64 numpy array.
    """
    atom_mask = atom_mask.cpu().numpy()
    batch, n_atoms = atom_mask.shape
    references = np.where(reference_mask.cpu().numpy(), references.cpu().numpy(), n_atoms)  # undefined -> sentinel column
    levels = np.zeros((batch, n_atoms + 1), dtype=np.int64)
    levels[:, n_atoms] = -1
    rows = np.arange(batch)[:, None]
    for i in range(1, n_atoms):
        levels[:, i] = 1 + levels[rows, references[:, i]].max(axis=1)
    return np.where(atom_mask, levels[:, :n_atoms], -1)


class PlacementPlan(NamedTuple):
    """Level-by-level schedule of a batch for `level_positions` (built on the CPU by `placement_plan`)."""
    order: torch.Tensor  # (B * N,) flat atom rows sorted by level (stable), on the model's device
    reference_rows: torch.Tensor  # (B * N, 3) flat rows of each atom's references, on the model's device
    bounds: List[int]  # rows of level l are order[bounds[l] : bounds[l + 1]], l = 0 .. n_levels - 1


def placement_plan(references: torch.Tensor, reference_mask: torch.Tensor, atom_mask: torch.Tensor) -> PlacementPlan:
    """The `PlacementPlan` of a batch: one host sync (the references are read on the CPU); `forward` builds it before the
    encoder is queued, when the device has little left to drain."""
    levels = placement_levels(references, reference_mask, atom_mask)
    batch, n_atoms = levels.shape
    flat_levels = levels.reshape(-1)
    order = np.argsort(flat_levels, kind="stable")
    counts = np.bincount(flat_levels + 1, minlength=1)[1:]  # padding (-1) sorts first and is skipped
    bounds = (int((flat_levels < 0).sum()) + np.concatenate([[0], np.cumsum(counts)])).tolist()
    reference_rows = np.arange(batch)[:, None, None] * n_atoms + references.clamp(min=0).cpu().numpy()
    device = references.device
    return PlacementPlan(torch.from_numpy(order).to(device, non_blocking=True),
                         torch.from_numpy(reference_rows.reshape(-1, 3)).to(device, non_blocking=True), bounds)


@torch.no_grad()
def level_positions(internal: torch.Tensor, references: torch.Tensor, reference_mask: torch.Tensor, atom_mask: torch.Tensor,
                    plan: Optional[PlacementPlan] = None) -> torch.Tensor:
    """Cartesian positions (B, N, 3) float32 of every real atom of a batch of Z-matrices; padding rows stay 0.

    Same placement as `zmatrix_positions` (atoms 0-2 by `place_step`, then the arithmetic of `place_atoms` in the same order,
    so the values are identical bit for bit, tests.TestPhiScan), but level by level (`placement_plan`): ~20 batched steps for
    a batch of mol3d molecules instead of one per atom (~47 rows with hydrogens), each on that level's rows only, with the
    local (r, theta, phi) vectors computed once. Without gradients, float32, autocast off (decoder inputs, not a target).

    Args:
        internal: (B, N, 3) [r, theta, phi] per atom.
        references, reference_mask: (B, N, 3).
        atom_mask: (B, N) bool.
        plan: the batch's `placement_plan`, built here if None.
    """
    with torch.autocast(device_type=internal.device.type, enabled=False):
        internal = internal.float()
        batch, n_atoms = atom_mask.shape
        positions = torch.zeros(batch, n_atoms, 3, device=internal.device)
        if n_atoms == 0:
            return positions
        plan = plan if plan is not None else placement_plan(references, reference_mask, atom_mask)
        clamped = references.clamp(min=0)
        for i in range(min(3, n_atoms)):
            positions[:, i] = place_step(positions, internal, clamped, i) * atom_mask[:, i, None]
        r, theta, phi = internal[..., 0], torch.deg2rad(internal[..., 1]), torch.deg2rad(internal[..., 2])
        local = torch.stack([-r * torch.cos(theta), r * torch.sin(theta) * torch.cos(phi), -r * torch.sin(theta) * torch.sin(phi)],
                            dim=-1).reshape(-1, 3)
        flat = positions.view(-1, 3)
        axes = torch.eye(3, device=internal.device)
        for level in range(3, len(plan.bounds) - 1):  # atoms >= 3 have three distinct earlier references, hence level >= 3
            rows = plan.order[plan.bounds[level] : plan.bounds[level + 1]]
            ref1, ref2, ref3 = flat[plan.reference_rows[rows]].unbind(1)
            bc = _unit(ref1 - ref2)
            normal = torch.cross(ref2 - ref3, bc, dim=-1)  # from here on place_atoms, operation for operation
            collinear = normal.norm(dim=-1) <= _COLLINEAR_RELATIVE * (ref2 - ref3).norm(dim=-1).clamp(min=_NERF_EPS)
            normal = torch.where(collinear[:, None], torch.cross(bc, axes[bc.abs().argmin(dim=-1)], dim=-1), normal)
            normal = _unit(normal)
            m = torch.cross(normal, bc, dim=-1)
            step = local[rows]
            flat[rows] = ref1 + step[:, :1] * bc + step[:, 1:2] * m + step[:, 2:] * normal
    return positions


def phi_scan_features(positions: torch.Tensor, references: torch.Tensor, reference_mask: torch.Tensor,
                      atomic_numbers: torch.Tensor, n_bins: int) -> torch.Tensor:
    """(B, N, n_bins * 2 * PHI_SCAN_RBF_CENTERS) float32: what lies around atom i's possible positions (module docstring).

    Probe k of row i is the position `place_atoms` gives atom i for r = PHI_SCAN_RADIUS, theta = PHI_SCAN_ANGLE and
    phi = k * 360 / n_bins in atom i's frame (ref1, ref2, ref3), so probe k sits where dihedral phi_k would put the atom.
    Per probe: RBF of the distance to the nearest atom j < i, and to the nearest N / O j < i, with j not ref1 or ref2 (their
    distances are fixed by r and theta). No such atom: zero RBF. Rows without a full frame (i < 3, undefined or collinear
    references) and padding are zero. Distances are computed directly (no matmul expansion), so a row's features depend only
    on the positions of its earlier atoms, bit for bit, in teacher forcing and in generation alike.

    Args:
        positions: (B, N, 3) positions of the placed atoms (rows >= i are not read for row i).
        references, reference_mask: (B, N, 3).
        atomic_numbers: (B, N), 0 at padding.
        n_bins: number of probe dihedrals.
    """
    with torch.autocast(device_type=positions.device.type, enabled=False):
        positions = positions.float()
        batch, n_atoms, _ = positions.shape
        index = references.clamp(min=0)
        gather = lambda k: torch.gather(positions, 1, index[..., k, None].expand(-1, -1, 3))  # noqa: E731
        ref1, ref2, ref3 = gather(0), gather(1), gather(2)
        bc = _unit(ref1 - ref2)
        normal = torch.cross(ref2 - ref3, bc, dim=-1)
        atom = torch.arange(n_atoms, device=positions.device)
        valid = reference_mask.all(dim=-1) & (normal.norm(dim=-1) > 1e-4) & (atomic_numbers > 0) & (atom >= 3)
        normal = _unit(normal)
        m = torch.cross(normal, bc, dim=-1)
        theta = math.radians(PHI_SCAN_ANGLE)
        phi = torch.arange(n_bins, device=positions.device, dtype=torch.float32) * (2.0 * math.pi / n_bins)
        local = torch.stack([torch.full_like(phi, -PHI_SCAN_RADIUS * math.cos(theta)),
                             PHI_SCAN_RADIUS * math.sin(theta) * torch.cos(phi),
                             -PHI_SCAN_RADIUS * math.sin(theta) * torch.sin(phi)], dim=-1)  # (K, 3), as place_atoms
        frame = torch.stack([bc, m, normal], dim=-2)  # (B, N, 3 axes, 3)
        probes = ref1[:, :, None] + torch.einsum("kc,bncx->bnkx", local, frame)  # (B, N, K, 3)
        # squared distances element-wise (no matmul expansion: each pair depends on its own two points only); sqrt after the min
        squared = ((probes[:, :, :, None, :] - positions[:, None, None, :, :]) ** 2).sum(dim=-1)  # (B, N, K, N)
        earlier = (atom[None, :, None] > atom[None, None, :]) & (atomic_numbers > 0)[:, None, :]  # (B, N rows, N atoms)
        earlier = earlier & (atom[None, None, :] != index[..., 0, None]) & (atom[None, None, :] != index[..., 1, None])
        polar = (atomic_numbers[..., None] == atomic_numbers.new_tensor(PHI_SCAN_POLAR)).any(dim=-1)
        centres = torch.linspace(PHI_SCAN_RBF_MIN, PHI_SCAN_RBF_MAX, PHI_SCAN_RBF_CENTERS, device=positions.device)
        width = (PHI_SCAN_RBF_MAX - PHI_SCAN_RBF_MIN) / (PHI_SCAN_RBF_CENTERS - 1)
        channels = []
        for allowed in (earlier, earlier & polar[:, None, :]):
            nearest = squared.masked_fill(~allowed[:, :, None, :], float("inf")).min(dim=-1).values.sqrt()
            channels.append(torch.exp(-(((nearest[..., None] - centres) / width) ** 2)))  # inf -> 0
        features = torch.cat(channels, dim=-1).reshape(batch, n_atoms, n_bins * 2 * PHI_SCAN_RBF_CENTERS)
        return features * valid[..., None]


def ring_target_features(positions: torch.Tensor, references: torch.Tensor, reference_mask: torch.Tensor,
                         ring_anchor: torch.Tensor) -> torch.Tensor:
    """(B, N, RING_RBF_CENTERS + 3) float32: where atom i's ring target lies in the frame atom i is placed in.

    Frame of row i: origin ref1, x along ref1 - ref2, z normal to the ref1-ref2-ref3 plane (as `place_atoms`). Features:
    RBF of the target's distance from ref1 and the unit vector to it in that frame; zero rows without a target, without
    a full frame (ref3 undefined) or with collinear references.

    Args:
        positions: (B, N, 3) positions of the placed atoms (rows >= i are not read for row i).
        references, reference_mask: (B, N, 3) Z-matrix references and their validity.
        ring_anchor: (B, N) sequence index of the target, -1 for none.
    """
    with torch.autocast(device_type=positions.device.type, enabled=False):
        positions = positions.float()
        gather = lambda index: torch.gather(positions, 1, index.clamp(min=0)[..., None].expand(-1, -1, 3))  # noqa: E731
        ref1, ref2, ref3 = (gather(references[..., k]) for k in range(3))
        target = gather(ring_anchor)
        bc = _unit(ref1 - ref2)
        normal = torch.cross(ref2 - ref3, bc, dim=-1)
        valid = (ring_anchor >= 0) & reference_mask.all(dim=-1) & (normal.norm(dim=-1) > 1e-4)
        normal = _unit(normal)
        m = torch.cross(normal, bc, dim=-1)
        offset = target - ref1
        distance = offset.norm(dim=-1)
        direction = offset / distance[..., None].clamp(min=1e-6)
        local = torch.stack([(direction * axis).sum(-1) for axis in (bc, m, normal)], dim=-1)
        centres = torch.linspace(0.0, RING_RBF_MAX_DISTANCE, RING_RBF_CENTERS, device=positions.device)
        width = RING_RBF_MAX_DISTANCE / (RING_RBF_CENTERS - 1)
        rbf = torch.exp(-(((distance[..., None] - centres) / width) ** 2))
        return torch.cat([rbf, local], dim=-1) * valid[..., None]


class AtomStepEmbedding(nn.Module):
    """Builds the decoder input for every step (module docstring)."""

    N_COORD_FEATURES = 7

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.memory_projection = nn.Linear(d, d)
        self.element_embedding = nn.Embedding(MAX_ATOMIC_NUMBER + 1, d, padding_idx=0)
        self.hydrogen_rank_embedding = nn.Embedding(cfg.max_hydrogen_rank + 1, d)
        self.position_embedding = nn.Embedding(cfg.max_atoms, d)
        self.previous_coordinates = nn.Linear(self.N_COORD_FEATURES, d)
        self.start_vector = nn.Parameter(torch.zeros(d))
        # index 0 = undefined reference, 1..max_reference_offset = clipped offset i - ref
        self.reference_offset_embedding = nn.ModuleList(
            [nn.Embedding(cfg.max_reference_offset + 1, d) for _ in range(3)]
        )
        self.reference_element_embedding = nn.ModuleList(
            [nn.Embedding(MAX_ATOMIC_NUMBER + 1, d, padding_idx=0) for _ in range(3)]
        )
        if cfg.decoder_inputs >= 2:
            self.hydrogen_count_embedding = nn.Embedding(cfg.max_hydrogen_rank + 1, d)
            self.placed_element_embedding = nn.Embedding(MAX_ATOMIC_NUMBER + 1, d, padding_idx=0)
            self.placed_hydrogen_count_embedding = nn.Embedding(cfg.max_hydrogen_rank + 1, d)
            self.placed_hydrogen_rank_embedding = nn.Embedding(cfg.max_hydrogen_rank + 1, d)
            self.placed_reference_offset_embedding = nn.ModuleList(
                [nn.Embedding(cfg.max_reference_offset + 1, d) for _ in range(3)]
            )
        if cfg.decoder_inputs >= 3:
            self.ring_target_projection = nn.Linear(RING_RBF_CENTERS + 3, d)
            self.ring_bonds_left_embedding = nn.Embedding(RING_BONDS_LEFT_MAX + 1, d)
        if cfg.phi_scan_bins > 0:
            self.phi_scan_projection = nn.Linear(cfg.phi_scan_bins * 2 * PHI_SCAN_RBF_CENTERS, d)
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(cfg.dropout)
        nn.init.normal_(self.start_vector, std=0.02)

    def forward(
        self,
        memory: torch.Tensor,
        atomic_numbers: torch.Tensor,
        token_positions: torch.Tensor,
        hydrogen_rank: torch.Tensor,
        references: torch.Tensor,
        reference_mask: torch.Tensor,
        previous_internal_coords: torch.Tensor,
        previous_coord_mask: torch.Tensor,
        hydrogen_count: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        ring_anchor: Optional[torch.Tensor] = None,
        ring_bonds_left: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args (B = batch, N = atoms):
            memory (B, L, d); atomic_numbers, token_positions, hydrogen_rank (B, N);
            references (B, N, 3), reference_mask (B, N, 3);
            previous_internal_coords (B, N, 3) = coords of atom i-1 at row i (row 0 unused);
            previous_coord_mask (B, N, 3) likewise;
            hydrogen_count (B, N), required with decoder_inputs >= 2;
            condition (B, d) added to every step (Conditioning), optional;
            ring_anchor, ring_bonds_left (B, N) and positions (B, N, 3) of the placed atoms, required with decoder_inputs = 3;
            positions (of every atom, hydrogens included) also with phi_scan_bins > 0.
        Returns: (B, N, d)
        Raises:
            ValueError: decoder_inputs >= 2 without hydrogen_count, 3 without the ring inputs, or a phi scan without positions.
        """
        batch, n_atoms = atomic_numbers.shape
        atom_index = torch.arange(n_atoms, device=memory.device)
        gathered = torch.gather(memory, 1, token_positions[..., None].expand(-1, -1, memory.shape[-1]))
        x = self.memory_projection(gathered)
        x = x + self.element_embedding(atomic_numbers)
        x = x + self.hydrogen_rank_embedding(hydrogen_rank.clamp(max=self.cfg.max_hydrogen_rank))
        x = x + self.position_embedding(atom_index)[None]

        offsets = (atom_index[None, :, None] - references).clamp(min=1, max=self.cfg.max_reference_offset)
        offsets = torch.where(reference_mask, offsets, torch.zeros_like(offsets))

        prev = self.previous_coordinates(coordinate_features(previous_internal_coords, previous_coord_mask, self.cfg))
        if self.cfg.decoder_inputs >= 2:
            if hydrogen_count is None:
                raise ValueError("decoder_inputs = 2 needs batch['hydrogen_count']")
            counts = hydrogen_count.clamp(max=self.cfg.max_hydrogen_rank)
            x = x + self.hydrogen_count_embedding(counts)
            # record of the atom placed at step i-1, next to its coordinates (row 0 is replaced below)
            placed = lambda t: torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], dim=1)  # noqa: E731
            prev = prev + self.placed_element_embedding(placed(atomic_numbers))
            prev = prev + self.placed_hydrogen_count_embedding(placed(counts))
            prev = prev + self.placed_hydrogen_rank_embedding(placed(hydrogen_rank.clamp(max=self.cfg.max_hydrogen_rank)))
            placed_offsets = placed(offsets)
            for k in range(3):
                prev = prev + self.placed_reference_offset_embedding[k](placed_offsets[..., k])
        prev[:, 0] = self.start_vector  # nothing precedes atom 0
        x = x + prev
        if self.cfg.decoder_inputs >= 3:
            if ring_anchor is None or ring_bonds_left is None or positions is None:
                raise ValueError("decoder_inputs = 3 needs batch['ring_anchor'], batch['ring_bonds_left'] and the placed positions")
            features = ring_target_features(positions, references, reference_mask, ring_anchor)
            x = x + self.ring_target_projection(features.to(x.dtype))
            x = x + self.ring_bonds_left_embedding(ring_bonds_left.clamp(min=0, max=RING_BONDS_LEFT_MAX))
        if self.cfg.phi_scan_bins > 0:
            if positions is None:
                raise ValueError("phi_scan_bins > 0 needs the placed positions")
            features = phi_scan_features(positions, references, reference_mask, atomic_numbers, self.cfg.phi_scan_bins)
            x = x + self.phi_scan_projection(features.to(x.dtype))

        reference_elements = torch.gather(atomic_numbers, 1, references.flatten(1)).view(batch, n_atoms, 3)
        reference_elements = torch.where(reference_mask, reference_elements, torch.zeros_like(reference_elements))
        for k in range(3):
            x = x + self.reference_offset_embedding[k](offsets[..., k])
            x = x + self.reference_element_embedding[k](reference_elements[..., k])
        if condition is not None:
            x = x + condition[:, None]
        return self.dropout(self.norm(x))


def input_coord_mask(reference_mask: torch.Tensor) -> torch.Tensor:
    """Validity flags of the previous-atom coordinate features (B, N, 3), from the string alone.

    Positional rule (r from atom 1, theta from atom 2, phi from atom 3) combined with the
    reference mask. Deliberately not the data's `coord_mask`: that also masks phi where the
    3D geometry is nearly collinear, which is unknown at inference, so teacher forcing and
    `generate` must share this mask.
    """
    batch_size, n_atoms = reference_mask.shape[:2]
    position = torch.arange(n_atoms, device=reference_mask.device)
    positional = torch.stack([position >= 1, position >= 2, position >= 3], dim=-1)[None].expand(batch_size, -1, -1)
    return positional & reference_mask


def shift_right(internal_coords: torch.Tensor, coord_mask: torch.Tensor):
    """Teacher-forcing inputs: row i holds the coordinates of atom i-1 (row 0 = zeros)."""
    prev = torch.zeros_like(internal_coords)
    prev[:, 1:] = internal_coords[:, :-1]
    prev_mask = torch.zeros_like(coord_mask)
    prev_mask[:, 1:] = coord_mask[:, :-1]
    return prev, prev_mask


def perturb_prefix(prev: torch.Tensor, prev_mask: torch.Tensor, sigma: Tuple[float, float, float]) -> torch.Tensor:
    """Gaussian noise on teacher-forcing inputs (exposure-bias training); targets are not touched.

    Under teacher forcing the decoder reads the exact DFT prefix, down to milli-Angstrom and sub-degree detail it
    never sees in generation: input noise below the model's own generation error (r 5 mA, theta 1 deg, phi 2 deg)
    doubles the teacher-forced RMSD (0.30 -> 0.64 A, round 6, trimurti/BOARD.md). Training on noisy inputs targets
    that sensitivity.

    Args:
        prev: (B, N, 3) [r A, theta deg, phi deg] from `shift_right`.
        prev_mask: (B, N, 3) bool, defined entries; only these are perturbed.
        sigma: standard deviations (r A, theta deg, phi deg).
    Returns:
        perturbed copy; phi wrapped to [-180, 180), theta clamped to [0, 180].
    """
    noise = torch.randn_like(prev) * prev.new_tensor(sigma) * prev_mask.to(prev.dtype)
    noisy = prev + noise
    theta = noisy[..., 1].clamp(0.0, 180.0)
    phi = torch.remainder(noisy[..., 2] + 180.0, 360.0) - 180.0
    return torch.stack([noisy[..., 0], theta, phi], dim=-1)


class InternalCoordsTransformer(nn.Module):
    """Full encoder-decoder model (module docstring).

    Args:
        cfg: architecture and head configuration.
        marginals: optional training-target samples for the data-dependent init of
            distributional heads (output_heads.TargetMarginals); ignored by the regression head.
    """

    def __init__(self, cfg: ModelConfig, marginals: TargetMarginals | None = None):
        super().__init__()
        self.cfg = cfg
        self.encoder = TokenEncoder(cfg)
        self.step_embedding = AtomStepEmbedding(cfg)
        layer = nn.TransformerDecoderLayer(
            cfg.d_model, cfg.n_heads, cfg.d_feedforward, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, cfg.n_decoder_layers)
        self.decoder_graph_bias = graph_attention_bias(cfg, cfg.n_decoder_layers)
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head: OutputHead = build_output_head(cfg)
        self.conditioning = Conditioning(cfg) if cfg.conditioned else None
        self.apply(self._init_weights)
        if cfg.decoder_inputs >= 3:  # zero: starts out as the decoder_inputs = 2 model
            for module in (self.step_embedding.ring_target_projection, self.step_embedding.ring_bonds_left_embedding):
                nn.init.zeros_(module.weight)
            nn.init.zeros_(self.step_embedding.ring_target_projection.bias)
        if cfg.phi_scan_bins > 0:  # zero: starts out as the model without the phi scan
            nn.init.zeros_(self.step_embedding.phi_scan_projection.weight)
            nn.init.zeros_(self.step_embedding.phi_scan_projection.bias)
        self.head.reset_parameters(marginals)  # after the generic init, which would overwrite head-specific biases
        if self.conditioning is not None:
            self.conditioning.reset_projections()
        if cfg.lora_rank > 0:  # after the generic init: B must stay zero
            add_low_rank_adapters(self.decoder, cfg.lora_rank, cfg.lora_alpha)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def parameter_counts(self) -> Dict[str, int]:
        """Parameters per top-level module (encoder, step_embedding, decoder, head, optional modules) and "total"."""
        counts = {name: sum(p.numel() for p in module.parameters()) for name, module in self.named_children()}
        counts["total"] = self.n_parameters()
        return counts

    def condition_terms(self, batch: Dict[str, torch.Tensor]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """(encoder, decoder) conditioning terms (B, d), or (None, None) for an unconditioned model."""
        return (None, None) if self.conditioning is None else self.conditioning(batch)

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch["token_ids"], batch["token_mask"], batch.get("token_hops"), self.condition_terms(batch)[0])

    def decode(
        self,
        memory: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        previous_internal_coords: torch.Tensor,
        previous_coord_mask: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run the decoder for all steps present in `batch` (teacher forcing or partial
        generation) and return head outputs of shape (B, N); `positions` (B, N, 3) of the placed atoms for
        decoder_inputs = 3 or a phi scan (default: built from `previous_internal_coords`, `teacher_forced_positions`)."""
        if positions is None and self.needs_positions:
            positions = self.teacher_forced_positions(batch, previous_internal_coords, all_atoms=self.cfg.phi_scan_bins > 0)
        x = self.step_embedding(
            memory,
            batch["atomic_numbers"],
            batch["token_positions"],
            batch["hydrogen_rank"],
            batch["references"],
            batch["reference_mask"],
            previous_internal_coords,
            previous_coord_mask,
            batch.get("hydrogen_count"),
            self.condition_terms(batch)[1],
            batch.get("ring_anchor"),
            batch.get("ring_bonds_left"),
            positions,
        )
        if self.decoder_graph_bias is None:
            n_atoms = x.shape[1]
            causal = torch.triu(torch.ones(n_atoms, n_atoms, dtype=torch.bool, device=x.device), diagonal=1)
            state = self.decoder(
                x,
                memory,
                tgt_mask=causal,
                tgt_key_padding_mask=~batch["atom_mask"],
                memory_key_padding_mask=~batch["token_mask"],
                tgt_is_causal=True,
            )
        else:
            if "atom_hops" not in batch:
                raise ValueError("graph_bias needs batch['atom_hops'] (dataset graph_max_hop)")
            state = x
            masks = self.decoder_graph_bias(batch["atom_hops"], batch["atom_mask"], causal=True)
            for layer, mask in zip(self.decoder.layers, masks):
                state = layer(state, memory, tgt_mask=mask, memory_key_padding_mask=~batch["token_mask"])
        return self.head(self.final_norm(state))

    @property
    def needs_positions(self) -> bool:
        """Whether the step inputs read the positions of the placed atoms (ring targets or phi scan)."""
        return self.cfg.decoder_inputs >= 3 or self.cfg.phi_scan_bins > 0

    @staticmethod
    def teacher_forced_positions(batch: Dict[str, torch.Tensor], previous_internal_coords: torch.Tensor,
                                 all_atoms: bool = False, plan: Optional[PlacementPlan] = None) -> torch.Tensor:
        """Positions (B, N, 3) of the heavy atoms rebuilt from the decoder's coordinate inputs (row i holds atom i - 1's
        coordinates, possibly prefix-noised), so ring targets are seen through the same inputs as everything else.
        Only heavy atoms are placed: ring targets and the references of heavy atoms are heavy atoms. `all_atoms` (phi scan):
        every real atom, hydrogens included, level by level (`level_positions`, with the batch's `plan` if given); the last
        atom has no coordinate input (it is placed with r = 0, at its ref1) and is read by no step."""
        internal = torch.cat([previous_internal_coords[:, 1:], torch.zeros_like(previous_internal_coords[:, :1])], dim=1)
        if all_atoms:
            return level_positions(internal, batch["references"], batch["reference_mask"], batch["atom_mask"], plan)
        heavy = batch["atomic_numbers"] > 1  # heavy atoms come first in real sequences: the loop stops after them
        index = torch.arange(1, heavy.shape[1] + 1, device=heavy.device)
        n_steps = int((heavy * index).max()) if heavy.numel() else 0
        return zmatrix_positions(internal, batch["references"], n_steps)

    def forward(self, batch: Dict[str, torch.Tensor], prefix_noise: Optional[Tuple[float, float, float]] = None) -> Dict[str, torch.Tensor]:
        """Teacher-forced prediction of every atom's coordinates.

        Args:
            batch: collated batch (dataset.CollateWithPad).
            prefix_noise: (r A, theta deg, phi deg) noise on the decoder inputs (`perturb_prefix`); None: exact inputs.
        """
        # phi scan: the placement plan reads the references on the host; built before the encoder is queued, the sync
        # waits only for the previous step's tail
        plan = placement_plan(batch["references"], batch["reference_mask"], batch["atom_mask"]) if self.cfg.phi_scan_bins > 0 else None
        memory = self.encode(batch)
        prev, prev_mask = shift_right(batch["internal_coords"], input_coord_mask(batch["reference_mask"]))
        if prefix_noise is not None:
            prev = perturb_prefix(prev, prev_mask, prefix_noise)
        positions = self.teacher_forced_positions(batch, prev, all_atoms=True, plan=plan) if plan is not None else None
        return self.decode(memory, batch, prev, prev_mask, positions)

    @torch.no_grad()
    def generate(
        self,
        batch: Dict[str, torch.Tensor],
        decoding: str = "point",
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        sample_bond_geometry: bool = False,
    ) -> torch.Tensor:
        """Autoregressively generate internal coordinates (B, N, 3) = [r, theta, phi] for
        the atom sequences in `batch` (needs no `internal_coords`). The step-i prediction
        uses the previously generated coordinates as input; positional validity (atom 1
        has only r, atom 2 has r and theta) is enforced through `coord_mask`.

        Args:
            batch: collated batch (dataset.collate_batch) without coordinates.
            decoding: "point" (deterministic: head.point_estimate, e.g. the mixture mode) or
                "sample" (head.sample; regression heads return their point estimate).
            temperature: sampling temperature (> 0), "sample" only.
            generator: torch.Generator on the model's device for reproducible samples.
            sample_bond_geometry: also sample r and theta (default: their point estimate).
        Returns:
            (B, N, 3) float32 [r (A), theta (deg), phi (deg)], zero where undefined.
        Raises:
            ValueError: unknown decoding, or temperature <= 0 with "sample" (any head).
        """
        if decoding not in ("point", "sample"):
            raise ValueError(f"decoding must be 'point' or 'sample', got {decoding!r}")
        if decoding == "sample" and temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        memory = self.encode(batch)
        batch_size, n_atoms = batch["atomic_numbers"].shape
        device = memory.device
        generated = torch.zeros(batch_size, n_atoms, 3, device=device)
        positional_mask = input_coord_mask(batch["reference_mask"])
        positions = torch.zeros(batch_size, n_atoms, 3, device=device) if self.needs_positions else None
        with parametrize.cached():  # adapted decoder matrices (lora_rank > 0) computed once, not once per atom
            for i in range(n_atoms):
                prev, prev_mask = shift_right(generated, positional_mask)
                out = self.decode(memory, batch, prev, prev_mask, positions)
                # slice step i before decoding the distribution: grid modes over (B, N) would be wasted work
                step_params = {key: value[:, i] for key, value in out.items()}
                if decoding == "point":
                    prediction = self.head.point_estimate(step_params)
                else:
                    prediction = self.head.sample(step_params, temperature, generator, sample_bond_geometry)
                step = torch.stack([prediction["r"], prediction["theta"], prediction["phi"]], dim=-1)
                generated[:, i] = step * positional_mask[:, i].to(step.dtype)
                if positions is not None:  # the placed atom's position, for the ring targets / phi scans of later steps
                    positions[:, i] = place_step(positions, generated.float(), batch["references"], i)
        return generated


def build_model(cfg: ModelConfig, marginals: TargetMarginals | None = None) -> InternalCoordsTransformer:
    """Construct the model; `marginals` initialises distributional heads from data."""
    return InternalCoordsTransformer(cfg, marginals)
