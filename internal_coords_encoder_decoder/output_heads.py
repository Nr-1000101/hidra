"""Output heads: decoder states (..., d_model) -> Z-matrix predictions or distribution parameters.

Two independent switches in `ModelConfig` select the head:

    rtheta_head   "regression" | "gaussian" | "binned"      for r and theta
    phi_head      "regression" | "von_mises" | "binned"     for phi

"regression" is the ModelConfig default, which configs of older checkpoints load with; train.py defaults to
"gaussian" + "von_mises" (2026-10-12).

* Both regression -> `RegressionHead`, the original head (module path `head.projection` kept so
  that checkpoints written before the distributional heads load unchanged).
* Otherwise -> `DistributionalHead`: a shared Linear + GELU hidden layer followed by one output
  projection per active part (`r` + `theta` (Gaussian or binned), or `rtheta` for regression; and `phi`). Only the
  active parts are built, so DDP never sees parameters without gradients.

Every head returns a flat dict of float32 tensors (DDP / torch.compile friendly) and offers
    point_estimate(params) -> {"r": Angstrom, "theta": degrees, "phi": degrees}
    sample(params, temperature, generator, sample_bond_geometry) -> same keys
on any leading shape. Distribution parameters are in Angstrom (r) and radians (theta, phi);
see distributions.py for the densities and DESIGN.md for the formulas.

Initialisation follows Bishop's mixture-density-network recipe: output biases are set so that,
before training, every input predicts the unconditional (pooled) distribution of the targets,
and output weights are tiny so that this holds for every input. With `TargetMarginals` from the
training split the biases come from the data (Gaussian mean/std or quantiles, von Mises weights
and binned logits from the phi histogram); without, from pooled mol3d statistics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from distributions import (
    bin_centers,
    bin_index,
    bin_width,
    interval_bin_centers,
    interval_bin_index,
    mixture_mode_on_grid,
    sample_categorical,
    sample_von_mises,
    von_mises_mixture_log_prob,
    wrap_angle_rad,
)

if TYPE_CHECKING:
    from model import ModelConfig

RTHETA_HEADS = ("regression", "gaussian", "binned")
PHI_HEADS = ("regression", "von_mises", "binned")

# Initialisation of the distributional parts (applied by reset_parameters, after the model's
# generic init). Output weights are tiny so that at step 0 the biases alone define the predicted
# distribution, identically for every input.
OUTPUT_WEIGHT_STD = 1e-3
# Fallback when no TargetMarginals are given: pooled mean / std of the mol3d targets
# (ic/statistics_smiles.json, all four files agree to 0.01 A / 0.5 deg).
DEFAULT_R_MEAN_STD = (1.26, 0.20)  # Angstrom
DEFAULT_THETA_MEAN_STD_DEG = (114.7, 7.9)
INIT_KAPPA = 4.0  # phi components start broad (width ~ 1/sqrt(kappa) ~ 29 deg)

# Grid resolution of mixture modes (point estimates).
PHI_GRID_POINTS = 720  # 0.5 degrees
# Mixture modes: grid search, then MODE_REFINE_POINTS points on each side within one grid step plus the component
# means (distributions.mixture_mode_on_grid): the grid step alone is as large as the error of sharp dihedrals.
MODE_REFINE_POINTS = 16


@dataclass
class TargetMarginals:
    """Pooled samples of the training targets (all atoms of many molecules), for head init.

    Only used to initialise output biases; not stored in checkpoints (a resumed or loaded model
    takes its weights from the state dict).
    """

    r: torch.Tensor  # (M_r,) Angstrom
    theta: torch.Tensor  # (M_theta,) radians
    phi: torch.Tensor  # (M_phi,) radians

    @classmethod
    def from_dataset(cls, dataset: Sequence[dict], max_molecules: int = 20000, seed: int = 0) -> TargetMarginals:
        """Collect defined targets (`coord_mask`) from a random subset of `dataset` items.

        Args:
            dataset: items with "internal_coords" (n, 3) [r, theta_deg, phi_deg] and "coord_mask" (n, 3).
            max_molecules: subset size (20 000 molecules ~ 500 k atoms: every 5-degree phi bin
                then holds hundreds of samples).
            seed: subset selection (own generator; the global RNG is untouched).
        Raises:
            ValueError: empty dataset.
        """
        if len(dataset) == 0:
            raise ValueError("cannot compute target marginals of an empty dataset")
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(dataset), size=min(max_molecules, len(dataset)), replace=False))
        columns: list[list[np.ndarray]] = [[], [], []]
        for index in chosen:
            item = dataset[int(index)]
            coords, mask = np.asarray(item["internal_coords"]), np.asarray(item["coord_mask"], dtype=bool)
            for k in range(3):
                columns[k].append(coords[mask[:, k], k])
        r, theta_deg, phi_deg = (torch.as_tensor(np.concatenate(c), dtype=torch.float32) for c in columns)
        return cls(r=r, theta=torch.deg2rad(theta_deg), phi=torch.deg2rad(phi_deg))


def _inverse_softplus(y: float) -> float:
    """x with softplus(x) = y (y > 0)."""
    return y + math.log(-math.expm1(-y))


def _logit(p: float) -> float:
    """x with sigmoid(x) = p (0 < p < 1)."""
    return math.log(p / (1.0 - p))


def regression_r_theta(raw: torch.Tensor, cfg: ModelConfig) -> dict[str, torch.Tensor]:
    """Bounded regression of r (Angstrom, in [r_min, r_max]) and theta (degrees, in (0, 180)).

    Args:
        raw: (..., 2) float32 network outputs.
    Returns:
        {"r", "theta"}, each (...).
    """
    r = cfg.r_min + (cfg.r_max - cfg.r_min) * torch.sigmoid(raw[..., 0])
    theta = 180.0 * torch.sigmoid(raw[..., 1])
    return {"r": r, "theta": theta}


def regression_phi(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """phi regression as a unit (sin, cos) vector, continuous across +-180 degrees.

    Args:
        raw: (..., 2) float32 network outputs.
    Returns:
        {"phi_sin", "phi_cos", "phi" (degrees)}, each (...).
    """
    phi_vector = F.normalize(raw, dim=-1, eps=1e-6)
    phi = torch.rad2deg(torch.atan2(phi_vector[..., 0], phi_vector[..., 1]))
    return {"phi_sin": phi_vector[..., 0], "phi_cos": phi_vector[..., 1], "phi": phi}


class OutputHead(nn.Module):
    """Common interface of all heads (module docstring)."""

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        """(..., d_model) decoder states -> flat dict of float32 parameter tensors."""
        raise NotImplementedError

    def point_estimate(self, params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Deterministic prediction {"r": Angstrom, "theta": deg, "phi": deg}, each of the params' leading shape."""
        raise NotImplementedError

    def sample(
        self,
        params: dict[str, torch.Tensor],
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        sample_bond_geometry: bool = False,
    ) -> dict[str, torch.Tensor]:
        """One random draw per element, same keys and units as `point_estimate`.

        r and theta use the point estimate unless `sample_bond_geometry` (bond-length noise only
        adds jitter); regression parts always return their point estimate. `temperature` (> 0) is validated
        by the caller (model.generate).
        """
        raise NotImplementedError

    def reset_parameters(self, marginals: TargetMarginals | None = None) -> None:
        """Head-specific initialisation; called after the model's generic weight init.

        Args:
            marginals: training-target samples for data-dependent bias init (module docstring);
                None uses pooled mol3d constants. Regression heads ignore it.
        """


class RegressionHead(OutputHead):
    """The original regression head: r and theta via bounded sigmoids, phi as a (sin, cos) unit vector."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.projection = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, 4))

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        out = output_projection(self.projection[2], self.projection[1](self.projection[0](state)), self.cfg.head_fp32)
        return {**regression_r_theta(out[..., 0:2], self.cfg), **regression_phi(out[..., 2:4])}

    def point_estimate(self, params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"r": params["r"], "theta": params["theta"], "phi": params["phi"]}

    def sample(self, params, temperature=1.0, generator=None, sample_bond_geometry=False) -> dict[str, torch.Tensor]:
        return self.point_estimate(params)


def output_projection(linear: nn.Linear, hidden: torch.Tensor, fp32: bool) -> torch.Tensor:
    """The last linear layer of a head, returned in float32.

    Args:
        linear: the output layer.
        hidden: its input (bf16 under autocast).
        fp32: compute the layer in float32 with autocast off (`ModelConfig.head_fp32`); otherwise it runs in the
            autocast dtype and only its result is cast, which quantises the predictions.
    Returns:
        (..., out_features) float32.
    """
    if not fp32:
        return linear(hidden).float()
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        return linear(hidden.float())


# --- parts of the distributional head ---


class _Part(nn.Module):
    """One output projection of `DistributionalHead`, producing a subset of the parameter keys."""

    fp32_output = False  # set from ModelConfig.head_fp32 by DistributionalHead

    def __init__(self, d_model: int, n_outputs: int):
        super().__init__()
        self.output = nn.Linear(d_model, n_outputs)

    def raw(self, hidden: torch.Tensor) -> torch.Tensor:
        # head math in float32 even under bf16 autocast (DESIGN §9, pitfall 4)
        return output_projection(self.output, hidden, self.fp32_output)

    def _init_output(self, bias: torch.Tensor) -> None:
        with torch.no_grad():
            nn.init.normal_(self.output.weight, std=OUTPUT_WEIGHT_STD)
            self.output.bias.copy_(bias)


class _RegressionRThetaPart(_Part):
    """Regression r and theta inside a mixed head (e.g. regression r/theta + von Mises phi)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg.d_model, 2)
        self.cfg = cfg

    def forward(self, hidden):
        return regression_r_theta(self.raw(hidden), self.cfg)

    def point_estimate(self, params):
        return {"r": params["r"], "theta": params["theta"]}

    def sample(self, params, temperature, generator, sample_bond_geometry):
        return self.point_estimate(params)

    def reset_parameters(self, marginals):
        pass  # keeps the generic init, like RegressionHead


class _RegressionPhiPart(_Part):
    """Regression (sin, cos) phi inside a mixed head (Gaussian r/theta + regression phi)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg.d_model, 2)

    def forward(self, hidden):
        return regression_phi(self.raw(hidden))

    def point_estimate(self, params):
        return {"phi": params["phi"]}

    def sample(self, params, temperature, generator, sample_bond_geometry):
        return self.point_estimate(params)

    def reset_parameters(self, marginals):
        pass


class _GaussianPart(_Part):
    """Gaussian over a bounded scalar (r in Angstrom or theta in radians).

    Raw outputs: (logit, mean_raw, sigma_raw) ->
        mean = low + (high - low) * sigmoid(mean_raw)      (bounded like the regression head)
        sigma = sigma_min + softplus(sigma_raw)            (floor: avoids collapse onto a point)
    The logit is a one-component mixture weight (log weight 0), kept so the output layout and the
    checkpoints stay those of the former K-component mixture with K = 1 (mixtures removed 2026-10-13).
    """

    def __init__(
        self,
        name: str,
        d_model: int,
        low: float,
        high: float,
        sigma_min: float,
        default_mean_std: tuple[float, float],
        to_output_units: float,
    ):
        super().__init__(d_model, 3)
        self.name = name
        self.low, self.high, self.sigma_min = low, high, sigma_min
        self.default_mean_std = default_mean_std  # in this part's units (Angstrom or radians)
        self.to_output_units = to_output_units  # 1 for r; rad -> deg for theta

    def forward(self, hidden):
        logits, mean_raw, sigma_raw = self.raw(hidden).split(1, dim=-1)
        return {
            f"{self.name}_log_weights": torch.log_softmax(logits, dim=-1),
            f"{self.name}_mean": self.low + (self.high - self.low) * torch.sigmoid(mean_raw),
            f"{self.name}_sigma": self.sigma_min + F.softplus(sigma_raw),
        }

    def point_estimate(self, params):
        return {self.name: params[f"{self.name}_mean"][..., 0] * self.to_output_units}

    def sample(self, params, temperature, generator, sample_bond_geometry):
        if not sample_bond_geometry:
            return self.point_estimate(params)
        sample_categorical(params[f"{self.name}_log_weights"], temperature, generator)  # same random stream as the former mixture
        mean, sigma = params[f"{self.name}_mean"][..., 0], params[f"{self.name}_sigma"][..., 0]
        noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
        value = (mean + math.sqrt(temperature) * sigma * noise).clamp(self.low, self.high)
        return {self.name: value * self.to_output_units}

    def reset_parameters(self, marginals):
        # the unconditional mean and std of the training targets
        values = getattr(marginals, self.name) if marginals is not None else None
        if values is not None and values.numel() > 1:
            values = values.double()
            mean, std = float(values.mean()), float(values.std())
        else:
            mean, std = self.default_mean_std
        fraction = min(max((mean - self.low) / (self.high - self.low), 1e-4), 1 - 1e-4)
        mean_bias = math.log(fraction / (1 - fraction))
        sigma_bias = _inverse_softplus(max(std - self.sigma_min, 1e-4))
        self._init_output(torch.tensor([0.0, mean_bias, sigma_bias]))


class _VonMisesPart(_Part):
    """Mixture of K von Mises distributions for phi (radians).

    Raw outputs per component: (logit, u, v, kappa_raw) ->
        mean direction = atan2(u, v), never computed in the loss (see distributions.py)
        kappa = exp(log kappa_min + (log kappa_max - log kappa_min) * sigmoid(kappa_raw)):
            smooth, bounded and evenly spread in log space (width ~ 1/sqrt(kappa)).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg.d_model, 4 * cfg.n_components_phi)
        self.n_components = cfg.n_components_phi
        self.log_kappa_min, self.log_kappa_max = math.log(cfg.kappa_min), math.log(cfg.kappa_max)

    def forward(self, hidden):
        logits, mean_sin, mean_cos, kappa_raw = self.raw(hidden).split(self.n_components, dim=-1)
        log_kappa = self.log_kappa_min + (self.log_kappa_max - self.log_kappa_min) * torch.sigmoid(kappa_raw)
        return {
            "phi_log_weights": torch.log_softmax(logits, dim=-1),
            "phi_mean_sin": mean_sin,
            "phi_mean_cos": mean_cos,
            "phi_kappa": torch.exp(log_kappa),
        }

    @staticmethod
    def _params(params):
        return params["phi_log_weights"], params["phi_mean_sin"], params["phi_mean_cos"], params["phi_kappa"]

    def point_estimate(self, params):
        mixture = self._params(params)
        mode = mixture_mode_on_grid(
            lambda grid: von_mises_mixture_log_prob(grid, *(p[..., None, :] for p in mixture)),
            -math.pi,
            math.pi,
            PHI_GRID_POINTS,
            periodic=True,
            device=mixture[0].device,
            dtype=mixture[0].dtype,
            candidates=torch.atan2(mixture[1], mixture[2]),
            n_refine=MODE_REFINE_POINTS,
        )
        return {"phi": torch.rad2deg(mode)}

    def sample(self, params, temperature, generator, sample_bond_geometry):
        log_weights, mean_sin, mean_cos, kappa = self._params(params)
        component = sample_categorical(log_weights, temperature, generator)[..., None]
        mean = torch.atan2(mean_sin.gather(-1, component), mean_cos.gather(-1, component))[..., 0]
        phi = sample_von_mises(mean, kappa.gather(-1, component)[..., 0] / temperature, generator)
        return {"phi": torch.rad2deg(phi)}

    def initial_means(self) -> torch.Tensor:
        """(K,) initial component means a_k = -pi + k 2 pi / K (radians).

        Evenly spread (avoids dead or coincident components); for K = 6 they sit on the peaks of
        the pooled mol3d phi distribution: 180 (33 %), 0 (12 %), +-60 (16 % each), +-120 degrees.
        """
        return -math.pi + torch.arange(self.n_components, dtype=torch.float32) * 2 * math.pi / self.n_components

    def reset_parameters(self, marginals):
        k = self.n_components
        angles = self.initial_means()
        # weights: share of the pooled phi samples nearest to each component (+1 smoothing)
        logits = torch.zeros(k)
        if marginals is not None and marginals.phi.numel() > 0:
            distance = wrap_angle_rad(marginals.phi.float()[:, None] - angles[None, :]).abs()
            counts = torch.bincount(distance.argmin(dim=1), minlength=k).float()
            logits = torch.log((counts + 1.0) / (counts.sum() + k))
        fraction = (math.log(INIT_KAPPA) - self.log_kappa_min) / (self.log_kappa_max - self.log_kappa_min)
        kappa_bias = torch.full((k,), _logit(min(max(fraction, 1e-4), 1 - 1e-4)))
        self._init_output(torch.cat([logits, torch.sin(angles), torch.cos(angles), kappa_bias]))


class _BinnedPart(_Part):
    """phi as n bins over (-pi, pi] plus an in-bin offset: phi = c_j + 0.5 w tanh(offset_raw_j)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg.d_model, 2 * cfg.n_phi_bins)
        self.n_bins = cfg.n_phi_bins
        self.half_width = 0.5 * bin_width(cfg.n_phi_bins)

    def forward(self, hidden):
        logits, offset_raw = self.raw(hidden).split(self.n_bins, dim=-1)
        return {"phi_bin_logits": logits, "phi_bin_offsets": self.half_width * torch.tanh(offset_raw)}

    def _angle_of_bin(self, params, index: torch.Tensor) -> torch.Tensor:
        offsets = params["phi_bin_offsets"]
        centers = bin_centers(self.n_bins, device=offsets.device, dtype=offsets.dtype)
        phi = centers[index] + offsets.gather(-1, index[..., None])[..., 0]
        return torch.rad2deg(wrap_angle_rad(phi))

    def point_estimate(self, params):
        return {"phi": self._angle_of_bin(params, params["phi_bin_logits"].argmax(dim=-1))}

    def sample(self, params, temperature, generator, sample_bond_geometry):
        return {"phi": self._angle_of_bin(params, sample_categorical(params["phi_bin_logits"], temperature, generator))}

    def reset_parameters(self, marginals):
        # logits = log of the pooled phi histogram (+1 smoothing): the class-prior bias init of
        # Lin et al. (2017); uniform without data. Offsets start at the bin centres.
        logits = torch.zeros(self.n_bins)
        if marginals is not None and marginals.phi.numel() > 0:
            counts = torch.bincount(bin_index(marginals.phi.float(), self.n_bins), minlength=self.n_bins).float()
            logits = torch.log((counts + 1.0) / (counts.sum() + self.n_bins))
        self._init_output(torch.cat([logits, torch.zeros(self.n_bins)]))


class _BinnedIntervalPart(_Part):
    """r (Angstrom) or theta (radians) as n bins over [low, high] plus an in-bin offset (round 16, all-coordinate binned head).

    Raw outputs (logit_j, offset_raw_j) -> value = c_j + 0.5 w tanh(offset_raw_j) for the chosen bin j, as `_BinnedPart`
    for phi but non-periodic. `{name}_bin_bounds` carries [low, high] per element (an expanded view, no copy), so the
    loss and the calibration metrics recover the bins from the parameter keys alone.
    """

    def __init__(self, name: str, d_model: int, low: float, high: float, n_bins: int, to_output_units: float):
        super().__init__(d_model, 2 * n_bins)
        self.name, self.low, self.high, self.n_bins = name, low, high, n_bins
        self.half_width = 0.5 * (high - low) / n_bins
        self.to_output_units = to_output_units  # 1 for r; rad -> deg for theta

    def forward(self, hidden):
        logits, offset_raw = self.raw(hidden).split(self.n_bins, dim=-1)
        # float32 even with a bf16 head (--no_head_fp32): bf16 would move r_min 0.6 to 0.6016, about half a bin
        bounds = torch.tensor([self.low, self.high], device=logits.device, dtype=torch.float32).expand(*logits.shape[:-1], 2)
        return {f"{self.name}_bin_logits": logits, f"{self.name}_bin_offsets": self.half_width * torch.tanh(offset_raw),
                f"{self.name}_bin_bounds": bounds}

    def _value_of_bin(self, params, index: torch.Tensor) -> torch.Tensor:
        offsets = params[f"{self.name}_bin_offsets"]
        centers = interval_bin_centers(self.low, self.high, self.n_bins, device=offsets.device, dtype=offsets.dtype)
        return (centers[index] + offsets.gather(-1, index[..., None])[..., 0]) * self.to_output_units

    def point_estimate(self, params):
        return {self.name: self._value_of_bin(params, params[f"{self.name}_bin_logits"].argmax(dim=-1))}

    def sample(self, params, temperature, generator, sample_bond_geometry):
        if not sample_bond_geometry:  # as the Gaussian part: bond geometry at its point estimate unless asked
            return self.point_estimate(params)
        return {self.name: self._value_of_bin(params, sample_categorical(params[f"{self.name}_bin_logits"], temperature, generator))}

    def reset_parameters(self, marginals):
        # logits = log of the pooled target histogram (+1 smoothing), offsets at the bin centres; uniform without data
        logits = torch.zeros(self.n_bins)
        values = getattr(marginals, self.name) if marginals is not None else None
        if values is not None and values.numel() > 0:
            counts = torch.bincount(interval_bin_index(values.float(), self.low, self.high, self.n_bins), minlength=self.n_bins).float()
            logits = torch.log((counts + 1.0) / (counts.sum() + self.n_bins))
        self._init_output(torch.cat([logits, torch.zeros(self.n_bins)]))


class DistributionalHead(OutputHead):
    """Shared hidden layer + one output projection per active part (module docstring)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.hidden = nn.Sequential(nn.Linear(d, d), nn.GELU())
        parts: dict[str, nn.Module] = {}
        if cfg.rtheta_head == "gaussian":
            parts["r"] = _GaussianPart("r", d, cfg.r_min, cfg.r_max, cfg.sigma_min_r, DEFAULT_R_MEAN_STD, 1.0)
            parts["theta"] = _GaussianPart(
                "theta",
                d,
                0.0,
                math.pi,
                math.radians(cfg.sigma_min_theta_deg),
                (math.radians(DEFAULT_THETA_MEAN_STD_DEG[0]), math.radians(DEFAULT_THETA_MEAN_STD_DEG[1])),
                180.0 / math.pi,
            )
        elif cfg.rtheta_head == "binned":
            parts["r"] = _BinnedIntervalPart("r", d, cfg.r_min, cfg.r_max, cfg.n_r_bins, 1.0)
            parts["theta"] = _BinnedIntervalPart("theta", d, 0.0, math.pi, cfg.n_theta_bins, 180.0 / math.pi)
        else:
            parts["rtheta"] = _RegressionRThetaPart(cfg)
        phi_parts = {"regression": _RegressionPhiPart, "von_mises": _VonMisesPart, "binned": _BinnedPart}
        parts["phi"] = phi_parts[cfg.phi_head](cfg)
        self.parts = nn.ModuleDict(parts)
        for part in parts.values():
            part.fp32_output = cfg.head_fp32

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.hidden(state)
        params: dict[str, torch.Tensor] = {}
        for part in self.parts.values():
            params.update(part(hidden))
        return params

    def point_estimate(self, params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for part in self.parts.values():
            out.update(part.point_estimate(params))
        return out

    def sample(self, params, temperature=1.0, generator=None, sample_bond_geometry=False) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}  # temperature validated once in model.generate (round 13)
        for part in self.parts.values():
            out.update(part.sample(params, temperature, generator, sample_bond_geometry))
        return out

    def reset_parameters(self, marginals: TargetMarginals | None = None) -> None:
        for part in self.parts.values():
            part.reset_parameters(marginals)


def build_output_head(cfg: ModelConfig) -> OutputHead:
    """RegressionHead for the default configuration, DistributionalHead otherwise."""
    if cfg.rtheta_head == "regression" and cfg.phi_head == "regression":
        return RegressionHead(cfg)
    return DistributionalHead(cfg)


def point_estimate_in_chunks(
    head: OutputHead, params: dict[str, torch.Tensor], chunk_size: int = 4096
) -> dict[str, torch.Tensor]:
    """`head.point_estimate` over (B, N, ...) parameters, evaluated in row chunks.

    Mixture modes are searched on grids ((rows, grid, K) intermediates), so full teacher-forced
    batches are flattened to B * N rows and processed `chunk_size` rows at a time.

    Returns:
        {"r", "theta", "phi"}, each (B, N).
    """
    leading = next(iter(params.values())).shape[:2]
    flat = {key: value.reshape(-1, *value.shape[2:]) for key, value in params.items()}
    n_rows = leading[0] * leading[1]
    pieces = [
        head.point_estimate({key: value[start : start + chunk_size] for key, value in flat.items()})
        for start in range(0, n_rows, chunk_size)
    ]
    if not pieces:  # empty batch
        device = next(iter(flat.values())).device
        return {name: torch.zeros(leading, device=device) for name in ("r", "theta", "phi")}
    return {name: torch.cat([piece[name] for piece in pieces]).view(leading) for name in ("r", "theta", "phi")}
