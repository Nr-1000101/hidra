"""Masked losses and metrics for Z-matrix prediction.

Loss = w_r L_r + w_theta L_theta + w_phi L_phi, each a masked mean over `coord_mask`. The
form of each term follows the head that produced the prediction (output_heads.py), detected
from the parameter keys:

    regression (keys r, theta, phi_sin/phi_cos)   masked_mean(residual^2) / scale^2
        r: Angstrom, theta: radians, phi: residual of the unit (sin, cos) vector; the scales
        (~ dataset standard deviations) put the three terms on a common footing.
    Gaussian r / theta (keys *_log_weights, *_mean, *_sigma)
        beta-NLL (Seitzer et al., 2022) for K = 1: NLL * stop_grad(sigma)^(2 beta); plain NLL
        (beta must be 0) for mixtures. Units: nats per Angstrom / per radian.
    von Mises phi (keys phi_log_weights, phi_mean_sin, phi_mean_cos, phi_kappa)    NLL per radian
    binned phi (keys phi_bin_logits, phi_bin_offsets)
        cross-entropy against circularly smoothed bin targets + offset_loss_weight *
        ((offset - true in-bin offset) / bin width)^2 at the true bin only.
    binned r / theta (keys r_bin_logits, r_bin_offsets, r_bin_bounds; theta_*, radians)
        the same on an interval, with Gaussian label smoothing (r_smoothing, theta_smoothing_deg).
Regression and distributional terms have different units; mixed configurations are allowed
but their weights are then not comparable.

Metrics: MAE of r (A), theta (deg) and circular MAE of phi (deg) from point estimates; for
distributional heads also plain NLL, highest-density-region coverage and mixture diagnostics
(`distribution_metrics`). All are returned as sums and counts so that batches and ranks
aggregate exactly; `finalize_metrics` turns them into means.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch

from distributions import (  # circular_difference_deg re-exported: `from losses import ...` keeps working
    adaptive_grid,
    bin_centers,
    bin_index,
    bin_width,
    binned_log_density,
    circular_difference_deg,
    circular_soft_targets,
    gaussian_hpd_level,
    interval_bin_centers,
    interval_bin_index,
    interval_binned_log_density,
    interval_soft_targets,
    gaussian_log_prob,
    hpd_level,
    von_mises_mixture_log_prob,
    wrap_angle_rad,
)

COORDINATES = ("r", "theta", "phi")


@dataclass
class LossConfig:
    weight_r: float = 1.0
    weight_theta: float = 1.0
    weight_phi: float = 1.0
    scale_r: float = 0.1  # Angstrom, regression only
    scale_theta: float = 0.15  # radians (~8.6 degrees), regression only
    scale_phi: float = 0.5  # sin/cos units, regression only
    beta_nll: float = 0.5  # Gaussian heads: 0 = plain NLL, 1 ~ MSE-like gradients
    phi_smoothing_deg: float = 2.5  # binned phi: width of the circular label smoothing (minimum: half a bin)
    offset_loss_weight: float = 1.0  # binned phi, r, theta: weight of the in-bin offset regression
    r_smoothing: float = 0.005  # binned r: Gaussian label-smoothing width (Angstrom; minimum as for phi)
    theta_smoothing_deg: float = 1.0  # binned theta: Gaussian label-smoothing width


def validate_loss_config(loss_cfg: LossConfig, model_cfg) -> None:
    """Check head-dependent loss settings at start-up.

    Args:
        loss_cfg: loss configuration.
        model_cfg: model.ModelConfig (head type, components, bins).
    Raises:
        ValueError: beta outside [0, 1]; label smoothing narrower than half a bin (or than 2 bins for > 180 bins), which turns the
            binned loss into a noisy one-hot classification.
    """
    if not 0.0 <= loss_cfg.beta_nll <= 1.0:
        raise ValueError(f"beta_nll must be in [0, 1], got {loss_cfg.beta_nll}")
    binned = []
    if model_cfg.phi_head == "binned":
        binned.append(("phi_smoothing_deg", loss_cfg.phi_smoothing_deg, 360.0, model_cfg.n_phi_bins))
    if model_cfg.rtheta_head == "binned":
        binned.append(("r_smoothing", loss_cfg.r_smoothing, model_cfg.r_max - model_cfg.r_min, model_cfg.n_r_bins))
        binned.append(("theta_smoothing_deg", loss_cfg.theta_smoothing_deg, 180.0, model_cfg.n_theta_bins))
    for name, smoothing, span, n_bins in binned:
        width = span / n_bins
        minimum = 2.0 * width if n_bins > 180 else 0.5 * width
        if smoothing < minimum:
            raise ValueError(f"{name} {smoothing} is below {minimum:.3g} for {n_bins} bins")


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def gaussian_nll_term(
    log_weights: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor, x: torch.Tensor, beta: float
) -> torch.Tensor:
    """Per-element (beta-)NLL of a Gaussian (the r / theta heads are single Gaussians since 2026-10-13).

    Args:
        log_weights, mean, sigma: (..., 1) head parameters in the units of x (the log weight is unused).
        x: (...) targets, finite everywhere (mask before calling).
        beta: beta-NLL exponent; the NLL is scaled by sigma.detach()^(2 beta), which keeps the
            gradient on the mean from vanishing where sigma is large (Seitzer et al., 2022).
    Returns:
        (...) loss values.
    """
    nll = -gaussian_log_prob(x, mean[..., 0], sigma[..., 0])
    return nll * sigma[..., 0].detach() ** (2.0 * beta) if beta != 0 else nll


def binned_phi_loss(
    bin_logits: torch.Tensor, bin_offsets: torch.Tensor, phi_rad: torch.Tensor, smoothing_rad: float, offset_weight: float
) -> torch.Tensor:
    """Per-element binned phi loss: smoothed cross-entropy + offset regression at the true bin.

    Args:
        bin_logits: (..., n) logits.
        bin_offsets: (..., n) predicted offsets from the bin centres (radians, |offset| <= w/2).
        phi_rad: (...) targets in radians, finite.
        smoothing_rad: label-smoothing width (radians).
        offset_weight: weight of the offset term, which is normalised by the bin width.
    Returns:
        (...) loss values.
    """
    n_bins = bin_logits.shape[-1]
    soft_targets = circular_soft_targets(phi_rad, n_bins, smoothing_rad)
    cross_entropy = -(soft_targets * torch.log_softmax(bin_logits, dim=-1)).sum(dim=-1)
    true_bin = bin_index(phi_rad, n_bins)
    center = bin_centers(n_bins, device=phi_rad.device, dtype=phi_rad.dtype)[true_bin]
    predicted_offset = bin_offsets.gather(-1, true_bin[..., None])[..., 0]
    offset_error = (predicted_offset - wrap_angle_rad(phi_rad - center)) / bin_width(n_bins)
    return cross_entropy + offset_weight * offset_error**2


def binned_interval_loss(
    bin_logits: torch.Tensor, bin_offsets: torch.Tensor, bounds: torch.Tensor, x: torch.Tensor, smoothing: float, offset_weight: float
) -> torch.Tensor:
    """Per-element binned loss on an interval (r, theta): smoothed cross-entropy + offset regression at the true bin.

    Args:
        bin_logits, bin_offsets: (..., n) logits and offsets from the bin centres (|offset| <= w/2).
        bounds: (..., 2) [low, high] of the bins (the part's `*_bin_bounds`; equal for all elements).
        x: (...) targets in the bins' units, finite.
        smoothing: Gaussian label-smoothing width in those units.
        offset_weight: weight of the offset term, which is normalised by the bin width.
    Returns:
        (...) loss values.
    """
    n_bins = bin_logits.shape[-1]
    if x.numel() == 0:  # empty batch: no bounds to read
        return x.clone()
    low, high = float(bounds.reshape(-1, 2)[0, 0]), float(bounds.reshape(-1, 2)[0, 1])
    cross_entropy = -(interval_soft_targets(x, low, high, n_bins, smoothing) * torch.log_softmax(bin_logits, dim=-1)).sum(dim=-1)
    true_bin = interval_bin_index(x, low, high, n_bins)
    center = interval_bin_centers(low, high, n_bins, device=x.device, dtype=x.dtype)[true_bin]
    width = (high - low) / n_bins
    offset_error = (bin_offsets.gather(-1, true_bin[..., None])[..., 0] - (x - center).clamp(-0.5 * width, 0.5 * width)) / width
    return cross_entropy + offset_weight * offset_error**2


def zmatrix_loss(
    prediction: Dict[str, torch.Tensor], target: torch.Tensor, coord_mask: torch.Tensor, cfg: LossConfig
) -> Dict[str, torch.Tensor]:
    """Compute the weighted loss and its components.

    Args:
        prediction: head outputs (output_heads.py), float32; the keys select each term's form.
        target: (B, N, 3) [r, theta_deg, phi_deg].
        coord_mask: (B, N, 3) bool.
    Returns:
        dict with "loss" (scalar to backprop) and detached components loss_r/theta/phi.
    Raises:
        ValueError: beta-NLL requested for a Gaussian mixture.
    """
    # masked targets (padding, undefined, possibly NaN) are replaced before any math: masking the
    # loss afterwards is not enough because NaN * 0 = NaN. Finite targets give identical results.
    target = torch.where(coord_mask, target.float(), 0.0)
    mask_r, mask_theta, mask_phi = coord_mask.unbind(-1)
    if "r" in prediction:
        r_sq = (prediction["r"] - target[..., 0]) ** 2
        loss_r = _masked_mean(r_sq, mask_r) / cfg.scale_r**2
    elif "r_bin_logits" in prediction:
        binned_r = binned_interval_loss(prediction["r_bin_logits"], prediction["r_bin_offsets"], prediction["r_bin_bounds"],
                                        target[..., 0], cfg.r_smoothing, cfg.offset_loss_weight)
        loss_r = _masked_mean(binned_r, mask_r)
    else:
        r_mixture = (prediction["r_log_weights"], prediction["r_mean"], prediction["r_sigma"])
        nll_r = gaussian_nll_term(*r_mixture, target[..., 0], cfg.beta_nll)
        loss_r = _masked_mean(nll_r, mask_r)
    if "theta" in prediction:
        theta_sq = torch.deg2rad(prediction["theta"] - target[..., 1]) ** 2
        loss_theta = _masked_mean(theta_sq, mask_theta) / cfg.scale_theta**2
    elif "theta_bin_logits" in prediction:
        binned_theta = binned_interval_loss(
            prediction["theta_bin_logits"], prediction["theta_bin_offsets"], prediction["theta_bin_bounds"],
            torch.deg2rad(target[..., 1]), math.radians(cfg.theta_smoothing_deg), cfg.offset_loss_weight,
        )
        loss_theta = _masked_mean(binned_theta, mask_theta)
    else:
        theta = torch.deg2rad(target[..., 1])
        nll_theta = gaussian_nll_term(
            prediction["theta_log_weights"], prediction["theta_mean"], prediction["theta_sigma"], theta, cfg.beta_nll
        )
        loss_theta = _masked_mean(nll_theta, mask_theta)
    if "phi_sin" in prediction:
        phi_rad = torch.deg2rad(target[..., 2])
        phi_sq = (prediction["phi_sin"] - torch.sin(phi_rad)) ** 2 + (prediction["phi_cos"] - torch.cos(phi_rad)) ** 2
        loss_phi = _masked_mean(phi_sq, mask_phi) / cfg.scale_phi**2
    else:
        phi_rad = torch.deg2rad(target[..., 2])
        if "phi_kappa" in prediction:
            mixture = [prediction[k] for k in ("phi_log_weights", "phi_mean_sin", "phi_mean_cos", "phi_kappa")]
            per_element = -von_mises_mixture_log_prob(phi_rad, *mixture)
        else:
            per_element = binned_phi_loss(
                prediction["phi_bin_logits"],
                prediction["phi_bin_offsets"],
                phi_rad,
                math.radians(cfg.phi_smoothing_deg),
                cfg.offset_loss_weight,
            )
        loss_phi = _masked_mean(per_element, mask_phi)
    loss = cfg.weight_r * loss_r + cfg.weight_theta * loss_theta + cfg.weight_phi * loss_phi
    return {"loss": loss, "loss_r": loss_r.detach(), "loss_theta": loss_theta.detach(), "loss_phi": loss_phi.detach()}


# --- metrics ---


@torch.no_grad()
def zmatrix_metrics(
    r: torch.Tensor,
    theta: torch.Tensor,
    phi: torch.Tensor,
    target: torch.Tensor,
    coord_mask: torch.Tensor,
    is_hydrogen: torch.Tensor | None = None,
) -> Dict[str, float]:
    """Sums of absolute errors and counts (so that batches can be aggregated exactly).

    Returns keys `abs_err_{r,theta,phi}[_H|_heavy]` and `count_{r,theta,phi}[_H|_heavy]`.
    """
    target = target.float()
    errors = {
        "r": (r - target[..., 0]).abs(),
        "theta": (theta - target[..., 1]).abs(),
        "phi": circular_difference_deg(phi, target[..., 2]).abs(),
    }
    groups = {"": torch.ones_like(coord_mask[..., 0])}
    if is_hydrogen is not None:
        groups["_H"], groups["_heavy"] = is_hydrogen, ~is_hydrogen
    out: Dict[str, float] = {}
    for suffix, group in groups.items():
        for k, name in enumerate(("r", "theta", "phi")):
            mask = coord_mask[..., k] & group
            out[f"abs_err_{name}{suffix}"] = float((errors[name] * mask).sum())
            out[f"count_{name}{suffix}"] = float(mask.sum())
    return out


# Base grid for HPD levels of von Mises mixtures (no closed form; Gaussians have one); each row adds points around
# its own components (distributions.adaptive_grid), so components narrower than the base step (kappa_max 1e6 =
# 0.057 deg) are resolved.
_HPD_GRIDS = {"phi": (-math.pi, math.pi, 1440, True)}
# Log-spaced histogram of von Mises widths 1/sqrt(kappa) (degrees): an exactly aggregable median.
_WIDTH_MIN_DEG, _WIDTH_MAX_DEG = 0.02, 200.0
_WIDTH_EDGES_DEG = torch.logspace(math.log10(_WIDTH_MIN_DEG), math.log10(_WIDTH_MAX_DEG), 121, dtype=torch.float64)


def _grid(name: str, device: torch.device) -> torch.Tensor:
    low, high, n_grid, periodic = _HPD_GRIDS[name]
    if periodic:
        return low + (high - low) * torch.arange(n_grid, device=device, dtype=torch.float32) / n_grid
    return torch.linspace(low, high, n_grid, device=device, dtype=torch.float32)


def _log_prob_and_hpd(name: str, params: dict[str, torch.Tensor], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain log density and HPD level of targets x (M,) under the flattened parameters (M, ...)."""
    if f"{name}_bin_bounds" in params:  # binned r / theta: piecewise-constant density on the interval
        logits, bounds = params[f"{name}_bin_logits"], params[f"{name}_bin_bounds"]
        low, high = float(bounds[0, 0]), float(bounds[0, 1])
        log_p = interval_binned_log_density(x, logits, low, high)
        density = torch.softmax(logits, dim=-1) / ((high - low) / logits.shape[-1])
        return log_p, hpd_level(density, log_p.exp())
    if name == "phi" and "phi_bin_logits" in params:
        logits = params["phi_bin_logits"]
        log_p = binned_log_density(x, logits)
        density = torch.softmax(logits, dim=-1) / bin_width(logits.shape[-1])
        return log_p, hpd_level(density, log_p.exp())
    if name == "phi":
        low, high, _, periodic = _HPD_GRIDS["phi"]
        mixture = (params["phi_log_weights"], params["phi_mean_sin"], params["phi_mean_cos"], params["phi_kappa"])
        log_p = von_mises_mixture_log_prob(x, *mixture)
        centers, widths = torch.atan2(mixture[1], mixture[2]), mixture[3].rsqrt()
        extra = torch.cat([x[:, None], 2.0 * centers - x[:, None]], dim=-1)  # target + mirrors: exact region boundary
        points, cell_width = adaptive_grid(_grid("phi", x.device), centers, widths, low, high, periodic, extra=extra)
        grid_log_p = von_mises_mixture_log_prob(points, *(p[:, None, :] for p in mixture))
        return log_p, hpd_level(grid_log_p.exp(), log_p.exp(), cell_width)
    mean, sigma = params[f"{name}_mean"][:, 0], params[f"{name}_sigma"][:, 0]
    return gaussian_log_prob(x, mean, sigma), gaussian_hpd_level(x, mean, sigma)


def _distributional_coordinates(prediction: dict[str, torch.Tensor]) -> list[str]:
    """Coordinates predicted as distributions (regression parts have no likelihood)."""
    names = [name for name in ("r", "theta") if f"{name}_log_weights" in prediction or f"{name}_bin_logits" in prediction]
    if "phi_kappa" in prediction or "phi_bin_logits" in prediction:
        names.append("phi")
    return names


@torch.no_grad()
def row_log_prob(prediction: dict[str, torch.Tensor], target: torch.Tensor, coord_mask: torch.Tensor,
                 chunk_size: int = 1024) -> torch.Tensor:
    """(B,) float64 log density of each row's targets, summed over its `coord_mask` entries.

    The densities are those of `distribution_metrics` (r per Angstrom, theta / phi per radian); regression parts have
    no likelihood and contribute 0, so only differences between conditions of the same rows are meaningful
    (ensembles.py swap likelihood).
    """
    total = torch.zeros(target.shape[0], dtype=torch.float64, device=target.device)
    names = _distributional_coordinates(prediction)
    target = target.float()
    for k, name in enumerate(COORDINATES):
        if name not in names:
            continue
        mask = coord_mask[..., k]
        x = target[..., k][mask]
        x = torch.deg2rad(x) if name != "r" else x
        params = {key: value[mask] for key, value in prediction.items() if key.startswith(f"{name}_")}
        rows = mask.nonzero()[:, 0]  # row of each masked entry, in the order of `value[mask]`
        for start in range(0, x.shape[0], chunk_size):
            chunk = slice(start, start + chunk_size)
            log_p, _ = _log_prob_and_hpd(name, {key: v[chunk] for key, v in params.items()}, x[chunk])
            total.index_add_(0, rows[chunk], log_p.double())
    return total


@torch.no_grad()
def distribution_metrics(
    prediction: dict[str, torch.Tensor],
    target: torch.Tensor,
    coord_mask: torch.Tensor,
    is_hydrogen: torch.Tensor | None = None,
    chunk_size: int = 1024,
) -> dict[str, float]:
    """Likelihood and calibration sums for the distributional parts of a prediction.

    Args:
        prediction: head outputs (B, N, ...) of a distributional head.
        target: (B, N, 3) [r, theta_deg, phi_deg].
        coord_mask: (B, N, 3) bool.
        is_hydrogen: optional (B, N) bool for _H / _heavy splits.
        chunk_size: rows per grid evaluation (bounds memory of the HPD grids).
    Returns:
        sums and counts, empty for regression heads:
        `nll_sum_{q}[_H|_heavy]`, `hpd50_hits_...`, `hpd90_hits_...`, `dist_count_...` for each
        distributional coordinate q (NLL in nats per Angstrom / per radian, plain, not beta-NLL);
        von Mises: `phi_effective_components_sum`, `phi_width_hist_{j}`; binned: `phi_effective_bins_sum`.
    """
    names = _distributional_coordinates(prediction)
    out: dict[str, float] = {}
    if not names:
        return out
    target = target.float()
    hydrogen = is_hydrogen if is_hydrogen is not None else torch.zeros_like(coord_mask[..., 0])
    for k, name in enumerate(COORDINATES):
        if name not in names:
            continue
        mask = coord_mask[..., k]
        x = target[..., k][mask]
        x = torch.deg2rad(x) if name != "r" else x
        params = {key: value[mask] for key, value in prediction.items() if key.startswith(f"{name}_")}
        rows_hydrogen = hydrogen[mask]
        log_p = torch.empty_like(x)
        level = torch.empty_like(x)
        for start in range(0, x.shape[0], chunk_size):
            chunk = slice(start, start + chunk_size)
            log_p[chunk], level[chunk] = _log_prob_and_hpd(name, {key: v[chunk] for key, v in params.items()}, x[chunk])
        groups = {"": torch.ones_like(rows_hydrogen)}
        if is_hydrogen is not None:
            groups["_H"], groups["_heavy"] = rows_hydrogen, ~rows_hydrogen
        for suffix, group in groups.items():
            out[f"nll_sum_{name}{suffix}"] = float(-(log_p * group).sum())
            out[f"hpd50_hits_{name}{suffix}"] = float(((level <= 0.5) & group).sum())
            out[f"hpd90_hits_{name}{suffix}"] = float(((level <= 0.9) & group).sum())
            out[f"dist_count_{name}{suffix}"] = float(group.sum())
        if "phi_log_weights" in params:
            weights = params["phi_log_weights"].exp()
            entropy = -(weights * params["phi_log_weights"]).sum(-1)
            out["phi_effective_components_sum"] = float(entropy.exp().sum())
            top = params["phi_log_weights"].argmax(-1, keepdim=True)
            width_deg = torch.rad2deg(params["phi_kappa"].gather(-1, top)[:, 0].double().rsqrt())
            counts = torch.histc(width_deg.clamp(_WIDTH_MIN_DEG, _WIDTH_MAX_DEG).log10().cpu(), bins=120,
                                 min=math.log10(_WIDTH_MIN_DEG), max=math.log10(_WIDTH_MAX_DEG))
            out.update({f"phi_width_hist_{j:03d}": float(c) for j, c in enumerate(counts)})
        elif "phi_bin_logits" in params:
            probs = torch.softmax(params["phi_bin_logits"], dim=-1)
            entropy = -(probs * torch.log_softmax(params["phi_bin_logits"], dim=-1)).sum(-1)
            out["phi_effective_bins_sum"] = float(entropy.exp().sum())
    return out


def finalize_metrics(sums: Dict[str, float]) -> Dict[str, float]:
    """Turn accumulated sums/counts into MAE, NLL, HPD coverage and mixture diagnostics."""
    result = {}
    for key, value in sums.items():
        if key.startswith("abs_err_"):
            name = key[len("abs_err_") :]
            result[f"mae_{name}"] = value / max(sums.get(f"count_{name}", 0.0), 1.0)
        for prefix, label in (("nll_sum_", "nll_"), ("hpd50_hits_", "hpd50_"), ("hpd90_hits_", "hpd90_")):
            if key.startswith(prefix):
                name = key[len(prefix) :]
                result[f"{label}{name}"] = value / max(sums.get(f"dist_count_{name}", 0.0), 1.0)
    for label in ("phi_effective_components", "phi_effective_bins"):
        key = f"{label}_sum"
        if key in sums:
            result[label] = sums[key] / max(sums.get("dist_count_phi", 0.0), 1.0)
    histogram = [sums[key] for key in sorted(sums) if key.startswith("phi_width_hist_")]
    if histogram and sum(histogram) > 0:
        cumulative = torch.tensor(histogram, dtype=torch.float64).cumsum(0)
        j = int(torch.searchsorted(cumulative, 0.5 * cumulative[-1]))
        result["phi_width_deg"] = float((_WIDTH_EDGES_DEG[j] * _WIDTH_EDGES_DEG[j + 1]).sqrt())  # geometric bin centre
    return result
