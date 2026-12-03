"""Probability distributions for the distributional output heads: pure tensor functions.

    Gaussian                    r (Angstrom) and theta (radians)
    von Mises (mixture)         phi (radians), periodic
    binned + label smoothing    phi (radians), n bins over (-pi, pi]

Conventions:
    * angles are in **radians** everywhere in this module except `circular_difference_deg`;
      callers convert degrees at the boundary.
    * mixture parameters carry the component axis last: `x` (...) with params (..., K).
    * log densities are per unit of the variable (nats per Angstrom / per radian), so the
      von Mises and binned phi heads give comparable NLLs.
    * inputs must be float32 or float64; under bf16 autocast the callers cast to float32
      first (bf16 has ~3 significant digits, not enough for kappa * (cos - 1) at kappa ~ 1e3).
No state and no nn.Module: heads and losses compose these functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

LOG_2PI = math.log(2.0 * math.pi)
# Added to |(u, v)|^2 before the square root: keeps the mean direction differentiable at u = v = 0.
_DIRECTION_EPS = 1e-8


# --- angles ---


def wrap_angle_rad(x: torch.Tensor) -> torch.Tensor:
    """Wrap angles (radians, any shape) into (-pi, pi]."""
    return math.pi - torch.remainder(math.pi - x, 2.0 * math.pi)


def circular_difference_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Signed angular difference a - b in degrees, wrapped into [-180, 180)."""
    return torch.remainder(a - b + 180.0, 360.0) - 180.0


# --- Gaussian ---


def gaussian_log_prob(x: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Elementwise log N(x; mean, sigma); all arguments broadcast, sigma > 0."""
    z = (x - mean) / sigma
    return -0.5 * z * z - torch.log(sigma) - 0.5 * LOG_2PI


def gaussian_hpd_level(x: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Smallest central (= highest-density) probability mass of N(mean, sigma) that contains x.

    Closed form erf(|z| / sqrt 2); uniform on [0, 1] when x ~ N(mean, sigma). Shapes broadcast.
    """
    return torch.erf(((x - mean) / sigma).abs() / math.sqrt(2.0))


# --- von Mises ---


def von_mises_log_prob(cos_x_minus_mean: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """Elementwise von Mises log density (per radian) from cos(x - mean) and kappa > 0.

    log p = kappa * (cos(x - mean) - 1) - log(2 pi i0e(kappa)), using the exponentially scaled
    Bessel function i0e(kappa) = exp(-kappa) I0(kappa): I0 itself overflows float32 near
    kappa ~ 90, while both terms here stay O(log kappa) and the first is <= 0.
    """
    return von_mises_log_prob_from_cos_minus_one(cos_x_minus_mean - 1.0, kappa)


def von_mises_log_prob_from_cos_minus_one(cos_minus_one: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    """`von_mises_log_prob` from cos(x - mean) - 1 given directly (<= 0).

    Forming cos - 1 from a cosine near 1 cancels: in float32 its absolute error is ~1e-7, i.e. ~0.1 nat
    at kappa = 1e6 (width 0.057 deg). Callers that can compute cos - 1 without cancellation pass it here.
    """
    return kappa * cos_minus_one - LOG_2PI - torch.log(torch.special.i0e(kappa))


def von_mises_mixture_log_prob(
    x: torch.Tensor, log_weights: torch.Tensor, mean_sin: torch.Tensor, mean_cos: torch.Tensor, kappa: torch.Tensor
) -> torch.Tensor:
    """Log density of a von Mises mixture.

    The mean direction is given as an unnormalised vector (mean_sin, mean_cos) = (u, v), with
    mean = atan2(u, v). cos(x - mean) - 1 is computed as -|e_x - m|^2 / 2 with e_x = (cos x, sin x) and
    m = (v, u) / |(u, v)|: no atan2 (whose gradient is undefined at u = v = 0) and no cancellation of
    cos(x - mean) against 1, which costs ~0.1 nat in float32 at kappa = 1e6.

    Args:
        x: (...) angles in radians.
        log_weights: (..., K) normalised log mixture weights.
        mean_sin, mean_cos: (..., K) unnormalised direction components.
        kappa: (..., K) concentrations > 0.
    Returns:
        (...) log p(x) in nats per radian.
    """
    x = x[..., None]
    norm = torch.sqrt(mean_sin * mean_sin + mean_cos * mean_cos + _DIRECTION_EPS)
    cos_minus_one = -0.5 * ((torch.cos(x) - mean_cos / norm) ** 2 + (torch.sin(x) - mean_sin / norm) ** 2)
    return torch.logsumexp(log_weights + von_mises_log_prob_from_cos_minus_one(cos_minus_one, kappa), dim=-1)


def sample_von_mises(mean: torch.Tensor, kappa: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Draw one sample per element from von Mises(mean, kappa) (Best & Fisher, 1979).

    Adapted from `torch.distributions.von_mises._rejection_sample`, adding `generator`
    support. Runs in float64 (the proposal envelope loses precision in float32 at large
    kappa); the accept loop is the only Python loop and typically ends after 1-2 rounds.

    Args:
        mean: (...) mean directions in radians.
        kappa: (...) concentrations > 0, same shape as mean.
        generator: optional torch.Generator on mean's device, for reproducible draws.
    Returns:
        (...) samples in (-pi, pi], dtype of `mean`.
    """
    kappa64 = kappa.to(torch.float64)
    tau = 1.0 + torch.sqrt(1.0 + 4.0 * kappa64 * kappa64)
    rho = (tau - torch.sqrt(2.0 * tau)) / (2.0 * kappa64)
    proposal_r = torch.where(kappa64 < 1e-5, 1.0 / kappa64 + kappa64, (1.0 + rho * rho) / (2.0 * rho))
    offset = torch.zeros_like(kappa64)
    done = torch.zeros(kappa64.shape, dtype=torch.bool, device=kappa64.device)
    while not bool(done.all()):
        u1, u2, u3 = torch.rand((3, *kappa64.shape), dtype=torch.float64, device=kappa64.device, generator=generator).unbind(0)
        z = torch.cos(math.pi * u1)
        f = (1.0 + proposal_r * z) / (proposal_r + z)
        c = kappa64 * (proposal_r - f)
        accept = ~done & (((c * (2.0 - c) - u2) > 0) | (torch.log(c / u2) + 1.0 - c >= 0))
        offset = torch.where(accept, torch.sign(u3 - 0.5) * torch.acos(f.clamp(-1.0, 1.0)), offset)
        done = done | accept
    return wrap_angle_rad(mean.to(torch.float64) + offset).to(mean.dtype)


# --- categorical / binned ---


def sample_categorical(
    log_weights: torch.Tensor, temperature: float = 1.0, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Draw one index per row from Categorical(softmax(log_weights / temperature)).

    Args:
        log_weights: (..., K) log weights or logits (need not be normalised).
        temperature: > 0; < 1 sharpens, > 1 flattens.
        generator: optional torch.Generator for reproducible draws.
    Returns:
        (...) int64 indices in [0, K).
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    n_components = log_weights.shape[-1]
    probs = torch.softmax(log_weights.float() / temperature, dim=-1).reshape(-1, n_components)
    if probs.shape[0] == 0:
        return torch.zeros(log_weights.shape[:-1], dtype=torch.long, device=log_weights.device)
    return torch.multinomial(probs, 1, generator=generator).view(log_weights.shape[:-1])


def bin_width(n_bins: int) -> float:
    """Width in radians of each of `n_bins` equal bins covering the circle."""
    return 2.0 * math.pi / n_bins


def bin_centers(n_bins: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(n_bins,) centres c_j = -pi + (j + 0.5) * w in radians."""
    return -math.pi + (torch.arange(n_bins, device=device, dtype=dtype) + 0.5) * bin_width(n_bins)


def bin_index(x: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Bin index (int64, same shape) of angles x in radians.

    Bins are [-pi + j w, -pi + (j + 1) w); x = -pi maps to bin 0 and x = pi to bin n - 1
    (clamped). Values outside [-pi, pi] are wrapped first.
    """
    x = torch.where((x < -math.pi) | (x > math.pi), wrap_angle_rad(x), x)
    return torch.floor((x + math.pi) / bin_width(n_bins)).long().clamp(0, n_bins - 1)


def circular_soft_targets(x: torch.Tensor, n_bins: int, smoothing_sigma_rad: float) -> torch.Tensor:
    """Label-smoothed bin targets: q_j proportional to exp(kappa_s (cos(c_j - x) - 1)), kappa_s = 1 / sigma^2.

    A von Mises kernel over the bin centres, so smoothing wraps around +-pi. Normalised with a
    softmax, which also makes sigma -> 0 a clean one-hot instead of 0 / 0.

    Args:
        x: (...) target angles in radians.
        n_bins: number of bins.
        smoothing_sigma_rad: kernel width in radians (> 0).
    Returns:
        (..., n_bins) probabilities summing to 1.
    """
    kappa_s = 1.0 / smoothing_sigma_rad**2
    centers = bin_centers(n_bins, device=x.device, dtype=x.dtype)
    return torch.softmax(kappa_s * (torch.cos(centers - x[..., None]) - 1.0), dim=-1)


def interval_bin_centers(low: float, high: float, n_bins: int, device: torch.device | None = None,
                         dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(n_bins,) centres of `n_bins` equal bins covering [low, high] (non-periodic: r, theta)."""
    width = (high - low) / n_bins
    return low + (torch.arange(n_bins, device=device, dtype=dtype) + 0.5) * width


def interval_bin_index(x: torch.Tensor, low: float, high: float, n_bins: int) -> torch.Tensor:
    """Bin index (int64) of x in [low, high]; values outside are clamped to the first / last bin."""
    return torch.floor((x - low) * (n_bins / (high - low))).long().clamp(0, n_bins - 1)


def interval_soft_targets(x: torch.Tensor, low: float, high: float, n_bins: int, smoothing_sigma: float) -> torch.Tensor:
    """Label-smoothed bin targets on an interval: q_j proportional to exp(-(c_j - x)^2 / (2 sigma^2)).

    The non-periodic counterpart of `circular_soft_targets` (mass beyond the ends is renormalised onto the bins).

    Args:
        x: (...) targets in the interval's units.
        low, high: interval bounds; n_bins: number of bins.
        smoothing_sigma: kernel width in the same units (> 0).
    Returns:
        (..., n_bins) probabilities summing to 1.
    """
    centers = interval_bin_centers(low, high, n_bins, device=x.device, dtype=x.dtype)
    return torch.softmax(-0.5 * ((centers - x[..., None]) / smoothing_sigma) ** 2, dim=-1)


def interval_binned_log_density(x: torch.Tensor, bin_logits: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Log density (nats per unit of x) of a piecewise-constant density on [low, high]: log softmax at x's bin - log width."""
    n_bins = bin_logits.shape[-1]
    log_probs = torch.log_softmax(bin_logits, dim=-1)
    true_bin = interval_bin_index(x, low, high, n_bins)[..., None]
    return torch.gather(log_probs, -1, true_bin).squeeze(-1) - math.log((high - low) / n_bins)


def binned_log_density(x: torch.Tensor, bin_logits: torch.Tensor) -> torch.Tensor:
    """Log density (nats per radian) of a piecewise-constant circular density.

    log softmax(bin_logits) at the bin of x, minus log(bin width), so that uniform logits
    give log p = -log(2 pi) like a uniform von Mises.

    Args:
        x: (...) angles in radians.
        bin_logits: (..., n_bins) unnormalised logits.
    Returns:
        (...) log p(x).
    """
    n_bins = bin_logits.shape[-1]
    log_probs = torch.log_softmax(bin_logits, dim=-1)
    true_bin = bin_index(x, n_bins)[..., None]
    return torch.gather(log_probs, -1, true_bin).squeeze(-1) - math.log(bin_width(n_bins))


# --- grid-based summaries ---


def mixture_mode_on_grid(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    low: float,
    high: float,
    n_grid: int,
    periodic: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    candidates: torch.Tensor | None = None,
    n_refine: int = 0,
) -> torch.Tensor:
    """Location of the maximum of a density: grid search, then optional refinement.

    The mode of a mixture is generally not the mean of its heaviest component (a broad
    heavy component can sit in a density hole), so the full mixture density is searched.
    The grid alone quantises the mode to its step (0.5 deg for phi), as large as the typical
    error of sharp dihedrals; the refinement removes that: the best of the grid maximum,
    `2 n_refine` points within one grid step around it, and the `candidates` (component
    means: the exact mode of a dominant sharp component) is returned.

    Args:
        log_prob_fn: maps points of shape (G,) or (..., C) to log densities (..., G) / (..., C).
        low, high: grid range; with periodic=True the endpoint `high` is excluded (it
            equals `low` on the circle).
        n_grid: number of grid points G.
        candidates: optional (..., C) extra points per row (wrapped / clamped into the range).
        n_refine: refinement points on each side of the grid maximum (0: grid only).
    Returns:
        (...) location with the highest density among the points searched.
    """
    if periodic:
        grid = low + (high - low) * torch.arange(n_grid, device=device, dtype=dtype) / n_grid
        step = (high - low) / n_grid
    else:
        grid = torch.linspace(low, high, n_grid, device=device, dtype=dtype)
        step = (high - low) / max(n_grid - 1, 1)
    best = grid[torch.argmax(log_prob_fn(grid), dim=-1)]
    if candidates is None and n_refine <= 0:
        return best
    points = [best[..., None]]
    if n_refine > 0:
        offsets = torch.linspace(-step, step, 2 * n_refine + 1, device=best.device, dtype=best.dtype)
        points.append(best[..., None] + offsets)
    if candidates is not None:
        points.append(candidates.to(best.dtype).expand(*best.shape, candidates.shape[-1]))
    points = torch.cat(points, dim=-1)
    points = low + torch.remainder(points - low, high - low) if periodic else points.clamp(low, high)
    return points.gather(-1, torch.argmax(log_prob_fn(points), dim=-1, keepdim=True))[..., 0]


def hpd_level(grid_prob: torch.Tensor, target_prob: torch.Tensor, cell_width: torch.Tensor | None = None) -> torch.Tensor:
    """Probability mass of the region denser than the target (calibration of HPD regions).

    The target lies inside the level-alpha highest-density region iff the result is <= alpha;
    for targets drawn from the distribution itself the result is uniform on [0, 1].
    Cells exactly as dense as the target (piecewise-constant densities, e.g. bins) count with
    half their mass (mid-rank), which removes most of the bias from those ties.

    Args:
        grid_prob: (..., G) density (unnormalised is fine) on a grid.
        target_prob: (...) density at the target, on the same scale as grid_prob.
        cell_width: optional (..., G) width of each grid point's cell (non-uniform grids, see
            `adaptive_grid`); None for a uniform grid.
    Returns:
        (...) mass in [0, 1].
    """
    weighted = grid_prob if cell_width is None else grid_prob * cell_width
    mass = weighted / weighted.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(grid_prob.dtype).tiny)
    target = target_prob[..., None]
    tie = torch.isclose(grid_prob, target, rtol=1e-6, atol=0.0)
    denser = (grid_prob > target) & ~tie
    return (mass * denser).sum(dim=-1) + 0.5 * (mass * tie).sum(dim=-1)


def adaptive_grid(
    base: torch.Tensor,
    centers: torch.Tensor,
    widths: torch.Tensor,
    low: float,
    high: float,
    periodic: bool,
    n_local: int = 48,
    half_range: float = 6.0,
    extra: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row grid that resolves every mixture component, with the cell width of each point.

    A uniform grid misses components narrower than its step (kappa = 1e6 is 0.057 deg wide, the
    phi grid step 0.25 deg). Each row gets the base grid plus `n_local` points over
    center_k +- half_range * width_k of each component; sorting the union and taking midpoints
    between neighbours as cell boundaries gives quadrature weights that stay correct where
    windows overlap each other or the base grid.

    For HPD levels pass the target and its mirror images 2 center_k - x as `extra`: the boundary of
    the region denser than the target then falls on grid points for every unimodal component. Without
    them the cell holding the target counts as a whole, which biases every level upwards by about half
    a cell mass (HPD90 coverage 0.877 instead of 0.90 at 0.25-sigma spacing).

    Args:
        base: (G,) uniform grid over [low, high) (periodic) or [low, high].
        centers, widths: (M, K) component locations and standard deviations (von Mises: 1 / sqrt(kappa)).
        low, high: support; periodic wraps local points onto [low, high), otherwise clamps.
        n_local: points per component window.
        half_range: window half-width in units of the component width.
        extra: optional (M, E) further points per row.
    Returns:
        points (M, G + K * n_local) sorted, cell widths of the same shape (sum high - low per row).
    """
    offsets = torch.linspace(-half_range, half_range, n_local, device=base.device, dtype=base.dtype)
    local = (centers[..., None] + widths[..., None] * offsets).flatten(start_dim=-2)  # (M, K * n_local)
    if extra is not None:
        local = torch.cat([local, extra.to(local.dtype)], dim=-1)
    local = low + torch.remainder(local - low, high - low) if periodic else local.clamp(low, high)
    points = torch.sort(torch.cat([base.expand(local.shape[0], -1), local.to(base.dtype)], dim=-1), dim=-1).values
    if periodic:
        previous = torch.cat([points[:, -1:] - (high - low), points[:, :-1]], dim=-1)
        following = torch.cat([points[:, 1:], points[:, :1] + (high - low)], dim=-1)
        width = 0.5 * (following - previous)
    else:
        bounds = torch.cat([torch.full_like(points[:, :1], low), 0.5 * (points[:, 1:] + points[:, :-1]), torch.full_like(points[:, :1], high)], dim=-1)
        width = bounds[:, 1:] - bounds[:, :-1]
    return points, width
