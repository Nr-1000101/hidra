"""Reinforcement fine-tuning of a trained decoder on its own samples (GRPO-style; user 2026-11-10, ideas in EXPERIMENTS).

The supervised model learns each dihedral given the DFT prefix; this stage trains it on the conformers it generates
itself, rewarding the ones that are valid molecules first and low in energy second. One step:

  1. molecules: `molecules_per_step` molecules from a pool of the training split, stratified over chemistry groups
     (`build_pool`: every POOL_TAGS group represented); `priority_fraction` of them drawn in proportion to their learned
     priority (`PriorityPool`), the rest in proportion to GROUP_WEIGHTS (3x macrocycles and >= 3 H-bond donors, 2x one
     aromatic ring and halogens: the groups whose DFT minima hidra1.0 misses most in study B); or (`--pool_mode
     enriched`, `build_enriched_pool`) every training molecule of those groups, also from `--pool_files` (conformer
     data sets, `write_pool_file`), plus a background, drawn at ENRICHED_SHARES;
  2. rollouts: `samples` conformers per molecule from the current model, without gradients (KV cache, phi sampled at
     temperature 1, r and theta at their point estimate: the sampling of `inference.py --start`);
  3. scores (`score_molecule`, CPU process pool): a sample is valid if it passes every check, each with a severity in
     [0, 1]: topology and stereo of the string (structure_checks), ring closure <= REFINE_TAU (evaluate.closure_deviation)
     and the extended checks (structure_checks.geometry_measures within `GeometryLimits`: bond and angle bounds, van der
     Waals contacts incl. hydrogens, planarity, ring threading); energy of valid samples (`energy`): "gfn2" = GFN2-xTB
     single point (tblite) of the raw sample, "gfn2_mmff" = GFN2-xTB single point at the sample's MMFF minimum (plain
     single points for the whole molecule if MMFF fails for any of its valid samples);
  4. reward (`group_rewards`), lexicographic: invalid -> -(largest + mean severity) / 2 in [-1, 0) (`reward_tier_gap` > 0,
     Study ST: ranked by the first REWARD_TIERS tier failed, structure < overlap < ring closure); valid, by default ->
     1 + 0.5 x (1 - energy rank / (n_valid - 1)) in [1, 1.5], with `reward_tau_kcal` > 0 -> 1 + 0.5 x exp(-(E - E_min) /
     tau) (energies within a few tau get nearly equal rewards; `reward_reference best_found`: E_min also covers the lowest
     energy of the same kind found for the molecule on earlier visits, so a group that misses a known lower basin gets
     little energy reward); with `focus_rmsd_weight` > 0 (Study RF4), valid samples of focus molecules add
     weight x exp(-RMSD to the focus row's geometry / focus_rmsd_scale) (`reference_bonus`, symmetric heavy-atom RMSD;
     valid samples stay >= 1 > every invalid one; weight 0.5 = the energy reward's range); advantage = (reward - group mean) / max(group std + eps,
     `advantage_std_floor`), so a molecule whose samples all score alike gives no gradient;
  5. loss (`policy_terms`) = policy gradient on the sampled phi bins (token-level mean over the batch's sampled
     dihedrals) + kl_beta x exact KL(model || initial model) of the phi bins on the rollouts + anchor_weight x the
     supervised loss (losses.zmatrix_loss, prefix noise as the initial run) on a batch of DFT training geometries.
     One update per rollout batch (on-policy, no ratio clipping). Dropout is off throughout (rollouts and gradients
     must see the same policy).

A job ends at its time budget (`max_hours`) or `max_steps` and saves last_checkpoint.pt (resumable; the next job continues
it with the same random draws: rollouts, pool and anchor draws, randomized SMILES and prefix noise come from generators
stored in the checkpoint); warmup, then cosine
decay of the learning rate over `steps`; at every evaluation on fixed held-out molecules the best state by
`eval_objective` is saved as best_model.pt (no stop rules: PENDING 17b, user 2026-11-12).

Condition tokens (2026-11-22, round 32): a conditioned model (ModelConfig.condition_media / condition_sources; or an
unconditioned one given the names of `condition_like`, conditioning zero-initialised so step 0 is the initial model) gets
every molecule's own source and default medium (dataset.condition_id_maps) in rollouts, the KL reference and the anchor.
`--focus_files` (e.g. the DFT relabels, own source token) append preprocessed rows that are favoured: `focus_share` of
every step's molecules (a count) and of the anchor rows (in expectation; `focus_anchor_share` sets the anchor share
separately, 0 = rollouts only, which an unconditioned model may use: the focus rows then get the model's one
distribution) are theirs. `eval_objective` (best_model.pt)
scores the mol3d-token held-out molecules only: read a focus run's relabel token from its snapshots.

Priority of a molecule = moving average of its reward std (`PriorityPool.update`): partly solved molecules and broken
ones with graded severities rank high. With the default rank reward every molecule with two or more distinct valid
energies keeps a reward std of ~0.154 (16 samples), so priority separates molecules with failing samples from the rest;
with `reward_tau_kcal`, molecules whose valid samples share one energy basin (the model has learned them) drop.
Round 30 (EXPERIMENTS E36): the raw single point mostly ranks strain within one basin (Spearman vs the GFN2-relaxed
energy 0.38-0.44; MMFF minimum + single point 0.74-0.82), hence "gfn2_mmff" and `reward_tau_kcal`.

Energies come from the GFN2-xTB of tblite, which only study B's venv has (benchmark_dft/setup.sh): `rl.sh` runs there.
The decoder never imports benchmark_dft, so the single point is called here directly (`gfn2_energy`).

Subcommands:
    calibrate   GeometryLimits from DFT reference geometries of the training split (JSON)
    pool_file   one lowest-energy conformer per training molecule of converted conformer files (h5, for --pool_files)
    pool        build <output_dir>/pool.npz only (login node; train reuses it if its inputs match)
    train       the RL fine-tune
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from cached_generation import cached_generate
from dataset import CollateWithPad, InternalCoordsDataset, RaggedInternalCoords, collate_batch, condition_id_maps, splits_for_config
from distributions import bin_index
from evaluate import (
    CHEMISTRY_TAGS,
    REFINE_TAU,
    ROTATABLE_EDGES,
    _with_conformer,
    chemistry_tags,
    closure_deviation,
    heavy_atom_frame,
    heavy_cartesian,
    stratified_selection,
    symmetric_rmsd,
)
from inference import PredictedGeometry, reference_smiles, sequence_to_item
from losses import LossConfig, zmatrix_loss
from model import ModelConfig, build_model, input_coord_mask
from molecule_graph import build_atom_sequence, parse_molecule
from structure_checks import (
    MEASURES,
    GeometryLimits,
    charge_and_multiplicity,
    geometry_measures,
    geometry_problems,
    stereo_matches,
    topology_matches,
)
from tokenizers import SequenceTokenizer
from training import (
    TrainConfig,
    build_optimizer,
    build_scheduler,
    code_version,
    load_initial_weights,
    load_model_from_checkpoint,
    move_batch,
    save_checkpoint,
    save_snapshot,
)
from zmatrix import internal_to_cartesian, kabsch_rmsd_matrix

BOHR_ANGSTROM = 0.529177210903
HARTREE_KCAL = 627.509474
CHECKS = ("topology", "stereo", "closure") + MEASURES  # severity keys of score_molecule
CLOSURE_SCALE = 1.0  # A past REFINE_TAU at which the closure severity reaches 1
# Tiered reward (Study ST, user 2026-11-25: "valid > no overlap > closed rings > lowest energy"): an invalid sample is
# ranked by the first tier it fails, so a sample that only fails ring closure outranks one that clashes, which outranks
# one with a wrong structure. Every CHECKS entry is in exactly one tier (test_tiered_rewards_order_and_cover).
REWARD_TIERS = (
    ("topology", "stereo", "bond_excess", "angle_excess", "ring_planarity", "sp2_planarity"),  # a valid structure
    ("nonbonded_ratio", "threading"),  # no overlapping atoms, no ring threading
    ("closure",),  # rings closed
)
# What a molecule's energies are (score_molecule): energies of different kinds are never compared (best_found reference)
ENERGY_KINDS = ("none", "single_point", "mmff_minimum")
REWARD_REFERENCES = ("group", "best_found")
# Pool groups: evaluate.CHEMISTRY_TAGS plus two of study B's categories (benchmark_dft/starts.molecule_categories, same
# definitions; the decoder does not import benchmark_dft).
EXTRA_TAGS = ("one aromatic ring", "H-bond donors >= 3")
POOL_TAGS = CHEMISTRY_TAGS + EXTRA_TAGS
_DONOR = Chem.MolFromSmarts("[OX2H,NX3;!H0]")
# Sampling weight of a pool molecule (largest over its groups; 1 otherwise): the four categories where hidra1.0's DFT
# minima end clearly above ETKDG+MMFF's in study B (mean kcal/mol above the lowest minimum, hidra_start vs etkdg_mmff:
# macrocycle 12.3 vs 4.2, H-bond donors >= 3 8.5 vs 2.8, one aromatic ring 2.6 vs 1.0, halogen 1.9 vs 0.4; user 2026-11-10).
GROUP_WEIGHTS = {"macrocycle": 3.0, "H-bond donors >= 3": 3.0, "one aromatic ring": 2.0, "halogen": 2.0}
# Share of the weighted draws per group in an "enriched" pool (`build_enriched_pool`: every training molecule of these
# groups from mol3d and the conformer data sets, plus a background of other molecules). E36 (2026-11-11): v2 learned
# training macrocycles (point validity 0.69 -> 0.92 after >= 10 visits) but transferred weakly to held-out ones (0.14 ->
# 0.24), so more distinct macrocycles rather than more visits; >= 3 donors gave the largest energy gain (-2.2 kcal/mol).
ENRICHED_SHARES = {"macrocycle": 0.25, "H-bond donors >= 3": 0.25, "one aromatic ring": 0.15, "halogen": 0.15}
POOL_MODES = ("stratified", "enriched")
# Held-out evaluation molecules per group per 256 (validation split, scaled to --eval_molecules), then random ones.
EVAL_QUOTAS = {"macrocycle": 64, "H-bond donors >= 3": 64, "one aromatic ring": 32, "halogen": 32}


@dataclass
class RLConfig:
    """Settings of `train` (stored in the snapshots' configs["rl"])."""

    init_checkpoint: str = ""
    steps: int = 90000  # length of the warmup + cosine schedule (then lr stays at lr x min_lr_ratio); ~2 x 23.5 h at 1.8 s
    max_steps: int = 0  # stop after this many steps (0: only the time budget, max_hours, ends a job)
    molecules_per_step: int = 16
    samples: int = 16
    temperature: float = 1.0
    lr: float = 1e-5
    warmup_steps: int = 100
    min_lr_ratio: float = 0.1  # cosine decay to lr x this at `steps`
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    kl_beta: float = 0.05
    anchor_weight: float = 1.0
    anchor_batch: int = 64
    priority_fraction: float = 0.5
    priority_decay: float = 0.5  # weight of the old value in the moving average
    priority_floor: float = 0.02
    energy: str = "gfn2"  # gfn2 | gfn2_mmff | none (module docstring, step 3)
    reward_tau_kcal: float = 0.0  # 0: rank reward of the valid samples; > 0: 1 + 0.5 x exp(-(E - E_min) / tau)
    advantage_std_floor: float = 0.0  # advantage denominator at least this (single-basin groups then give ~0 gradient)
    # "group": the energy-gap reward is relative to the group's lowest energy; "best_found": to the lowest energy of the
    # same kind found for the molecule on any visit so far (PriorityPool.best_energy; needs reward_tau_kcal > 0)
    reward_reference: str = "group"
    policy_chunk: int = 64  # rollouts per gradient pass (memory)
    bf16: bool = True
    seed: int = 42
    eval_every: int = 1000
    save_every: int = 5000
    log_every: int = 50
    max_hours: float = 0.0
    # a conditioned checkpoint whose condition names an unconditioned init_checkpoint gets (zero-initialised conditioning)
    condition_like: str = ""
    focus_share: float = 0.0  # share of the anchor rows and of the pool's base weight taken by the --focus_files rows
    # share of the anchor rows from the focus files (-1: focus_share; 0: focus rows in the rollouts only, Study RF4)
    focus_anchor_share: float = -1.0
    # Study RF4: valid samples of focus molecules get + focus_rmsd_weight x exp(-RMSD / focus_rmsd_scale), RMSD = symmetric
    # heavy-atom RMSD (A) to the focus row's geometry (`reference_bonus`); 0: off
    focus_rmsd_weight: float = 0.0
    focus_rmsd_scale: float = 1.0
    # Study ST: > 0 ranks invalid samples by REWARD_TIERS with this gap between tiers (`tiered_invalid_rewards`, at most
    # 1/3 so invalid rewards stay in [-1, 0)); 0: the flat severity reward of `group_rewards`
    reward_tier_gap: float = 0.0

    def anchor_focus_share(self) -> float:
        """Share of the anchor rows drawn from the focus files."""
        return self.focus_share if self.focus_anchor_share < 0 else self.focus_anchor_share


# ------------------------------------------------------------------------------------------------------- energies


def gfn2_energy(atomic_numbers: Sequence[int], xyz: np.ndarray, charge: int, multiplicity: int) -> float:
    """GFN2-xTB single-point energy (Hartree) through tblite; inf if the SCF fails or tblite is missing a parameter.

    Raises:
        ImportError: tblite is not installed (run from study B's venv, rl.sh).
    """
    from tblite.interface import Calculator  # noqa: PLC0415 - only in study B's venv

    calculator = Calculator("GFN2-xTB", np.asarray(atomic_numbers, dtype=np.int64),
                            np.asarray(xyz, dtype=np.float64) / BOHR_ANGSTROM, charge=float(charge), uhf=multiplicity - 1)
    calculator.set("verbosity", 0)
    try:
        return float(calculator.singlepoint().get("energy"))
    except Exception:  # noqa: BLE001 - tblite raises its own runtime error types; an unconverged SCF ranks last
        return float("inf")


# ------------------------------------------------------------------------------------------------------ scoring


@dataclass
class ScoreJob:
    """One molecule's rollouts to score (picklable)."""

    string: str
    mode: str
    atom_order: str
    samples: np.ndarray  # (K, n, 3) [r, theta, phi] in sequence order
    reference: Optional[np.ndarray]  # (n_heavy, 3) DFT Z-matrix of the heavy block (radius of gyration), or None
    limits: dict
    energy: str
    reference_rmsd: bool = False  # symmetric heavy-atom RMSD of the valid samples to `reference` (focus rows, Study RF4)


def radius_of_gyration(xyz: np.ndarray) -> float:
    return float(np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=1).mean()))


def score_molecule(job: ScoreJob) -> Dict[str, np.ndarray]:
    """Validity, severities, energy and watch quantities of one molecule's samples.

    Returns:
        {"valid": (K,) bool, "severity": (K, len(CHECKS)) in [0, 1], "energy": (K,) Hartree (inf: invalid, failed or
        energy "none"), "energy_kind": () ENERGY_KINDS index of the energies (0 none, 1 raw single point, 2 at the MMFF
        minimum), "rg_ratio": (K,) heavy-atom radius of gyration / the DFT reference's (NaN without one),
        "diversity": () mean pairwise heavy-atom Kabsch RMSD of the valid samples (NaN with fewer than two),
        "reference_rmsd": (K,) symmetric heavy-atom RMSD (A) of the valid samples to the reference (NaN elsewhere, or
        without `job.reference_rmsd`)}.
    """
    limits = GeometryLimits.from_dict(job.limits)
    parsed = parse_molecule(job.string, job.mode)
    sequence = build_atom_sequence(parsed, order=job.atom_order)
    frame = heavy_atom_frame(job.string, job.mode, job.atom_order)
    smiles = reference_smiles(parsed)
    n_samples = len(job.samples)
    severity = np.ones((n_samples, len(CHECKS)), dtype=np.float64)
    energy = np.full(n_samples, np.inf)
    heavy = np.full((n_samples, frame.n_heavy, 3), np.nan)
    charge = multiplicity = numbers = None
    to_score: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}  # valid sample -> (raw, MMFF minimum or None)
    for k, internal in enumerate(np.asarray(job.samples, dtype=np.float64)):
        cartesian = internal_to_cartesian(internal, sequence.references)
        if not np.isfinite(cartesian).all():
            continue
        mol = PredictedGeometry(job.string, parsed, sequence, internal, cartesian).to_rdkit_mol()
        heavy[k] = heavy_cartesian(frame, internal)
        closure = closure_deviation(frame, heavy[k])
        problems = geometry_problems(geometry_measures(mol, cartesian), limits)
        severity[k] = [
            0.0 if topology_matches(mol, cartesian) else 1.0,
            0.0 if stereo_matches(mol, smiles, cartesian) else 1.0,
            1.0 if not np.isfinite(closure) else min(1.0, max(0.0, closure - REFINE_TAU) / CLOSURE_SCALE),
        ] + [problems[name] for name in MEASURES]
        if job.energy in ("gfn2", "gfn2_mmff") and not severity[k].any():
            if charge is None:
                charge, multiplicity, numbers = *charge_and_multiplicity(mol), [a.GetAtomicNum() for a in mol.GetAtoms()]
            to_score[k] = (cartesian, mmff_minimum(mol) if job.energy == "gfn2_mmff" else None)
    # one kind of energy per molecule: the MMFF minima only if every valid sample has one (else all raw single points)
    use_mmff = bool(to_score) and all(minimum is not None for _, minimum in to_score.values())
    for k, (cartesian, minimum) in to_score.items():
        energy[k] = gfn2_energy(numbers, minimum if use_mmff else cartesian, charge, multiplicity)
    valid = ~severity.any(axis=1)
    rg_ratio = np.full(n_samples, np.nan)
    reference_rg = 0.0 if job.reference is None else radius_of_gyration(heavy_cartesian(frame, np.asarray(job.reference, dtype=np.float64)))
    if reference_rg > 0:  # 0 for one heavy atom (Cl, C, O, ...): no ratio (23602485 died on it at step ~911)
        finite = np.isfinite(heavy).all(axis=(1, 2))
        rg_ratio[finite] = [radius_of_gyration(x) / reference_rg for x in heavy[finite]]
    diversity = float("nan")
    if valid.sum() >= 2 and frame.n_heavy > 2:
        rmsd = kabsch_rmsd_matrix(heavy[valid], heavy[valid])
        diversity = float(rmsd[np.triu_indices(len(rmsd), k=1)].mean())
    reference_rmsd = np.full(n_samples, np.nan)
    if job.reference_rmsd and job.reference is not None and valid.any():
        reference_mol = _with_conformer(frame.mol, heavy_cartesian(frame, np.asarray(job.reference, dtype=np.float64)))
        reference_rmsd[valid] = [symmetric_rmsd(frame, heavy[k], reference_mol) for k in np.flatnonzero(valid)]
    kind = ENERGY_KINDS.index("none") if not to_score else ENERGY_KINDS.index("mmff_minimum" if use_mmff else "single_point")
    return {"valid": valid, "severity": severity, "energy": energy, "energy_kind": np.array(kind), "rg_ratio": rg_ratio,
            "diversity": np.array(diversity), "reference_rmsd": reference_rmsd}


def mmff_minimum(mol: Chem.Mol, max_iterations: int = 2000) -> Optional[np.ndarray]:
    """(n, 3) coordinates of the MMFF94 minimum reached from `mol`'s conformer, or None without MMFF parameters / on failure."""
    from rdkit.Chem import AllChem  # noqa: PLC0415

    try:
        copy_ = Chem.Mol(mol)
        properties = AllChem.MMFFGetMoleculeProperties(copy_)
        if properties is None:
            return None
        force_field = AllChem.MMFFGetMoleculeForceField(copy_, properties)
        if force_field is None:
            return None
        force_field.Minimize(maxIts=max_iterations)
        xyz = np.asarray(copy_.GetConformer().GetPositions(), dtype=np.float64)
        return xyz if np.isfinite(xyz).all() else None
    except Exception:  # noqa: BLE001 - RDKit raises for unsanitizable or unparameterised molecules; the caller falls back
        return None


def tiered_invalid_rewards(severity: np.ndarray, gap: float) -> np.ndarray:
    """Rewards (K,) of samples ranked by the first REWARD_TIERS tier they fail (Study ST).

    A sample failing first in tier t (0-based, T tiers) gets -gap x (T - t) + 0.5 x gap x (1 - s), s = (largest + mean
    severity of that tier's checks) / 2 in (0, 1]: tier t's rewards lie in [-gap x (T - t), -gap x (T - t - 0.5)), so
    every sample of a later tier outranks every sample of an earlier one, and a milder failure ranks higher within a tier.

    Args:
        severity: (K, len(CHECKS)) in [0, 1] (`score_molecule`); gap: in (0, 1 / T].
    Returns:
        (K,) rewards in [-gap x T, 0) for samples with a failed check; 0 for samples that pass every check (the caller
        overwrites them with the valid rewards).
    Raises:
        ValueError: gap outside (0, 1 / T] or severity without one column per CHECKS entry.
    """
    severity = np.asarray(severity, dtype=np.float64)
    n_tiers = len(REWARD_TIERS)
    if not 0 < gap <= 1.0 / n_tiers + 1e-12:
        raise ValueError(f"reward tier gap must be in (0, 1/{n_tiers}], got {gap}")
    if severity.ndim != 2 or severity.shape[1] != len(CHECKS):
        raise ValueError(f"severity must be (K, {len(CHECKS)}), got {severity.shape}")
    rewards = np.zeros(len(severity))
    pending = np.ones(len(severity), dtype=bool)
    for t, names in enumerate(REWARD_TIERS):
        tier = severity[:, [CHECKS.index(name) for name in names]]
        failed = pending & tier.any(axis=1)
        level = (tier.max(axis=1) + tier.mean(axis=1)) / 2.0
        rewards[failed] = -gap * (n_tiers - t) + 0.5 * gap * (1.0 - level[failed])
        pending &= ~failed
    return rewards


def group_rewards(valid: np.ndarray, severity: np.ndarray, energy: np.ndarray, tau_kcal: float = 0.0,
                  reference: float = math.inf, tier_gap: float = 0.0) -> np.ndarray:
    """Lexicographic rewards (K,) of one molecule's samples (module docstring, step 4).

    Args:
        valid: (K,) bool; severity: (K, C) in [0, 1]; energy: (K,) Hartree, inf where unknown.
        tau_kcal: 0 for the rank reward; > 0 for the energy-gap reward with this scale (kcal/mol).
        reference: energy-gap reward only: a lower energy known for the molecule (Hartree; inf: none), so E_min is the
            lower of it and the group's lowest energy.
        tier_gap: > 0: invalid samples ranked by REWARD_TIERS (`tiered_invalid_rewards`); 0: the flat severity reward.
    Returns:
        invalid samples -(max + mean severity) / 2 in [-1, 0) (tier_gap > 0: `tiered_invalid_rewards`); valid samples with a finite energy: tau 0 -> 1 + 0.5 x
        (1 - rank / (n - 1)) (lowest energy 1.5; one such sample 1.5), tau > 0 -> 1 + 0.5 x exp(-(E - E_min) / tau);
        valid without energy 1.0.
    """
    if tier_gap > 0:
        rewards = tiered_invalid_rewards(severity, tier_gap)
    else:
        rewards = -(severity.max(axis=1) + severity.mean(axis=1)) / 2.0
    ranked = np.flatnonzero(valid & np.isfinite(energy))
    rewards[valid] = 1.0
    if tau_kcal > 0 and len(ranked):
        gap = (energy[ranked] - min(energy[ranked].min(), reference)) * HARTREE_KCAL
        rewards[ranked] = 1.0 + 0.5 * np.exp(-gap / tau_kcal)
    elif len(ranked) == 1:
        rewards[ranked] = 1.5
    elif len(ranked) > 1:
        rank = np.empty(len(ranked))
        rank[np.argsort(energy[ranked], kind="stable")] = np.arange(len(ranked))
        rewards[ranked] = 1.0 + 0.5 * (1.0 - rank / (len(ranked) - 1))
    return rewards


def reference_bonus(valid: np.ndarray, reference_rmsd: np.ndarray, weight: float, scale: float) -> np.ndarray:
    """Additive reward (K,) pulling one focus molecule's samples toward its reference geometry (Study RF4).

    Valid samples get weight x exp(-RMSD / scale) >= 0, so a valid sample still outranks every invalid one (lexicographic
    order of `group_rewards` kept); invalid samples and NaN RMSDs (RDKit failure) get 0.

    Args:
        valid: (K,) bool; reference_rmsd: (K,) A (`score_molecule`); weight >= 0; scale > 0 (A).
    """
    rmsd = np.asarray(reference_rmsd, dtype=np.float64)
    usable = np.asarray(valid, dtype=bool) & np.isfinite(rmsd)
    bonus = np.zeros(len(rmsd))
    bonus[usable] = weight * np.exp(-rmsd[usable] / scale)
    return bonus


def group_advantages(rewards: np.ndarray, eps: float = 1e-4, std_floor: float = 0.0) -> np.ndarray:
    """(reward - mean) / max(std + eps, std_floor) within one group; zeros if all rewards are equal."""
    std = float(rewards.std())
    if std < 1e-8:
        return np.zeros_like(rewards)
    return (rewards - rewards.mean()) / max(std + eps, std_floor)


# ------------------------------------------------------------------------------------------------- priorities


def add_focus_rows(pool: Dict[str, np.ndarray], data: RaggedInternalCoords, tokenizer: SequenceTokenizer,
                   focus_rows: np.ndarray, share: float, max_atoms: int, max_tokens: int, workers: int,
                   seed: int) -> Dict[str, np.ndarray]:
    """Append the focus rows (`--focus_files`) to a pool with equal weights summing to `share` of the new total.

    Args:
        pool: `build_pool` / `build_enriched_pool` output.
        focus_rows: data rows of the focus files (every one within the model's limits is added).
        share: in (0, 1).
    Returns:
        the pool with the focus rows appended (same keys).
    Raises:
        ValueError: share outside (0, 1), or no focus row within the model's limits.
    """
    if not 0 < share < 1:
        raise ValueError(f"focus_share must be in (0, 1), got {share}")
    rows, tags, _ = tagged_candidates(data, tokenizer, np.asarray(focus_rows, dtype=np.int64), len(focus_rows), max_atoms,
                                      max_tokens, workers, seed)
    if not len(rows):
        raise ValueError("no focus row fits the model's limits")
    order = np.argsort(rows)
    weights = np.full(len(rows), float(pool["weights"].sum()) * share / (1 - share) / len(rows))
    return {"rows": np.concatenate([pool["rows"], rows[order]]), "weights": np.concatenate([pool["weights"], weights]),
            "tags": np.concatenate([pool["tags"], tags[order]]), "tag_names": pool["tag_names"]}


class PriorityPool:
    """Molecule pool with base weights and learned priorities.

    Each step draws `priority_fraction` of its molecules in proportion to their priority (moving average of the reward std
    of the molecule's sample groups) among the molecules already visited, the rest in proportion to the base weights
    (GROUP_WEIGHTS, ENRICHED_SHARES, focus_share) among the other molecules.

    Args:
        rows: (P,) data rows of the pool.
        weights: (P,) base sampling weights (default 1).
        decay: weight of the old value in the moving average; floor: lowest priority (every molecule stays reachable).
    Raises:
        ValueError: weights and rows of different lengths.
    """

    def __init__(self, rows: np.ndarray, weights: Optional[np.ndarray] = None, decay: float = 0.5, floor: float = 0.02):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.weights = np.ones(len(self.rows)) if weights is None else np.asarray(weights, dtype=np.float64)
        if len(self.weights) != len(self.rows):
            raise ValueError(f"{len(self.weights)} weights for {len(self.rows)} pool rows")
        self.priority = np.ones(len(self.rows))
        self.visits = np.zeros(len(self.rows), dtype=np.int64)
        self.scored = np.zeros(len(self.rows), dtype=bool)
        self.decay, self.floor = decay, floor
        self.best_energy = np.full(len(self.rows), np.inf)  # lowest valid-sample energy found (Hartree), of best_kind
        self.best_kind = np.zeros(len(self.rows), dtype=np.int8)  # ENERGY_KINDS index (0: nothing recorded)

    def sample(self, n: int, priority_fraction: float, rng: np.random.Generator,
               among: Optional[np.ndarray] = None) -> np.ndarray:
        """n distinct pool positions (module docstring); fewer scored molecules than asked: the rest by weight.

        Args:
            among: (P,) bool, draw only from these positions (default: all).
        """
        allowed = np.ones(len(self.rows), dtype=bool) if among is None else np.asarray(among, dtype=bool)
        n = min(n, int(allowed.sum()))
        scored = np.flatnonzero(self.scored & allowed)
        n_priority = min(int(round(n * priority_fraction)), len(scored))
        chosen = rng.choice(scored, size=n_priority, replace=False, p=self.priority[scored] / self.priority[scored].sum()) \
            if n_priority else np.zeros(0, dtype=np.int64)
        free = allowed.copy()
        free[chosen] = False
        others = np.flatnonzero(free)
        rest = rng.choice(others, size=n - n_priority, replace=False, p=self.weights[others] / self.weights[others].sum())
        return np.concatenate([chosen, rest]).astype(np.int64)

    def update(self, positions: np.ndarray, reward_std: np.ndarray) -> None:
        new = np.maximum(np.asarray(reward_std, dtype=np.float64), self.floor)
        old = self.priority[positions]
        self.priority[positions] = np.where(self.scored[positions], self.decay * old + (1 - self.decay) * new, new)
        self.scored[positions] = True
        self.visits[positions] += 1

    def reference(self, position: int, kind: int) -> float:
        """Lowest energy found for the molecule at `position` if it is of `kind` (ENERGY_KINDS index), else inf."""
        return float(self.best_energy[position]) if kind and self.best_kind[position] == kind else math.inf

    def record_energy(self, position: int, kind: int, lowest: float) -> None:
        """Keep the lower of the stored and the new lowest energy; a new kind replaces the stored one (not comparable)."""
        if not kind or not np.isfinite(lowest):
            return
        if self.best_kind[position] != kind:
            self.best_energy[position], self.best_kind[position] = lowest, kind
        else:
            self.best_energy[position] = min(self.best_energy[position], lowest)

    def state_dict(self) -> dict:
        return {"rows": self.rows, "weights": self.weights, "priority": self.priority, "visits": self.visits, "scored": self.scored,
                "best_energy": self.best_energy, "best_kind": self.best_kind}

    def load_state_dict(self, state: dict) -> None:
        if not np.array_equal(np.asarray(state["rows"]), self.rows):
            raise ValueError("saved pool rows differ from this pool")
        self.priority, self.visits = np.asarray(state["priority"], dtype=np.float64), np.asarray(state["visits"], dtype=np.int64)
        self.scored = np.asarray(state["scored"], dtype=bool)
        if "best_energy" in state:  # checkpoints before 2026-11-12 have no energy memory
            self.best_energy = np.asarray(state["best_energy"], dtype=np.float64)
            self.best_kind = np.asarray(state["best_kind"], dtype=np.int8)


# ------------------------------------------------------------------------------------------------ policy terms


def policy_terms(model, ref_model, batch: Dict[str, torch.Tensor], samples: torch.Tensor, advantages: torch.Tensor,
                 bf16: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summed policy-gradient and KL terms of a batch of rollouts (normalise by the token count outside).

    The model reads every rollout as its teacher-forcing prefix, so row i holds the phi distribution the sample's i-th
    dihedral was drawn from.

    Args:
        model: the trained policy (binned phi head), in eval mode; ref_model: the frozen initial model or None.
        batch: collated rollout items; samples: (B, N, 3) the rollouts; advantages: (B,).
    Returns:
        (sum of -advantage x log p(sampled phi bin), sum of KL(model || ref) over the phi bins (0 without ref_model),
        number of sampled dihedrals), each a scalar tensor; only rows with a defined phi count.
    """
    batch = dict(batch, internal_coords=samples)
    with torch.autocast(device_type=samples.device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(batch)["phi_bin_logits"].float()
    log_p = torch.log_softmax(logits, dim=-1)
    sampled = input_coord_mask(batch["reference_mask"])[..., 2] & batch["atom_mask"]
    index = bin_index(torch.deg2rad(samples[..., 2].float()), logits.shape[-1])
    chosen = log_p.gather(-1, index[..., None])[..., 0]
    weight = sampled.to(log_p.dtype)
    pg = -(advantages[:, None] * chosen * weight).sum()
    kl = torch.zeros((), device=samples.device)
    if ref_model is not None:
        with torch.no_grad(), torch.autocast(device_type=samples.device.type, dtype=torch.bfloat16, enabled=bf16):
            ref_log_p = torch.log_softmax(ref_model(batch)["phi_bin_logits"].float(), dim=-1)
        kl = ((log_p.exp() * (log_p - ref_log_p)).sum(-1) * weight).sum()
    return pg, kl, weight.sum()


# ------------------------------------------------------------------------------------------------------- data


def rollout_items(strings: Sequence[str], tokenizer: SequenceTokenizer, atom_order: str) -> List[dict]:
    """Inference-style items (graph only, `inference.sequence_to_item`) of the strings."""
    items = []
    for string in strings:
        sequence = build_atom_sequence(parse_molecule(string, tokenizer.mode), order=atom_order)
        items.append(sequence_to_item(sequence, np.asarray(tokenizer.encode(string), dtype=np.int64), False))
    return items


@torch.no_grad()
def rollouts(model, items: List[dict], pad_id: int, n_samples: int, temperature: float, generator: torch.Generator,
             device: torch.device, bf16: bool) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """n_samples rollouts per item (consecutive rows); returns (collated batch on device, samples (B * K, N, 3))."""
    batch = move_batch(collate_batch([item for item in items for _ in range(n_samples)], pad_id), device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        samples = cached_generate(model, batch, decoding="sample", temperature=temperature, generator=generator)
    return batch, samples.float()


def score_jobs(items: List[dict], strings: Sequence[str], samples: np.ndarray, references: Sequence[Optional[np.ndarray]],
               mode: str, atom_order: str, limits: GeometryLimits, energy: str,
               reference_rmsd: Optional[Sequence[bool]] = None) -> List[ScoreJob]:
    k = len(samples) // len(items)
    wanted = [False] * len(items) if reference_rmsd is None else [bool(x) for x in reference_rmsd]
    return [ScoreJob(string, mode, atom_order, samples[m * k:(m + 1) * k, : len(item["atomic_numbers"])], reference,
                     limits.to_dict(), energy, want)
            for m, (item, string, reference, want) in enumerate(zip(items, strings, references, wanted))]


def pool_tags(smiles: str) -> Tuple[np.ndarray, int]:
    """(POOL_TAGS bool, size x flexibility cell) of a SMILES (evaluate.chemistry_tags + EXTRA_TAGS).

    Raises:
        ValueError: unparsable SMILES.
    """
    tags, size, rotatable = chemistry_tags(smiles)
    mol = Chem.MolFromSmiles(smiles)
    rings = mol.GetRingInfo().AtomRings()
    aromatic = [r for r in rings if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    extra = [len(rings) == 1 and len(aromatic) == 1, len(mol.GetSubstructMatches(_DONOR)) >= 3]
    return np.concatenate([tags, np.array(extra, dtype=bool)]), size * (len(ROTATABLE_EDGES) + 1) + rotatable


def group_weights(tags: np.ndarray, iterations: int = 200, shares: Optional[Dict[str, float]] = None) -> np.ndarray:
    """(P,) sampling weights from (P, len(POOL_TAGS)) pool tags: each GROUP_WEIGHTS group's share of the weighted draws is
    its factor x its share of the pool (capped at 0.9), or `shares[group]` when given (e.g. ENRICHED_SHARES), as closely
    as the groups' overlaps allow (iterative proportional fitting; weights normalised to mean 1). Without such groups in
    the pool, all weights are 1."""
    weights = np.ones(len(tags))
    targets = shares if shares is not None else GROUP_WEIGHTS
    groups = [(tags[:, POOL_TAGS.index(name)], value) for name, value in targets.items()
              if tags[:, POOL_TAGS.index(name)].any() and not tags[:, POOL_TAGS.index(name)].all()]
    for _ in range(iterations):
        for members, value in groups:
            target = value if shares is not None else min(0.9, value * members.mean())
            share = weights[members].sum() / weights.sum()
            # scale members and non-members so that the members' share becomes the target, total unchanged
            weights[members] *= target / share
            weights[~members] *= (1 - target) / (1 - share)
    return weights / weights.mean()


def tagged_candidates(data: RaggedInternalCoords, tokenizer: SequenceTokenizer, rows: np.ndarray, n: int, max_atoms: int,
                      max_tokens: int, workers: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n random rows within the model's limits (atoms, tokens, vocabulary) with their (tags, cells).

    Raises:
        ValueError: data not in SMILES (the tags are SMILES-based).
    """
    if data.mode != "smiles":
        raise ValueError("pool groups are computed from SMILES data")
    rows = np.random.default_rng(seed).choice(rows, size=min(len(rows), n), replace=False)
    rows = rows[data.n_atoms[rows] <= max_atoms]
    ids = [tokenizer.encode(data.strings[int(r)]) for r in rows]
    rows = rows[[len(t) <= max_tokens and tokenizer.unk_id not in t for t in ids]]
    with multiprocessing.Pool(workers, initializer=_worker_init) as pool:
        tagged = pool.map(pool_tags, [data.strings[int(r)] for r in rows], chunksize=1024)
    return rows, np.stack([t for t, _ in tagged]), np.array([c for _, c in tagged], dtype=np.int64)


def build_pool(data: RaggedInternalCoords, tokenizer: SequenceTokenizer, rows: np.ndarray, pool_size: int, candidates: int,
               min_per_tag: int, max_atoms: int, max_tokens: int, workers: int, seed: int) -> Dict[str, np.ndarray]:
    """Training pool: a stratified sample (evaluate.stratified_selection: every POOL_TAGS group gets min_per_tag molecules
    where it has them, the rest spread over size x flexibility cells) of `candidates` random training rows.

    Returns:
        {"rows": (P,) sorted data rows, "weights": (P,) `group_weights`, "tags": (P, T) bool, "tag_names": POOL_TAGS}.
    """
    candidate_rows, tags, cells = tagged_candidates(data, tokenizer, rows, candidates, max_atoms, max_tokens, workers, seed)
    positions, _ = stratified_selection(tags, cells, min(pool_size, len(candidate_rows)), min_per_tag, seed)
    return {"rows": candidate_rows[positions], "weights": group_weights(tags[positions]), "tags": tags[positions],
            "tag_names": np.array(POOL_TAGS)}


def build_enriched_pool(data: RaggedInternalCoords, tokenizer: SequenceTokenizer, rows: np.ndarray, background: int,
                        max_atoms: int, max_tokens: int, workers: int, seed: int) -> Dict[str, np.ndarray]:
    """Training pool of every candidate molecule in an ENRICHED_SHARES group plus `background` random other molecules,
    one row per distinct string (the lowest row: mol3d before the appended pool files); draws weighted to ENRICHED_SHARES.

    Args:
        rows: candidate data rows (the training split of the data files and every row of the pool files).
        background: molecules outside the groups (all of them if fewer).
    Returns:
        as `build_pool`.
    """
    candidate_rows, tags, _ = tagged_candidates(data, tokenizer, rows, len(rows), max_atoms, max_tokens, workers, seed)
    order = np.argsort(candidate_rows, kind="stable")
    candidate_rows, tags = candidate_rows[order], tags[order]
    seen, first = set(), np.zeros(len(candidate_rows), dtype=bool)
    for k, row in enumerate(candidate_rows):
        string = data.strings[int(row)]
        first[k] = string not in seen
        seen.add(string)
    problem = tags[:, [POOL_TAGS.index(name) for name in ENRICHED_SHARES]].any(axis=1)
    others = np.flatnonzero(first & ~problem)
    chosen = np.flatnonzero(first & problem)
    picked = np.random.default_rng(seed).choice(others, size=min(background, len(others)), replace=False)
    positions = np.sort(np.concatenate([chosen, picked]))
    return {"rows": candidate_rows[positions], "weights": group_weights(tags[positions], shares=ENRICHED_SHARES),
            "tags": tags[positions], "tag_names": np.array(POOL_TAGS)}


def representative_rows(path: str) -> np.ndarray:
    """Rows of a converted conformer file (preprocessed, with metadata) to use as RL pool molecules: per molecule of the
    training split (metadata/split 0), its lowest-energy conformer (metadata/relative_energy_kcal; without it, the
    largest weight in the first medium).

    Raises:
        ValueError: the file has no metadata/split or metadata/molecule_key (not a converted conformer file).
    """
    import h5py  # noqa: PLC0415

    with h5py.File(path, "r") as h:
        if "metadata/split" not in h or "metadata/molecule_key" not in h:
            raise ValueError(f"{path}: no metadata/split or metadata/molecule_key (not a converted conformer file)")
        split = h["metadata/split"][:]
        _, molecule = np.unique(h["metadata/molecule_key"][:], return_inverse=True)
        if "metadata/relative_energy_kcal" in h:
            score = h["metadata/relative_energy_kcal"][:].astype(np.float64)
        else:
            score = -h["metadata/weights"][:, 0].astype(np.float64)
    score = np.where(np.isfinite(score), score, np.inf)
    train = np.flatnonzero(split == 0)
    order = train[np.lexsort((train, score[train], molecule[train]))]  # by molecule, then score, then row
    keep = np.ones(len(order), dtype=bool)
    keep[1:] = molecule[order][1:] != molecule[order][:-1]
    return np.sort(order[keep])


def write_pool_file(files: Sequence[str], output: str, chunk_rows: int = 200000) -> List[int]:
    """One preprocessed file of the `representative_rows` of conformer files, for `--pool_files`: the same per-row and
    per-atom fields as the inputs (string of the files' mode, n_atoms, n_heavy, ATOM_FIELDS, cartesian), no metadata
    (each row a molecule of its own), plus pool_source_file / pool_source_row and attrs pool_source_files. Strings
    already written from an earlier file are skipped.

    Args:
        files: converted conformer preprocessed files (same mode and atom order); output: the file to write.
        chunk_rows: rows read at a time (memory).
    Returns:
        molecules written per file, in file order.
    Raises:
        ValueError: mixed modes or atom orders.
    """
    import h5py  # noqa: PLC0415
    from dataset import ATOM_FIELDS  # noqa: PLC0415

    atom_fields = ATOM_FIELDS + ("cartesian",)
    out: Dict[str, list] = {name: [] for name in ("strings", "n_atoms", "n_heavy", "source_file", "source_row") + atom_fields}
    mode = atom_order = None
    seen: set = set()
    written: List[int] = []
    for file_index, path in enumerate(files):
        rows = representative_rows(path)
        with h5py.File(path, "r") as h:
            file_mode, file_order = str(h.attrs["mode"]), str(h.attrs.get("atom_order", "string"))
            if (mode, atom_order) not in ((None, None), (file_mode, file_order)):
                raise ValueError(f"{path}: mode / atom order {file_mode} / {file_order} differ from {mode} / {atom_order}")
            mode, atom_order = file_mode, file_order
            n_atoms = h["n_atoms"][:].astype(np.int64)
            offsets = np.concatenate([[0], np.cumsum(n_atoms)])
            count = 0
            for begin in range(0, len(n_atoms), chunk_rows):
                end = min(begin + chunk_rows, len(n_atoms))
                selected = rows[(rows >= begin) & (rows < end)]
                strings = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in h[mode][begin:end]]
                selected = [int(r) for r in selected if strings[r - begin] not in seen]
                if not selected:
                    continue
                seen.update(strings[r - begin] for r in selected)
                atom_index = np.concatenate([np.arange(offsets[r], offsets[r + 1]) for r in selected]) - offsets[begin]
                for name in atom_fields:
                    out[name].append(h[name][offsets[begin]:offsets[end]][atom_index])
                out["strings"].extend(strings[r - begin] for r in selected)
                out["n_atoms"].append(n_atoms[selected])
                out["n_heavy"].append(h["n_heavy"][begin:end][np.array(selected) - begin])
                out["source_file"].append(np.full(len(selected), file_index, dtype=np.int16))
                out["source_row"].append(np.array(selected, dtype=np.int64))
                count += len(selected)
        written.append(count)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with h5py.File(output, "w") as h:
        h.attrs["mode"], h.attrs["atom_order"] = mode, atom_order
        h.attrs["pool_source_files"] = json.dumps([os.path.abspath(f) for f in files])
        h.create_dataset(mode, data=np.array(out["strings"], dtype=object), dtype=h5py.string_dtype())
        for name in ("n_atoms", "n_heavy"):
            h.create_dataset(name, data=np.concatenate(out[name]))
        h.create_dataset("pool_source_file", data=np.concatenate(out["source_file"]))
        h.create_dataset("pool_source_row", data=np.concatenate(out["source_row"]))
        for name in atom_fields:
            h.create_dataset(name, data=np.concatenate(out[name]))
    return written


def evaluation_rows(data: RaggedInternalCoords, tokenizer: SequenceTokenizer, rows: np.ndarray, n: int, max_atoms: int,
                    max_tokens: int, workers: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Held-out molecules: EVAL_QUOTAS x n / 256 per group (distinct molecules, in that order), then random ones up to n.

    Returns:
        (rows (n,), tags (n, len(POOL_TAGS))).
    """
    candidate_rows, tags, _ = tagged_candidates(data, tokenizer, rows, 50 * n, max_atoms, max_tokens, workers, seed)
    chosen: List[int] = []
    for name, quota in EVAL_QUOTAS.items():
        taken = set(chosen)
        chosen.extend([k for k in np.flatnonzero(tags[:, POOL_TAGS.index(name)]) if k not in taken][: round(quota * n / 256)])
    taken = set(chosen)
    chosen.extend([k for k in range(len(candidate_rows)) if k not in taken][: max(0, n - len(chosen))])
    return candidate_rows[chosen], tags[chosen]


def heavy_reference(data: RaggedInternalCoords, row: int) -> np.ndarray:
    return np.nan_to_num(data.molecule(int(row))["internal_coords"][: int(data.n_heavy[row])].astype(np.float64))


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------------------------------- calibrate


def calibrate(data_files: Sequence[str], n: int, split_seed: int, seed: int, workers: int, output: str) -> dict:
    """GeometryLimits from DFT reference geometries: each limit at its 99.9 % quantile with a 20 % margin (the
    van der Waals factor at the 0.1 % quantile minus 10 %), so about 1 in 1 000 references fails a check.

    References whose stored Z-matrix references differ from the string's sequence are skipped.
    """
    data = RaggedInternalCoords.load(data_files)
    cfg = {"data_files": [os.path.abspath(f) for f in data_files], "split": "scaffold", "split_seed": split_seed,
           "train_ratio": 0.9, "val_ratio": 0.05, "n_total": len(data)}
    rows = np.random.default_rng(seed).choice(splits_for_config(data, cfg)["train"], size=n, replace=False)
    jobs = [(data.strings[int(r)], data.mode, data.atom_order, data.molecule(int(r))["internal_coords"], data.molecule(int(r))["references"])
            for r in rows]
    with multiprocessing.Pool(workers, initializer=_worker_init) as pool:
        measured = [m for m in pool.map(_reference_measures, jobs, chunksize=64) if m is not None]
    values = {name: np.array([m[name] for m in measured]) for name in MEASURES}
    q = lambda name, p: float(np.nanquantile(values[name][np.isfinite(values[name])], p))  # noqa: E731
    limits = GeometryLimits(
        bond_tolerance=max(0.05, 1.2 * q("bond_excess", 0.999)),
        angle_tolerance=max(0.05, 1.2 * q("angle_excess", 0.999)),
        nonbonded_factor=min(0.9, 0.9 * q("nonbonded_ratio", 0.001)),
        ring_planarity=max(0.02, 1.2 * q("ring_planarity", 0.999)),
        sp2_planarity=max(0.02, 1.2 * q("sp2_planarity", 0.999)),
        max_threading=int(np.nanmax(values["threading"])) if q("threading", 0.999) > 0 else 0,
    )
    failing = {name: float(np.mean([geometry_problems(m, limits)[name] > 0 for m in measured])) for name in MEASURES}
    report = {"limits": limits.to_dict(), "n_references": len(measured), "n_skipped": len(jobs) - len(measured),
              "reference_fail_fraction": failing,
              "quantiles": {name: {str(p): q(name, p) for p in (0.001, 0.01, 0.5, 0.99, 0.999)} for name in MEASURES}}
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w") as f:
        json.dump(report, f, indent=1)
    return report


def _reference_measures(job: Tuple) -> Optional[dict]:
    string, mode, atom_order, internal, references = job
    parsed = parse_molecule(string, mode)
    sequence = build_atom_sequence(parsed, order=atom_order)
    if sequence.n_atoms != len(references) or not np.array_equal(sequence.references, references):
        return None
    internal = np.nan_to_num(np.asarray(internal, dtype=np.float64))
    cartesian = internal_to_cartesian(internal, sequence.references)
    return geometry_measures(PredictedGeometry(string, parsed, sequence, internal, cartesian).to_rdkit_mol(), cartesian)


# -------------------------------------------------------------------------------------------------------- train


def load_rl_model(checkpoint: str, condition_like: str, device: torch.device, seed: int = 0) -> Tuple[torch.nn.Module, dict]:
    """The initial model and its configs: the checkpoint as saved, or with `condition_like` its model given the condition
    names of that conditioned checkpoint and warm-started (training.load_initial_weights: the conditioning projections
    start at zero, so the outputs equal the checkpoint's; its embeddings are initialised from `seed`).

    Raises:
        ValueError: `condition_like` for an already conditioned checkpoint, or naming an unconditioned one.
    """
    model, configs = load_model_from_checkpoint(checkpoint, device, weights="raw")
    if not condition_like:
        return model, configs
    if model.cfg.conditioned:
        raise ValueError(f"{checkpoint} is conditioned already: condition_like is for an unconditioned model")
    like = torch.load(condition_like, map_location="cpu", weights_only=False)["configs"]["model"]
    if not like.get("condition_media"):
        raise ValueError(f"{condition_like} is not a conditioned checkpoint")
    model_cfg = ModelConfig.from_dict({**configs["model"], "condition_media": like["condition_media"],
                                       "condition_sources": like["condition_sources"]})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = build_model(model_cfg)
    load_initial_weights(model, checkpoint, weights="raw")
    model.to(device)
    return model, {**configs, "model": model_cfg.to_dict()}


class RLTrainer:
    """The RL loop (module docstring). Single process, one GPU; scoring in a CPU process pool created before CUDA."""

    def __init__(self, cfg: RLConfig, data_files: Sequence[str], output_dir: str, limits: GeometryLimits,
                 pool: Dict[str, np.ndarray], eval_rows: np.ndarray, eval_tags: np.ndarray, workers: int,
                 pool_files: Sequence[str] = (), focus_files: Sequence[str] = ()):
        """Load the model and the data, build the anchor set and the pool, start the scoring processes.

        Args:
            cfg: settings; data_files: the initial run's preprocessed files, in its order (split, anchor, evaluation).
            output_dir: run directory; limits: GeometryLimits of the checks.
            pool: `_pool` output (rows into data_files + pool_files + focus_files, base weights).
            eval_rows / eval_tags: held-out evaluation molecules (`evaluation_rows`).
            workers: scoring processes; pool_files: extra pool molecules (no anchor); focus_files: favoured rows
                (anchor and pool at `focus_share`; their own source token).
        Raises:
            ValueError: off-policy temperature, unknown energy or reward reference, a phi head that is not binned,
                focus_share outside [0, 1) or without focus files, or focus files for an unconditioned model.
        """
        self.cfg, self.output_dir, self.limits = cfg, output_dir, limits
        if cfg.temperature != 1.0:
            raise ValueError("policy_terms scores the rollouts at temperature 1: other temperatures would be off-policy")
        if cfg.energy not in ("gfn2", "gfn2_mmff", "none"):
            raise ValueError(f"unknown energy {cfg.energy!r} (gfn2 | gfn2_mmff | none)")
        if cfg.reward_reference not in REWARD_REFERENCES:
            raise ValueError(f"unknown reward_reference {cfg.reward_reference!r} ({' | '.join(REWARD_REFERENCES)})")
        if cfg.reward_reference == "best_found" and (cfg.reward_tau_kcal <= 0 or cfg.energy == "none"):
            raise ValueError("reward_reference best_found needs reward_tau_kcal > 0 and an energy")
        if not 0 <= cfg.focus_share < 1 or (cfg.focus_share > 0) != bool(focus_files):
            raise ValueError("focus_share in (0, 1) goes with --focus_files, 0 without them")
        if not (cfg.focus_anchor_share == -1 or 0 <= cfg.focus_anchor_share < 1):
            raise ValueError(f"focus_anchor_share must be -1 (= focus_share) or in [0, 1), got {cfg.focus_anchor_share}")
        if cfg.focus_rmsd_weight < 0 or cfg.focus_rmsd_scale <= 0 or (cfg.focus_rmsd_weight > 0 and not focus_files):
            raise ValueError("focus_rmsd_weight >= 0 (> 0 only with --focus_files) and focus_rmsd_scale > 0")
        if not 0 <= cfg.reward_tier_gap <= 1.0 / len(REWARD_TIERS) + 1e-12:
            raise ValueError(f"reward_tier_gap must be in [0, 1/{len(REWARD_TIERS)}], got {cfg.reward_tier_gap}")
        os.makedirs(output_dir, exist_ok=True)
        self.scorer = multiprocessing.get_context("fork").Pool(workers, initializer=_worker_init)  # before CUDA
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.configs = load_rl_model(cfg.init_checkpoint, cfg.condition_like, self.device, cfg.seed)
        if self.model.cfg.phi_head != "binned":
            raise ValueError("rl.py needs a binned phi head (the sampled bin is the action)")
        condition = (self.model.cfg.condition_media, self.model.cfg.condition_sources) if self.model.cfg.conditioned else None
        if focus_files and condition is None and cfg.anchor_focus_share() > 0:
            raise ValueError("focus rows in the anchor need a conditioned model (their rows carry their own source token): "
                             "a conditioned checkpoint or --condition_like, or --focus_anchor_share 0 (rollouts only)")
        self.model.eval()  # dropout off throughout
        self.ref_model = copy.deepcopy(self.model).requires_grad_(False) if cfg.kl_beta > 0 else None
        data_cfg = self.configs["data"]
        # pool files (`write_pool_file`) and then focus files follow the data files; the split covers the data files only
        self.data = RaggedInternalCoords.load(list(data_files) + list(pool_files) + list(focus_files),
                                              with_cartesian=data_cfg.get("randomize_smiles", 0) > 0)
        self.tokenizer = SequenceTokenizer(data_cfg["vocab_file"], data_cfg["mode"])
        self.row_medium = self.row_source = None  # model condition ids of every data row (conditioned models)
        if condition is not None:
            medium_ids, source_ids = condition_id_maps(self.data, condition)
            self.row_medium = medium_ids[self.data.row_default_medium()]
            self.row_source = source_ids[self.data.row_table()]
        split = splits_for_config(self.data, {**{k: data_cfg[k] for k in ("split", "split_seed", "train_ratio", "val_ratio")},
                                              "data_files": [os.path.abspath(f) for f in data_files],
                                              "n_total": data_rows(self.data, len(data_files))})
        first_focus = data_rows(self.data, len(data_files) + len(pool_files))
        anchor_share = cfg.anchor_focus_share()
        anchor_rows = split["train"] if anchor_share == 0 else np.concatenate([split["train"], np.arange(first_focus, len(self.data))])
        self.anchor_set = InternalCoordsDataset(self.data, self.tokenizer, anchor_rows,
                                                max_atoms=self.model.cfg.max_atoms, max_tokens=self.model.cfg.max_tokens,
                                                condition=condition, randomize_smiles=data_cfg.get("randomize_smiles", 0.0))
        # anchor draws (`_anchor_batch`): uniform over the training rows, the focus rows taking focus_share
        focus = self.anchor_set.indices >= first_focus
        if focus_files and anchor_share > 0 and not focus.any():
            raise ValueError("no focus row fits the model's limits")
        self.anchor_p = None
        if focus.any():
            self.anchor_p = np.where(focus, anchor_share / focus.sum(), (1 - anchor_share) / max((~focus).sum(), 1))
            self.anchor_p /= self.anchor_p.sum()
        self.collate = CollateWithPad(self.tokenizer.pad_id)
        self.loss_cfg = LossConfig(**self.configs["loss"])
        train = self.configs["train"]
        self.prefix_noise = (train.get("prefix_noise_r", 0.0), train.get("prefix_noise_theta_deg", 0.0), train.get("prefix_noise_phi_deg", 0.0))
        self.pool = PriorityPool(pool["rows"], pool["weights"], cfg.priority_decay, cfg.priority_floor)
        self.first_focus = first_focus
        self.pool_focus = self.pool.rows >= first_focus  # focus molecules: focus_share of every step's molecules
        self.eval_rows, self.eval_tags = np.asarray(eval_rows, dtype=np.int64), np.asarray(eval_tags, dtype=bool)
        opt_cfg = TrainConfig(lr=cfg.lr, weight_decay=cfg.weight_decay, warmup_steps=cfg.warmup_steps, min_lr_ratio=cfg.min_lr_ratio)
        self.optimizer = build_optimizer(self.model, opt_cfg)
        self.scheduler = build_scheduler(self.optimizer, opt_cfg, cfg.steps)  # warmup, then cosine to lr x min_lr_ratio
        self.guard = {"best_objective": -math.inf, "best_step": 0}
        self.rng = np.random.default_rng(cfg.seed)
        self.generator = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.step = 0
        self.eval_baseline: Optional[np.ndarray] = None  # best valid energy per eval molecule at step 0
        self.log_path = os.path.join(output_dir, "rl_log.jsonl")

    # --- one step ---

    def _rollouts_and_scores(self, rows: np.ndarray, energy: str, generator: torch.Generator):
        strings = [self.data.strings[int(r)] for r in rows]
        items = rollout_items(strings, self.tokenizer, self.model.cfg.atom_order)
        if self.row_source is not None:  # each molecule's own condition (focus rows: their source token)
            for item, row in zip(items, rows):
                item["medium"], item["source"] = int(self.row_medium[int(row)]), int(self.row_source[int(row)])
        batch, samples = rollouts(self.model, items, self.tokenizer.pad_id, self.cfg.samples, self.cfg.temperature,
                                  generator, self.device, self.cfg.bf16)
        jobs = score_jobs(items, strings, samples.cpu().numpy(), [heavy_reference(self.data, r) for r in rows],
                          self.data.mode, self.model.cfg.atom_order, self.limits, energy,
                          reference_rmsd=self._is_focus_row(rows) if self.cfg.focus_rmsd_weight > 0 else None)
        return batch, samples, self.scorer.map(score_molecule, jobs)

    def train_step(self) -> dict:
        begin = time.perf_counter()
        positions = self._draw_molecules()
        batch, samples, scores = self._rollouts_and_scores(self.pool.rows[positions], self.cfg.energy, self.generator)
        scored = time.perf_counter()
        kinds = [int(s["energy_kind"]) for s in scores]
        known = np.array([self.pool.reference(int(p), k) for p, k in zip(positions, kinds)])  # before this visit
        lowest = np.array([float(s["energy"][s["valid"]].min()) if s["valid"].any() else np.inf for s in scores])
        references = known if self.cfg.reward_reference == "best_found" else np.full(len(scores), np.inf)
        rewards = [group_rewards(s["valid"], s["severity"], s["energy"], self.cfg.reward_tau_kcal, ref, self.cfg.reward_tier_gap)
                   + reference_bonus(s["valid"], s["reference_rmsd"], self.cfg.focus_rmsd_weight, self.cfg.focus_rmsd_scale)
                   for s, ref in zip(scores, references)]
        for p, k, e in zip(positions, kinds, lowest):
            self.pool.record_energy(int(p), k, e)
        compared = np.isfinite(known) & np.isfinite(lowest)  # revisits with a lowest energy of the same kind
        advantages = torch.tensor(np.concatenate([group_advantages(r, std_floor=self.cfg.advantage_std_floor) for r in rewards]),
                                  dtype=torch.float32, device=self.device)
        self.pool.update(positions, np.array([r.std() for r in rewards]))
        self.optimizer.zero_grad(set_to_none=True)
        weight = input_coord_mask(batch["reference_mask"])[..., 2] & batch["atom_mask"]
        n_tokens = float(weight.sum())
        pg_total = kl_total = 0.0
        for start in range(0, len(samples), self.cfg.policy_chunk):
            part = slice(start, start + self.cfg.policy_chunk)
            chunk = {k: v[part] for k, v in batch.items()}
            pg, kl, _ = policy_terms(self.model, self.ref_model, chunk, samples[part], advantages[part], self.cfg.bf16)
            ((pg + self.cfg.kl_beta * kl) / max(n_tokens, 1.0)).backward()
            pg_total, kl_total = pg_total + pg.item(), kl_total + kl.item()
        # norm of the policy + KL gradient alone (no clipping at inf), to balance anchor_weight against it
        policy_grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), float("inf")))
        # the anchor rows, their randomized SMILES and the prefix noise all come from the run's generator (resumable)
        anchor_seed = int(self.rng.integers(2**31))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if self.device.type == "cuda" else []):
            torch.manual_seed(anchor_seed)
            anchor = self._anchor_batch()
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.bf16):
                out = self.model(anchor, prefix_noise=self.prefix_noise if any(self.prefix_noise) else None)
        anchor_losses = zmatrix_loss({k: v.float() for k, v in out.items()}, anchor["internal_coords"], anchor["coord_mask"], self.loss_cfg)
        (self.cfg.anchor_weight * anchor_losses["loss"]).backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip))
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        valid = np.concatenate([s["valid"] for s in scores])
        severity = np.concatenate([s["severity"] for s in scores])
        rg = np.concatenate([s["rg_ratio"][s["valid"]] for s in scores])
        energy_span = [float(np.ptp(s["energy"][np.isfinite(s["energy"])])) * HARTREE_KCAL for s in scores if np.isfinite(s["energy"]).sum() > 1]
        return {
            "step": self.step, "reward": float(np.mean(np.concatenate(rewards))), "valid": float(valid.mean()),
            "focus_molecules": float(self.pool_focus[positions].mean()),
            # Study RF4: mean symmetric heavy-atom RMSD (A) of the focus molecules' valid samples to their focus geometry
            "focus_reference_rmsd": _nanmean(np.concatenate([s["reference_rmsd"] for s in scores])),
            **{f"fail_{name}": float((severity[:, c] > 0).mean()) for c, name in enumerate(CHECKS)},
            "groups_without_signal": float(np.mean([r.std() < 1e-8 for r in rewards])),
            "energy_span_kcal": float(np.mean(energy_span)) if energy_span else float("nan"),
            # revisited molecules: share of groups, their lowest energy above the best found before (kcal/mol, >= 0 part),
            # share that found a new lowest energy
            "revisit_compared": float(compared.mean()),
            "above_best_kcal": float(np.mean(np.maximum(lowest[compared] - known[compared], 0) * HARTREE_KCAL)) if compared.any() else float("nan"),
            "new_best": float(np.mean(lowest[compared] < known[compared])) if compared.any() else float("nan"),
            "diversity": float(np.nanmean([s["diversity"] for s in scores])) if any(np.isfinite(s["diversity"]) for s in scores) else float("nan"),
            "rg_ratio_valid": float(np.mean(rg)) if len(rg) else float("nan"),
            "pg": pg_total / max(n_tokens, 1.0), "kl": kl_total / max(n_tokens, 1.0), "anchor": anchor_losses["loss"].item(),
            "grad_norm_policy": policy_grad_norm, "grad_norm": grad_norm, "lr": self.scheduler.get_last_lr()[0],
            "rollout_score_s": scored - begin, "step_s": time.perf_counter() - begin,
        }

    def _is_focus_row(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows),) bool: data rows of the --focus_files (they follow the data and pool files)."""
        return np.asarray(rows, dtype=np.int64) >= self.first_focus

    def _draw_molecules(self) -> np.ndarray:
        """The step's pool positions: with focus rows, round(molecules_per_step x focus_share) of them from the focus
        molecules and the rest from the others (each part by priority and base weight, `PriorityPool.sample`): a count,
        since the priority half of a draw ignores the base weights."""
        n, fraction = self.cfg.molecules_per_step, self.cfg.priority_fraction
        if not self.pool_focus.any():
            return self.pool.sample(n, fraction, self.rng)
        n_focus = int(round(n * self.cfg.focus_share))
        return np.concatenate([self.pool.sample(n_focus, fraction, self.rng, among=self.pool_focus),
                               self.pool.sample(n - n_focus, fraction, self.rng, among=~self.pool_focus)])

    def _anchor_batch(self) -> Dict[str, torch.Tensor]:
        """`anchor_batch` training rows drawn with replacement (focus rows at focus_share) from the run's generator, so a
        resumed run draws the same rows (`train_step` seeds the torch RNG of randomized SMILES and prefix noise)."""
        positions = self.rng.choice(len(self.anchor_set), size=self.cfg.anchor_batch, p=self.anchor_p)
        return move_batch(self.collate([self.anchor_set[int(p)] for p in positions]), self.device)

    # --- evaluation, saving ---

    def evaluate(self) -> dict:
        """Fixed held-out molecules (EVAL_QUOTAS groups + random ones), same sampling as training (seeded generator):
        validity, failures per check, diversity, compaction and the best valid GFN2 energy relative to step 0 (kcal/mol,
        mean over molecules with a valid sample at both), overall and per group; `eval_objective` = valid fraction -
        0.01 x that energy change (1 percentage point of validity weighs as 1 kcal/mol)."""
        generator = torch.Generator(device=self.device).manual_seed(12345)
        valid, severity, best, diversity, rg = [], [], [], [], []
        for start in range(0, len(self.eval_rows), self.cfg.molecules_per_step):
            _, _, scores = self._rollouts_and_scores(self.eval_rows[start:start + self.cfg.molecules_per_step], self.cfg.energy, generator)
            for s in scores:
                valid.append(s["valid"]), severity.append(s["severity"]), diversity.append(float(s["diversity"]))
                rg.extend(s["rg_ratio"][s["valid"]])
                finite = s["energy"][np.isfinite(s["energy"])]
                best.append(float(finite.min()) if len(finite) else np.nan)
        best = np.array(best)
        if self.eval_baseline is None:
            self.eval_baseline = best
        delta = (best - self.eval_baseline) * HARTREE_KCAL  # NaN where either has no valid sample
        valid_fraction = np.array([v.mean() for v in valid])
        severity_all = np.concatenate(severity)
        mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")  # noqa: E731
        record = {"step": self.step, "eval_valid": float(valid_fraction.mean()),
                  "eval_molecules_with_valid": float(np.mean([v.any() for v in valid])),
                  **{f"eval_fail_{name}": float((severity_all[:, c] > 0).mean()) for c, name in enumerate(CHECKS)},
                  "eval_diversity": mean(np.array(diversity)), "eval_rg_ratio_valid": float(np.mean(rg)) if rg else float("nan"),
                  "eval_best_energy_vs_step0_kcal": mean(delta)}
        for name in EVAL_QUOTAS:
            members = self.eval_tags[:, POOL_TAGS.index(name)]
            record[f"eval_valid[{name}]"] = float(valid_fraction[members].mean()) if members.any() else float("nan")
            record[f"eval_best_energy_vs_step0_kcal[{name}]"] = mean(delta[members]) if members.any() else float("nan")
        energy_change = record["eval_best_energy_vs_step0_kcal"]
        record["eval_objective"] = record["eval_valid"] - 0.01 * (energy_change if np.isfinite(energy_change) else 0.0)
        return record

    def keep_best(self, evaluation: dict) -> None:
        """Save the state as best_model.pt if its `eval_objective` is the best so far (step 0 too: the file exists even
        if the initial model stays best)."""
        if evaluation["eval_objective"] > self.guard["best_objective"]:
            self.guard["best_objective"], self.guard["best_step"] = evaluation["eval_objective"], self.step
            save_snapshot(os.path.join(self.output_dir, "best_model.pt"), self.model, self._state(), self._configs())

    def _configs(self) -> dict:
        return {**{k: v for k, v in self.configs.items() if k != "loaded"}, "rl": asdict(self.cfg), "rl_limits": self.limits.to_dict(),
                "rl_code": code_version()}

    def _state(self) -> dict:
        return {"epoch": -1, "rl_step": self.step, "pool": self.pool.state_dict(), "eval_baseline": self.eval_baseline,
                "guard": self.guard, "rng": self.rng.bit_generator.state, "generator": self.generator.get_state()}

    def save(self) -> None:
        save_checkpoint(os.path.join(self.output_dir, "last_checkpoint.pt"), self.model, self.optimizer, self.scheduler,
                        self._state(), self._configs())

    def resume(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["state"]
        self.step, self.eval_baseline = int(state["rl_step"]), state["eval_baseline"]
        self.pool.load_state_dict(state["pool"])
        self.guard = state["guard"]
        self.rng.bit_generator.state = state["rng"]
        self.generator.set_state(state["generator"])

    def _write(self, record: dict) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def fit(self) -> None:
        begin = time.time()
        if self.cfg.max_steps <= 0 and self.cfg.max_hours <= 0:
            raise ValueError("set max_hours or max_steps: nothing else ends the run")
        if self.step == 0:
            evaluation = self.evaluate()
            self._write(evaluation)
            self.keep_best(evaluation)
        while self.cfg.max_steps <= 0 or self.step < self.cfg.max_steps:
            record = self.train_step()
            self._write(record)
            if self.step % self.cfg.log_every == 0:
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
            if self.step % self.cfg.eval_every == 0:
                evaluation = self.evaluate()
                self.keep_best(evaluation)
                self._write(evaluation)
                print(json.dumps(evaluation), flush=True)
            if self.step % self.cfg.save_every == 0:
                save_snapshot(os.path.join(self.output_dir, f"snapshot_step{self.step}.pt"), self.model, self._state(), self._configs())
                self.save()
            if self.cfg.max_hours > 0 and time.time() - begin > self.cfg.max_hours * 3600:
                print(f"time budget reached at step {self.step}", flush=True)
                break
        self.save()
        self.scorer.close()


# --------------------------------------------------------------------------------------------------------- CLI


def _nanmean(values: np.ndarray) -> float:
    """Mean of the finite values; NaN (no warning) if there is none."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if len(finite) else float("nan")


def data_rows(data: RaggedInternalCoords, n_data_files: int) -> int:
    """Rows of the first n_data_files loaded files (the data files before any `--pool_files`)."""
    return int(sum(table.n_rows for table in data.tables[:n_data_files]))


def _split_rows(data_files: Sequence[str], data: RaggedInternalCoords, data_cfg: dict, subset: str) -> np.ndarray:
    """Positions of a split subset of the data files (pool files appended after them are in no split)."""
    cfg = {**{k: data_cfg[k] for k in ("split", "split_seed", "train_ratio", "val_ratio")},
           "data_files": [os.path.abspath(f) for f in data_files], "n_total": data_rows(data, len(data_files))}
    return splits_for_config(data, cfg)[subset]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibrate", help="GeometryLimits from DFT reference geometries")
    c.add_argument("--data_files", nargs="+", required=True)
    c.add_argument("--n", type=int, default=10000)
    c.add_argument("--split_seed", type=int, default=42)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--output", required=True)
    f = sub.add_parser("pool_file", help="representative conformers of converted conformer files, for --pool_files")
    f.add_argument("--files", nargs="+", required=True, help="preprocessed conformer files (e.g. ic/external/*_smiles_*.h5)")
    f.add_argument("--output", required=True)
    for name in ("pool", "train"):
        s = sub.add_parser(name)
        s.add_argument("--checkpoint", required=True, help="initial model (e.g. results/hidra1_0/best_model.pt)")
        s.add_argument("--data_files", nargs="+", required=True, help="the initial run's preprocessed files, in its order")
        s.add_argument("--limits", required=True, help="calibrate output (JSON)")
        s.add_argument("--output_dir", required=True)
        s.add_argument("--pool_size", type=int, default=500000)
        s.add_argument("--candidates", type=int, default=1500000, help="random training rows the stratified pool is drawn from")
        s.add_argument("--min_per_tag", type=int, default=5000, help="molecules per POOL_TAGS group in the pool (where available)")
        s.add_argument("--pool_files", nargs="*", default=[], help="pool_file outputs: extra pool molecules (no anchor, no split)")
        s.add_argument("--focus_files", nargs="*", default=[],
                       help="preprocessed files of favoured molecules (e.g. the DFT relabels, own source token): anchor rows and "
                            "pool molecules at --focus_share")
        s.add_argument("--focus_share", type=float, default=0.0, help="share of the anchor rows and of the pool's base weight")
        s.add_argument("--pool_mode", choices=POOL_MODES, default="stratified",
                       help="stratified: build_pool over --candidates training rows; enriched: build_enriched_pool")
        s.add_argument("--background", type=int, default=100000, help="enriched: molecules outside the ENRICHED_SHARES groups")
        s.add_argument("--workers", type=int, default=16, help="CPU processes for scoring")
        s.add_argument("--samples", type=int, default=16)
        s.add_argument("--seed", type=int, default=42)
        s.add_argument("--no_bf16", action="store_true")
    t = sub.choices["train"]
    t.add_argument("--eval_molecules", type=int, default=256, help="held-out validation molecules (EVAL_QUOTAS groups + random)")
    t.add_argument("--resume", action="store_true", help="continue from <output_dir>/last_checkpoint.pt")
    for field, default in asdict(RLConfig()).items():
        if field in ("init_checkpoint", "samples", "seed", "bf16", "focus_share"):
            continue
        t.add_argument(f"--{field}", type=type(default), default=default)
    return p.parse_args(argv)


def pool_fingerprint(args) -> str:
    """What a pool is built from (`_pool`): file names, the pool options and the seed, as JSON."""
    return json.dumps({"data_files": [os.path.basename(f) for f in args.data_files],
                       "pool_files": [os.path.basename(f) for f in args.pool_files],
                       "focus_files": [os.path.basename(f) for f in args.focus_files], "focus_share": args.focus_share,
                       **{k: getattr(args, k) for k in ("pool_mode", "background", "pool_size", "candidates", "min_per_tag", "seed")}},
                      sort_keys=True)


def _pool(args, data: RaggedInternalCoords, tokenizer: SequenceTokenizer, model_cfg: dict, data_cfg: dict) -> Dict[str, np.ndarray]:
    """The run's pool (`build_pool` / `build_enriched_pool`, plus the focus rows), built once and stored as
    <output_dir>/pool.npz with its `pool_fingerprint`.

    Raises:
        ValueError: the stored pool was built from other inputs (a pool.npz written before 2026-11-22 has no fingerprint
            and is reused with a warning).
    """
    path, fingerprint = os.path.join(args.output_dir, "pool.npz"), pool_fingerprint(args)
    if os.path.exists(path):
        with np.load(path) as saved:
            pool = {key: saved[key] for key in saved.files}
        stored = str(pool.pop("fingerprint")) if "fingerprint" in pool else None
        if stored is None:
            print(f"warning: {path} has no fingerprint (written before 2026-11-22); reused as is", flush=True)
        elif stored != fingerprint:
            raise ValueError(f"{path} was built from other inputs:\n  stored  {stored}\n  current {fingerprint}")
        return pool
    n_data, n_pool = data_rows(data, len(args.data_files)), data_rows(data, len(args.data_files) + len(args.pool_files))
    train_rows = _split_rows(args.data_files, data, data_cfg, "train")
    if args.pool_mode == "enriched":
        rows = np.concatenate([train_rows, np.arange(n_data, n_pool)])
        pool = build_enriched_pool(data, tokenizer, rows, args.background, model_cfg["max_atoms"], model_cfg["max_tokens"],
                                   args.workers, args.seed)
    else:
        pool = build_pool(data, tokenizer, train_rows, args.pool_size, args.candidates, args.min_per_tag,
                          model_cfg["max_atoms"], model_cfg["max_tokens"], args.workers, args.seed)
    if args.focus_files:
        pool = add_focus_rows(pool, data, tokenizer, np.arange(n_pool, len(data)), args.focus_share, model_cfg["max_atoms"],
                              model_cfg["max_tokens"], args.workers, args.seed)
    np.savez(path, **pool, fingerprint=np.array(fingerprint))
    return pool


def main(argv=None):
    args = parse_args(argv)
    if args.command == "calibrate":
        report = calibrate(args.data_files, args.n, args.split_seed, args.seed, args.workers, args.output)
        print(json.dumps({k: report[k] for k in ("limits", "n_references", "n_skipped", "reference_fail_fraction")}, indent=1))
        return
    if args.command == "pool_file":
        print(json.dumps(dict(zip(args.files, write_pool_file(args.files, args.output))), indent=1))
        return
    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.limits) as f:
        limits = GeometryLimits.from_dict(json.load(f)["limits"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    configs = checkpoint["configs"]
    del checkpoint
    data = RaggedInternalCoords.load(list(args.data_files) + list(args.pool_files) + list(args.focus_files))
    tokenizer = SequenceTokenizer(configs["data"]["vocab_file"], configs["data"]["mode"])
    pool = _pool(args, data, tokenizer, configs["model"], configs["data"])
    pool_rows = pool["rows"]
    shares = {name: round(float(pool["tags"][:, k].mean()), 4) for k, name in enumerate(POOL_TAGS)}
    weighted = {name: round(float((pool["weights"] * pool["tags"][:, k]).sum() / pool["weights"].sum()), 4) for k, name in enumerate(POOL_TAGS)}
    n_data, n_pool = data_rows(data, len(args.data_files)), data_rows(data, len(args.data_files) + len(args.pool_files))
    focus_weight = float(pool["weights"][pool_rows >= n_pool].sum() / pool["weights"].sum())
    print(json.dumps({"pool": len(pool_rows), "from_pool_files": int(((pool_rows >= n_data) & (pool_rows < n_pool)).sum()),
                      "from_focus_files": int((pool_rows >= n_pool).sum()), "focus_weight_share": round(focus_weight, 4),
                      "group_share": shares, "group_share_sampled": weighted}), flush=True)
    if args.command == "pool":
        return
    eval_rows, eval_tags = evaluation_rows(data, tokenizer, _split_rows(args.data_files, data, configs["data"], "val"),
                                           args.eval_molecules, configs["model"]["max_atoms"], configs["model"]["max_tokens"],
                                           args.workers, args.seed + 1)
    del data
    cfg = RLConfig(init_checkpoint=os.path.abspath(args.checkpoint), samples=args.samples, seed=args.seed, bf16=not args.no_bf16,
                   **{k: getattr(args, k) for k in asdict(RLConfig()) if k not in ("init_checkpoint", "samples", "seed", "bf16")})
    trainer = RLTrainer(cfg, args.data_files, args.output_dir, limits, pool, eval_rows, eval_tags, args.workers,
                        args.pool_files, args.focus_files)
    if args.resume:
        trainer.resume(os.path.join(args.output_dir, "last_checkpoint.pt"))
    with open(os.path.join(args.output_dir, "rl_config.json"), "w") as f:
        json.dump({"rl": asdict(cfg), "limits": limits.to_dict(), "argv": sys.argv, "pool": len(pool_rows),
                   "eval_rows": eval_rows.tolist()}, f, indent=1)
    trainer.fit()


if __name__ == "__main__":
    main()
