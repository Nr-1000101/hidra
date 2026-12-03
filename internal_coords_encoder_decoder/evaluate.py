#!/usr/bin/env python
"""Evaluate generated geometries against the reference (DFT) geometry: the metrics of trimurti/GOALS.md.

    string --parse_molecule/build_atom_sequence--> heavy-atom references + placement order
    generated Z-matrix --internal_to_cartesian--> heavy-atom coordinates in string order
           --GetBestRMS (symmetry-aware, heavy atoms)--> RMSD to the reference geometry

Per molecule: symmetric heavy-atom RMSD of the point decoding, of the teacher-forced estimate and of every
sample; a clash flag per geometry (two heavy atoms >= 3 bonds apart closer than 2.0 A); the ring-closure deviation
(round 20, `closure_deviation`: how far a ring-closing bond, which the Z-matrix tree never places directly, is from a
normal length); the error decomposition
(round 16): RMSD of the point's r and theta with the reference phi (`rmsd_gold_phi`, what local geometry leaves) and
|delta phi| per heavy-atom dihedral by torsion class (rotatable / ring / other, `torsion_classes`) for the point and the
best sample. Summary: mean and median point RMSD, best-of-N RMSD (N = 1, 8, 32, the first N samples), clash
fractions, pooled per-class phi MAE and the share of dihedrals off by more than 30 deg.

Only the heavy atoms are scored: hydrogens follow every heavy atom in the sequence, so the heavy block of a
Z-matrix reconstructs on its own (also for models trained without hydrogens).

Usage:
    # molecules: a versioned molecule set (seeded rows of one split) in the gen-npz layout, input of generate --molecules
    python evaluate.py molecules --data_files ic/mol3d_mil*_smiles_internal_coords.h5 --split scaffold --subset test \
        --n 1000 --seed 0 --output results/<dir>/molecules_scaffold_test_1000.npz
    # ensembles: conformer-ensemble metrics on the test molecules of the ensemble data sets (symmetric COV / MAT recall
    # and precision, population TV, medium shift and discrimination; ensembles.py), one row per molecule
    python evaluate.py ensembles results/<run>/last_checkpoint.pt --data_files ic/mol3d_mil*_smiles_internal_coords.h5 \
        ic/external/*_smiles_internal_coords.h5 --weights raw --n 200 --output results/<dir>/ens_<run>.json
    # generate: same molecules and reference geometries as an existing gen npz, one checkpoint, one weight set
    python evaluate.py generate results/<run>/best_generation.pt --molecules results/<dir>/gen_<old>.npz --weights raw \
        --output results/<dir>/gen_<run>_raw.npz [--n_samples 32] [--seed 0] [--no_bf16] [--limit N] [--device cuda]
    # baseline: RDKit ETKDGv3+MMFF94 conformers for the same molecules, as a gen npz (point = first conformer); score it
    python evaluate.py baseline --molecules results/<dir>/molecules_scaffold_test_1000.npz --n_samples 32 --seed 42 \
        --workers 8 --output results/<dir>/gen_etkdg_mmff.npz
    # distinct samples (round 17): draw 4 x 32, keep 32 conformers >= 0.25 A apart (the baseline takes the same flags)
    python evaluate.py generate <checkpoint> --molecules <set.npz> --weights raw --oversample 4 --distinct_rmsd 0.25 --output <gen.npz>
    # score: RMSD and clashes of a gen npz (--data_files only for npz files without stored strings)
    python evaluate.py score results/<dir>/gen_<run>_raw.npz --output results/<dir>/score_<run>_raw.json [--workers 8]
    # compare: paired differences A - B per metric over the shared molecules, with standard errors (stratified sets: also
    # weighted, per tag and per largest-ring size)
    python evaluate.py compare results/<dir>/score_<run>_ema.json results/<dir>/score_<run>_raw.json [--output cmp.json]
    # starts (round 24): the start `inference.py --start` would deliver, replayed on a stored generation (point + the first
    # --n_samples samples, --rule, MMFF repair, ETKDG fallback); writes a gen npz whose point is the start, to score / compare
    python evaluate.py starts results/<dir>/gen_<run>_T10k.npz --n_samples 32 --output results/<dir>/gen_<run>_T10kS32.npz --workers 16
    # macrocycle set (round 24): every molecule of the split whose largest ring has >= 9 atoms
    python evaluate.py molecules --data_files ... --n 100000 --min_ring 9 --workers 16 --output <dir>/molecules_scaffold_test_macro.npz

The npz layout is the one of the 2026-10-09 audit: `indices` (rows of the concatenated data files), `n_atoms`,
`gold`, `point`, optionally `tf` and `samples` (n, n_samples, atoms, 3). `generate` adds `strings`, `mode`,
`atom_order` and what produced it: `checkpoint`, `weights` (ema | raw), `epoch`, `ema_updates`, `bf16`, `seed`,
`gold_atom_order`, `generation_s` (wall time of decoding and sampling), and for a conditioned (fine-tuned) model `condition` = (medium, source) names, `--medium` / `--source`. A checkpoint of another atom order than the molecule npz (string | dfs | bfs) is scored on the same
molecules and reference geometries: `generate` rewrites the heavy rows of `gold` in the model's order (hydrogen rows
NaN; scoring is heavy only) and records the order the reference came in as `gold_atom_order`. Indices and strings stay
those of the molecule npz, so `compare` pairs models of different orders.
Generation runs under bf16 autocast by default (as training-time evaluation); `--no_bf16` for float32. The two
give different geometries for the same weights (autoregressive decoding amplifies rounding), so compare runs
only at the same setting.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit import rdBase
from rdkit.Chem import AllChem, Lipinski, rdMolAlign

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augmentation import randomized_smiles_molecule  # noqa: E402
from dataset import SPLIT_METHODS, SPLIT_NAMES, InternalCoordsDataset, RaggedInternalCoords, splits_for_config  # noqa: E402
from ensembles import ENSEMBLE_METRICS, HIGHER_IS_BETTER, NO_DIRECTION, ensemble_eval_sets, ensemble_rows, finalize_ensemble_sums, sum_rows  # noqa: E402
from molecule_graph import build_atom_sequence, heavy_atom_mol, largest_ring_size, largest_ring_sizes, parse_molecule, string_ranks  # noqa: E402
from inference import DEFAULT_START_RULE, START_RULES, PredictedGeometry, choose_start, condition_ids, condition_labels, predict_geometries, reference_smiles, sample_geometries  # noqa: E402
from structure_checks import MMFF_MAX_ITERS, START_FALLBACK_SEED, stereo_matches, topology_matches  # noqa: E402  (the 2026-10-09 audit setting)
from tokenizers import SequenceTokenizer  # noqa: E402
from training import WEIGHT_SETS, load_model_from_checkpoint  # noqa: E402
from zmatrix import cartesian_to_internal, coordinate_validity_mask, internal_to_cartesian, kabsch_rmsd_matrix  # noqa: E402

BEST_OF = (1, 8, 32)
CLASH_DISTANCE = 2.0  # Angstrom, heavy atoms
CLASH_MIN_BONDS = 3  # pairs at least this many bonds apart can clash (1-2 and 1-3 pairs are always close)
MAX_MATCHES = 20000  # GetBestRMS symmetry matches (the 2026-10-09 audit setting)
TORSION_CLASSES = ("rotatable", "ring", "other")  # by the torsion axis ref1-ref2 of a heavy-atom dihedral
ROTATABLE_BOND = Lipinski.RotatableBondSmarts  # RDKit's rotatable-bond query: acyclic single bond, no terminal atom or triple bond
PHI_ERROR_LARGE_DEG = 30.0  # a dihedral off by more than this sits in another rotamer well
BASELINE_METHOD = "ETKDGv3+MMFF94"


@dataclass
class HeavyAtomFrame:
    """What scoring needs from a string: the heavy-atom molecule and how the decoder placed its atoms.

    Attributes:
        mol: heavy-atom RDKit molecule; atom k is the k-th heavy atom written in the string.
        references: (n_heavy, 3) Z-matrix references of the heavy block (sequence indices, -1 undefined).
        string_rank: (n_heavy,) heavy atom i of the sequence is atom `string_rank[i]` of `mol`.
        n_atoms: sequence length with hydrogens (to check the generated data belongs to this string).
        topological_distance: (n_heavy, n_heavy) bond counts between heavy atoms, `mol` order.
    """

    mol: Chem.Mol
    references: np.ndarray
    string_rank: np.ndarray
    n_atoms: int
    topological_distance: np.ndarray

    @property
    def n_heavy(self) -> int:
        return len(self.string_rank)


def heavy_atom_frame(string: str, mode: str, atom_order: str) -> HeavyAtomFrame:
    """Rebuild the heavy-atom sequence of `string` as preprocessing and inference build it (graph only).

    Raises:
        ValueError: unparsable string or unknown mode / atom order.
    """
    parsed = parse_molecule(string, mode)
    sequence = build_atom_sequence(parsed, order=atom_order)
    mol = heavy_atom_mol(parsed)
    return HeavyAtomFrame(
        mol=mol,
        references=sequence.references[: sequence.n_heavy],
        string_rank=string_ranks(parsed, sequence),
        n_atoms=sequence.n_atoms,
        topological_distance=Chem.GetDistanceMatrix(mol),
    )


def heavy_cartesian(frame: HeavyAtomFrame, internal: np.ndarray) -> np.ndarray:
    """(n_heavy, 3) coordinates in `frame.mol` atom order from a Z-matrix in sequence order.

    Args:
        internal: (>= n_heavy, 3) [r, theta, phi] in sequence order; rows past the heavy block are ignored.
    """
    sequence_xyz = internal_to_cartesian(np.asarray(internal[: frame.n_heavy], dtype=np.float64), frame.references)
    xyz = np.empty_like(sequence_xyz)
    xyz[frame.string_rank] = sequence_xyz
    return xyz


def reexpress_heavy_zmatrix(string: str, mode: str, internal: np.ndarray, from_order: str, to_order: str) -> np.ndarray:
    """The heavy-atom Z-matrix of a geometry given in `from_order`, rewritten in the `to_order` sequence.

    Exact up to float rounding: the heavy block is rebuilt in Cartesian coordinates (string atom order) and
    converted back with the references of the other order. Entries undefined in the new order are 0.

    Args:
        string, mode: the molecule.
        internal: (n_rows, 3) [r, theta, phi] in `from_order` sequence order; rows past the heavy block are ignored.
        from_order, to_order: atom orders (molecule_graph.ATOM_ORDERS).
    Returns:
        (n_rows, 3) float32: heavy rows in `to_order`, hydrogen and padding rows NaN.
    Raises:
        ValueError: unparsable string or unknown mode / atom order.
    """
    source, target = heavy_atom_frame(string, mode, from_order), heavy_atom_frame(string, mode, to_order)
    xyz = heavy_cartesian(source, internal)  # string atom order
    out = np.full(np.shape(internal), np.nan, dtype=np.float32)
    out[: target.n_heavy] = np.nan_to_num(cartesian_to_internal(xyz[target.string_rank], target.references))
    return out


def _with_conformer(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    mol = Chem.Mol(mol)
    mol.RemoveAllConformers()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for i, position in enumerate(xyz):
        conformer.SetAtomPosition(i, [float(v) for v in position])
    mol.AddConformer(conformer, assignId=True)
    return mol


def symmetric_rmsd(frame: HeavyAtomFrame, xyz: np.ndarray, reference: Chem.Mol) -> float:
    """Heavy-atom RMSD after the best superposition over the molecule's symmetry matches.

    0.0 for one or two heavy atoms (nothing to compare after superposition); NaN if RDKit fails or a coordinate is not
    finite (GetBestRMS returns ~1e154 for NaN coordinates instead of failing).
    """
    if frame.n_heavy <= 2:
        return 0.0
    if not np.isfinite(xyz).all():
        return float("nan")
    try:
        return float(rdMolAlign.GetBestRMS(_with_conformer(frame.mol, xyz), reference, maxMatches=MAX_MATCHES))
    except (RuntimeError, ValueError):
        return float("nan")


def has_clash(frame: HeavyAtomFrame, xyz: np.ndarray) -> bool:
    """True if two heavy atoms at least CLASH_MIN_BONDS bonds apart are closer than CLASH_DISTANCE."""
    if frame.n_heavy <= CLASH_MIN_BONDS:
        return False
    far = frame.topological_distance >= CLASH_MIN_BONDS
    distances = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    return bool((distances[far] < CLASH_DISTANCE).any())


def closure_deviation(frame: HeavyAtomFrame, xyz: np.ndarray) -> float:
    """Largest deviation (A) of a ring-closing bond from the molecule's own typical length of that bond (round 20).

    Every heavy atom is placed from one bonded reference (ref1), so the bonds of that spanning tree are predicted
    directly; the other bonds (one per ring) only follow from the angles and dihedrals along the ring and can stay open.
    The typical length of a closing bond is the median predicted length of the molecule's tree bonds with the same
    element pair and bond type, else the sum of covalent radii. Gold-free (prediction and graph only), so usable as a
    gate at inference.

    Args:
        frame: heavy_atom_frame of the molecule; xyz: (n_heavy, 3) in `frame.mol` atom order.
    Returns:
        0.0 without ring-closing bonds; NaN for non-finite coordinates.
    """
    if not np.isfinite(xyz).all():
        return float("nan")
    rank = frame.string_rank
    tree = {frozenset((int(rank[j]), int(rank[frame.references[j, 0]]))) for j in range(1, frame.n_heavy)}
    tree_lengths: Dict[Tuple, List[float]] = {}
    closing = []
    for bond in frame.mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        key = (tuple(sorted((bond.GetBeginAtom().GetAtomicNum(), bond.GetEndAtom().GetAtomicNum()))), str(bond.GetBondType()))
        length = float(np.linalg.norm(xyz[a] - xyz[b]))
        if frozenset((a, b)) in tree:
            tree_lengths.setdefault(key, []).append(length)
        else:
            closing.append((length, key))
    table = Chem.GetPeriodicTable()
    deviation = 0.0
    for length, key in closing:
        typical = float(np.median(tree_lengths[key])) if key in tree_lengths else sum(table.GetRcovalent(z) for z in key[0])
        deviation = max(deviation, abs(length - typical))
    return deviation


# largest SSSR ring of a molecule (round 20): ring systems by size, independent of the stratification tags, which they would
# reorder (stratified_selection draws the rarest tag first)
RING_SIZE_BINS = (("no ring", 0, 0), ("largest ring 3-8", 3, 8), ("largest ring 9-11", 9, 11), ("largest ring 12-14", 12, 14),
                  ("largest ring >= 15", 15, 10**9))


def ring_size_bin(size: int) -> str:
    """The RING_SIZE_BINS name of a largest-ring size."""
    return next(name for name, low, high in RING_SIZE_BINS if low <= size <= high)


def torsion_classes(frame: HeavyAtomFrame, gold: np.ndarray) -> np.ndarray:
    """Class of every heavy-atom dihedral of the sequence, by the bond it turns about (ref1-ref2).

    Args:
        frame: the molecule (`heavy_atom_frame`).
        gold: (>= n_heavy, 3) reference Z-matrix in sequence order (defines which dihedrals are geometrically defined).
    Returns:
        (n_heavy,) int: index into TORSION_CLASSES (rotatable: RDKit's rotatable-bond query; ring: a ring bond;
        other: any other axis), -1 where the dihedral is undefined (first three atoms, collinear references).
    """
    n = frame.n_heavy
    classes = np.full(n, -1, dtype=np.int64)
    if n < 4:
        return classes
    internal = np.asarray(gold[:n], dtype=np.float64)
    defined = coordinate_validity_mask(internal, internal_to_cartesian(internal, frame.references), frame.references)[:, 2]
    rotatable = {frozenset(match) for match in frame.mol.GetSubstructMatches(ROTATABLE_BOND)}
    for i in np.flatnonzero(defined):
        a, b = (int(frame.string_rank[frame.references[i, k]]) for k in (0, 1))
        bond = frame.mol.GetBondBetweenAtoms(a, b)
        classes[i] = (0 if frozenset((a, b)) in rotatable else 1 if bond is not None and bond.IsInRing() else 2)
    return classes


def phi_errors_deg(internal: np.ndarray, gold: np.ndarray, classes: np.ndarray) -> List[float]:
    """|Δφ| in degrees (wrapped to [0, 180]) of the defined heavy-atom dihedrals, in the order of `classes >= 0`.

    Label-wise, unlike the symmetric RMSD: an atom with a symmetry-equivalent sibling at its ref1 (CF3, nitro, phenyl
    ortho) can be off by 120-180 deg with no geometric error, so compare these values between models (paired), not to 0.
    """
    defined = np.flatnonzero(classes >= 0)
    delta = (np.asarray(internal, dtype=np.float64)[defined, 2] - np.asarray(gold, dtype=np.float64)[defined, 2] + 180.0) % 360.0 - 180.0
    return [round(float(abs(d)), 3) for d in delta]


def score_molecule(
    string: str,
    mode: str,
    atom_order: str,
    gold: np.ndarray,
    point: Optional[np.ndarray] = None,
    samples: Optional[np.ndarray] = None,
    teacher_forced: Optional[np.ndarray] = None,
    n_atoms: Optional[int] = None,
) -> Dict:
    """Score the generated Z-matrices of one molecule against its reference Z-matrix.

    Args:
        string, mode, atom_order: the molecule and how its sequence was built (data/model settings).
        gold: (>= n_heavy, 3) reference Z-matrix in sequence order.
        point, teacher_forced: (>= n_heavy, 3) single predictions, optional.
        samples: (n_samples, >= n_heavy, 3) sampled Z-matrices, optional.
        n_atoms: sequence length the data was generated with; checked against the string if given.
    Returns:
        {"string", "n_heavy", "gold_clash", "phi_classes", "point"/"tf": {"rmsd_heavy_sym", "clash"},
         "samples": {"rmsd_heavy_sym": [...], "clash": fraction}} (keys only for the inputs given). Error decomposition
        (round 16): `phi_classes` lists the class (TORSION_CLASSES index) of every defined heavy-atom dihedral; "point"
        adds `rmsd_gold_phi` (the point's r and θ with the reference φ: the error left by local geometry) and
        `phi_error_deg` (|Δφ| per dihedral, aligned with `phi_classes`); "samples" adds `best_phi_error_deg`, the same
        for the sample with the lowest RMSD.
    Raises:
        ValueError: the string does not give `n_atoms` atoms (wrong data files, mode or atom order).
    """
    frame = heavy_atom_frame(string, mode, atom_order)
    if n_atoms is not None and n_atoms != frame.n_atoms:
        raise ValueError(f"{string!r} gives {frame.n_atoms} atoms, the generated data has {n_atoms}")
    gold_xyz = heavy_cartesian(frame, gold)
    reference = _with_conformer(frame.mol, gold_xyz)
    classes = torsion_classes(frame, gold)
    row: Dict = {"string": string, "n_heavy": frame.n_heavy, "gold_clash": has_clash(frame, gold_xyz),
                 "phi_classes": [int(c) for c in classes[classes >= 0]]}
    for key, internal in (("point", point), ("tf", teacher_forced)):
        if internal is not None:
            xyz = heavy_cartesian(frame, internal)
            row[key] = {"rmsd_heavy_sym": symmetric_rmsd(frame, xyz, reference), "clash": has_clash(frame, xyz),
                        "closure_dev": closure_deviation(frame, xyz)}
    if point is not None:
        with_gold_phi = np.array(point[: frame.n_heavy], dtype=np.float64)
        with_gold_phi[:, 2] = gold[: frame.n_heavy, 2]
        row["point"]["rmsd_gold_phi"] = symmetric_rmsd(frame, heavy_cartesian(frame, with_gold_phi), reference)
        row["point"]["phi_error_deg"] = phi_errors_deg(point, gold, classes)
    if samples is not None and len(samples):
        geometries = [heavy_cartesian(frame, s) for s in samples]
        rmsd = [symmetric_rmsd(frame, xyz, reference) for xyz in geometries]
        row["samples"] = {"rmsd_heavy_sym": rmsd, "clash": float(np.mean([has_clash(frame, xyz) for xyz in geometries])),
                          "closure_dev": _nan_mean([closure_deviation(frame, xyz) for xyz in geometries])}
        if np.isfinite(rmsd).any():
            row["samples"]["best_phi_error_deg"] = phi_errors_deg(samples[int(np.nanargmin(rmsd))], gold, classes)
    return row


def _nan_mean(values: Sequence[float]) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def _nan_median(values: Sequence[float]) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")


def summarize(rows: List[Dict], best_of: Sequence[int] = BEST_OF, by_tag: bool = True) -> Dict:
    """Means over molecules (NaN RMSDs, i.e. RDKit failures, are skipped and counted).

    Key names follow the 2026-10-09 audit's analysis.json, so old and new numbers compare directly. Rows of a stratified
    molecule set (with `tags` and `weight`) add `weighted` (post-stratification means of the per-molecule metrics, an
    estimate for the whole split) and, if `by_tag`, `by_tag` = {tag: summary of the rows with that tag}.
    """
    summary: Dict = {"n_molecules": len(rows), "gold_clash_fraction": _nan_mean([r["gold_clash"] for r in rows])}
    if not rows:
        return summary
    n_failed = 0
    for key in ("point", "tf"):
        if key in rows[0]:
            rmsd = [r[key]["rmsd_heavy_sym"] for r in rows]
            n_failed += int(np.isnan(rmsd).sum())
            summary[f"{key}_rmsd_heavy_sym_mean"] = _nan_mean(rmsd)
            summary[f"{key}_rmsd_heavy_sym_median"] = _nan_median(rmsd)
            summary[f"{key}_clash_fraction"] = _nan_mean([r[key]["clash"] for r in rows])
            if "closure_dev" in rows[0][key]:
                summary[f"{key}_closure_dev_mean"] = _nan_mean([r[key]["closure_dev"] for r in rows])
    if "samples" in rows[0]:
        per_molecule = [np.asarray(r["samples"]["rmsd_heavy_sym"], dtype=np.float64) for r in rows]
        n_samples = min(len(v) for v in per_molecule)
        n_failed += int(sum(np.isnan(v).sum() for v in per_molecule))
        for n in best_of:
            if n <= n_samples:
                summary[f"best_of_{n}_rmsd_heavy_sym"] = _nan_mean(
                    [np.nanmin(v[:n]) if np.isfinite(v[:n]).any() else np.nan for v in per_molecule])
        summary["sample_mean_rmsd_heavy_sym"] = _nan_mean([_nan_mean(v) for v in per_molecule])
        summary["sample_clash_fraction"] = _nan_mean([r["samples"]["clash"] for r in rows])
        summary["n_samples"] = n_samples
    summary["n_rmsd_failures"] = n_failed
    if "weight" in rows[0]:
        weights = np.array([r["weight"] for r in rows], dtype=np.float64)
        values = [_row_metrics(r, best_of) for r in rows]
        summary["weighted"] = {}
        for name in dict.fromkeys(k for v in values for k in v):
            x = np.array([v.get(name, np.nan) for v in values], dtype=np.float64)
            finite = np.isfinite(x)
            if finite.any():
                summary["weighted"][name] = float((weights[finite] * x[finite]).sum() / weights[finite].sum())
    if by_tag and "tags" in rows[0]:
        names = dict.fromkeys(tag for r in rows for tag in r["tags"])
        summary["by_tag"] = {tag: summarize([r for r in rows if tag in r["tags"]], best_of, by_tag=False) for tag in names}
    if "phi_classes" in rows[0] and "point" in rows[0] and "rmsd_gold_phi" in rows[0]["point"]:
        summary["point_rmsd_gold_phi_mean"] = _nan_mean([r["point"]["rmsd_gold_phi"] for r in rows])
        for key, source, field in (("point", "point", "phi_error_deg"), ("best_sample", "samples", "best_phi_error_deg")):
            scored = [r for r in rows if field in r.get(source, {})]  # a molecule without any finite sample has no best one
            if not scored:
                continue
            classes = np.concatenate([np.asarray(r["phi_classes"], dtype=np.int64) for r in scored])
            errors = np.concatenate([np.asarray(r[source][field], dtype=np.float64) for r in scored])
            for k, name in enumerate(TORSION_CLASSES):  # pooled over the dihedrals of the class
                chosen = errors[classes == k]
                summary[f"{key}_phi_{name}_n"] = int(len(chosen))
                summary[f"{key}_phi_{name}_mae_deg"] = _nan_mean(chosen)
                summary[f"{key}_phi_{name}_large_fraction"] = _nan_mean(chosen > PHI_ERROR_LARGE_DEG) if len(chosen) else float("nan")
    return summary


def _row_metrics(row: Dict, best_of: Sequence[int]) -> Dict[str, float]:
    """Per-molecule values of the summary metrics (NaN where the row lacks them)."""
    metrics: Dict[str, float] = {}
    for key in ("point", "tf"):
        if key in row:
            metrics[f"{key}_rmsd_heavy_sym"] = float(row[key]["rmsd_heavy_sym"])
            metrics[f"{key}_clash"] = float(row[key]["clash"])
            if "closure_dev" in row[key]:  # scores since round 20
                metrics[f"{key}_closure_dev"] = float(row[key]["closure_dev"])
    if "rmsd_gold_phi" in row.get("point", {}):
        metrics["point_rmsd_gold_phi"] = float(row["point"]["rmsd_gold_phi"])
        rotatable = np.asarray(row["phi_classes"]) == TORSION_CLASSES.index("rotatable")
        errors = np.asarray(row["point"]["phi_error_deg"], dtype=np.float64)
        # per molecule (NaN without rotatable bonds): the share of its rotatable dihedrals in another rotamer well
        metrics["point_phi_rotatable_large_fraction"] = float((errors[rotatable] > PHI_ERROR_LARGE_DEG).mean()) if rotatable.any() else np.nan
    for key in ENSEMBLE_METRICS:  # rows of `evaluate.py ensembles`
        if key in row:
            metrics[f"ens_{key}"] = float(row[key])
    if "samples" in row:
        rmsd = np.asarray(row["samples"]["rmsd_heavy_sym"], dtype=np.float64)
        for n in best_of:
            if n <= len(rmsd):
                metrics[f"best_of_{n}_rmsd_heavy_sym"] = float(np.nanmin(rmsd[:n])) if np.isfinite(rmsd[:n]).any() else np.nan
        metrics["sample_mean_rmsd_heavy_sym"] = _nan_mean(rmsd)
        metrics["sample_clash"] = float(row["samples"]["clash"])
        if "closure_dev" in row["samples"]:
            metrics["sample_closure_dev"] = float(row["samples"]["closure_dev"])
    return metrics


SETTING_DEFAULTS = {"temperature": 1.0, "oversample": 1, "distinct_rmsd": 0.0, "kv_cache": False}  # what older files used


def _pairing_settings(inputs: Dict) -> Dict:
    """PAIRING_SETTINGS of a result's inputs; files without a setting get its pre-round-17 default (bf16 and, for the
    ETKDG baseline, temperature are not filled: they do not apply)."""
    recorded = {k: inputs[k] for k in PAIRING_SETTINGS if k in inputs}
    for key, value in SETTING_DEFAULTS.items():
        if key not in recorded and not (key in ("temperature", "kv_cache") and "baseline" in inputs):
            recorded[key] = value
    return recorded


def compare_scores(a: Dict, b: Dict, best_of: Sequence[int] = BEST_OF, allow_mismatch: bool = False, by_tag: bool = True) -> Dict:
    """Paired differences A - B of two `score` results over the molecules both contain (matched by `index`).

    Per metric: n (molecules where both values are finite), mean_a, mean_b, mean_diff, se (standard error of the
    mean difference), a_better (fraction where A is better: lower, except higher for ens_cov / ens_cov_p /
    ens_discrimination; NaN for ens_shift_*, which have no direction), ties.

    Args:
        a, b: `score` or `ensembles` outputs ({"rows": [...], ...}) for the same data files.
        allow_mismatch: pair scores made with different PAIRING_SETTINGS (bf16, temperature, oversample, distinct_rmsd)
            instead of refusing them; a setting a file does not record counts as its pre-round-17 default (SETTING_DEFAULTS).
        by_tag: for rows of a stratified set (with `tags`), also the paired metrics per tag (`by_tag`).
    Returns:
        {"n_common", "n_only_a", "n_only_b", "metrics": {name: {...}}, "notes"[, "by_tag": {tag: metrics}]}.
    Per-dihedral metrics (ORDER_DEPENDENT_METRICS) are left out when the two scores come from different atom orders:
    their dihedrals are other quantities (references and classes follow the order); the result's `notes` say so.
    Raises:
        ValueError: a shared index has different strings (different data files or modes), two `ensembles` outputs
            were made with different selection settings (seed, split, subset, n: other molecules or media per row), or two
            results differ in a PAIRING_SETTINGS value (unless allow_mismatch).
    """
    selection = ("seed", "split", "subset", "n")  # the cases; temperature is a sampling setting (PAIRING_SETTINGS)
    inputs_a, inputs_b = a.get("inputs", {}), b.get("inputs", {})
    if "rmsd" in inputs_a and "rmsd" in inputs_b:
        differing = [k for k in selection if inputs_a.get(k, SETTING_DEFAULTS.get(k)) != inputs_b.get(k, SETTING_DEFAULTS.get(k))]
        if differing:
            raise ValueError(f"ensemble results with different {differing}: the rows describe different cases")
    recorded_a, recorded_b = _pairing_settings(inputs_a), _pairing_settings(inputs_b)
    settings = [k for k in PAIRING_SETTINGS if k in recorded_a and k in recorded_b and recorded_a[k] != recorded_b[k]]
    if settings and not allow_mismatch:
        raise ValueError(f"scores made with different {settings} ({[recorded_a[k] for k in settings]} vs "
                         f"{[recorded_b[k] for k in settings]}); pass allow_mismatch to pair them anyway")
    notes = [f"settings differ: {settings}"] if settings else []
    other_order = inputs_a.get("atom_order", "string") != inputs_b.get("atom_order", "string") and "rmsd" not in inputs_a
    if other_order:
        notes.append(f"atom orders differ ({inputs_a.get('atom_order')} vs {inputs_b.get('atom_order')}): "
                     f"{list(ORDER_DEPENDENT_METRICS)} not paired")
    rows_a = {row["index"]: row for row in a["rows"]}
    rows_b = {row["index"]: row for row in b["rows"]}
    common = sorted(rows_a.keys() & rows_b.keys())
    for index in common:
        if rows_a[index]["string"] != rows_b[index]["string"]:
            raise ValueError(f"index {index}: {rows_a[index]['string']!r} vs {rows_b[index]['string']!r} (different data files?)")
    values_a = [_row_metrics(rows_a[index], best_of) for index in common]
    values_b = [_row_metrics(rows_b[index], best_of) for index in common]
    names = [name for name in dict.fromkeys(name for v in values_a for name in v) if any(name in v for v in values_b)
             and not (other_order and name in ORDER_DEPENDENT_METRICS)]
    weights = (np.array([rows_a[index]["weight"] for index in common], dtype=np.float64)
               if common and all("weight" in rows_a[index] for index in common) else None)
    metrics = {}
    for name in names:
        x = np.array([v.get(name, np.nan) for v in values_a])
        y = np.array([v.get(name, np.nan) for v in values_b])
        finite = np.isfinite(x) & np.isfinite(y)
        diff = x[finite] - y[finite]
        n = int(finite.sum())
        weighted = {}
        if weights is not None and n > 1:
            weighted = dict(zip(("mean_diff_weighted", "se_weighted"), weighted_mean_se(diff, weights[finite])))
        metrics[name] = {
            "n": n,
            "mean_a": float(x[finite].mean()) if n else float("nan"),
            "mean_b": float(y[finite].mean()) if n else float("nan"),
            "mean_diff": float(diff.mean()) if n else float("nan"),
            "se": float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "a_better": (float("nan") if not n or name.removeprefix("ens_") in NO_DIRECTION
                         else float(((diff > 0) if name.removeprefix("ens_") in HIGHER_IS_BETTER else (diff < 0)).mean())),
            "ties": float((diff == 0).mean()) if n else float("nan"),
            **weighted,
        }
    result = {"n_common": len(common), "n_only_a": len(rows_a) - len(common), "n_only_b": len(rows_b) - len(common), "metrics": metrics,
              "notes": notes}
    if by_tag and common and "tags" in rows_a[common[0]]:
        subset = lambda chosen: compare_scores({"rows": [rows_a[i] for i in chosen], "inputs": inputs_a},  # noqa: E731
                                               {"rows": [rows_b[i] for i in chosen], "inputs": inputs_b},
                                               best_of, allow_mismatch, by_tag=False)["metrics"]
        tags = dict.fromkeys(tag for index in common for tag in rows_a[index]["tags"])
        result["by_tag"] = {tag: subset([i for i in common if tag in rows_a[i]["tags"]]) for tag in tags}
        mode = inputs_a.get("mode", "smiles")
        ring_bin = {i: ring_size_bin(largest_ring_size(rows_a[i]["string"], mode)) for i in common}
        result["by_ring_size"] = {name: subset(chosen) for name, *_ in RING_SIZE_BINS
                                  if (chosen := [i for i in common if ring_bin[i] == name])}
    return result


def weighted_mean_se(values: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    """Weighted mean of `values` and its standard error (linearised ratio estimator, sum(w (x - mean))^2 / (sum w)^2 with
    the n / (n - 1) correction), for post-stratification weights of a stratified molecule set (round 20)."""
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    n = len(values)
    mean = float((weights * values).sum() / weights.sum())
    if n < 2:
        return mean, float("nan")
    variance = (weights**2 * (values - mean) ** 2).sum() / weights.sum() ** 2 * n / (n - 1)
    return mean, float(np.sqrt(variance))


def read_strings(data_files: Sequence[str], indices: Sequence[int]) -> Tuple[List[str], str, str]:
    """Strings of rows `indices` of the concatenated preprocessed files, plus their mode and atom order.

    Reads only the string column, and only the requested rows.

    Raises:
        ValueError: files disagree on mode or atom order, or an index is out of range.
    """
    indices = np.asarray(indices, dtype=np.int64)
    strings: List[Optional[str]] = [None] * len(indices)
    mode = atom_order = None
    start = 0
    for path in data_files:
        with h5py.File(path, "r") as h:
            file_mode = str(h.attrs["mode"])
            file_order = str(h.attrs.get("atom_order", "string"))  # files before format 3: string order
            if (mode, atom_order) not in ((None, None), (file_mode, file_order)):
                raise ValueError(f"{path}: mode/atom order {file_mode}/{file_order}, earlier files {mode}/{atom_order}")
            mode, atom_order = file_mode, file_order
            column = h[mode]
            local = np.flatnonzero((indices >= start) & (indices < start + len(column)))
            if len(local):
                rows, inverse = np.unique(indices[local] - start, return_inverse=True)  # h5py wants increasing rows
                values = column[rows]
                for k, v in zip(local, values[inverse]):
                    strings[k] = v.decode("utf-8") if isinstance(v, bytes) else str(v)
            start += len(column)
    if mode is None:
        raise ValueError("no data files given")
    missing = [int(indices[k]) for k, s in enumerate(strings) if s is None]
    if missing:
        raise ValueError(f"indices beyond the {start} rows of the data files: {missing[:5]}")
    return strings, mode, atom_order


GENERATION_METADATA = ("checkpoint", "weights", "epoch", "ema_updates", "bf16", "seed", "gold_atom_order", "baseline",
                       "generation_s", "temperature", "oversample", "distinct_rmsd", "n_samples", "batch_size", "kv_cache")
# sampling settings two scores must share to be paired (round 17): a missing key (older files, the ETKDG baseline for bf16 /
# temperature) is not compared
PAIRING_SETTINGS = ("bf16", "temperature", "oversample", "distinct_rmsd", "kv_cache")
ORDER_DEPENDENT_METRICS = ("point_rmsd_gold_phi", "point_phi_rotatable_large_fraction")  # per-dihedral: not paired across orders


def _stored_or_read_strings(arrays: Dict, n: int, data_files: Optional[Sequence[str]]) -> Tuple[List[str], str, str]:
    """Strings, mode and atom order of the first n molecules: stored in the npz (`generate`), else read."""
    if "strings" in arrays:
        return [str(s) for s in arrays["strings"][:n]], str(arrays["mode"]), str(arrays["atom_order"])
    if not data_files:
        raise ValueError("this npz stores no strings: pass the data files its indices refer to")
    return read_strings(data_files, arrays["indices"][:n])


# Chemistry-space subsets of a stratified molecule set (round 18): ring systems, elements, electronic state, stereo; size and
# flexibility bins form the 30 sampling cells and are tags as well.
STRUCTURE_TAGS = ("acyclic", "one ring", "separate rings", "fused rings", "spiro or bridged", "macrocycle", "CHNO only", "halogen",
                  "sulfur", "phosphorus", "other element", "radical", "charged", "chiral centre", "E/Z bond")
SIZE_EDGES = (10, 13, 15, 17, 20)  # heavy atoms: <= 10, 11-13, 14-15, 16-17, 18-20, >= 21 (scaffold test median 15, 95 % 17)
ROTATABLE_EDGES = (0, 2, 4, 6)  # rotatable bonds (ROTATABLE_BOND): 0, 1-2, 3-4, 5-6, >= 7


def _bin_names(prefix: str, edges: Sequence[int]) -> List[str]:
    lows = [None] + [e + 1 for e in edges]
    highs = list(edges) + [None]
    return [f"{prefix} {'<= ' + str(h) if lo is None else ('>= ' + str(lo) if h is None else (str(lo) if lo == h else f'{lo}-{h}'))}"
            for lo, h in zip(lows, highs)]


SIZE_TAGS, ROTATABLE_TAGS = _bin_names("heavy atoms", SIZE_EDGES), _bin_names("rotatable bonds", ROTATABLE_EDGES)
CHEMISTRY_TAGS = STRUCTURE_TAGS + tuple(SIZE_TAGS) + tuple(ROTATABLE_TAGS)


def chemistry_tags(smiles: str) -> Tuple[np.ndarray, int, int]:
    """Subsets of chemistry space a molecule belongs to (CHEMISTRY_TAGS), from its SMILES (RDKit, graph only).

    Returns:
        (tags (len(CHEMISTRY_TAGS),) bool, size bin, rotatable-bond bin).
    Raises:
        ValueError: unparsable SMILES.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparsable SMILES {smiles!r}")
    ring_info = mol.GetRingInfo()
    rings, bond_rings = ring_info.AtomRings(), ring_info.BondRings()
    fused = any(set(a) & set(b) for i, a in enumerate(bond_rings) for b in bond_rings[i + 1:])
    elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
    from rdkit.Chem import rdMolDescriptors
    structure = {
        "acyclic": not rings, "one ring": len(rings) == 1, "separate rings": len(rings) >= 2 and not fused, "fused rings": fused,
        "spiro or bridged": bool(rdMolDescriptors.CalcNumSpiroAtoms(mol) or rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
        "macrocycle": any(len(ring) > 8 for ring in rings), "CHNO only": elements <= {"C", "H", "N", "O"},
        "halogen": bool(elements & {"F", "Cl", "Br", "I"}), "sulfur": "S" in elements, "phosphorus": "P" in elements,
        "other element": bool(elements - {"C", "H", "N", "O", "F", "Cl", "Br", "I", "S", "P"}),
        "radical": any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()),
        "charged": any(atom.GetFormalCharge() for atom in mol.GetAtoms()),
        "chiral centre": bool(Chem.FindMolChiralCenters(mol, includeUnassigned=False)),
        "E/Z bond": any(bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in mol.GetBonds()),
    }
    size_bin = int(np.searchsorted(SIZE_EDGES, mol.GetNumHeavyAtoms(), side="left"))
    rotatable_bin = int(np.searchsorted(ROTATABLE_EDGES, len(mol.GetSubstructMatches(ROTATABLE_BOND)), side="left"))
    tags = np.zeros(len(CHEMISTRY_TAGS), dtype=bool)
    tags[[CHEMISTRY_TAGS.index(name) for name, value in structure.items() if value]] = True
    tags[len(STRUCTURE_TAGS) + size_bin] = True
    tags[len(STRUCTURE_TAGS) + len(SIZE_TAGS) + rotatable_bin] = True
    return tags, size_bin, rotatable_bin


def _tags_job(smiles: str) -> Tuple[np.ndarray, int, int]:
    return chemistry_tags(smiles)


def stratified_selection(tags: np.ndarray, cells: np.ndarray, n: int, min_per_tag: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Positions of a stratified sample of a pool and their post-stratification weights (round 18).

    First every tag gets min(min_per_tag, its pool count) molecules (rarest tag first, counting molecules already drawn for
    other tags); the remaining slots are spread as evenly as the pool allows over the size x flexibility cells (each cell up
    to a common target, a small cell gives all it has). The weight of a molecule is pool share / sample share of its cell, so
    weighted means estimate the pool (test-split) mean while every subset has enough molecules for its own table.

    Args:
        tags: (P, T) bool tags of the pool; cells: (P,) cell index; n: sample size (<= P); min_per_tag: per-tag minimum.
        seed: selection seed.
    Returns:
        (sorted positions (n,), weights (n,) with mean 1).
    """
    rng = np.random.default_rng(seed)
    pool = len(cells)
    chosen = np.zeros(pool, dtype=bool)
    for t in np.argsort(tags.sum(axis=0), kind="stable"):  # rarest first
        members = np.flatnonzero(tags[:, t])
        need = min(min_per_tag, len(members)) - int(chosen[members].sum())
        free = members[~chosen[members]]
        if need > 0 and len(free):
            chosen[rng.choice(free, size=min(need, len(free)), replace=False)] = True
    n_cells = int(cells.max(initial=0)) + 1
    capacity = np.bincount(cells, minlength=n_cells)
    have = np.bincount(cells[chosen], minlength=n_cells)
    remaining = max(0, n - int(chosen.sum()))
    low, high = 0.0, float(capacity.max(initial=0))
    for _ in range(60):  # common target per cell (bisection on the total)
        target = 0.5 * (low + high)
        total = np.minimum(capacity, np.maximum(have, np.floor(target))).sum() - have.sum()
        low, high = (target, high) if total < remaining else (low, target)
    quota = np.minimum(capacity, np.maximum(have, np.floor(high))) - have
    excess = int(quota.sum()) - remaining
    for cell in np.argsort(-quota, kind="stable")[: max(0, excess)]:  # trim rounding overshoot from the largest quotas
        quota[cell] -= 1
    for cell in range(n_cells):
        free = np.flatnonzero((cells == cell) & ~chosen)
        if quota[cell] > 0:
            chosen[rng.choice(free, size=min(int(quota[cell]), len(free)), replace=False)] = True
    positions = np.flatnonzero(chosen)
    sample = np.bincount(cells[positions], minlength=n_cells)
    weights = (capacity[cells[positions]] / pool) / (sample[cells[positions]] / len(positions))
    return positions, weights / weights.mean()


def build_molecule_set(
    data_files: Sequence[str],
    split: str = "scaffold",
    subset: str = "test",
    n: int = 1000,
    seed: int = 0,
    label: str = "mol3d",
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    split_seed: int = 42,
    randomize_smiles_seed: Optional[int] = None,
    stratified: bool = False,
    min_per_tag: int = 300,
    workers: int = 1,
    min_ring: int = 0,
) -> Dict[str, np.ndarray]:
    """A versioned single-structure molecule set: `n` seeded random rows of one split, in the gen-npz layout.

    The same files, split settings and seed give the same set, so checkpoints trained on these files are scored on
    identical molecules (`generate --molecules`). Split settings as train.py (`dataset.splits_for_config`).

    Args:
        data_files: preprocessed files, in the order a training run listed them (indices are rows of their
            concatenation).
        split: "scaffold" (split files), "source" or "position" (with train_ratio, val_ratio, split_seed).
        subset: "train", "val" or "test".
        n: molecules (fewer if the subset is smaller).
        seed: row selection seed.
        label: data set (`RaggedInternalCoords.dataset_labels`); single-structure sets only (a weighted file with one row
            per molecule counts, e.g. the relabelling hold-out of external_data/convert_relabel.py).
        randomize_smiles_seed: write every molecule under a random SMILES (`augmentation.randomized_smiles_molecule`, seed
            = this seed + row) with its reference rebuilt for that string; the same rows as without it, so a model is
            scored on canonical and on randomized input of the same molecules (molecules that cannot be rewritten keep
            their stored string; `set_randomized` marks the rewritten ones). None: the stored strings.
        stratified: draw the rows by `stratified_selection` over CHEMISTRY_TAGS of the whole subset (SMILES; tags from the
            stored strings) instead of uniformly; adds `tags` (n, T) bool, `tag_names`, `weight` (n,) post-stratification
            weights, which `score` / `compare` use for per-subset tables and weighted means.
        min_per_tag: per-tag minimum of the stratified sample.
        workers: processes for the tags of the pool and the ring sizes.
        min_ring: keep only molecules whose largest ring has at least this many atoms before drawing (round 24, the
            macrocycle set; 0: no filter).
    Returns:
        `indices`, `n_atoms`, `gold` (zero-padded Z-matrices), `strings`, `mode`, `atom_order` and the selection
        settings (`set_*`).
    Raises:
        ValueError: unknown subset or label, or an ensemble data set (several conformers of a molecule).
    """
    if subset not in SPLIT_NAMES:
        raise ValueError(f"subset must be one of {SPLIT_NAMES}, got {subset!r}")
    data = RaggedInternalCoords.load(data_files, with_cartesian=randomize_smiles_seed is not None)
    tables = [t for t in data.tables if t.label == label]
    if not tables:
        raise ValueError(f"no data set {label!r} in the files (labels: {data.dataset_labels()})")
    if any(t.is_ensemble and len(np.unique(t.groups)) != t.n_rows for t in tables):  # one row per molecule is fine
        raise ValueError(f"{label!r} holds conformer ensembles: one reference per molecule is not defined")
    cfg = {"data_files": list(data_files), "split": split, "train_ratio": train_ratio, "val_ratio": val_ratio,
           "split_seed": split_seed, "n_total": len(data)}
    rows = splits_for_config(data, cfg)[subset]
    in_label = np.zeros(len(data), dtype=bool)
    for table in tables:
        in_label[table.start : table.start + table.n_rows] = True
    rows = rows[in_label[rows]]
    if min_ring > 0:
        rings = largest_ring_sizes([data.strings[int(r)] for r in rows], data.mode, workers)
        rows = rows[rings >= min_ring]
    stratification = {}
    if stratified:
        if data.mode != "smiles":
            raise ValueError("stratified sets need SMILES data")
        pool_strings = [data.strings[int(r)] for r in rows]
        if workers > 1:
            with multiprocessing.Pool(workers) as pool:
                tagged = pool.map(_tags_job, pool_strings, chunksize=256)
        else:
            tagged = [_tags_job(string) for string in pool_strings]
        pool_tags = np.stack([t for t, _, _ in tagged])
        cells = np.array([size * (len(ROTATABLE_EDGES) + 1) + rotatable for _, size, rotatable in tagged])
        positions, weights = stratified_selection(pool_tags, cells, min(n, len(rows)), min_per_tag, seed)
        chosen = rows[positions]
        order = np.argsort(chosen, kind="stable")
        chosen, positions, weights = chosen[order], positions[order], weights[order]
        stratification = {"tags": pool_tags[positions], "tag_names": np.array(CHEMISTRY_TAGS), "weight": weights,
                          "set_min_per_tag": np.array(min_per_tag), "set_pool_size": np.array(len(rows))}
    else:
        chosen = np.sort(np.random.default_rng(seed).choice(rows, size=min(n, len(rows)), replace=False))
    n_atoms = data.n_atoms[chosen]
    gold = np.zeros((len(chosen), int(n_atoms.max(initial=1)), 3), dtype=np.float32)
    strings = [data.strings[int(r)] for r in chosen]
    randomized = np.zeros(len(chosen), dtype=bool)  # molecules actually rewritten (the rest keep their stored string)
    for k, row in enumerate(chosen):
        molecule = data.molecule(int(row))
        if randomize_smiles_seed is not None:
            if data.mode != "smiles":
                raise ValueError("randomized strings need SMILES data")
            rewritten = randomized_smiles_molecule(strings[k], molecule, int(data.n_heavy[row]), data.atom_order,
                                                   randomize_smiles_seed + int(row))
            if rewritten is not None:
                (strings[k], molecule), randomized[k] = rewritten, True
        gold[k, : n_atoms[k]] = molecule["internal_coords"]
    return {
        "indices": chosen, "n_atoms": n_atoms, "gold": gold, "strings": np.array(strings),
        "mode": np.array(data.mode), "atom_order": np.array(data.atom_order),
        "set_data_files": np.array([os.path.basename(f) for f in data_files]), "set_split": np.array(split),
        "set_subset": np.array(subset), "set_seed": np.array(seed), "set_label": np.array(label),
        "set_split_settings": np.array([train_ratio, val_ratio, split_seed]),
        "set_randomize_smiles_seed": np.array(-1 if randomize_smiles_seed is None else randomize_smiles_seed),
        "set_randomized": randomized, "set_stratified": np.array(stratified), "set_min_ring": np.array(min_ring), **stratification,
    }


def evaluate_ensemble_sets(
    checkpoint: str,
    data_files: Sequence[str],
    weights: str,
    n: int = 200,
    seed: int = 0,
    split: str = "scaffold",
    subset: str = "test",
    labels: Optional[Sequence[str]] = None,
    bf16: bool = True,
    device: Optional[torch.device] = None,
    train_ratio: float = 0.9,
    val_ratio: float = 0.05,
    split_seed: int = 42,
    temperature: float = 1.0,
) -> Dict:
    """Conformer-ensemble metrics of one checkpoint on `n` seeded molecules per ensemble data set of one split.

    The molecules and media are chosen as during training (`ensembles.ensemble_eval_sets`, from `subset` rows instead
    of validation rows), so the same files, split and seed give the same cases for every checkpoint and `compare`
    pairs them by row index. A conditioned model samples each case under its medium and its file's source; an
    unconditioned one (e.g. a pretraining checkpoint) the same distribution in every medium.

    Args:
        checkpoint: model checkpoint (or weights-only snapshot).
        data_files: preprocessed files (mol3d may be included; only ensemble data sets are scored).
        weights: "raw" or "ema".
        n: molecules per data set.
        seed: molecule selection and sampling seed.
        split, subset, train_ratio, val_ratio, split_seed: as `build_molecule_set`.
        labels: data sets to score (default: every ensemble data set).
        bf16: generate under bf16 autocast.
        device: default CPU.
        temperature: sampling temperature (recorded; `compare` refuses results of different temperatures).
    Returns:
        {"summary": {label: metrics}, "rows": [per molecule, with "label"], "inputs": {...}}.
    Raises:
        ValueError: mode or atom order of the files differ from the checkpoint's, or an unknown subset.
    """
    if subset not in SPLIT_NAMES:
        raise ValueError(f"subset must be one of {SPLIT_NAMES}, got {subset!r}")
    device = device or torch.device("cpu")
    model, configs = load_model_from_checkpoint(checkpoint, device, weights=weights)
    data_cfg = configs["data"]
    tokenizer = SequenceTokenizer(data_cfg["vocab_file"], data_cfg["mode"])
    data = RaggedInternalCoords.load(data_files)
    if (data.mode, data.atom_order) != (tokenizer.mode, model.cfg.atom_order):
        raise ValueError(f"files are {data.mode} / {data.atom_order}, {checkpoint} is {tokenizer.mode} / {model.cfg.atom_order}")
    cfg = {"data_files": list(data_files), "split": split, "train_ratio": train_ratio, "val_ratio": val_ratio,
           "split_seed": split_seed, "n_total": len(data)}
    rows = splits_for_config(data, cfg)[subset]
    condition = (model.cfg.condition_media, model.cfg.condition_sources) if model.cfg.conditioned else None
    graph_max_hop = model.cfg.graph_max_hop if model.cfg.graph_bias else None
    make = lambda r: InternalCoordsDataset(data, tokenizer, r, bool(data_cfg.get("exclude_hydrogens", False)),  # noqa: E731
                                           model.cfg.max_atoms, model.cfg.max_tokens, graph_max_hop, condition,
                                           ring_targets=model.cfg.decoder_inputs >= 3)
    sets = ensemble_eval_sets(data, rows, n, seed, make)
    summary, all_rows = {}, []
    for label, (dataset, cases, delta) in sets.items():
        if labels and label not in labels:
            continue
        label_rows = ensemble_rows(model, dataset, cases, delta, device, bf16, seed, temperature=temperature)
        for row in label_rows:
            row["label"] = label
        summary[label] = {**finalize_ensemble_sums(sum_rows(label_rows)), "delta": delta}
        all_rows += label_rows
    loaded = configs["loaded"]
    inputs = {"checkpoint": checkpoint, "weights": loaded["weights"], "epoch": loaded["epoch"], "data_files": [os.path.basename(f) for f in data_files],
              "split": split, "subset": subset, "n": n, "seed": seed, "bf16": bf16, "temperature": temperature,
              "rmsd": "symmetric heavy-atom Kabsch",
              "conditioned": model.cfg.conditioned}
    return {"summary": summary, "rows": all_rows, "inputs": inputs}


SET_LABELS = ("tags", "tag_names", "weight")  # per-molecule labels of a stratified set, carried into every gen npz


def _set_labels(arrays: Dict[str, np.ndarray], n: int) -> Dict[str, np.ndarray]:
    """The stratified-set labels of the first n molecules (empty for an unstratified set)."""
    return {key: (arrays[key] if key == "tag_names" else arrays[key][:n]) for key in SET_LABELS if key in arrays}


def distinct_draws(xyz: np.ndarray, n_keep: int, threshold: float) -> Tuple[np.ndarray, int, np.ndarray]:
    """Up to `n_keep` mutually distinct conformers among draws, chosen greedily in draw order (round 17).

    A draw is kept when its fixed-order Kabsch RMSD (`zmatrix.kabsch_rmsd_matrix`, heavy atoms in sequence order, so
    symmetry-equivalent duplicates still count as distinct: a lower bound on the merging) to every kept draw is at least
    `threshold`. Draw order keeps the selection proportional to the model's distribution. When fewer than `n_keep`
    draws are distinct, the remaining slots take the first unused draws.

    Args:
        xyz: (D, n, 3) heavy-atom coordinates of the draws; draws with non-finite coordinates are never kept as distinct
            and fill slots only after every finite draw.
        n_keep: conformers to return (<= D).
        threshold: RMSD in Angstrom (> 0).
    Returns:
        (kept (n_keep,) draw indices, number of distinct draws kept, multiplicity (n_keep,): draws whose nearest distinct
        kept conformer is this one; 0 for fill-in slots).
    """
    valid = np.flatnonzero(np.isfinite(xyz).all(axis=(1, 2)))
    kept: List[int] = []
    for j in valid:  # RMSD only against the kept draws (at most n_keep per candidate), not the full D x D matrix
        if len(kept) == n_keep:
            break
        if not kept or kabsch_rmsd_matrix(xyz[j : j + 1], xyz[kept])[0].min() >= threshold:
            kept.append(int(j))
    n_distinct = len(kept)
    multiplicity = np.zeros(n_keep, dtype=np.int64)
    if n_distinct:
        nearest = np.argmin(kabsch_rmsd_matrix(xyz[valid], xyz[kept]), axis=1)
        multiplicity[:n_distinct] = np.bincount(nearest, minlength=n_distinct)
    used = set(kept)
    fill = [int(j) for j in valid if j not in used] + [j for j in range(len(xyz)) if j not in used and j not in set(valid.tolist())]
    kept += fill[: n_keep - n_distinct]  # finite duplicates first, non-finite draws last
    return np.asarray(kept, dtype=np.int64), n_distinct, multiplicity


def _keep_distinct(strings: Sequence[str], mode: str, atom_order: str, draws: np.ndarray, n_keep: int,
                   threshold: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`distinct_draws` per molecule of (n, D, atoms, 3) Z-matrix draws -> (n, n_keep, atoms, 3), n_distinct, multiplicity."""
    out = np.zeros((len(draws), n_keep) + draws.shape[2:], dtype=draws.dtype)
    n_distinct = np.zeros(len(draws), dtype=np.int64)
    multiplicity = np.zeros((len(draws), n_keep), dtype=np.int64)
    for k, string in enumerate(strings):
        frame = heavy_atom_frame(string, mode, atom_order)
        xyz = np.stack([heavy_cartesian(frame, z) for z in draws[k]])
        kept, n_distinct[k], multiplicity[k] = distinct_draws(xyz, n_keep, threshold)
        out[k] = draws[k][kept]
    return out, n_distinct, multiplicity


def generate_for_molecules(
    checkpoint: str,
    molecules: str,
    weights: str,
    data_files: Optional[Sequence[str]] = None,
    n_samples: int = 32,
    seed: int = 0,
    bf16: bool = True,
    limit: Optional[int] = None,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
    medium: Optional[str] = None,
    source: Optional[str] = None,
    temperature: float = 1.0,
    oversample: int = 1,
    distinct_rmsd: float = 0.0,
    kv_cache: bool = False,
) -> Dict[str, np.ndarray]:
    """Point-decode and sample one checkpoint on the molecules of an existing gen npz (same reference geometries).

    Generation goes through `inference.predict_geometries` / `sample_geometries` (strings only, as at inference).

    Args:
        checkpoint: model checkpoint.
        molecules: gen npz providing `indices`, `n_atoms`, `gold` (and `strings` if written by this function).
        weights: "ema" or "raw" (`training.load_model_from_checkpoint`; "ema" fails on checkpoints without EMA).
        data_files: files the npz indices refer to; required when the npz stores no strings (older npz files).
        n_samples: sampled conformers per molecule (0 or a regression phi head: none).
        seed: sampling seed.
        bf16: generate under bf16 autocast (training-time evaluation does); False: float32.
        limit: only the first N molecules.
        batch_size: rows (molecules x samples) per generate call.
        device: default CPU.
        medium, source: condition of a conditioned (fine-tuned) model, `inference.condition_ids` (None: vacuum,
            mol3d_b3lyp, the pretraining data's; "null": unknown). Recorded in the npz.
        temperature: sampling temperature (`model.generate`; the point decoding does not use it).
        oversample, distinct_rmsd: draw `oversample * n_samples` conformers and keep `n_samples` mutually distinct ones
            (`distinct_draws`, RMSD >= distinct_rmsd); defaults (1, 0) keep the plain i.i.d. draws.
        kv_cache: cached generation (`cached_generation`, same output up to rounding; recorded).
    Returns:
        arrays of the npz layout (module docstring), including the generation metadata; with distinct sampling also
        `n_distinct` (n,) and `multiplicity` (n, n_samples).
    Raises:
        ValueError: the checkpoint's mode differs from the molecules', a string does not give the
            reference's atom count, the npz has neither strings nor `data_files`, or EMA weights are missing.
    """
    if oversample < 1 or distinct_rmsd < 0 or (oversample > 1) != (distinct_rmsd > 0):
        raise ValueError(f"oversample {oversample} needs distinct_rmsd > 0 and vice versa (got {distinct_rmsd})")
    device = device or torch.device("cpu")
    model, configs = load_model_from_checkpoint(checkpoint, device, weights=weights)
    data_cfg = configs["data"]
    tokenizer = SequenceTokenizer(data_cfg["vocab_file"], data_cfg["mode"])
    exclude_hydrogens = bool(data_cfg.get("exclude_hydrogens", False))
    with np.load(molecules) as reference:
        arrays = {key: reference[key] for key in ("indices", "n_atoms", "gold", "strings", "mode", "atom_order") + SET_LABELS
                  if key in reference.files}
    n = len(arrays["indices"]) if limit is None else min(limit, len(arrays["indices"]))
    strings, mode, atom_order = _stored_or_read_strings(arrays, n, data_files)
    if mode != tokenizer.mode:
        raise ValueError(f"{checkpoint} is a {tokenizer.mode} model, the molecules are {mode}")
    gold, gold_atom_order = arrays["gold"][:n], atom_order
    if atom_order != model.cfg.atom_order:  # same molecules and reference geometries, in the model's sequence order
        gold = np.stack([reexpress_heavy_zmatrix(strings[k], mode, gold[k], atom_order, model.cfg.atom_order) for k in range(n)])
        atom_order = model.cfg.atom_order

    condition = condition_ids(model, medium, source)
    started = time.time()
    order = np.argsort(arrays["n_atoms"][:n], kind="stable")  # similar sizes per batch
    ordered = [strings[k] for k in order]
    point = np.zeros_like(gold, dtype=np.float32)
    for k, geometry in zip(order, predict_geometries(model, tokenizer, ordered, exclude_hydrogens, device, batch_size, bf16=bf16,
                                                          medium=medium, source=source, kv_cache=kv_cache)):
        if geometry.sequence.n_atoms != arrays["n_atoms"][k]:
            raise ValueError(f"{strings[k]!r} gives {geometry.sequence.n_atoms} atoms, the reference has {arrays['n_atoms'][k]} "
                             "(wrong data files or mode for these indices?)")
        point[k, : len(geometry.internal_coords)] = geometry.internal_coords
    n_samples = n_samples if model.cfg.phi_head != "regression" else 0
    samples = np.zeros((n, n_samples) + gold.shape[1:], dtype=np.float32)
    distinct = {}
    if n_samples:
        n_draws = n_samples * oversample
        draws = np.zeros((n, n_draws) + gold.shape[1:], dtype=np.float32)
        sampled = sample_geometries(model, tokenizer, ordered, n_draws, temperature=temperature, seed=seed,
                                    exclude_hydrogens=exclude_hydrogens, device=device, batch_size=batch_size, bf16=bf16,
                                    medium=medium, source=source, kv_cache=kv_cache)
        for k, geometries in zip(order, sampled):
            for s, geometry in enumerate(geometries):
                draws[k, s, : len(geometry.internal_coords)] = geometry.internal_coords
        if distinct_rmsd > 0:
            samples, n_distinct, multiplicity = _keep_distinct(strings, mode, atom_order, draws, n_samples, distinct_rmsd)
            distinct = {"n_distinct": n_distinct, "multiplicity": multiplicity}
        else:
            samples = draws[:, :n_samples]
    generation_s = time.time() - started
    loaded = configs["loaded"]
    return {
        "indices": arrays["indices"][:n], "n_atoms": arrays["n_atoms"][:n], "gold": gold, "point": point, "samples": samples,
        **_set_labels(arrays, n),
        "strings": np.array(strings), "mode": np.array(mode), "atom_order": np.array(atom_order),
        "checkpoint": np.array(checkpoint), "weights": np.array(loaded["weights"]), "epoch": np.array(loaded["epoch"]),
        "ema_updates": np.array(loaded["ema_updates"]), "bf16": np.array(bf16), "seed": np.array(seed),
        "gold_atom_order": np.array(gold_atom_order), "generation_s": np.array(generation_s),
        "temperature": np.array(temperature), "oversample": np.array(oversample), "distinct_rmsd": np.array(distinct_rmsd),
        "n_samples": np.array(n_samples), "batch_size": np.array(batch_size), "kv_cache": np.array(kv_cache), **distinct,
        **({"condition": np.array(condition_labels(model, condition))} if condition is not None else {}),
    }


def etkdg_mmff_conformers(string: str, mode: str, atom_order: str, n_conformers: int, seed: int) -> Tuple[np.ndarray, bool]:
    """Heavy-atom Z-matrices of ETKDGv3 conformers relaxed with MMFF94, in the decoder's sequence order.

    The molecule is the one scoring uses (`heavy_atom_frame`, so SMILES and SELFIES strings both work) with all
    hydrogens added; MMFF runs on every conformer (MMFF_MAX_ITERS); a molecule without MMFF parameters keeps its
    ETKDG geometries. One embedding retry with random initial coordinates if ETKDG returns no conformer.

    Args:
        string, mode, atom_order: the molecule and the sequence order of the output rows.
        n_conformers: conformers to embed (ETKDG may return fewer).
        seed: ETKDG random seed, >= 1 (seed 0 returned identical conformers, RUN_LOG 2026-10-04).
    Returns:
        (n_conformers, n_heavy, 3) float32 [r, theta, phi], rows past the returned conformers NaN;
        True if MMFF parameters existed (the geometries are MMFF minima).
    Raises:
        ValueError: seed < 1, or an unparsable string.
    """
    if seed < 1:
        raise ValueError(f"the ETKDG seed must be >= 1, got {seed}")
    frame = heavy_atom_frame(string, mode, atom_order)
    mol = Chem.AddHs(frame.mol)  # hydrogens appended: heavy atom k stays atom k
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, n_conformers, params))
    if not ids:
        params.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(mol, n_conformers, params))
    mmff = bool(ids) and AllChem.MMFFHasAllMoleculeParams(mol)
    if mmff:
        AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=MMFF_MAX_ITERS)
    out = np.full((n_conformers, frame.n_heavy, 3), np.nan, dtype=np.float32)
    for k, conformer_id in enumerate(ids):
        xyz = mol.GetConformer(conformer_id).GetPositions()[: frame.n_heavy]  # mol (string) atom order
        out[k] = cartesian_to_internal(xyz[frame.string_rank], frame.references)
    return out, mmff


def _baseline_job(job: Tuple) -> Tuple[np.ndarray, bool]:
    return etkdg_mmff_conformers(*job)


def baseline_for_molecules(
    molecules: str,
    data_files: Optional[Sequence[str]] = None,
    n_samples: int = 32,
    seed: int = 42,
    limit: Optional[int] = None,
    workers: int = 1,
    oversample: int = 1,
    distinct_rmsd: float = 0.0,
) -> Dict[str, np.ndarray]:
    """The RDKit ETKDG+MMFF baseline on the molecules of a gen npz, written as a gen npz for `score` and `compare`.

    `samples` are the conformers (`etkdg_mmff_conformers`) and `point` is the first one, so point = best-of-1, as in
    the 2026-10-09 audit (ETKDG has no single best guess; MMFF energies do not identify the DFT conformer). Indices,
    strings and reference geometries are those of the molecule npz, so the baseline pairs with every model scored on it.
    Conformers ETKDG did not return are NaN rows: `score` counts them in `n_rmsd_failures`, and best-of-N then takes the
    best of the conformers that exist (`n_conformers` says how many).

    Args:
        molecules: gen npz providing `indices`, `n_atoms`, `gold` (and `strings`).
        data_files: files the npz indices refer to; required when the npz stores no strings.
        n_samples: conformers per molecule (>= 1).
        seed: ETKDG random seed (>= 1), the same for every molecule.
        limit: only the first N molecules.
        workers: processes (one molecule per task).
        oversample, distinct_rmsd: embed `oversample * n_samples` conformers and keep `n_samples` distinct ones, the
            rule of `generate_for_molecules` (pair a distinct-sampled model only with a baseline under the same rule).
    Returns:
        arrays of the npz layout (module docstring); `checkpoint` / `baseline` name the method and RDKit version,
        `mmff` (n,) marks molecules relaxed with MMFF, `n_conformers` (n,) counts the embedded conformers.
    Raises:
        ValueError: n_samples < 1, seed < 1, or the npz has neither strings nor `data_files`.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if oversample < 1 or distinct_rmsd < 0 or (oversample > 1) != (distinct_rmsd > 0):
        raise ValueError(f"oversample {oversample} needs distinct_rmsd > 0 and vice versa (got {distinct_rmsd})")
    with np.load(molecules) as reference:
        arrays = {key: reference[key] for key in ("indices", "n_atoms", "gold", "strings", "mode", "atom_order") + SET_LABELS
                  if key in reference.files}
    n = len(arrays["indices"]) if limit is None else min(limit, len(arrays["indices"]))
    strings, mode, atom_order = _stored_or_read_strings(arrays, n, data_files)
    gold = arrays["gold"][:n]
    jobs = [(strings[k], mode, atom_order, n_samples * oversample, seed) for k in range(n)]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            results = pool.map(_baseline_job, jobs, chunksize=4)
    else:
        results = [_baseline_job(job) for job in jobs]
    draws = np.full((n, n_samples * oversample) + gold.shape[1:], np.nan, dtype=np.float32)  # hydrogen rows NaN (heavy-only scoring)
    for k, (conformers, _) in enumerate(results):
        draws[k, :, : conformers.shape[1]] = conformers
    distinct = {}
    if distinct_rmsd > 0:
        samples, n_distinct, multiplicity = _keep_distinct(strings, mode, atom_order, draws, n_samples, distinct_rmsd)
        distinct = {"n_distinct": n_distinct, "multiplicity": multiplicity}
    else:
        samples = draws
    method = f"{BASELINE_METHOD} (RDKit {rdBase.rdkitVersion}, MMFF maxIters {MMFF_MAX_ITERS})"
    return {
        "indices": arrays["indices"][:n], "n_atoms": arrays["n_atoms"][:n], "gold": gold, "point": samples[:, 0].copy(),
        **_set_labels(arrays, n),
        "samples": samples, "strings": np.array(strings), "mode": np.array(mode), "atom_order": np.array(atom_order),
        "checkpoint": np.array(BASELINE_METHOD), "baseline": np.array(method), "seed": np.array(seed),
        "mmff": np.array([mmff for _, mmff in results], dtype=bool),
        "n_conformers": np.array([int(np.isfinite(c[:, :, 0]).all(axis=1).sum()) for c, _ in results]),
        "oversample": np.array(oversample), "distinct_rmsd": np.array(distinct_rmsd), "n_samples": np.array(n_samples), **distinct,
    }


REFINE_TAU = 0.2  # Angstrom; closure-deviation gate of selection.py (fixed before the round-20 T10k readout)


def start_kind(source: str) -> str:
    """The source class of a start: "sample 3+mmff" -> "sample+mmff" (point, point+mmff, sample, sample+mmff, etkdg_mmff, none)."""
    if source.startswith("sample"):
        return "sample" + ("+mmff" if source.endswith("+mmff") else "")
    return source


def _graph_only(mol: Chem.Mol) -> Chem.Mol:
    """Heavy atoms with single, non-aromatic bonds and no charges: matches two spellings of one molecule by element and graph."""
    plain = Chem.RWMol(Chem.RemoveAllHs(mol, sanitize=False))
    for atom in plain.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNumRadicalElectrons(0)
    for bond in plain.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    return plain.GetMol()


def start_heavy_zmatrix(frame: HeavyAtomFrame, start_mol: Chem.Mol, sequence_order: bool = False) -> Optional[np.ndarray]:
    """(n_heavy, 3) heavy-atom Z-matrix in sequence order of a start molecule.

    sequence_order: the molecule is in the model's sequence order (a model candidate, as is or MMFF-repaired: heavy atoms
    first), read directly, so label-wise metrics (per-dihedral φ errors) stay valid. Otherwise (the ETKDG fallback) its heavy
    atoms are matched to the string's by element and bond graph; the match is one graph automorphism, so symmetric atoms may be
    permuted: symmetric RMSD is exact, label-wise metrics of those molecules are not. None if the graphs do not match."""
    if sequence_order:
        xyz = start_mol.GetConformer().GetPositions()[: frame.n_heavy]
        return cartesian_to_internal(xyz, frame.references)
    match = _graph_only(start_mol).GetSubstructMatch(_graph_only(frame.mol))
    if len(match) != frame.n_heavy:
        return None
    heavy = [a.GetIdx() for a in start_mol.GetAtoms() if a.GetAtomicNum() > 1]
    positions = start_mol.GetConformer().GetPositions()[heavy]  # RemoveAllHs keeps the heavy atoms in order
    xyz = positions[list(match)]  # string (frame.mol) order
    return cartesian_to_internal(xyz[frame.string_rank], frame.references)


def _passes_checks(geometry: PredictedGeometry, smiles: str) -> bool:
    """Topology and stereo of a geometry against its string (structure_checks; False for non-finite coordinates)."""
    mol = geometry.to_rdkit_mol()
    return bool(topology_matches(mol) and stereo_matches(mol, smiles))


def _start_job(job: Tuple) -> Tuple[Optional[np.ndarray], str, bool, bool, bool]:
    """One molecule: (start Z-matrix or None, source, start ok, gold passes the checks, raw point passes the checks)."""
    RDLogger.DisableLog("rdApp.*")
    string, mode, atom_order, gold, candidates, rule, fallback_seed = job
    parsed = parse_molecule(string, mode)
    sequence = build_atom_sequence(parsed, order=atom_order)
    smiles = reference_smiles(parsed)
    geometries = []
    for internal in [gold, *candidates]:
        internal = np.asarray(internal[: sequence.n_atoms], dtype=np.float64)
        geometries.append(PredictedGeometry(string, parsed, sequence, internal, internal_to_cartesian(internal, sequence.references)))
    gold_ok, point_ok = _passes_checks(geometries[0], smiles), _passes_checks(geometries[1], smiles)
    start = choose_start(string, smiles, geometries[1], geometries[2:], mode, atom_order, rule, fallback_seed)
    ok = start.mol is not None and start.topology_ok and start.stereo_ok
    model_source = start.source.startswith(("point", "sample"))  # built by to_rdkit_mol: sequence order
    zmatrix = start_heavy_zmatrix(heavy_atom_frame(string, mode, atom_order), start.mol, model_source) if ok else None
    return zmatrix, start.source, bool(ok and zmatrix is not None), gold_ok, point_ok


def starts_for_molecules(gen_file: str, n_samples: int = 32, rule: str = "gate_consensus", workers: int = 1,
                         limit: Optional[int] = None, fallback_seed: int = START_FALLBACK_SEED) -> Dict[str, np.ndarray]:
    """The start `inference.py --start` delivers, replayed on a stored generation (round 24): per molecule the point decoding
    and its first `n_samples` samples go through `inference.choose_start` (rule, MMFF repair, ETKDG fallback). No model is
    loaded, so the stored (bf16 by default) generation is what is measured.

    Args:
        gen_file: `generate` output with strings, all atoms (a model trained with hydrogens) and >= n_samples samples.
        n_samples: samples per molecule (inference.py --start_samples). A file of a deterministic φ head (`generate`
            recorded n_samples 0) uses none: every sample would equal the point; `start_samples` then records 0.
        rule: one of inference.START_RULES.
        workers: processes (one molecule per task).
        limit: only the first N molecules.
        fallback_seed: ETKDG seed of the fallback.
    Returns:
        the input arrays with `point` = the start's heavy-atom Z-matrix in sequence order (hydrogen rows NaN; NaN for a
        molecule without a checked start, scored as a failure), no samples, and `start_source` (n,), `start_source_kind` (n,),
        `start_ok` (n,) bool, `start_rule`, `start_samples`, `start_fallback_seed`, and the validity counts of the former
        analysis/start_validity.py: `start_gold_ok` (n,) bool (the reference passes the topology / stereo checks; False when
        its hydrogen rows are not stored, e.g. a model of another atom order) and `start_point_ok` (n,) bool (the raw point
        decoding passes them).
    Raises:
        ValueError: an unknown rule, n_samples < 0, a file without strings, fewer stored samples than n_samples, or a
            heavy-atom-only generation (starts need every hydrogen).
    """
    if rule not in START_RULES:
        raise ValueError(f"rule must be one of {START_RULES}, got {rule!r}")
    if n_samples < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples}")
    with np.load(gen_file) as gen:
        arrays = {key: gen[key] for key in gen.files}
    if "strings" not in arrays:
        raise ValueError(f"{gen_file} stores no strings (starts need generate output)")
    stored = arrays.get("samples", np.zeros((len(arrays["point"]), 0) + arrays["point"].shape[1:], dtype=np.float32))
    if int(arrays.get("n_samples", -1)) == 0 and stored.shape[1] == 0:
        n_samples = 0  # deterministic φ head (generate stores no samples): --start would rank n copies of the point
    if stored.shape[1] < n_samples:
        raise ValueError(f"{gen_file} holds {stored.shape[1]} samples, {n_samples} requested")
    n = len(arrays["indices"]) if limit is None else min(limit, len(arrays["indices"]))
    arrays = {key: (value[:n] if value.ndim and len(value) == len(arrays["indices"]) else value) for key, value in arrays.items()}
    mode, atom_order = str(arrays["mode"]), str(arrays["atom_order"])
    strings = [str(s) for s in arrays["strings"]]
    for k, string in enumerate(strings[: min(n, 20)]):  # a heavy-only file has n_atoms == n_heavy
        if int(arrays["n_atoms"][k]) != build_atom_sequence(parse_molecule(string, mode), order=atom_order).n_atoms:
            raise ValueError(f"{gen_file}: molecule {k} has {arrays['n_atoms'][k]} atoms in the file, its string more "
                             "(a heavy-atom-only generation; starts need every hydrogen)")
    jobs = [(strings[k], mode, atom_order, arrays["gold"][k], np.concatenate([arrays["point"][k][None], stored[k, :n_samples]]),
             rule, fallback_seed) for k in range(n)]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            results = pool.map(_start_job, jobs, chunksize=4)
    else:
        results = [_start_job(job) for job in jobs]
    point = np.full_like(arrays["point"], np.nan)
    for k, (zmatrix, _, ok, _, _) in enumerate(results):
        if ok:
            point[k, : len(zmatrix)] = zmatrix
    sources = [result[1] for result in results]
    arrays.update(point=point, samples=np.zeros((n, 0) + point.shape[1:], dtype=np.float32), n_samples=np.array(0),
                  start_source=np.array(sources), start_source_kind=np.array([start_kind(s) for s in sources]),
                  start_ok=np.array([result[2] for result in results], dtype=bool), start_rule=np.array(rule),
                  start_gold_ok=np.array([result[3] for result in results], dtype=bool),
                  start_point_ok=np.array([result[4] for result in results], dtype=bool),
                  start_samples=np.array(n_samples), start_fallback_seed=np.array(fallback_seed),
                  start_from=np.array(os.path.abspath(gen_file)))
    arrays.pop("tf", None)  # the teacher-forced estimate belongs to the original point
    return arrays


def _score_job(job: Tuple) -> Dict:
    return score_molecule(*job)


def score_generated(gen_file: str, data_files: Optional[Sequence[str]] = None, limit: Optional[int] = None, workers: int = 1) -> Dict:
    """Score a generated-geometry npz (layout in the module docstring); returns {"summary", "rows", "inputs"}."""
    with np.load(gen_file) as gen:
        keys = ("indices", "n_atoms", "gold", "point", "tf", "samples", "strings", "mode", "atom_order", "tags", "tag_names",
                "weight") + GENERATION_METADATA
        arrays = {key: gen[key] for key in keys if key in gen.files}
    n = len(arrays["indices"]) if limit is None else min(limit, len(arrays["indices"]))
    strings, mode, atom_order = _stored_or_read_strings(arrays, n, data_files)
    samples = arrays.get("samples")
    if samples is not None and samples.shape[1] == 0:
        samples = None
    jobs = [
        (strings[k], mode, atom_order, arrays["gold"][k], arrays["point"][k],
         samples[k] if samples is not None else None,
         arrays["tf"][k] if "tf" in arrays else None, int(arrays["n_atoms"][k]))
        for k in range(n)
    ]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            rows = pool.map(_score_job, jobs, chunksize=4)
    else:
        rows = [_score_job(job) for job in jobs]
    for k, row in enumerate(rows):
        row["index"] = int(arrays["indices"][k])
        if "tags" in arrays:  # a stratified molecule set (build_molecule_set(stratified=True))
            row["tags"] = [str(name) for name in arrays["tag_names"][arrays["tags"][k]]]
            row["weight"] = float(arrays["weight"][k])
    inputs = {"gen_file": gen_file, "data_files": list(data_files or []), "limit": limit, "mode": mode, "atom_order": atom_order,
              **{key: arrays[key].item() for key in GENERATION_METADATA if key in arrays}}
    return {"summary": summarize(rows), "rows": rows, "inputs": inputs}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    molecules = commands.add_parser("molecules", help="Write a versioned molecule set (seeded rows of one split) as a gen npz")
    molecules.add_argument("--data_files", nargs="+", required=True, help="Preprocessed files, in the training run's order")
    molecules.add_argument("--split", choices=SPLIT_METHODS, default="scaffold")
    molecules.add_argument("--subset", choices=SPLIT_NAMES, default="test")
    molecules.add_argument("--n", type=int, default=1000, help="Molecules (fewer if the subset is smaller)")
    molecules.add_argument("--seed", type=int, default=0, help="Row selection seed")
    molecules.add_argument("--label", default="mol3d", help="Data set (single-structure sets only)")
    molecules.add_argument("--train_ratio", type=float, default=0.9, help="source / position splits, as train.py")
    molecules.add_argument("--val_ratio", type=float, default=0.05)
    molecules.add_argument("--split_seed", type=int, default=42, help="source / position splits: train.py --seed")
    molecules.add_argument("--stratified", action="store_true",
                           help="Stratified over chemistry-space subsets (CHEMISTRY_TAGS) instead of uniform; SMILES")
    molecules.add_argument("--min_per_tag", type=int, default=300, help="Stratified: molecules per tag at least (or all it has)")
    molecules.add_argument("--min_ring", type=int, default=0,
                           help="Only molecules whose largest ring has >= this many atoms (round 24 macrocycle set; 0: all)")
    molecules.add_argument("--workers", type=int, default=1, help="Processes for the pool's tags (--stratified) and ring sizes (--min_ring)")
    molecules.add_argument("--randomize_smiles_seed", type=int, default=None,
                           help="Write the molecules under random SMILES (robustness to the input string; SMILES only)")
    molecules.add_argument("--output", required=True)
    ensembles = commands.add_parser("ensembles", help="Conformer-ensemble metrics of one checkpoint on the test molecules")
    ensembles.add_argument("checkpoint")
    ensembles.add_argument("--data_files", nargs="+", required=True, help="Preprocessed files, in the training run's order")
    ensembles.add_argument("--weights", choices=WEIGHT_SETS, required=True)
    ensembles.add_argument("--n", type=int, default=200, help="Molecules per ensemble data set")
    ensembles.add_argument("--seed", type=int, default=0, help="Molecule selection and sampling seed")
    ensembles.add_argument("--split", choices=SPLIT_METHODS, default="scaffold")
    ensembles.add_argument("--subset", choices=SPLIT_NAMES, default="test")
    ensembles.add_argument("--labels", nargs="*", default=None, help="Data sets to score (default: all ensemble sets)")
    ensembles.add_argument("--train_ratio", type=float, default=0.9)
    ensembles.add_argument("--val_ratio", type=float, default=0.05)
    ensembles.add_argument("--split_seed", type=int, default=42)
    ensembles.add_argument("--no_bf16", action="store_true")
    ensembles.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    ensembles.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ensembles.add_argument("--output", required=True)
    generate = commands.add_parser("generate", help="Generate geometries with one checkpoint for the molecules of a gen npz")
    generate.add_argument("checkpoint")
    generate.add_argument("--molecules", required=True, help="Existing gen npz: its molecules and reference geometries are used")
    generate.add_argument("--weights", choices=WEIGHT_SETS, required=True, help="Weight set of the checkpoint")
    generate.add_argument("--output", required=True, help="npz to write")
    generate.add_argument("--data_files", nargs="+", default=None,
                          help="Files the indices refer to, in order (required for npz files without stored strings)")
    generate.add_argument("--n_samples", type=int, default=32)
    generate.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (the point decoding ignores it)")
    generate.add_argument("--kv_cache", action="store_true", help="Cached generation (cached_generation.py; same output up to rounding)")
    generate.add_argument("--oversample", type=int, default=1, help="Draw oversample x n_samples, keep n_samples distinct (with --distinct_rmsd)")
    generate.add_argument("--distinct_rmsd", type=float, default=0.0, help="Minimum heavy-atom RMSD (A) between kept samples; 0: i.i.d. draws")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--no_bf16", action="store_true", help="Generate in float32 instead of under bf16 autocast")
    generate.add_argument("--limit", type=int, default=None, help="Only the first N molecules")
    generate.add_argument("--batch_size", type=int, default=256, help="Rows (molecules x samples) per generate call")
    generate.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    generate.add_argument("--medium", default=None, help="Conditioned models: medium (default vacuum; 'null': unknown)")
    generate.add_argument("--source", default=None, help="Conditioned models: geometry source (default mol3d_b3lyp in vacuum, "
                                                         "null with another medium; 'null': unknown)")
    baseline = commands.add_parser("baseline", help="RDKit ETKDG+MMFF conformers for the molecules of a gen npz, as a gen npz")
    baseline.add_argument("--molecules", required=True, help="Existing gen npz (e.g. from `molecules`): its molecules and references")
    baseline.add_argument("--output", required=True, help="npz to write (score it with `score`)")
    baseline.add_argument("--data_files", nargs="+", default=None, help="Files the indices refer to (npz files without strings)")
    baseline.add_argument("--n_samples", type=int, default=32, help="Conformers per molecule; point = the first")
    baseline.add_argument("--seed", type=int, default=42, help="ETKDG random seed (>= 1)")
    baseline.add_argument("--limit", type=int, default=None, help="Only the first N molecules")
    baseline.add_argument("--workers", type=int, default=1, help="Processes")
    baseline.add_argument("--oversample", type=int, default=1, help="Embed oversample x n_samples, keep n_samples distinct (as generate)")
    baseline.add_argument("--distinct_rmsd", type=float, default=0.0, help="Minimum heavy-atom RMSD (A) between kept conformers")
    score = commands.add_parser("score", help="Score a generated-geometry npz against the reference geometries")
    score.add_argument("gen_file", help="npz with indices, n_atoms, gold, point[, tf, samples]")
    score.add_argument("--data_files", nargs="+", default=None,
                       help="Preprocessed files the npz indices refer to, in order (only for npz files without strings)")
    score.add_argument("--output", default=None, help="Write summary and per-molecule rows to this JSON file")
    score.add_argument("--limit", type=int, default=None, help="Score only the first N molecules")
    score.add_argument("--workers", type=int, default=1, help="Processes for the RMSD computation")
    starts = commands.add_parser("starts", help="Replay inference.py --start on a stored generation (the delivered start)")
    starts.add_argument("gen_file", help="gen npz with strings and samples (generate output, all atoms)")
    starts.add_argument("--output", required=True, help="gen npz whose point is the start (score and compare it as usual)")
    starts.add_argument("--n_samples", type=int, default=32, help="Samples per molecule (inference.py --start_samples)")
    starts.add_argument("--rule", choices=START_RULES, default=DEFAULT_START_RULE,
                        help="inference.py --start_rule (default the same)")
    starts.add_argument("--workers", type=int, default=1, help="Processes")
    starts.add_argument("--limit", type=int, default=None, help="Only the first N molecules")
    compare = commands.add_parser("compare", help="Paired differences A - B of two score JSON files (same molecules)")
    compare.add_argument("score_a")
    compare.add_argument("score_b")
    compare.add_argument("--output", default=None, help="Write the comparison to this JSON file")
    compare.add_argument("--allow_mismatch", action="store_true", help="Pair scores made with different sampling settings")
    return p.parse_args(argv)


def main(argv=None) -> Dict:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args(argv)
    if args.command == "molecules":
        arrays = build_molecule_set(args.data_files, args.split, args.subset, args.n, args.seed, args.label,
                                    args.train_ratio, args.val_ratio, args.split_seed, args.randomize_smiles_seed,
                                    args.stratified, args.min_per_tag, args.workers, args.min_ring)
        np.savez_compressed(args.output, **arrays)
        rewritten = "" if args.randomize_smiles_seed is None else f", {int(arrays['set_randomized'].sum())} under random SMILES"
        smallest = int(arrays["n_atoms"].min(initial=10**9)) if len(arrays["n_atoms"]) else 0
        print(f"written {args.output}: {len(arrays['indices'])} {args.label} molecules of the {args.split} {args.subset} split "
              f"(seed {args.seed}){rewritten}, atoms {smallest}-"
              f"{int(arrays['n_atoms'].max(initial=0))}")
        return arrays
    if args.command == "ensembles":
        result = evaluate_ensemble_sets(args.checkpoint, args.data_files, args.weights, args.n, args.seed, args.split,
                                        args.subset, args.labels, not args.no_bf16, torch.device(args.device),
                                        args.train_ratio, args.val_ratio, args.split_seed, args.temperature)
        with open(args.output, "w") as f:
            json.dump(result, f)
        for label, metrics in result["summary"].items():
            print(label, json.dumps({k: round(v, 4) for k, v in metrics.items()}))
        print(f"written {args.output}")
        return result
    if args.command == "generate":
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        arrays = generate_for_molecules(
            args.checkpoint, args.molecules, args.weights, args.data_files, args.n_samples, args.seed, not args.no_bf16,
            args.limit, args.batch_size, device, args.medium, args.source, args.temperature, args.oversample, args.distinct_rmsd, args.kv_cache,
        )
        np.savez_compressed(args.output, **arrays)
        # peak over checkpoint loading and generation: the number that must fit the inference GPU (DESIGN §8)
        memory = (f", peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB allocated / "
                  f"{torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB reserved" if device.type == "cuda" else "")
        print(f"written {args.output}: {len(arrays['indices'])} molecules, {arrays['samples'].shape[1]} samples, "
              f"weights {arrays['weights']}, epoch {arrays['epoch']}, bf16 {bool(arrays['bf16'])}, "
              f"batch {args.batch_size} rows{memory}")
        return arrays
    if args.command == "baseline":
        arrays = baseline_for_molecules(args.molecules, args.data_files, args.n_samples, args.seed, args.limit, args.workers,
                                        args.oversample, args.distinct_rmsd)
        np.savez_compressed(args.output, **arrays)
        print(f"written {args.output}: {len(arrays['indices'])} molecules, {args.n_samples} conformers, {arrays['baseline']}, "
              f"seed {args.seed}; MMFF {int(arrays['mmff'].sum())}, fewer conformers for {int((arrays['n_conformers'] < args.n_samples).sum())}, "
              f"none for {int((arrays['n_conformers'] == 0).sum())}")
        return arrays
    if args.command == "starts":
        arrays = starts_for_molecules(args.gen_file, args.n_samples, args.rule, args.workers, args.limit)
        np.savez_compressed(args.output, **arrays)
        counts = {str(k): int(v) for k, v in zip(*np.unique(arrays["start_source_kind"], return_counts=True))}
        gold_ok = arrays["start_gold_ok"]
        print(f"written {args.output}: {len(arrays['indices'])} molecules, rule {args.rule}, {args.n_samples} samples; sources "
              f"{counts}; without a checked start {int((~arrays['start_ok']).sum())}; of the {int(gold_ok.sum())} whose reference "
              f"passes the checks: point invalid {int((gold_ok & ~arrays['start_point_ok']).sum())}, start invalid "
              f"{int((gold_ok & ~arrays['start_ok']).sum())}")
        return arrays
    if args.command == "compare":
        with open(args.score_a) as f_a, open(args.score_b) as f_b:
            result = compare_scores(json.load(f_a), json.load(f_b), allow_mismatch=args.allow_mismatch)
        print(f"A = {args.score_a}\nB = {args.score_b}\n{result['n_common']} common molecules "
              f"(only A {result['n_only_a']}, only B {result['n_only_b']})")
        print(f"{'metric':28s} {'n':>5s} {'A':>8s} {'B':>8s} {'A - B':>8s} {'s.e.':>7s} {'A better':>8s} {'weighted':>9s} {'s.e.':>7s}")
        for name, m in result["metrics"].items():
            weighted = f" {m['mean_diff_weighted']:+9.4f} {m['se_weighted']:7.4f}" if "mean_diff_weighted" in m else ""
            print(f"{name:28s} {m['n']:5d} {m['mean_a']:8.4f} {m['mean_b']:8.4f} {m['mean_diff']:+8.4f} {m['se']:7.4f} {m['a_better']:8.3f}{weighted}")
        for note in result["notes"]:
            print(f"note: {note}")
        print("s.e. covers molecule sampling only, not training seed or epoch snapshot (raw snapshots of one run differ by "
              "up to ~0.1 A point RMSD, RUN_LOG 2026-10-12)")
        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=1)
        return result
    result = score_generated(args.gen_file, args.data_files, args.limit, args.workers)
    print(json.dumps(result["summary"], indent=1))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f)
        print(f"written {args.output}")
    return result


if __name__ == "__main__":
    main()
