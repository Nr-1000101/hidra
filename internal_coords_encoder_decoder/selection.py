#!/usr/bin/env python
"""Reference-free selection among a molecule's generated geometries (study S, E23).

The best of 8 samples, picked with the reference, beats the point decoding by ~0.3 A on T10k (weighted 0.346 vs 0.666 A, 3
seeds): the sampled distribution often contains a better geometry than the point decoding. Every candidate of a molecule (the
point decoding and its samples, from a gen npz of evaluate.py generate) gets gold-free features:

    clash      heavy-atom pairs >= CLASH_MIN_BONDS bonds apart closer than CLASH_DISTANCE (evaluate.has_clash's rule), counted
    closure    largest ring-closure bond deviation (evaluate.closure_deviation)
    consensus  mean heavy-atom Kabsch RMSD to the other candidates (label-wise, no symmetry): the medoid of the candidates

and a rule picks one (pre-registered, EXPERIMENTS.md study S; candidates with a non-finite feature are never picked):
    consensus       the lowest consensus RMSD
    gate_consensus  the lowest consensus RMSD among the candidates without a clash and with closure <= evaluate.REFINE_TAU
                    (all candidates if none passes)
E23 (3 seeds, point + 32 samples): consensus -0.022 A, gate_consensus -0.024 A on the T10k point RMSD, both beyond the bound.
The other rules of the study (the gate alone, the generator's log likelihood and their combination) did not pass; they stay on
the branch `refiner` (commit 3ddb975). `inference.predict_starts` ranks a molecule's candidates with `gate_consensus_order`.
`select` writes a gen npz whose point is the chosen candidate and that holds no samples, so evaluate.py score / compare pair it
with the point decoding of the original file (same molecules, same settings).

Usage:
    python selection.py features results/<dir>/gen_<run>_T10k.npz --output results/<dir>/features_<run>_T10k.npz --workers 7 \
        [--max_samples 8]
    python selection.py select results/<dir>/gen_<run>_T10k.npz results/<dir>/features_<run>_T10k.npz --rule gate_consensus \
        --output results/<dir>/gen_<run>_T10k_sel.npz
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
from rdkit import RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import CLASH_DISTANCE, CLASH_MIN_BONDS, REFINE_TAU, closure_deviation, heavy_atom_frame, heavy_cartesian  # noqa: E402
from zmatrix import kabsch_rmsd_matrix  # noqa: E402

RULES = ("consensus", "gate_consensus")
GEOMETRY_FEATURES = ("n_clash", "closure_dev", "consensus_rmsd")


def candidates_of(arrays: Dict[str, np.ndarray], max_samples: Optional[int] = None) -> np.ndarray:
    """(n, 1 + S, atoms, 3): the point decoding (candidate 0) and the samples of a gen npz (the first `max_samples` only)."""
    samples = arrays.get("samples", np.zeros((len(arrays["point"]), 0) + arrays["point"].shape[1:], dtype=np.float32))
    if max_samples is not None:
        if max_samples < 0 or max_samples > samples.shape[1]:
            raise ValueError(f"max_samples must be in [0, {samples.shape[1]}], got {max_samples}")
        samples = samples[:, :max_samples]
    return np.concatenate([arrays["point"][:, None], samples], axis=1)


def geometry_features(string: str, mode: str, atom_order: str, candidates: np.ndarray) -> Dict[str, np.ndarray]:
    """Gold-free geometric features of one molecule's candidates.

    Args:
        string, mode, atom_order: the molecule and its sequence order.
        candidates: (C, >= n_heavy, 3) Z-matrices in sequence order.
    Returns:
        {"n_clash": (C,) clashing heavy-atom pairs, "closure_dev": (C,) A, "consensus_rmsd": (C,) mean Kabsch RMSD to the
        other candidates (0 with one candidate or <= 2 heavy atoms)}; NaN for a candidate with non-finite coordinates.
    """
    frame = heavy_atom_frame(string, mode, atom_order)
    xyz = np.stack([heavy_cartesian(frame, c) for c in candidates])  # (C, n_heavy, 3)
    finite = np.isfinite(xyz).all(axis=(1, 2))
    far = np.triu(frame.topological_distance >= CLASH_MIN_BONDS, k=1)
    n_clash = np.full(len(xyz), np.nan)
    closure = np.full(len(xyz), np.nan)
    for c in np.flatnonzero(finite):
        distances = np.linalg.norm(xyz[c][:, None] - xyz[c][None], axis=-1)
        n_clash[c] = float((distances[far] < CLASH_DISTANCE).sum())
        closure[c] = closure_deviation(frame, xyz[c])
    consensus = np.full(len(xyz), np.nan)
    good = np.flatnonzero(finite)
    if len(good) == 1 or frame.n_heavy <= 2:
        consensus[good] = 0.0
    elif len(good) > 1:
        rmsd = kabsch_rmsd_matrix(xyz[good], xyz[good])
        consensus[good] = (rmsd.sum(axis=1) - np.diag(rmsd)) / (len(good) - 1)
    return {"n_clash": n_clash, "closure_dev": closure, "consensus_rmsd": consensus}


def _features_job(job: Tuple) -> Dict[str, np.ndarray]:
    return geometry_features(*job)


def compute_features(gen_file: str, workers: int = 1, limit: Optional[int] = None,
                     max_samples: Optional[int] = None) -> Dict[str, np.ndarray]:
    """GEOMETRY_FEATURES (n, C) of every candidate (the point and the first `max_samples` samples); plus `indices` and metadata.

    Raises:
        ValueError: an npz without strings, or max_samples outside [0, samples in the file].
    """
    with np.load(gen_file) as gen:
        arrays = {key: gen[key] for key in gen.files}
    if "strings" not in arrays:
        raise ValueError(f"{gen_file} stores no strings (evaluate.py generate output needed)")
    n = len(arrays["indices"]) if limit is None else min(limit, len(arrays["indices"]))
    arrays = {key: (value[:n] if value.ndim and len(value) == len(arrays["indices"]) else value) for key, value in arrays.items()}
    candidates = candidates_of(arrays, max_samples)
    mode, atom_order = str(arrays["mode"]), str(arrays["atom_order"])
    started = time.time()
    jobs = [(str(arrays["strings"][k]), mode, atom_order, candidates[k]) for k in range(n)]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            rows = pool.map(_features_job, jobs, chunksize=8)
    else:
        rows = [_features_job(job) for job in jobs]
    out = {name: np.stack([row[name] for row in rows]) if rows else np.zeros((0, candidates.shape[1])) for name in GEOMETRY_FEATURES}
    return {**out, "indices": arrays["indices"], "gen_file": np.array(os.path.abspath(gen_file)),
            "geometry_s": np.array(time.time() - started), "max_samples": np.array(candidates.shape[1] - 1),
            "clash_distance": np.array(CLASH_DISTANCE), "clash_min_bonds": np.array(CLASH_MIN_BONDS), "gate_tau": np.array(REFINE_TAU)}


def gate_passes(n_clash: np.ndarray, closure_dev: np.ndarray, tau: float = REFINE_TAU) -> np.ndarray:
    """Candidates with finite features, no clash and closure deviation <= tau (any shape)."""
    return np.isfinite(n_clash) & np.isfinite(closure_dev) & (n_clash == 0) & (closure_dev <= tau)


def select_candidates(features: Dict[str, np.ndarray], rule: str, tau: float = REFINE_TAU) -> np.ndarray:
    """(n,) index of the chosen candidate per molecule (0 = the point decoding) under one of RULES (module docstring).

    Raises:
        ValueError: unknown rule.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    clash, closure, consensus = features["n_clash"], features["closure_dev"], features["consensus_rmsd"]
    usable = np.isfinite(clash) & np.isfinite(closure) & np.isfinite(consensus)
    if rule == "gate_consensus":
        passes = gate_passes(clash, closure, tau) & usable
        usable = np.where(passes.any(axis=1, keepdims=True), passes, usable)
    choice = np.argmin(np.where(usable, consensus, np.inf), axis=1)
    return np.where(usable.any(axis=1), choice, 0)


def gate_consensus_order(features: Dict[str, np.ndarray], tau: float = REFINE_TAU) -> np.ndarray:
    """One molecule's candidates (features of shape (C,)) in gate_consensus preference: the candidates that pass the gate by
    consensus RMSD, then the others by consensus RMSD, then those with a non-finite feature (in index order); ties keep the
    index order, so the point comes first among equals. The first entry is `select_candidates(..., "gate_consensus")`."""
    clash, closure, consensus = features["n_clash"], features["closure_dev"], features["consensus_rmsd"]
    usable = np.isfinite(clash) & np.isfinite(closure) & np.isfinite(consensus)
    group = np.where(gate_passes(clash, closure, tau) & usable, 0, np.where(usable, 1, 2))
    return np.lexsort((np.arange(len(group)), np.where(usable, consensus, 0.0), group))


def write_selection(gen_file: str, features: Dict[str, np.ndarray], rule: str) -> Dict[str, np.ndarray]:
    """The gen npz arrays with `point` = the chosen candidate and no samples; adds `selection_rule`, `selected` (n,).

    Raises:
        ValueError: features of other molecules than the gen npz.
    """
    with np.load(gen_file) as gen:
        arrays = {key: gen[key] for key in gen.files}
    n = len(features["indices"])
    if not np.array_equal(arrays["indices"][:n], features["indices"]):
        raise ValueError(f"the features belong to other molecules than {gen_file}")
    arrays = {key: (value[:n] if value.ndim and len(value) == len(arrays["indices"]) else value) for key, value in arrays.items()}
    chosen = select_candidates(features, rule)
    candidates = candidates_of(arrays, features["n_clash"].shape[1] - 1)
    arrays["point"] = candidates[np.arange(n), chosen]
    arrays["samples"] = np.zeros((n, 0) + arrays["point"].shape[1:], dtype=np.float32)
    arrays.update(n_samples=np.array(0), selection_rule=np.array(rule), selected=chosen.astype(np.int64),
                  selection_candidates=np.array(candidates.shape[1]), selected_from=np.array(os.path.abspath(gen_file)))
    return arrays


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    feats = commands.add_parser("features", help="Gold-free features of every candidate of a gen npz")
    feats.add_argument("gen_file")
    feats.add_argument("--output", required=True)
    feats.add_argument("--workers", type=int, default=1)
    feats.add_argument("--limit", type=int, default=None)
    feats.add_argument("--max_samples", type=int, default=None, help="Candidates = the point and the first k samples (default: all)")
    sel = commands.add_parser("select", help="Write the chosen candidate per molecule as the point of a gen npz")
    sel.add_argument("gen_file")
    sel.add_argument("features")
    sel.add_argument("--rule", choices=RULES, required=True)
    sel.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv=None):
    RDLogger.DisableLog("rdApp.*")
    args = parse_args(argv)
    if args.command == "features":
        out = compute_features(args.gen_file, args.workers, args.limit, args.max_samples)
        np.savez_compressed(args.output, **out)
        print(f"written {args.output}: {len(out['indices'])} molecules x {out['n_clash'].shape[1]} candidates, geometry "
              f"{float(out['geometry_s']):.0f} s")
        return out
    with np.load(args.features) as f:
        features = {key: f[key] for key in f.files}
    arrays = write_selection(args.gen_file, features, args.rule)
    np.savez_compressed(args.output, **arrays)
    share = float((arrays["selected"] != 0).mean()) if len(arrays["selected"]) else 0.0
    print(f"written {args.output}: rule {args.rule}, a sample replaces the point for {100 * share:.1f} % of "
          f"{len(arrays['selected'])} molecules")
    return arrays


if __name__ == "__main__":
    main()
