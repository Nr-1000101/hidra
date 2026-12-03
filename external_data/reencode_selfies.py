#!/usr/bin/env python
"""Rewrite the `selfies` column of mol3d-format HDF5 files as isomeric SELFIES (stereo included).

Until 2026-10-04 every SELFIES (mol3d notebook, converters) was encoded from the non-stereo SMILES, so a
SELFIES model never saw R/S or E/Z (48-64 % of mol3d molecules carry stereo). This script encodes each
row's isomeric `smiles` with `molecule_graph.smiles_to_selfies` (round-trip verified) under the mol3d
SELFIES constraints, and changes each file in place:

    selfies            (n,) str   isomeric SELFIES; "" where no faithful SELFIES exists
    selfies_status     (n,) int8  0 exact, 1 rerooted, 2 non-tetrahedral stereo removed, -1 failed
    selfies_nostereo   (n,) str   the previous column, moved (not copied) on the first run only

Re-running is safe: the old column is kept once and `selfies` / `selfies_status` are rewritten.
`preprocess.py --mode selfies` must be rerun on rewritten files (a failed row has an empty string and
fails parsing there, so it is skipped and counted).

Usage:
    python reencode_selfies.py ../mol3d_data/mol3d_mil1.h5 ... /scratch/.../external/geom_drugs.h5 --n_workers 64
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from collections import Counter

import h5py
import numpy as np
import selfies as sf

from common import apply_to_each, ordered_parallel_map  # also applies the mol3d SELFIES constraints

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "internal_coords_encoder_decoder"))
from molecule_graph import SELFIES_EXACT, SELFIES_NON_TETRAHEDRAL_REMOVED, SELFIES_REROOTED, smiles_to_selfies  # noqa: E402

STATUS_CODES = {SELFIES_EXACT: 0, SELFIES_REROOTED: 1, SELFIES_NON_TETRAHEDRAL_REMOVED: 2}
FAILED = -1


def encode_one(smiles: str) -> tuple[str, int]:
    """(selfies, status code) for one SMILES; ("", FAILED) if no faithful SELFIES exists."""
    try:
        selfies, how = smiles_to_selfies(smiles)
        return selfies, STATUS_CODES[how]
    except ValueError:
        return "", FAILED


def reencode_file(path: str, n_workers: int, chunk_size: int = 500) -> dict:
    """Rewrite `selfies` of one file (module docstring); returns a summary with counts and failed examples."""
    start = time.time()
    with h5py.File(path, "r") as h:
        smiles = [s.decode() if isinstance(s, bytes) else str(s) for s in h["smiles"][:]]
    unique = list(dict.fromkeys(smiles))
    task = functools.partial(apply_to_each, encode_one)
    encoded = dict(zip(unique, ordered_parallel_map(task, unique, n_workers, chunk_size)))
    selfies = np.array([encoded[s][0] for s in smiles], dtype=object)
    status = np.array([encoded[s][1] for s in smiles], dtype=np.int8)
    with h5py.File(path, "r+") as h:
        if "selfies_nostereo" not in h:
            h.move("selfies", "selfies_nostereo")
        for name in ("selfies", "selfies_status"):
            if name in h:
                del h[name]
        h.create_dataset("selfies", data=selfies, dtype=h5py.string_dtype("utf-8"))
        h.create_dataset("selfies_status", data=status)
        h["selfies"].attrs["encoding"] = f"isomeric; molecule_graph.smiles_to_selfies; selfies {sf.__version__}; mol3d constraints"
    per_molecule = Counter(code for _, code in encoded.values())
    names = {v: k for k, v in STATUS_CODES.items()} | {FAILED: "failed"}
    return {
        "file": path,
        "rows": len(smiles),
        "molecules": len(unique),
        "molecules_by_status": {names[k]: v for k, v in sorted(per_molecule.items())},
        "failed_examples": [s for s, (_, code) in encoded.items() if code == FAILED][:20],
        "seconds": round(time.time() - start),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="mol3d-format HDF5 files (smiles + selfies columns)")
    p.add_argument("--n_workers", type=int, default=os.cpu_count())
    p.add_argument("--report", default=None, help="Write the summaries to this JSON file")
    args = p.parse_args(argv)
    summaries = []
    for path in args.files:
        summaries.append(reencode_file(path, args.n_workers))
        print(json.dumps(summaries[-1]), flush=True)
    if args.report:
        with open(args.report, "w") as f:
            json.dump(summaries, f, indent=1)


if __name__ == "__main__":
    main()
