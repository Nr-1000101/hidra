#!/usr/bin/env python
"""Convert Hessian QM9 (QM9 molecules re-optimised in vacuum, water, THF and toluene) into a
HIDRA molecule file with one row per molecule and medium.

Input (figshare 26363959): Hugging Face `save_to_disk` folders, one per medium, holding Arrow IPC
stream files with the fields label (QM9 id), atomic_numbers, positions (Angstrom, N x 3), energy
(eV), forces, hessian (eV/A^2), frequencies, normal_modes. Only label/atomic_numbers/positions are read,
batch by batch through a memory map, so the large Hessian column is never loaded (iter_arrow_rows(with_hessian=True)
reads it for the thermal-noise calibration, internal_coords_encoder_decoder/thermal.py).
Level: omegaB97X/6-31G* with SMD implicit solvent (NWChem). License CC BY-NC-ND 4.0: non-commercial
research use; do not redistribute converted copies.

Per QM9 label: bonds from xyz (neutral), strings from 3D per medium; rows whose graph or stereo
differs from the label's majority are dropped. weights is one-hot: a row has weight 1 in the
medium its geometry was optimised in. All rows of one label share group_label = the QM9 id, which
pairs the vacuum and solvent geometries of a molecule.

Usage:
    python convert_hessian_qm9.py --root /scratch/<id>/external_raw/hessian_qm9 --output .../hessian_qm9.h5
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
import time
from collections import Counter, defaultdict
from collections.abc import Iterator

import numpy as np
import pyarrow as pa

from common import (
    apply_to_each,
    ordered_parallel_map,
    DEFAULT_MAX_ATOMS,
    DEFAULT_MAX_TOKENS,
    ConformerRecord,
    ConversionReport,
    GroupResult,
    MoleculeFileWriter,
    canonical_medium,
    mol_from_xyz,
    size_rejection,
    strings_from_3d_mol,
    vocabulary_coverage,
)

MEDIA = ["vacuum", "water", "thf", "toluene"]
COLUMNS = ("label", "atomic_numbers", "positions")
SOURCE_ATTRS = {
    "source": "Hessian QM9",
    "level_of_theory": "omegaB97X/6-31G* geometries optimised in vacuum and SMD water / THF / toluene",
    "license": "CC BY-NC-ND 4.0 (non-commercial; no redistribution of derived data)",
    "citation": (
        "Hessian QM9: a quantum chemistry database of molecular Hessians in implicit solvents, Sci. Data, "
        "doi:10.1038/s41597-024-04361-2; data: figshare 26363959"
    ),
}

Geometry = tuple[np.ndarray, np.ndarray]  # atomic numbers (n,), positions (n, 3)


def find_medium_folders(root: str) -> dict[str, list[str]]:
    """Arrow files per medium: the medium is the nearest enclosing folder named after one of MEDIA."""
    found: dict[str, list[str]] = defaultdict(list)
    for folder, _, files in os.walk(root):
        arrows = sorted(os.path.join(folder, f) for f in files if f.endswith(".arrow"))
        if not arrows:
            continue
        parts = [canonical_medium(p) for p in os.path.relpath(folder, root).split(os.sep)]
        medium = next((p for p in reversed(parts) if p in MEDIA), None)
        if medium is None:
            raise ValueError(f"cannot tell the medium of {folder}; expected a folder named one of {MEDIA}")
        found[medium].extend(arrows)
    return dict(found)


def iter_arrow_rows(path: str, with_hessian: bool = False) -> Iterator[tuple]:
    """(label, atomic numbers, positions) per row of one Arrow IPC stream (or file) through a memory map;
    `with_hessian`: also the (3n, 3n) Hessian in eV/A^2 (column `hessian`, n x 3 x n x 3), batch by batch."""
    source = pa.memory_map(path, "r")
    try:
        reader = pa.ipc.open_stream(source)
        batches = iter(reader)
    except pa.ArrowInvalid:
        reader = pa.ipc.open_file(source)
        batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
    for batch in batches:
        names = batch.schema.names
        missing = [c for c in COLUMNS + (("hessian",) if with_hessian else ()) if c not in names]
        if missing:
            raise KeyError(f"{path} lacks columns {missing}; has {names}")
        labels = batch.column(names.index("label")).to_pylist()
        numbers = batch.column(names.index("atomic_numbers")).to_pylist()
        positions = batch.column(names.index("positions")).to_pylist()
        hessians = batch.column(names.index("hessian")).to_pylist() if with_hessian else [None] * len(labels)
        for label, z, xyz, hessian in zip(labels, numbers, positions, hessians, strict=True):
            row = (str(label), np.asarray(z, dtype=np.int64), np.asarray(xyz, dtype=np.float64).reshape(-1, 3))
            if with_hessian:
                n3 = 3 * len(z)
                row += (np.asarray(hessian, dtype=np.float64).reshape(n3, n3),)
            yield row


def collect_geometries(root: str) -> dict[str, dict[str, Geometry]]:
    """label -> medium -> geometry."""
    geometries: dict[str, dict[str, Geometry]] = defaultdict(dict)
    for medium, files in find_medium_folders(root).items():
        for path in files:
            for label, z, xyz in iter_arrow_rows(path):
                geometries[label][medium] = (z, xyz)
    return dict(geometries)


def convert_label(job: tuple[str, dict[str, Geometry], int, int]) -> tuple[str, GroupResult]:
    """Worker: all media of one QM9 molecule -> GroupResult."""
    label, by_medium, max_atoms, max_tokens = job
    result = GroupResult()
    rows: list[ConformerRecord] = []
    for medium in MEDIA:
        if medium not in by_medium:
            continue
        z, xyz = by_medium[medium]
        try:
            mol = mol_from_xyz(z, xyz, 0)
            strings = strings_from_3d_mol(mol)
        except ValueError as exc:
            result.dropped["fragmented" if "fragmented" in str(exc) else "bond_perception_failed"] += 1
            continue
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        reason = size_rejection(len(symbols), strings.smiles, max_atoms, max_tokens)
        if reason:
            result.dropped[reason] += 1
            continue
        rows.append(
            ConformerRecord(
                smiles=strings.smiles,
                selfies=strings.selfies,
                molecule_key=strings.molecule_key,
                atoms=symbols,
                coords=xyz,
                group_label=label,
                conformer_id=-1,
                geometry_medium=medium,
                relative_energy_kcal=0.0,
                weights=np.eye(len(MEDIA))[MEDIA.index(medium)],
            )
        )
    if not rows:
        result.failure = "no_valid_geometry"
        return label, result
    majority_key, _ = Counter(r.molecule_key for r in rows).most_common(1)[0]
    result.records = [r for r in rows if r.molecule_key == majority_key]
    result.dropped["graph_or_stereo_changed"] += len(rows) - len(result.records)
    return label, result


def convert(
    root: str, output: str, n_workers: int, max_atoms: int, max_tokens: int, limit: int | None, vocab: str | None
) -> dict:
    """Convert Hessian QM9; returns the report dictionary (also written next to `output`)."""
    start = time.time()
    geometries = collect_geometries(root)
    labels = sorted(geometries)[:limit] if limit else sorted(geometries)
    media_counts = Counter(m for label in labels for m in geometries[label])
    print(f"Hessian QM9: {len(labels)} molecules, geometries per medium {dict(media_counts)} -> {output}", flush=True)
    jobs = ((label, geometries[label], max_atoms, max_tokens) for label in labels)
    report = ConversionReport(source="Hessian QM9")
    with MoleculeFileWriter(output, MEDIA, SOURCE_ATTRS) as writer:
        # crash-safe ordered map: a worker killed by an RDKit segfault raises instead of hanging the job
        results = ordered_parallel_map(partial(apply_to_each, convert_label), jobs, n_workers, chunk_size=64)
        for label, result in results:
            report.add(label, result)
            writer.add(result.records)
    extra = {"elapsed_s": time.time() - start, "geometries_per_medium": dict(media_counts)}
    if vocab and report.n_rows_kept:
        extra["vocabulary"] = vocabulary_coverage(output, vocab)
    summary = report.write(os.path.splitext(output)[0] + "_report.json", extra)
    print(json.dumps({k: summary[k] for k in ("groups_seen", "groups_kept", "rows_kept", "group_failures", "row_drops")}))
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="folder containing the per-medium Hugging Face datasets")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--max_atoms", type=int, default=DEFAULT_MAX_ATOMS)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--vocab", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    convert(a.root, a.output, a.n_workers, a.max_atoms, a.max_tokens, a.limit, a.vocab)


if __name__ == "__main__":
    main()
