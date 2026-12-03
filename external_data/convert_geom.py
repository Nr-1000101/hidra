#!/usr/bin/env python
"""Convert GEOM (CREST / GFN2-xTB conformer ensembles) into a HIDRA molecule file.

Input: `rdkit_folder.tar.gz` from https://doi.org/10.7910/DVN/JNGTDF, either streamed directly
(--tar; no extraction, so ~440k small files never land on Lustre) or untarred (--rdkit_folder:
`summary_{drugs,qm9}.json` maps SMILES -> {"pickle_path": "drugs/<smiles>.pickle", ...}). Each
pickle holds one molecule: {"smiles", "conformers": [{"rd_mol", "boltzmannweight",
"relativeenergy", "geom_id", ...}], ...}; every rd_mol has explicit hydrogens and one 3D conformer.

Per molecule:
  1. conformers selected by their GEOM Boltzmann weight (already includes degeneracy) with
     `select_conformers` (default: weight >= 1e-3, at most 30);
  2. strings from every kept conformer's own 3D structure (stereo from 3D); fragmented conformers
     (failed xTB optimisations, ~0.18 % of GEOM-drugs) and size outliers are dropped;
  3. conformers whose graph or stereo differs from the molecule's majority are dropped (CREST can
     change connectivity; the group must describe one molecule); weights renormalised.
     One medium: "vacuum".

Output layout: see common.py. Usage:
    python convert_geom.py --tar /scratch/<id>/hidra/external_raw/geom/rdkit_folder.tar.gz --subset drugs \
        --output /scratch/<id>/hidra/external/geom_drugs.h5
"""

from __future__ import annotations

import argparse
from functools import partial
import itertools
import json
import os
import pickle
import tarfile
import time
from collections import Counter
from collections.abc import Iterator

import numpy as np

from common import (
    apply_to_each,
    ordered_parallel_map,
    DEFAULT_MAX_ATOMS,
    DEFAULT_MAX_TOKENS,
    ConformerRecord,
    ConversionReport,
    GroupResult,
    MoleculeFileWriter,
    normalise_columns,
    select_conformers,
    size_rejection,
    strings_from_3d_mol,
    symbols_and_coordinates,
    vocabulary_coverage,
)

MEDIA = ["vacuum"]
SOURCE_ATTRS = {
    "source": "GEOM",
    "level_of_theory": "GFN2-xTB geometries and energies (CREST conformer search, vacuum)",
    "license": "see https://doi.org/10.7910/DVN/JNGTDF",
    "citation": (
        "GEOM, energy-annotated molecular conformations for property prediction and molecular generation, "
        "Sci. Data, doi:10.1038/s41597-022-01288-4"
    ),
}


def list_molecules(rdkit_folder: str, subset: str) -> list[tuple[str, str]]:
    """(summary SMILES, absolute pickle path) for every molecule of the subset with a pickle."""
    with open(os.path.join(rdkit_folder, f"summary_{subset}.json")) as f:
        summary = json.load(f)
    entries = []
    for smiles, info in summary.items():
        relative = info.get("pickle_path")
        if relative:
            entries.append((smiles, os.path.join(rdkit_folder, relative)))
    return entries


def iter_tar_pickles(tar_path: str, subset: str) -> Iterator[tuple[str, bytes]]:
    """(member name, pickle bytes) for the subset's molecules, read sequentially from the archive."""
    with tarfile.open(tar_path, "r|*") as archive:
        for member in archive:
            folders = member.name.split("/")[:-1]
            if member.isfile() and member.name.endswith(".pickle") and subset in folders:
                yield member.name, archive.extractfile(member).read()


def convert_molecule(job: tuple[str, str | bytes, float, int, int, int]) -> tuple[str, GroupResult]:
    """Worker: one GEOM molecule (pickle path or pickle bytes) -> GroupResult (see module docstring)."""
    label, source, min_weight, max_conformers, max_atoms, max_tokens = job
    result = GroupResult()
    try:
        if isinstance(source, bytes):
            entry = pickle.loads(source)
        elif os.path.isfile(source):
            with open(source, "rb") as f:
                entry = pickle.load(f)
        else:
            result.failure = "missing_pickle"
            return label, result
    except Exception as exc:  # noqa: BLE001 - corrupt or incompatible pickle
        result.failure = f"unreadable_pickle: {exc}"
        return label, result
    label = str(entry.get("smiles", label))

    # Select by GEOM weight first, so the (slower) string generation runs only on kept conformers.
    conformers = [c for c in entry.get("conformers", []) if c.get("rd_mol") is not None and c["rd_mol"].GetNumConformers()]
    result.dropped["no_geometry"] += len(entry.get("conformers", [])) - len(conformers)
    if not conformers:
        result.failure = "no_valid_conformer"
        return label, result
    weight_matrix = np.array([[float(c.get("boltzmannweight") or 0.0)] for c in conformers])
    if weight_matrix.sum() <= 0:  # missing weights: treat the ensemble as uniform
        weight_matrix[:] = 1.0
    selected = select_conformers(normalise_columns(weight_matrix), min_weight, max_conformers)
    result.dropped["low_weight_or_cap"] += len(conformers) - len(selected)

    candidates: list[tuple[int, ConformerRecord]] = []
    for i in selected:
        conformer = conformers[i]
        mol = conformer["rd_mol"]
        try:
            strings = strings_from_3d_mol(mol)
        except ValueError as exc:
            result.dropped["fragmented" if "fragmented" in str(exc) else "invalid_structure"] += 1
            continue
        symbols, coords = symbols_and_coordinates(mol)
        reason = size_rejection(len(symbols), strings.smiles, max_atoms, max_tokens)
        if reason:
            result.dropped[reason] += 1
            continue
        relative_energy = conformer.get("relativeenergy")
        candidates.append(
            (
                i,
                ConformerRecord(
                    smiles=strings.smiles,
                    selfies=strings.selfies,
                    molecule_key=strings.molecule_key,
                    atoms=symbols,
                    coords=coords,
                    group_label=label,
                    conformer_id=int(conformer.get("geom_id", -1)),
                    geometry_medium="vacuum",
                    relative_energy_kcal=float(relative_energy) if relative_energy is not None else float("nan"),
                    weights=np.zeros(len(MEDIA)),
                ),
            )
        )
    if not candidates:
        result.failure = "no_valid_conformer"
        return label, result

    # One group = one molecule: keep the majority graph + stereo (CREST can change connectivity).
    majority_key, _ = Counter(c.molecule_key for _, c in candidates).most_common(1)[0]
    kept = [(i, c) for i, c in candidates if c.molecule_key == majority_key]
    result.dropped["graph_or_stereo_changed"] += len(candidates) - len(kept)
    final_weights = normalise_columns(weight_matrix[[i for i, _ in kept]])
    energies = np.array([c.relative_energy_kcal for _, c in kept])
    lowest = np.nanmin(energies) if np.isfinite(energies).any() else 0.0
    for (_, record), weights in zip(kept, final_weights, strict=True):
        record.weights = weights
        record.relative_energy_kcal = float(record.relative_energy_kcal - lowest)
        result.records.append(record)
    return label, result


def convert(
    source: str,
    subset: str,
    output: str,
    n_workers: int,
    min_weight: float,
    max_conformers: int,
    max_atoms: int,
    max_tokens: int,
    limit: int | None,
    vocab: str | None,
) -> dict:
    """Convert one GEOM subset from an rdkit_folder or the rdkit_folder tar archive (`source`);
    returns the report dictionary (also written next to `output`)."""
    if os.path.isdir(source):
        molecules: Iterator[tuple[str, str | bytes]] = iter(list_molecules(source, subset))
    else:
        molecules = iter_tar_pickles(source, subset)
    if limit:
        molecules = itertools.islice(molecules, limit)
    print(f"GEOM {subset}: {source} -> {output} ({n_workers} workers)", flush=True)
    jobs = ((label, item, min_weight, max_conformers, max_atoms, max_tokens) for label, item in molecules)
    report = ConversionReport(source=f"GEOM-{subset}")
    start = time.time()
    attrs = {**SOURCE_ATTRS, "subset": subset}
    with MoleculeFileWriter(output, MEDIA, attrs) as writer:
        # crash-safe ordered map: a worker killed by an RDKit segfault raises instead of hanging the job
        # chunks of 8: GEOM-drugs pickles reach ~1 MB, and 4 x n_workers chunks are held in memory
        results = ordered_parallel_map(partial(apply_to_each, convert_molecule), jobs, n_workers, chunk_size=8)
        for done, (label, result) in enumerate(results, start=1):
            report.add(label, result)
            writer.add(result.records)
            if done % 20_000 == 0:
                print(f"  {done} molecules, {report.n_rows_kept} rows, {done / (time.time() - start):.0f} mol/s", flush=True)
    extra = {
        "elapsed_s": time.time() - start,
        "settings": {
            "min_weight": min_weight,
            "max_conformers": max_conformers,
            "max_atoms": max_atoms,
            "max_tokens": max_tokens,
        },
    }
    if vocab and report.n_rows_kept:
        extra["vocabulary"] = vocabulary_coverage(output, vocab)
    summary = report.write(os.path.splitext(output)[0] + "_report.json", extra)
    print(json.dumps({k: summary[k] for k in ("groups_seen", "groups_kept", "rows_kept", "group_failures", "row_drops")}))
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tar", help="rdkit_folder.tar.gz, streamed without extraction (recommended on Lustre)")
    source.add_argument("--rdkit_folder", help="untarred rdkit_folder/")
    parser.add_argument("--subset", choices=("drugs", "qm9"), required=True)
    parser.add_argument("--output", required=True, help="output molecule HDF5")
    parser.add_argument("--n_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--min_weight", type=float, default=1e-3, help="drop conformers below this Boltzmann weight")
    parser.add_argument("--max_conformers", type=int, default=30, help="keep at most this many conformers per molecule")
    parser.add_argument("--max_atoms", type=int, default=DEFAULT_MAX_ATOMS)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--limit", type=int, default=None, help="first N molecules only (tests)")
    parser.add_argument("--vocab", default=None, help="smiles_vocab.json for a vocabulary coverage report")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    convert(
        args.tar or args.rdkit_folder,
        args.subset,
        args.output,
        args.n_workers,
        args.min_weight,
        args.max_conformers,
        args.max_atoms,
        args.max_tokens,
        args.limit,
        args.vocab,
    )


if __name__ == "__main__":
    main()
