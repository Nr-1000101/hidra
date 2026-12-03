#!/usr/bin/env python
"""Convert ConfSolv (DFT conformers + COSMO-RS free energies in many solvents) into a HIDRA
molecule file with solvent-dependent conformer weights.

Input (https://zenodo.org/records/8292520, unpacked full_dataset.zip), as read by the ConfSolv
code (github.com/PattanaikL/conf_solv, conf_solv/dataloaders/loader.py):
    coords pickle   pandas DataFrame: mol_id, conf_id, mol (ase.Atoms, Angstrom); conf_id is a string
                    such as "conf00001" in the real data (verified on LUMI 2026-10-03), ints are accepted too
    energies pickle pandas DataFrame: mol_id, conf_id, solvent, <energy column> (default
                    "dG(solution)") in **kJ/mol**: ConfSolv's own evaluation code reads this column
                    unscaled and labels it "dG_true (kJ/mol)"; the spread within a molecule (median
                    22 kJ/mol over ~200 conformers) confirms it (verified on LUMI 2026-10-03).
                    Converted to kcal/mol on load (`--energy_unit`). Solvent "scf" (gas phase) is
                    listed in ConfSolv's code but absent from full_dataset: the 42 media are solvents.

Per molecule:
  1. for every medium (gas -> "vacuum", each solvent) Boltzmann weights over the conformers from
     the energy column at `--temperature`; conformers without an energy in a medium get 0;
  2. conformers selected with `select_conformers` (most populated per medium always kept);
  3. bonds perceived from xyz (`mol_from_xyz`, total charge `--charge`), strings from 3D; rows whose
     graph or stereo differs from the molecule's majority are dropped; weights renormalised.
Geometries are gas-phase DFT conformers, so geometry_medium = "vacuum" for every row; the solvent
enters only through the weights. Ionic solvents are excluded unless --include_ionic_solvents.

Usage:
    python convert_confsolv.py --coords_pickle .../dft_coords.pkl.gz --energies_pickle .../free_energy.pkl.gz \
        --output /scratch/<id>/hidra/external/confsolv.h5
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
import re
import time
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd

from common import (
    apply_to_each,
    ordered_parallel_map,
    DEFAULT_MAX_ATOMS,
    DEFAULT_MAX_TOKENS,
    ROOM_TEMPERATURE_K,
    ConformerRecord,
    ConversionReport,
    GroupResult,
    MoleculeFileWriter,
    boltzmann_weights,
    canonical_medium,
    mol_from_xyz,
    normalise_columns,
    select_conformers,
    size_rejection,
    strings_from_3d_mol,
    vocabulary_coverage,
)

GAS_PHASE_LABEL = "scf"
KCAL_PER_UNIT = {"kJ/mol": 1.0 / 4.184, "kcal/mol": 1.0}
# Ionic "solvents" of ConfSolv (conf_solv/dataloaders/features.py: IONIC_SOLVENTS).
IONIC_SOLVENTS = {
    "Acetat",
    "Ammonium",
    "Benzoat",
    "Chloride",
    "Diethanolammonium",
    "Diethylenamin",
    "Diethylenammonium",
    "Ethylenamin",
    "Ethylenammonium",
    "Formiat",
    "Methanolat",
    "Tetraethylenammonium",
    "Triethanolammonium",
    "Triethylenamin",
    "Triethylenammonium",
}
SOURCE_ATTRS = {
    "source": "ConfSolv",
    "level_of_theory": "gas-phase DFT conformer geometries; COSMO-RS conformer free energies per solvent",
    "license": "CC BY 4.0",
    "citation": (
        "ConfSolv: Prediction of Solute Conformer-Free Energies across a Range of Solvents, J. Phys. Chem. B, "
        "doi:10.1021/acs.jpcb.3c05904; data doi:10.5281/zenodo.8292520"
    ),
}

# Job sent to a worker: label, conformer ids, atomic numbers per conformer, positions per conformer,
# weight matrix (n_conf, n_media), vacuum relative energies, settings.
Job = tuple[str, np.ndarray, list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, int, int, int]


def select_media(solvent_labels: Sequence[str], include_ionic: bool) -> list[str]:
    """Source solvent labels to keep, gas phase first."""
    labels = sorted(set(solvent_labels) - {GAS_PHASE_LABEL})
    if not include_ionic:
        labels = [s for s in labels if s not in IONIC_SOLVENTS]
    return ([GAS_PHASE_LABEL] if GAS_PHASE_LABEL in set(solvent_labels) else []) + labels


def energy_matrices(
    energies: pd.DataFrame, energy_column: str, source_media: list[str]
) -> Iterator[tuple[object, np.ndarray, np.ndarray]]:
    """Yield (mol_id, conf_ids, energies (n_conf, n_media) with NaN where missing) per molecule."""
    frame = energies[energies["solvent"].isin(source_media)]
    media_code = pd.Categorical(frame["solvent"], categories=source_media).codes
    frame = frame.assign(_medium=media_code)[["mol_id", "conf_id", "_medium", energy_column]]
    for mol_id, rows in frame.groupby("mol_id", sort=False):
        conf_ids, conf_row = np.unique(rows["conf_id"].to_numpy(), return_inverse=True)
        matrix = np.full((len(conf_ids), len(source_media)), np.nan)
        matrix[conf_row, rows["_medium"].to_numpy()] = rows[energy_column].to_numpy(dtype=np.float64)
        yield mol_id, conf_ids, matrix


def convert_molecule(job: Job) -> tuple[str, GroupResult]:
    """Worker: bond perception + strings for the selected conformers of one molecule."""
    label, conf_ids, numbers, positions, weights, vacuum_energy, charge, max_atoms, max_tokens = job
    result = GroupResult()
    rows: list[tuple[int, ConformerRecord]] = []
    for k, conf_id in enumerate(conf_ids):
        try:
            mol = mol_from_xyz(numbers[k], positions[k], charge)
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
            (
                k,
                ConformerRecord(
                    smiles=strings.smiles,
                    selfies=strings.selfies,
                    molecule_key=strings.molecule_key,
                    atoms=symbols,
                    coords=np.asarray(positions[k], dtype=np.float64),
                    group_label=label,
                    conformer_id=conformer_number(conf_id),
                    geometry_medium="vacuum",
                    relative_energy_kcal=float(vacuum_energy[k]),
                    weights=weights[k],
                ),
            )
        )
    if not rows:
        result.failure = "no_valid_conformer"
        return label, result
    majority_key, _ = Counter(r.molecule_key for _, r in rows).most_common(1)[0]
    kept = [(k, r) for k, r in rows if r.molecule_key == majority_key]
    result.dropped["graph_or_stereo_changed"] += len(rows) - len(kept)
    renormalised = normalise_columns(np.stack([weights[k] for k, _ in kept]))
    for (_, record), w in zip(kept, renormalised, strict=True):
        record.weights = w
        result.records.append(record)
    return label, result


def conformer_number(conf_id) -> int:
    """Integer conformer id for `metadata/conformer_id`: ints as they are, "conf00001" -> 1, else -1.

    Conformers are matched between the two tables by the raw `conf_id` value; this number is only
    stored for reference.
    """
    if isinstance(conf_id, (int, np.integer)):
        return int(conf_id)
    trailing_digits = re.search(r"(\d+)$", str(conf_id))
    return int(trailing_digits.group(1)) if trailing_digits else -1


def build_jobs(
    coords: pd.DataFrame,
    energies: pd.DataFrame,
    energy_column: str,
    source_media: list[str],
    temperature: float,
    min_weight: float,
    max_conformers: int,
    charge: int,
    max_atoms: int,
    max_tokens: int,
    limit: int | None,
    drops: Counter,
    spreads: list | None = None,
) -> Iterator[Job]:
    """Weights and conformer selection in the parent process; geometry arrays only for kept conformers.

    If `spreads` is a list, the max - min energy over all conformers of each (molecule, medium) with at
    least two energies is appended to it (unit sanity check, kcal/mol), computed from the matrices
    built here anyway: a groupby over the full ~373 M-row table at the end ran a 224 GB node out of
    memory (job 22514929).
    """
    coord_rows = coords.groupby("mol_id", sort=False).indices
    vacuum_column = source_media.index(GAS_PHASE_LABEL) if GAS_PHASE_LABEL in source_media else None
    for n, (mol_id, conf_ids, matrix) in enumerate(energy_matrices(energies, energy_column, source_media)):
        if limit and n >= limit:
            break
        if spreads is not None:
            finite_per_medium = np.isfinite(matrix).sum(axis=0)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN media
                spread = np.nanmax(matrix, axis=0) - np.nanmin(matrix, axis=0)
            spreads.append(spread[finite_per_medium >= 2])
        positions_in_coords = coord_rows.get(mol_id)
        if positions_in_coords is None:
            drops["molecule_without_coordinates"] += 1
            continue
        conf_id_of_row = coords["conf_id"].to_numpy()[positions_in_coords]
        by_conf = {c: int(i) for c, i in zip(conf_id_of_row, positions_in_coords, strict=True)}  # raw ids: str or int
        present = np.array([c in by_conf for c in conf_ids])
        drops["conformer_without_coordinates"] += int((~present).sum())
        conf_ids, matrix = conf_ids[present], matrix[present]
        if len(conf_ids) == 0:
            continue
        weights = np.stack([boltzmann_weights(matrix[:, m], temperature) for m in range(matrix.shape[1])], axis=1)
        kept = select_conformers(weights, min_weight, max_conformers)
        drops["low_weight_or_cap"] += len(conf_ids) - len(kept)
        atoms_objects = [coords["mol"].iat[by_conf[conf_ids[k]]] for k in kept]
        vacuum = matrix[kept, vacuum_column] if vacuum_column is not None else np.full(len(kept), np.nan)
        vacuum = vacuum - np.nanmin(vacuum) if np.isfinite(vacuum).any() else vacuum
        yield (
            str(mol_id),
            conf_ids[kept],
            [a.get_atomic_numbers() for a in atoms_objects],
            [a.get_positions() for a in atoms_objects],
            weights[kept],
            vacuum,
            charge,
            max_atoms,
            max_tokens,
        )


def convert(
    coords_pickle: str,
    energies_pickle: str,
    output: str,
    energy_column: str,
    include_ionic: bool,
    temperature: float,
    min_weight: float,
    max_conformers: int,
    charge: int,
    max_atoms: int,
    max_tokens: int,
    n_workers: int,
    limit: int | None,
    vocab: str | None,
    energy_unit: str = "kJ/mol",
) -> dict:
    """Convert ConfSolv; returns the report dictionary (also written next to `output`).

    Raises:
        KeyError: a required column is missing (the message lists the actual columns).
        ValueError: unknown `energy_unit`.
    """
    if energy_unit not in KCAL_PER_UNIT:
        raise ValueError(f"energy_unit must be one of {sorted(KCAL_PER_UNIT)}, got {energy_unit!r}")
    start = time.time()
    print(f"loading {energies_pickle}", flush=True)
    energies = pd.read_pickle(energies_pickle)
    missing = {"mol_id", "conf_id", "solvent", energy_column} - set(energies.columns)
    if missing:
        raise KeyError(f"energies table lacks {sorted(missing)}; columns are {list(energies.columns)}")
    # everything downstream (Boltzmann weights, relative energies, report) works in kcal/mol
    energies[energy_column] *= KCAL_PER_UNIT[energy_unit]
    print(f"loading {coords_pickle}", flush=True)
    coords = pd.read_pickle(coords_pickle)
    missing = {"mol_id", "conf_id", "mol"} - set(coords.columns)
    if missing:
        raise KeyError(f"coordinates table lacks {sorted(missing)}; columns are {list(coords.columns)}")
    source_media = select_media(energies["solvent"].unique(), include_ionic)
    media = [canonical_medium(m) for m in source_media]
    print(f"{energies['mol_id'].nunique()} molecules, {len(coords)} conformers, media: {media}", flush=True)

    drops: Counter = Counter()
    spreads: list = []
    report = ConversionReport(source="ConfSolv")
    jobs = build_jobs(
        coords,
        energies,
        energy_column,
        source_media,
        temperature,
        min_weight,
        max_conformers,
        charge,
        max_atoms,
        max_tokens,
        limit,
        drops,
        spreads,
    )
    with MoleculeFileWriter(
        output, media, {**SOURCE_ATTRS, "energy_column": energy_column, "temperature_k": str(temperature)}
    ) as writer:
        # crash-safe ordered map: a worker killed by an RDKit segfault raises instead of hanging the job
        results = ordered_parallel_map(partial(apply_to_each, convert_molecule), jobs, n_workers, chunk_size=8)
        for done, (label, result) in enumerate(results, start=1):
            report.add(label, result)
            writer.add(result.records)
            if done % 5_000 == 0:
                print(f"  {done} molecules, {report.n_rows_kept} rows, {done / (time.time() - start):.0f} mol/s", flush=True)
    report.row_drops.update(drops)
    spread = pd.Series(np.concatenate(spreads) if spreads else np.zeros(0))  # unit sanity check, kcal/mol
    extra = {
        "elapsed_s": time.time() - start,
        "media": media,
        "source_media": source_media,
        "energy_unit_in_source": energy_unit,
        "energy_spread_within_molecule_kcal": {"median": float(spread.median()), "p95": float(spread.quantile(0.95))},
        "settings": {
            "energy_column": energy_column,
            "temperature_k": temperature,
            "min_weight": min_weight,
            "max_conformers": max_conformers,
            "charge": charge,
            "include_ionic": include_ionic,
        },
    }
    if vocab and report.n_rows_kept:
        extra["vocabulary"] = vocabulary_coverage(output, vocab)
    summary = report.write(os.path.splitext(output)[0] + "_report.json", extra)
    print(json.dumps({k: summary[k] for k in ("groups_seen", "groups_kept", "rows_kept", "group_failures", "row_drops")}))
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coords_pickle", required=True)
    parser.add_argument("--energies_pickle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--energy_column", default="dG(solution)", help="free energy column")
    parser.add_argument("--energy_unit", choices=sorted(KCAL_PER_UNIT), default="kJ/mol", help="unit of the energy column")
    parser.add_argument("--include_ionic_solvents", action="store_true")
    parser.add_argument("--temperature", type=float, default=ROOM_TEMPERATURE_K)
    parser.add_argument("--min_weight", type=float, default=1e-3)
    parser.add_argument("--max_conformers", type=int, default=32)
    parser.add_argument("--charge", type=int, default=0, help="total charge used for bond perception")
    parser.add_argument("--max_atoms", type=int, default=DEFAULT_MAX_ATOMS)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--n_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None, help="first N molecules only (tests)")
    parser.add_argument("--vocab", default=None)
    return parser.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    convert(
        a.coords_pickle,
        a.energies_pickle,
        a.output,
        a.energy_column,
        a.include_ionic_solvents,
        a.temperature,
        a.min_weight,
        a.max_conformers,
        a.charge,
        a.max_atoms,
        a.max_tokens,
        a.n_workers,
        a.limit,
        a.vocab,
        a.energy_unit,
    )


if __name__ == "__main__":
    main()
