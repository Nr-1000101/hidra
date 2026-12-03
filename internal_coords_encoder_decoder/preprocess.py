#!/usr/bin/env python
"""Convert molecule HDF5 files (SMILES/SELFIES + Cartesian coordinates) into the
internal-coordinate dataset consumed by `dataset.py`.

For every molecule:
    string --parse_molecule--> token-aligned RDKit mol
           --map_molecule---> atom sequence (heavy atoms in placement order --atom_order, string order by
                               default, + hydrogens grouped by parent) aligned with the 3D data; molecules
                               whose hydrogens differ from the string's on any heavy atom are dropped
           --cartesian_to_internal--> Z-matrix [r, theta, phi] with graph-derived
                               references, plus a validity mask
           --internal_to_cartesian--> round-trip check (pairwise distance error)

Output HDF5 layout (ragged, atoms of all molecules concatenated; molecule m owns rows
atom_offsets[m] .. atom_offsets[m+1]):
    smiles, selfies            (n_mol,)   str
    source_index               (n_mol,)   int64   row in the source file
    source_file                (n_mol,)   int16   index into attrs["source_files"]
    n_atoms, n_heavy, n_tokens (n_mol,)   int32
    atom_offsets               (n_mol+1,) int64
    stereo_consistent, hydrogen_count_matches, all_references_bonded (n_mol,) bool
    atomic_numbers             (N,)    int8
    token_positions            (N,)    int32   token index (no <bos>) of the atom
    parent                     (N,)    int32   parent heavy atom for hydrogens, -1 otherwise
    references                 (N, 3)  int32   [ref1, ref2, ref3], -1 where undefined
    internal_coords            (N, 3)  float32 [r (A), theta (deg), phi (deg)]
    coord_mask                 (N, 3)  bool    which entries are defined
    cartesian                  (N, 3)  float32 coordinates in sequence order
Attributes: mode, atom_order, source_files, max_atoms, max_tokens, n_molecules, n_failed, format_version.
Output file: <output_dir>/<name>_<mode>_internal_coords.h5 for the string order, <name>_<mode>_<order>_internal_coords.h5
otherwise.

If the input has a `metadata/` group (converted external datasets, see ../external_data/),
every metadata column is copied to the output's `metadata/` restricted to the molecules that
were processed, in output row order (`copy_row_metadata`), together with the group's attrs.
mol3d files have no `metadata/`, and their output is unchanged.

Usage:
    python preprocess.py --mol_files ../mol3d_data/mol3d_mil1.h5 --output_dir ic --mode smiles [--atom_order dfs]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atom_mapping import map_molecule  # noqa: E402
from molecule_graph import ATOM_ORDERS, parse_molecule  # noqa: E402
from tokenizers import MODES  # noqa: E402
from zmatrix import (  # noqa: E402
    cartesian_to_internal,
    coordinate_validity_mask,
    internal_to_cartesian,
    max_pairwise_distance_error,
)

DATASET_FORMAT_VERSION = 3  # 3: atom_order attribute; hydrogen-count mismatches dropped (2026-10-07)
HYDROGEN_MISMATCH = "hydrogen counts differ from the 3D data"
RECONSTRUCTION_TOLERANCE_A = 1e-3


@dataclass
class ProcessedMolecule:
    """Per-molecule arrays destined for the output file (see module docstring)."""

    source_index: int
    smiles: str
    selfies: str
    n_tokens: int
    n_heavy: int
    atomic_numbers: np.ndarray
    token_positions: np.ndarray
    parent: np.ndarray
    references: np.ndarray
    internal_coords: np.ndarray
    coord_mask: np.ndarray
    cartesian: np.ndarray
    stereo_consistent: bool
    hydrogen_count_matches: bool
    all_references_bonded: bool
    reconstruction_error: float


@dataclass
class MoleculeJob:
    source_index: int
    smiles: str
    selfies: str
    atoms: List[str]
    coords: np.ndarray
    mode: str
    atom_order: str = "string"


def process_molecule(job: MoleculeJob) -> ProcessedMolecule | str:
    """Run the full pipeline for one molecule; returns an error message on failure."""
    try:
        string = job.smiles if job.mode == "smiles" else job.selfies
        parsed = parse_molecule(string, job.mode)
        mapped = map_molecule(parsed, job.atoms, job.coords, order=job.atom_order)
        if not mapped.hydrogen_count_matches:  # the string would describe another molecule than the geometry
            return HYDROGEN_MISMATCH
        seq = mapped.sequence
        internal = cartesian_to_internal(mapped.coords, seq.references)
        mask = coordinate_validity_mask(internal, mapped.coords, seq.references)
        reconstructed = internal_to_cartesian(internal, seq.references)
        error = max_pairwise_distance_error(mapped.coords, reconstructed)
        if error > RECONSTRUCTION_TOLERANCE_A:
            return f"reconstruction error {error:.2e} A"
        return ProcessedMolecule(
            source_index=job.source_index,
            smiles=job.smiles,
            selfies=job.selfies,
            n_tokens=len(parsed.tokens),
            n_heavy=seq.n_heavy,
            atomic_numbers=seq.atomic_numbers.astype(np.int8),
            token_positions=seq.token_positions.astype(np.int32),
            parent=seq.parent.astype(np.int32),
            references=seq.references.astype(np.int32),
            internal_coords=internal.astype(np.float32),
            coord_mask=mask,
            cartesian=mapped.coords.astype(np.float32),
            stereo_consistent=mapped.stereo_consistent,
            hydrogen_count_matches=mapped.hydrogen_count_matches,
            all_references_bonded=bool(seq.reference_is_bonded[1:, 0].all()),
            reconstruction_error=error,
        )
    except Exception as exc:  # noqa: BLE001 - any failure is reported per molecule
        return f"{type(exc).__name__}: {exc}"


def _decode(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def iter_jobs(mol_file: str, mode: str, indices: np.ndarray, read_chunk: int = 50_000, atom_order: str = "string"):
    """Yield MoleculeJobs for the given rows of a molecule HDF5 file.

    Rows are read as contiguous column slices of up to `read_chunk` rows: a per-row h5py
    read costs ~0.7 ms on variable-length data, which would make the single reading process
    ~20x slower than 127 RDKit workers; slices cost a few microseconds per row.
    """
    indices = np.asarray(indices)
    with h5py.File(mol_file, "r") as h:
        columns = [h["smiles"], h["selfies"], h["atoms"], h["coords"]]
        for start in range(0, len(indices), read_chunk):
            chunk = indices[start : start + read_chunk]
            lo, hi = int(chunk.min()), int(chunk.max()) + 1
            smiles, selfies, atoms, coords = (column[lo:hi] for column in columns)
            for i in chunk:
                j = int(i) - lo
                yield MoleculeJob(
                    source_index=int(i),
                    smiles=_decode(smiles[j]),
                    selfies=_decode(selfies[j]),
                    atoms=_decode(atoms[j]).split("|"),
                    coords=np.asarray(coords[j], dtype=np.float64).reshape(-1, 3),
                    mode=mode,
                    atom_order=atom_order,
                )


def apply_to_each(function, items: list) -> list:
    """Worker task: `function` applied to every item of one chunk (amortises inter-process overhead).

    Use with functools.partial to build a picklable chunk task for `ordered_parallel_map`.
    """
    return [function(item) for item in items]


def ordered_parallel_map(chunk_task, items: Iterable, n_workers: int, chunk_size: int) -> Iterator:
    """Apply `chunk_task` (list -> list of results, picklable) to consecutive chunks of `items` in
    worker processes and yield the results in input order.

    Uses a ProcessPoolExecutor rather than multiprocessing.Pool: when a worker dies (e.g. a
    segfault inside RDKit) Pool hangs forever, which on a cluster burns the job's whole time
    limit, whereas the executor raises BrokenProcessPool. At most 4 * n_workers chunks are in
    flight, so input is still read lazily. Shared with the external-data converters.

    Raises:
        RuntimeError: a worker process died.
    """
    items = iter(items)
    if n_workers <= 1:
        while chunk := list(itertools.islice(items, chunk_size)):
            yield from chunk_task(chunk)
        return
    in_flight: deque = deque()
    try:
        with ProcessPoolExecutor(n_workers) as executor:
            while True:
                chunk = list(itertools.islice(items, chunk_size))
                if chunk:
                    in_flight.append(executor.submit(chunk_task, chunk))
                if in_flight and (not chunk or len(in_flight) >= 4 * n_workers):
                    yield from in_flight.popleft().result()
                elif not chunk:
                    return
    except BrokenProcessPool as exc:
        raise RuntimeError("a worker process died (likely a crash inside RDKit); no output written") from exc



def _process_chunk(jobs: List[MoleculeJob]) -> List[ProcessedMolecule | str]:
    """Worker task: one chunk of molecules (looks up `process_molecule` in the worker)."""
    return [process_molecule(job) for job in jobs]


def process_in_parallel(jobs: Iterable[MoleculeJob], n_workers: int, chunk_size: int) -> Iterator[ProcessedMolecule | str]:
    """Yield `process_molecule` results in input order (`ordered_parallel_map`).

    Raises:
        RuntimeError: a worker process died.
    """
    if n_workers <= 1:
        yield from map(process_molecule, jobs)
        return
    yield from ordered_parallel_map(_process_chunk, jobs, n_workers, chunk_size)


@dataclass
class FileStatistics:
    n_molecules: int = 0
    n_success: int = 0
    n_failed: int = 0
    n_hydrogen_mismatch_dropped: int = 0
    n_stereo_inconsistent: int = 0
    n_hydrogen_count_mismatch: int = 0
    n_unbonded_reference: int = 0
    max_atoms: int = 0
    max_tokens: int = 0
    max_reconstruction_error: float = 0.0
    failure_examples: List[Dict[str, str]] = field(default_factory=list)


class RaggedWriter:
    """Accumulates ProcessedMolecules and writes the ragged HDF5 layout."""

    def __init__(self):
        self.molecules: List[ProcessedMolecule] = []

    def add(self, molecule: ProcessedMolecule):
        self.molecules.append(molecule)

    def write(self, path: str, mode: str, source_files: List[str], source_file_index: List[int], n_failed: int, atom_order: str = "string"):
        mols = self.molecules
        n_atoms = np.array([len(m.atomic_numbers) for m in mols], dtype=np.int32)
        offsets = np.concatenate([[0], np.cumsum(n_atoms)]).astype(np.int64)
        str_dtype = h5py.string_dtype(encoding="utf-8")

        def cat(name):
            return np.concatenate([getattr(m, name) for m in mols]) if mols else np.zeros((0,))

        with h5py.File(path, "w") as out:
            out.create_dataset("smiles", data=np.array([m.smiles for m in mols], dtype=object), dtype=str_dtype)
            out.create_dataset("selfies", data=np.array([m.selfies for m in mols], dtype=object), dtype=str_dtype)
            out.create_dataset("source_index", data=np.array([m.source_index for m in mols], dtype=np.int64))
            out.create_dataset("source_file", data=np.array(source_file_index, dtype=np.int16))
            out.create_dataset("n_atoms", data=n_atoms)
            out.create_dataset("n_heavy", data=np.array([m.n_heavy for m in mols], dtype=np.int32))
            out.create_dataset("n_tokens", data=np.array([m.n_tokens for m in mols], dtype=np.int32))
            out.create_dataset("atom_offsets", data=offsets)
            for flag in ("stereo_consistent", "hydrogen_count_matches", "all_references_bonded"):
                out.create_dataset(flag, data=np.array([getattr(m, flag) for m in mols], dtype=bool))
            for name in ("atomic_numbers", "token_positions", "parent", "references", "internal_coords", "coord_mask", "cartesian"):
                out.create_dataset(name, data=cat(name), compression="gzip", compression_opts=4)
            out.attrs["mode"] = mode
            out.attrs["atom_order"] = atom_order
            out.attrs["source_files"] = json.dumps(source_files)
            out.attrs["max_atoms"] = int(n_atoms.max()) if len(n_atoms) else 0
            out.attrs["max_tokens"] = int(max((m.n_tokens for m in mols), default=0))
            out.attrs["n_molecules"] = len(mols)
            out.attrs["n_failed"] = int(n_failed)
            out.attrs["format_version"] = DATASET_FORMAT_VERSION


def copy_row_metadata(source_path: str, output_path: str, source_indices: np.ndarray) -> bool:
    """Copy the source file's per-row `metadata/` group into the output, aligned with its rows.

    Args:
        source_path: molecule HDF5 file that may contain a `metadata/` group with one row per
            source row (any number of trailing dimensions, e.g. weights (n, n_media)).
        output_path: preprocessed file, opened for appending.
        source_indices: (n_out,) source row of each output row (`source_index` dataset).
    Returns:
        True if metadata was copied, False if the source has none (mol3d files).
    """
    with h5py.File(source_path, "r") as src:
        if "metadata" not in src:
            return False
        indices = np.asarray(source_indices, dtype=np.int64)
        with h5py.File(output_path, "a") as out:
            group = out.create_group("metadata")
            for name, column in src["metadata"].items():
                group.create_dataset(name, data=column[:][indices], dtype=column.dtype)
            for key, value in src["metadata"].attrs.items():
                group.attrs[key] = value
    return True


def process_file(
    mol_file: str,
    output_path: str,
    mode: str,
    n_workers: int,
    max_molecules: Optional[int],
    sample_n: Optional[int],
    seed: int,
    chunk_size: int = 64,
    atom_order: str = "string",
) -> FileStatistics:
    """Process one molecule file into one internal-coordinate file (heavy atoms in `atom_order`)."""
    with h5py.File(mol_file, "r") as h:
        n_total = len(h["smiles"])
    indices = np.arange(n_total)
    if sample_n is not None and sample_n < n_total:
        indices = np.sort(np.random.default_rng(seed).choice(n_total, sample_n, replace=False))
    if max_molecules is not None:
        indices = indices[:max_molecules]

    stats = FileStatistics(n_molecules=len(indices))
    writer = RaggedWriter()
    start = time.time()
    results = process_in_parallel(iter_jobs(mol_file, mode, indices, atom_order=atom_order), n_workers, chunk_size)
    for done, result in enumerate(results, start=1):
        if isinstance(result, str):
            stats.n_failed += 1
            stats.n_hydrogen_mismatch_dropped += result == HYDROGEN_MISMATCH
            if len(stats.failure_examples) < 20:
                stats.failure_examples.append({"source_index": str(int(indices[done - 1])), "error": result})
        else:
            stats.n_success += 1
            stats.n_stereo_inconsistent += not result.stereo_consistent
            stats.n_hydrogen_count_mismatch += not result.hydrogen_count_matches
            stats.n_unbonded_reference += not result.all_references_bonded
            stats.max_atoms = max(stats.max_atoms, len(result.atomic_numbers))
            stats.max_tokens = max(stats.max_tokens, result.n_tokens)
            stats.max_reconstruction_error = max(stats.max_reconstruction_error, result.reconstruction_error)
            writer.add(result)
        if done % 20000 == 0 or done == len(indices):
            rate = done / max(time.time() - start, 1e-9)
            print(f"  {done}/{len(indices)} ({rate:.0f} mol/s, failed={stats.n_failed})", flush=True)

    writer.write(output_path, mode, [os.path.abspath(mol_file)], [0] * stats.n_success, stats.n_failed, atom_order)
    copy_row_metadata(mol_file, output_path, np.array([m.source_index for m in writer.molecules], dtype=np.int64))
    return stats


def coordinate_statistics(output_path: str) -> Dict[str, Dict[str, float]]:
    """Summary statistics of the defined Z-matrix entries in an output file."""
    with h5py.File(output_path, "r") as h:
        internal, mask = h["internal_coords"][:], h["coord_mask"][:]
        n_atoms = h["n_atoms"][:]
    summary = {}
    for k, name in enumerate(("r", "theta", "phi")):
        values = internal[mask[:, k], k]
        summary[name] = {
            "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()), "std": float(values.std()), "count": int(len(values)),
        }
    summary["n_atoms"] = {"min": int(n_atoms.min()), "max": int(n_atoms.max()), "mean": float(n_atoms.mean()), "median": float(np.median(n_atoms))}
    summary["phi_undefined_fraction"] = float(1 - mask[:, 2].sum() / max((n_atoms - 3).clip(min=0).sum(), 1))
    return summary


def merge_statistics(report_path: str, report: dict) -> dict:
    """Add this run's per-file entries to an existing statistics file of the same mode and atom order.

    preprocess.sh runs one process per input file (memory grows from file to file inside one process:
    336 GB at the 4th mol3d file vs 14 GB alone, job 22599962), so each run must keep the other files' entries.
    Entries of re-processed files are replaced; a file of another mode/order or an unreadable one is overwritten.
    """
    try:
        with open(report_path) as f:
            previous = json.load(f)
    except (OSError, ValueError):
        return report
    if (previous.get("mode"), previous.get("atom_order", "string")) != (report["mode"], report["atom_order"]):
        return report
    return {**report, "files": {**previous.get("files", {}), **report["files"]}}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mol_files", nargs="+", required=True, help="Molecule HDF5 files (smiles, selfies, atoms, coords)")
    parser.add_argument("--output_dir", default="ic", help="Directory for <name>_internal_coords.h5 outputs")
    parser.add_argument("--mode", choices=MODES, default="smiles", help="Which string the atoms come from")
    parser.add_argument("--atom_order", choices=ATOM_ORDERS, default="string",
                        help="Heavy-atom placement order: string order, longest chain first (dfs) or breadth-first (bfs)")
    parser.add_argument("--n_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--max_molecules", type=int, default=None, help="Process only the first N molecules per file")
    parser.add_argument("--sample_n", type=int, default=None, help="Random subsample of N molecules per file")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    report = {"mode": args.mode, "atom_order": args.atom_order, "files": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    for mol_file in args.mol_files:
        name = os.path.splitext(os.path.basename(mol_file))[0]
        suffix = args.mode if args.atom_order == "string" else f"{args.mode}_{args.atom_order}"
        output_path = os.path.join(args.output_dir, f"{name}_{suffix}_internal_coords.h5")
        print(f"Processing {mol_file} -> {output_path} (mode={args.mode}, workers={args.n_workers})", flush=True)
        start = time.time()
        stats = process_file(mol_file, output_path, args.mode, args.n_workers, args.max_molecules, args.sample_n, args.seed,
                             atom_order=args.atom_order)
        elapsed = time.time() - start
        entry = {**stats.__dict__, "elapsed_s": elapsed, "success_rate_pct": 100.0 * stats.n_success / max(stats.n_molecules, 1)}
        if stats.n_success:
            entry["coordinates"] = coordinate_statistics(output_path)
        report["files"][os.path.basename(output_path)] = entry
        print(
            f"  done in {elapsed:.0f}s: {stats.n_success}/{stats.n_molecules} ok, "
            f"stereo inconsistent={stats.n_stereo_inconsistent}, dropped for H-count mismatch={stats.n_hydrogen_mismatch_dropped}, "
            f"max_atoms={stats.max_atoms}, max_tokens={stats.max_tokens}",
            flush=True,
        )
    report_path = os.path.join(args.output_dir, f"statistics_{suffix}.json")
    report = merge_statistics(report_path, report)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Statistics written to {report_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
