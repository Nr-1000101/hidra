"""Shared building blocks for converting external 3D datasets into HIDRA-GEN molecule files.

A converted file has the same core layout as `mol3d_data/mol3d_mil*.h5`, so
`internal_coords_encoder_decoder/preprocess.py` reads it unchanged, plus a `metadata/` group
with one row per conformer (preprocess copies it into its output, see its docstring):

    smiles, selfies   (n,)        str      canonical kekulized isomeric SMILES (stereo from 3D);
                                           SELFIES from the non-stereo SMILES (mol3d convention)
    atoms             (n,)        str      "C|C|O|H|..." in the order of `coords`
    coords            (n,)        vlen f4  flat xyz in Angstrom
    source_index      (n,)        int64    row index
    metadata/molecule_key         str      stereo-aware InChIKey of the row's SMILES
    metadata/group_label          str      source's molecule identifier (rows of one molecule)
    metadata/conformer_id         int64    source's conformer identifier (-1 if none)
    metadata/geometry_medium      str      medium the geometry was optimised in
    metadata/relative_energy_kcal f4       energy relative to the group's lowest row in the same
                                           geometry medium (NaN if unknown)
    metadata/weights  (n, n_media) f4      Boltzmann weight of the row among its group's rows in each
                                           medium of attrs["media"]; 0 where not applicable
    metadata/split                int8     -1 until make_splits.py: 0 train, 1 val, 2 test
Attributes of `metadata`: media (JSON list), source, level_of_theory, license, citation,
converter_version, created.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from collections.abc import Iterable, Sequence

import h5py
import numpy as np
import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "internal_coords_encoder_decoder"))
from preprocess import apply_to_each, ordered_parallel_map  # noqa: E402,F401  (re-exported for the converters)
from molecule_graph import configure_selfies, smiles_to_selfies  # noqa: E402,F401  (import applies the SELFIES constraints)
from tokenizers import tokenize_smiles  # noqa: E402

RDLogger.DisableLog("rdApp.*")

CONVERTER_VERSION = 1
BOLTZMANN_KCAL_PER_MOL_K = 0.0019872043
ROOM_TEMPERATURE_K = 298.15
DEFAULT_MAX_ATOMS = 128  # with hydrogens; matches train.py --max_atoms
DEFAULT_MAX_TOKENS = 192  # matches train.py --max_tokens
SPLIT_NAMES = ("train", "val", "test")
UNASSIGNED_SPLIT = -1

# One spelling per medium across all sources, so a medium token means the same everywhere.
MEDIUM_ALIASES = {
    "scf": "vacuum",
    "gas": "vacuum",
    "vacuum": "vacuum",
    "h2o": "water",
    "water": "water",
    "thf": "thf",
    "tetrahydrofuran": "thf",
    "toluol": "toluene",
    "toluene": "toluene",
}


def canonical_medium(name: str) -> str:
    """Map a source's medium label to the shared spelling (lowercase source name otherwise)."""
    return MEDIUM_ALIASES.get(name.strip().lower(), name.strip().lower())


# SELFIES constraints: molecule_graph.SELFIES_CONSTRAINTS (applied when molecule_graph is imported below).




# ----------------------------------------------------------------------------- molecules
@dataclass
class MolecularStrings:
    smiles: str
    selfies: str
    molecule_key: str


def strings_from_3d_mol(mol_with_hydrogens: Chem.Mol) -> MolecularStrings:
    """SMILES, SELFIES and InChIKey of a 3D molecule, following the mol3d convention.

    Stereochemistry comes from the 3D coordinates; SMILES are canonical, kekulized and
    isomeric; SELFIES are isomeric too (molecule_graph.smiles_to_selfies; non-stereo before 2026-10-04).

    Raises:
        ValueError: sanitisation fails, the molecule is fragmented, or SELFIES encoding fails.
    """
    mol = Chem.Mol(mol_with_hydrogens)
    Chem.SanitizeMol(mol)
    if mol.GetNumConformers():
        Chem.AssignStereochemistryFrom3D(mol)
    no_hydrogens = Chem.RemoveHs(mol, implicitOnly=False, updateExplicitCount=True, sanitize=True)
    Chem.SanitizeMol(no_hydrogens)
    Chem.AssignStereochemistry(no_hydrogens, cleanIt=True, force=True)
    # Round trip through the aromatic canonical SMILES: RDKit's kekulized output otherwise keeps
    # the input's double-bond placement, so one molecule could get several "canonical" strings.
    canonical_mol = Chem.MolFromSmiles(Chem.MolToSmiles(no_hydrogens, canonical=True, isomericSmiles=True))
    if canonical_mol is None:
        raise ValueError("canonical SMILES round trip failed")
    smiles = Chem.MolToSmiles(canonical_mol, kekuleSmiles=True, canonical=True, isomericSmiles=True)
    if "." in smiles:
        raise ValueError("fragmented molecule")
    selfies, _ = smiles_to_selfies(smiles)  # isomeric, round-trip checked; raises ValueError
    key = Chem.MolToInchiKey(no_hydrogens)
    if not key:
        raise ValueError("InChIKey generation failed")
    return MolecularStrings(smiles, selfies, key)


def mol_from_xyz(atomic_numbers: Sequence[int], positions: np.ndarray, charge: int = 0) -> Chem.Mol:
    """RDKit molecule (explicit hydrogens, 3D conformer) with bonds and bond orders perceived
    from Cartesian coordinates (rdDetermineBonds, Hueckel-free connectivity + xyz2mol orders).

    Raises:
        ValueError: if bond orders cannot be assigned for the given total charge.
    """
    editable = Chem.RWMol()
    for z in atomic_numbers:
        editable.AddAtom(Chem.Atom(int(z)))
    conformer = Chem.Conformer(len(atomic_numbers))
    for i, xyz in enumerate(np.asarray(positions, dtype=np.float64).reshape(-1, 3)):
        conformer.SetAtomPosition(i, xyz.tolist())
    editable.AddConformer(conformer, assignId=True)
    mol = editable.GetMol()
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=int(charge))
    except Exception as exc:  # noqa: BLE001 - RDKit raises several types here
        raise ValueError(f"bond perception failed: {exc}") from exc
    return mol


def symbols_and_coordinates(mol: Chem.Mol) -> tuple[list[str], np.ndarray]:
    """Element symbols and (n, 3) coordinates of the molecule's first conformer."""
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    return symbols, np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)


def size_rejection(n_atoms: int, smiles: str, max_atoms: int, max_tokens: int) -> str | None:
    """Reason string if the molecule exceeds the model's size limits, else None."""
    if n_atoms > max_atoms:
        return "too_many_atoms"
    if len(tokenize_smiles(smiles)) > max_tokens:
        return "too_many_tokens"
    return None


# ----------------------------------------------------------------------------- weights
def boltzmann_weights(relative_free_energy_kcal: np.ndarray, temperature_k: float = ROOM_TEMPERATURE_K) -> np.ndarray:
    """Normalised Boltzmann weights exp(-G / kT) over the finite entries; NaN/inf entries get 0.

    Args:
        relative_free_energy_kcal: (n,) free energies in kcal/mol (any common offset).
    Returns:
        (n,) float64 weights summing to 1 over finite entries (all zeros if none is finite).
    """
    energies = np.asarray(relative_free_energy_kcal, dtype=np.float64)
    finite = np.isfinite(energies)
    weights = np.zeros_like(energies)
    if finite.any():
        shifted = energies[finite] - energies[finite].min()  # avoids overflow
        unnormalised = np.exp(-shifted / (BOLTZMANN_KCAL_PER_MOL_K * temperature_k))
        weights[finite] = unnormalised / unnormalised.sum()
    return weights


def normalise_columns(weights: np.ndarray) -> np.ndarray:
    """Rescale each column of (n, m) weights to sum to 1 (columns summing to 0 stay 0)."""
    totals = weights.sum(axis=0, keepdims=True)
    return np.divide(weights, totals, out=np.zeros_like(weights, dtype=np.float64), where=totals > 0)


def select_conformers(weights: np.ndarray, min_weight: float, max_conformers: int) -> np.ndarray:
    """Indices of conformers worth keeping, most important first.

    A conformer is kept if its weight reaches `min_weight` in at least one medium; the most
    populated conformer of every medium is always kept; at most `max_conformers` survive
    (ranked by their largest weight over media).

    Args:
        weights: (n_conformers, n_media) normalised weights.
    Returns:
        int64 indices into the conformer axis.
    """
    weights = np.asarray(weights, dtype=np.float64)
    importance = weights.max(axis=1)
    keep = importance >= min_weight
    populated_media = weights.sum(axis=0) > 0
    keep[np.argmax(weights[:, populated_media], axis=0)] = True
    candidates = np.flatnonzero(keep)
    ranked = candidates[np.argsort(-importance[candidates], kind="stable")]
    return ranked[:max_conformers].astype(np.int64)


# ----------------------------------------------------------------------------- splits
def scaffold_of(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES. Acyclic molecules get their own canonical SMILES (without
    stereo) as pseudo-scaffold, so they don't all land in one split, and the same molecule gets the
    same pseudo-scaffold in every source whatever its kekulé form."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"unparsable:{smiles}"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold if scaffold else "acyclic:" + Chem.MolToSmiles(mol, isomericSmiles=False)


def molecule_identity(smiles: str) -> tuple[str, str, int]:
    """(scaffold, molecule key, heavy-atom count) of a SMILES, from one parse.

    The molecule key is the canonical SMILES without stereo, so stereoisomers and kekulé forms of one
    molecule share it in every source; `scaffold` is `scaffold_of(smiles)`. Unparsable strings get
    their own key and scaffold and 0 heavy atoms.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"unparsable:{smiles}", f"unparsable:{smiles}", 0
    key = Chem.MolToSmiles(mol, isomericSmiles=False)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return (scaffold or "acyclic:" + key), key, mol.GetNumHeavyAtoms()


def split_of_scaffold(scaffold: str, fractions: Sequence[float] = (0.8, 0.1, 0.1), salt: str = "hidra") -> int:
    """Deterministic split (0 train, 1 val, 2 test) from a hash of the scaffold.

    The same scaffold maps to the same split in every file and every run, so a molecule present
    in several sources (or in the mol3d pretraining data) can never leak across splits.
    """
    digest = hashlib.sha1(f"{salt}|{scaffold}".encode()).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    boundaries = np.cumsum(fractions)
    return int(min(np.searchsorted(boundaries, position, side="right"), len(fractions) - 1))


# ----------------------------------------------------------------------------- records / writer
@dataclass
class ConformerRecord:
    """One row of a converted file (one conformer in one geometry medium)."""

    smiles: str
    selfies: str
    molecule_key: str
    atoms: list[str]
    coords: np.ndarray  # (n_atoms, 3) Angstrom
    group_label: str
    conformer_id: int
    geometry_medium: str
    relative_energy_kcal: float
    weights: np.ndarray  # (n_media,)


@dataclass
class GroupResult:
    """Worker output for one source molecule: kept rows and per-reason drop counts."""

    records: list[ConformerRecord] = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    failure: str | None = None  # set when the whole molecule was rejected


class MoleculeFileWriter:
    """Streams ConformerRecords into a converted molecule file (layout in the module docstring)."""

    def __init__(self, path: str, media: Sequence[str], source_attrs: dict[str, str], chunk_rows: int = 20_000):
        self.path, self.media, self.chunk_rows = path, list(media), chunk_rows
        self.buffer: list[ConformerRecord] = []
        self.n_rows = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.file = h5py.File(path, "w")
        text, floats = h5py.string_dtype("utf-8"), h5py.vlen_dtype(np.float32)
        self.file.attrs["source_file"] = source_attrs.get("source", "")

        def column(group, name, dtype, shape_tail=()):
            return group.create_dataset(name, shape=(0, *shape_tail), maxshape=(None, *shape_tail), dtype=dtype, chunks=True)

        self.core = {
            "smiles": column(self.file, "smiles", text),
            "selfies": column(self.file, "selfies", text),
            "atoms": column(self.file, "atoms", text),
            "coords": column(self.file, "coords", floats),
            "source_index": column(self.file, "source_index", np.int64),
        }
        meta = self.file.create_group("metadata")
        self.meta = {
            "molecule_key": column(meta, "molecule_key", text),
            "group_label": column(meta, "group_label", text),
            "conformer_id": column(meta, "conformer_id", np.int64),
            "geometry_medium": column(meta, "geometry_medium", text),
            "relative_energy_kcal": column(meta, "relative_energy_kcal", np.float32),
            "weights": column(meta, "weights", np.float32, (len(self.media),)),
            "split": column(meta, "split", np.int8),
        }
        meta.attrs.update(
            {
                **source_attrs,
                "media": json.dumps(self.media),
                "converter_version": CONVERTER_VERSION,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    def add(self, records: Iterable[ConformerRecord]) -> None:
        self.buffer.extend(records)
        if len(self.buffer) >= self.chunk_rows:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        rows, start = self.buffer, self.n_rows
        stop = start + len(rows)

        def append(dataset, values):
            dataset.resize(stop, axis=0)
            dataset[start:stop] = values

        append(self.core["smiles"], np.array([r.smiles for r in rows], dtype=object))
        append(self.core["selfies"], np.array([r.selfies for r in rows], dtype=object))
        append(self.core["atoms"], np.array(["|".join(r.atoms) for r in rows], dtype=object))
        coords_column = self.core["coords"]
        coords_column.resize(stop, axis=0)
        for i, r in enumerate(rows):  # row by row: h5py turns equal-length vlen rows into a 2D array
            coords_column[start + i] = np.asarray(r.coords, dtype=np.float32).ravel()
        append(self.core["source_index"], np.arange(start, stop, dtype=np.int64))
        append(self.meta["molecule_key"], np.array([r.molecule_key for r in rows], dtype=object))
        append(self.meta["group_label"], np.array([r.group_label for r in rows], dtype=object))
        append(self.meta["conformer_id"], np.array([r.conformer_id for r in rows], dtype=np.int64))
        append(self.meta["geometry_medium"], np.array([r.geometry_medium for r in rows], dtype=object))
        append(self.meta["relative_energy_kcal"], np.array([r.relative_energy_kcal for r in rows], dtype=np.float32))
        append(self.meta["weights"], np.stack([np.asarray(r.weights, dtype=np.float32) for r in rows]))
        append(self.meta["split"], np.full(len(rows), UNASSIGNED_SPLIT, dtype=np.int8))
        self.n_rows, self.buffer = stop, []

    def close(self) -> None:
        self.flush()
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------------- reporting
@dataclass
class ConversionReport:
    """Counts collected while converting one source; written as JSON next to the output."""

    source: str
    n_groups_seen: int = 0
    n_groups_kept: int = 0
    n_rows_kept: int = 0
    group_failures: Counter = field(default_factory=Counter)
    row_drops: Counter = field(default_factory=Counter)
    failure_examples: list[str] = field(default_factory=list)

    def add(self, label: str, result: GroupResult) -> None:
        self.n_groups_seen += 1
        self.row_drops.update(result.dropped)
        if result.failure:
            self.group_failures[result.failure.split(":")[0]] += 1
            if len(self.failure_examples) < 20:
                self.failure_examples.append(f"{label}: {result.failure}")
        elif result.records:
            self.n_groups_kept += 1
            self.n_rows_kept += len(result.records)

    def write(self, path: str, extra: dict | None = None) -> dict:
        summary = {
            "source": self.source,
            "groups_seen": self.n_groups_seen,
            "groups_kept": self.n_groups_kept,
            "rows_kept": self.n_rows_kept,
            "group_failures": dict(self.group_failures),
            "row_drops": dict(self.row_drops),
            "failure_examples": self.failure_examples,
            **(extra or {}),
        }
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        return summary


def vocabulary_coverage(smiles_file: str, vocab_path: str, max_rows: int = 200_000) -> dict:
    """Fraction of SMILES (first `max_rows`) whose tokens are all in the model vocabulary, and
    the most frequent missing tokens (candidates for vocabulary extension before fine-tuning)."""
    with open(vocab_path) as f:
        known = set(json.load(f)["tokens"])
    with h5py.File(smiles_file, "r") as h:
        smiles = [s.decode() if isinstance(s, bytes) else s for s in h["smiles"][:max_rows]]
    missing, rows_with_missing = Counter(), 0
    for s in smiles:
        unknown = [t for t in tokenize_smiles(s) if t not in known]
        rows_with_missing += bool(unknown)
        missing.update(unknown)
    return {
        "rows_checked": len(smiles),
        "rows_fully_covered_fraction": 1.0 - rows_with_missing / max(len(smiles), 1),
        "top_missing_tokens": dict(missing.most_common(20)),
    }
