"""PyTorch dataset over the ragged internal-coordinate HDF5 files written by
`preprocess.py`, plus the collate function that pads a batch.

All arrays are loaded into RAM once (about 36 bytes per atom, ~4.1 GB for the full
3.9M-molecule set) and strings are tokenized up front, so __getitem__ is pure slicing.

Batch layout (see `collate_batch`), B = batch, L = padded token length, N = padded atoms:
    token_ids        (B, L)    int64   <bos> string <eos> <pad>...
    token_mask       (B, L)    bool    True at real tokens
    atomic_numbers   (B, N)    int64   0 at padding
    token_positions  (B, N)    int64   position in token_ids of the atom's token (BOS-shifted)
    hydrogen_rank    (B, N)    int64   0 for heavy atoms, k for the k-th hydrogen (1-based) of its parent
    hydrogen_count   (B, N)    int64   hydrogens on the heavy atom; for a hydrogen, on its parent
    references       (B, N, 3) int64   Z-matrix references, 0 where undefined (see reference_mask)
    reference_mask   (B, N, 3) bool    True where the reference is defined
    internal_coords  (B, N, 3) float32 [r, theta_deg, phi_deg]
    coord_mask       (B, N, 3) bool    entries that carry a defined target
    atom_mask        (B, N)    bool    True at real atoms
    n_atoms          (B,)      int64
  only with graph_max_hop (graph attention bias; graph_distances.py codes, HOP_NOT_ATOM at padding):
    token_hops       (B, L, L) int8    hop classes between the atoms of atom tokens
    atom_hops        (B, N, N) int8    hop classes between decoder atoms
  only for a conditioned model (dataset `condition`; model.Conditioning, 0 = null / unknown):
    medium           (B,)      int64   1 + index into ModelConfig.condition_media
    source           (B,)      int64   1 + index into ModelConfig.condition_sources

The hop matrices are computed per item from the string (parse + BFS, ~0.7 ms per molecule in the
loader workers) until preprocessing stores them (lumi/PENDING_DECISIONS.md).

Conformer data (fine-tuning, DESIGN_finetuning.md): files converted by external_data/ carry `metadata/molecule_key`
(rows of one molecule), `metadata/weights` (n, n_media) and attrs `media`, `source`; `RaggedInternalCoords` keeps them
per file as a `ConformerTable`. mol3d files have no metadata: one structure per row, medium vacuum, source
`mol3d_b3lyp`. An item's medium is the one a sampler chose (index `(position, medium)`, sampling.py) or by default
the medium in which the row has its largest weight (vacuum for mol3d and GEOM, the own medium for Hessian QM9).
"""

from __future__ import annotations

import json
import os
import re
import warnings
import zlib
from array import array
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from augmentation import randomized_smiles_molecule
from graph_distances import HOP_NOT_ATOM, molecule_hop_matrices
from molecule_graph import build_atom_sequence, parse_molecule, ring_closure_targets, string_ranks
from tokenizers import SequenceTokenizer

ATOM_FIELDS = ("atomic_numbers", "token_positions", "parent", "references", "internal_coords", "coord_mask")


SPLIT_METHODS = ("source", "position", "scaffold")
SPLIT_NAMES = ("train", "val", "test")  # scaffold split codes 0 / 1 / 2 (external_data/make_splits.py)


def _check_ratios(train_ratio: float, val_ratio: float) -> None:
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio > 1:
        raise ValueError("invalid split ratios")


def split_indices(n: int, train_ratio: float, val_ratio: float, seed: int) -> Dict[str, np.ndarray]:
    """Deterministic random train/val/test split of `n` items by position ("position" split, runs before 2026-10-09).

    Depends on the number and order of rows: two files that differ by one dropped molecule (SMILES vs
    SELFIES preprocessing) get unrelated splits. New runs use `split_by_source`.
    """
    _check_ratios(train_ratio, val_ratio)
    perm = np.random.default_rng(seed).permutation(n)
    n_train, n_val = int(round(train_ratio * n)), int(round(val_ratio * n))
    return {"train": perm[:n_train], "val": perm[n_train : n_train + n_val], "test": perm[n_train + n_val :]}


def source_keys(source_files: Sequence[str], file_index: np.ndarray, row_index: np.ndarray) -> np.ndarray:
    """uint64 identity of each molecule's source row: crc32(basename of its source file) << 32 | row.

    Independent of the mode, atom order and which other rows preprocessing dropped.
    """
    file_hash = np.array([zlib.crc32(os.path.basename(name).encode("utf-8")) for name in source_files], dtype=np.uint64)
    return (file_hash[np.asarray(file_index, dtype=np.int64)] << np.uint64(32)) | np.asarray(row_index, dtype=np.uint64)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser: a bijective mix of uint64 keys into well-spread uint64 values (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        return x ^ (x >> np.uint64(31))


def split_by_source(keys: np.ndarray, train_ratio: float, val_ratio: float, seed: int) -> Dict[str, np.ndarray]:
    """Train/val/test split decided per molecule by a seeded hash of its source key ("source" split).

    The same source molecule lands in the same split in every preprocessed variant (SMILES, SELFIES,
    atom orders), so models trained on different variants can be compared on one test set.
    Split sizes match the ratios up to sampling noise (~0.01 % at 3.9 M molecules).

    Args:
        keys: (n,) uint64 from `source_keys`.
        train_ratio, val_ratio: fractions; the rest is test.
        seed: mixed into the hash.
    Returns:
        {"train", "val", "test"}: ascending positions into `keys`.
    Raises:
        ValueError: invalid ratios.
    """
    _check_ratios(train_ratio, val_ratio)
    mixed = _splitmix64(np.asarray(keys, dtype=np.uint64) ^ _splitmix64(np.array([seed], dtype=np.uint64))[0])
    u = (mixed >> np.uint64(11)).astype(np.float64) / float(1 << 53)  # uniform in [0, 1)
    return {"train": np.flatnonzero(u < train_ratio), "val": np.flatnonzero((u >= train_ratio) & (u < train_ratio + val_ratio)),
            "test": np.flatnonzero(u >= train_ratio + val_ratio)}


SPLIT_STAMP_ATTRS = ("split_method", "split_salt", "split_fractions")  # written by make_splits.py into every split file


def _split_stamp(attrs) -> tuple:
    """The make_splits run that wrote a split file, from its attributes (None where absent)."""
    return tuple(str(attrs[name]) if name in attrs else None for name in SPLIT_STAMP_ATTRS)


def scaffold_split_codes(files: Sequence[str]) -> np.ndarray:
    """Scaffold split code of every molecule (0 train, 1 val, 2 test), concatenated in file order ("scaffold" split).

    The codes come from `external_data/make_splits.py`, which hashes the Bemis-Murcko scaffold, so a scaffold
    lands in the same split in every source. Converted (external) files carry `metadata/split` per row (copied
    by preprocess.py); mol3d files read the sidecar `<source>_split.h5` next to their source molecule file at
    row `source_index`.

    Args:
        files: preprocessed *_internal_coords.h5 files, in loading order.
    Returns:
        (n,) int8 codes, aligned with `RaggedInternalCoords.load(files)`.
    Raises:
        ValueError: a file has neither `metadata/split` nor `source_index`, a sidecar is missing, a row is
            unassigned (code -1: make_splits.py was not run on it), or the files come from different make_splits
            runs (their SPLIT_STAMP_ATTRS differ: e.g. old sidecars next to recomputed external files).
    """
    codes, stamps = [], {}
    for path in files:
        with h5py.File(path, "r") as h:
            if "metadata/split" in h:
                codes.append(h["metadata/split"][:].astype(np.int8))
                stamps[path] = _split_stamp(h["metadata"].attrs)
                continue
            if "source_index" not in h or "source_files" not in h.attrs:
                raise ValueError(f"{path}: no metadata/split and no source_index (preprocess format 3); cannot assign scaffold splits")
            file_index, row_index = h["source_file"][:], h["source_index"][:]
            file_codes = np.full(len(row_index), -1, dtype=np.int8)
            for k, source in enumerate(json.loads(h.attrs["source_files"])):
                rows = file_index == k
                if not rows.any():
                    continue
                sidecar = os.path.splitext(source)[0] + "_split.h5"
                if not os.path.exists(sidecar):
                    raise ValueError(f"{path}: scaffold split file {sidecar} missing (external_data/make_splits.py --plain_files)")
                with h5py.File(sidecar, "r") as s:
                    file_codes[rows] = s["split"][:][row_index[rows]]
                    stamps[sidecar] = _split_stamp(s.attrs)
            codes.append(file_codes)
    if len(set(stamps.values())) > 1:
        detail = "; ".join(f"{os.path.basename(k)}: {v}" for k, v in stamps.items())
        raise ValueError(f"split files from different make_splits runs ({detail}); recompute them in one call")
    codes_arr = np.concatenate(codes) if codes else np.zeros(0, dtype=np.int8)
    unassigned = int(((codes_arr < 0) | (codes_arr >= len(SPLIT_NAMES))).sum())
    if unassigned:
        raise ValueError(f"{unassigned} molecules have no scaffold split")
    return codes_arr


def split_by_scaffold(codes: np.ndarray) -> Dict[str, np.ndarray]:
    """{"train", "val", "test"}: ascending positions of the molecules with scaffold split code 0 / 1 / 2."""
    return {name: np.flatnonzero(np.asarray(codes) == i) for i, name in enumerate(SPLIT_NAMES)}


def check_split_leaks(strings: Sequence[str], splits: Dict[str, np.ndarray]) -> None:
    """Raise if an identical string is in train and in val or test.

    Under the scaffold split this cannot happen unless a split file was computed from other strings than the
    loaded ones (e.g. mol3d sidecars made before the 2026-10-07 hydrogen repair).

    Raises:
        ValueError: with the number of leaked strings and examples.
    """
    train = {strings[int(i)] for i in splits["train"]}
    leaked = sorted({strings[int(i)] for name in ("val", "test") for i in splits[name]} & train)
    if leaked:
        raise ValueError(f"{len(leaked)} strings are in train and in val/test (e.g. {leaked[:3]}); "
                         "recompute the split files from the current strings (external_data/make_splits.py)")


def splits_for_config(data: "RaggedInternalCoords", data_cfg: dict) -> Dict[str, np.ndarray]:
    """Train/val/test positions for a data config: train.py builds it, evaluation reads it back from config.json
    (runs before 2026-10-09 have no "split": "position")."""
    n_total = data_cfg.get("n_total", len(data))
    if data_cfg.get("split", "position") == "scaffold":
        return split_by_scaffold(scaffold_split_codes(data_cfg["data_files"])[:n_total])
    if data_cfg.get("split", "position") == "source":
        if data.source_keys is None:
            raise ValueError("the source split needs source_index in every data file (preprocess format 3); use --split position")
        return split_by_source(data.source_keys[:n_total], data_cfg["train_ratio"], data_cfg["val_ratio"], data_cfg["split_seed"])
    return split_indices(n_total, data_cfg["train_ratio"], data_cfg["val_ratio"], data_cfg["split_seed"])


VACUUM = "vacuum"
MOL3D_SOURCE = "mol3d_b3lyp"
# geometry source (level of theory) of each converter's `metadata.attrs["source"]` (ideas/10 §2): GEOM-drugs and
# GEOM-QM9 share CREST/GFN2-xTB geometries; ConfSolv geometries are gas-phase DFT; Hessian QM9 is wB97X with SMD;
# "mol3d relabel" (external_data/convert_relabel.py, PENDING 17) is B3LYP-D3(BJ)/def2-SVP minima of mol3d training molecules
CONFORMER_SOURCES = {"GEOM": "geom_xtb", "ConfSolv": "confsolv_dft", "Hessian QM9": "hessian_wb97x_smd",
                     "mol3d relabel": "mol3d_relabel_d3svp"}


def dataset_label(path: str, has_metadata: bool) -> str:
    """Data set name of a preprocessed file for per-data-set metrics: "mol3d" for files without conformer metadata,
    else the file name without mode, atom order and suffix (e.g. "geom_drugs", "confsolv")."""
    if not has_metadata:
        return "mol3d"
    name = os.path.basename(path).replace("_internal_coords.h5", "")
    return re.sub(r"_(smiles|selfies)(_(string|dfs|bfs))?$", "", name)


@dataclass
class ConformerTable:
    """Conformer metadata of one loaded file.

    Attributes:
        label: data set name (`dataset_label`).
        source: geometry source key (`CONFORMER_SOURCES` values, `MOL3D_SOURCE`).
        start, n_rows: rows [start, start + n_rows) of the concatenated data.
        media: names of the weight columns.
        weights: (n_rows, len(media)) float32 Boltzmann weights of each row among its molecule's rows per medium;
            None for single-structure files (mol3d: every row a molecule of its own, medium media[0]).
        groups: (n_rows,) int64 molecule index within the file (from metadata/molecule_key); None with weights None.
    """

    label: str
    source: str
    start: int
    n_rows: int
    media: List[str]
    weights: Optional[np.ndarray] = None
    groups: Optional[np.ndarray] = None

    @property
    def is_ensemble(self) -> bool:
        return self.weights is not None

    def molecule_groups(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The entries of `rows` (data rows) that lie in this ensemble table, grouped by molecule.

        Returns:
            (order, starts): `order` indexes `rows` (this table's entries, stable-sorted by molecule); `starts` is the
            offset in `order` where each molecule begins.
        """
        inside = np.flatnonzero((rows >= self.start) & (rows < self.start + self.n_rows))
        groups = self.groups[rows[inside] - self.start]
        sort = np.argsort(groups, kind="stable")
        order, groups = inside[sort], groups[sort]
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]]) if len(groups) else np.zeros(0, dtype=np.int64)
        return order, starts

    @classmethod
    def read(cls, h: "h5py.File", path: str, start: int, n_rows: int) -> "ConformerTable":
        """Table of an open preprocessed file (`metadata/` copied by preprocess.copy_row_metadata, if any).

        Raises:
            ValueError: metadata without weights / molecule keys / media, or an unknown `source` attribute.
        """
        if "metadata" not in h:
            return cls(dataset_label(path, False), MOL3D_SOURCE, start, n_rows, [VACUUM])
        meta = h["metadata"]
        missing = [name for name in ("weights", "molecule_key") if name not in meta] + [a for a in ("media", "source") if a not in meta.attrs]
        if missing:
            raise ValueError(f"{path}: conformer metadata lacks {missing}")
        source = str(meta.attrs["source"])
        if source not in CONFORMER_SOURCES:
            raise ValueError(f"{path}: unknown conformer source {source!r} (known: {sorted(CONFORMER_SOURCES)})")
        weights = meta["weights"][:].astype(np.float32)
        media = [str(m) for m in json.loads(meta.attrs["media"])]
        if weights.shape != (n_rows, len(media)):
            raise ValueError(f"{path}: weights {weights.shape} do not match {n_rows} rows x {len(media)} media")
        _, groups = np.unique(meta["molecule_key"][:], return_inverse=True)
        return cls(dataset_label(path, True), CONFORMER_SOURCES[source], start, n_rows, media, weights, groups.astype(np.int64))


@dataclass
class RaggedInternalCoords:
    """RAM-resident contents of one or more preprocessed files, concatenated."""

    mode: str
    atom_order: str
    strings: List[str]
    n_atoms: np.ndarray
    n_heavy: np.ndarray
    atom_offsets: np.ndarray
    atoms: Dict[str, np.ndarray]  # ATOM_FIELDS, concatenated over molecules
    source_keys: Optional[np.ndarray] = None  # (n,) uint64 (`source_keys`); None if any file lacks source_index
    tables: List[ConformerTable] = field(default_factory=list)  # one per loaded file, in file order

    @property
    def has_ensembles(self) -> bool:
        """True if any loaded file holds conformer ensembles (training then samples by molecule, sampling.py)."""
        return any(table.is_ensemble for table in self.tables)

    def media_names(self) -> List[str]:
        """Media of all loaded files, vacuum first, then in order of appearance."""
        names = [VACUUM]
        for table in self.tables:
            names += [m for m in table.media if m not in names]
        return names

    def source_names(self) -> List[str]:
        """Geometry sources of all loaded files, in order of appearance."""
        return list(dict.fromkeys(table.source for table in self.tables))

    def dataset_labels(self) -> List[str]:
        """Data set labels of all loaded files, in order of appearance."""
        return list(dict.fromkeys(table.label for table in self.tables))

    def row_table(self) -> np.ndarray:
        """(n,) int index into `tables` of every row."""
        return np.repeat(np.arange(len(self.tables)), [t.n_rows for t in self.tables])

    def row_default_medium(self) -> np.ndarray:
        """(n,) int index into `media_names()`: the medium in which each row has its largest weight (single
        structures: their file's first medium)."""
        names = self.media_names()
        out = np.empty(len(self), dtype=np.int64)
        for table in self.tables:
            columns = np.array([names.index(m) for m in table.media])
            local = np.argmax(table.weights, axis=1) if table.is_ensemble else np.zeros(table.n_rows, dtype=np.int64)
            out[table.start : table.start + table.n_rows] = columns[local]
        return out

    @classmethod
    def load(cls, files: Sequence[str], with_cartesian: bool = False) -> "RaggedInternalCoords":
        """Read preprocessed files into RAM (ATOM_FIELDS, plus `cartesian` if `with_cartesian`: randomized-SMILES
        augmentation rebuilds the Z-matrix from them; ~12 bytes per atom, ~1.4 GB for mol3d)."""
        fields = ATOM_FIELDS + (("cartesian",) if with_cartesian else ())
        strings, n_atoms, n_heavy, atoms = [], [], [], {name: [] for name in fields}
        keys: Optional[List[np.ndarray]] = []
        tables: List[ConformerTable] = []
        mode = atom_order = None
        for path in files:
            with h5py.File(path, "r") as h:
                file_mode = h.attrs["mode"]
                if mode not in (None, file_mode):
                    raise ValueError(f"Mixed modes across files: {mode} vs {file_mode} ({path})")
                mode = file_mode
                file_order = str(h.attrs.get("atom_order", "string"))  # files before format 3: string order
                if atom_order not in (None, file_order):
                    raise ValueError(f"Mixed atom orders across files: {atom_order} vs {file_order} ({path})")
                atom_order = file_order
                tables.append(ConformerTable.read(h, path, len(strings), len(h["n_atoms"])))
                strings.extend(s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in h[mode][:])
                n_atoms.append(h["n_atoms"][:])
                n_heavy.append(h["n_heavy"][:])
                for name in fields:
                    atoms[name].append(h[name][:])
                if keys is not None and "source_index" in h and "source_files" in h.attrs:
                    keys.append(source_keys(json.loads(h.attrs["source_files"]), h["source_file"][:], h["source_index"][:]))
                else:
                    keys = None
        if mode is None:
            raise ValueError("no files given")
        n_atoms_arr = np.concatenate(n_atoms).astype(np.int64)
        offsets = np.concatenate([[0], np.cumsum(n_atoms_arr)]).astype(np.int64)
        return cls(
            mode=str(mode),
            atom_order=atom_order,
            strings=strings,
            n_atoms=n_atoms_arr,
            n_heavy=np.concatenate(n_heavy).astype(np.int64),
            atom_offsets=offsets,
            atoms={name: np.concatenate(chunks) for name, chunks in atoms.items()},
            source_keys=np.concatenate(keys) if keys else None,
            tables=tables,
        )

    def __len__(self) -> int:
        return len(self.strings)

    def molecule(self, index: int) -> Dict[str, np.ndarray]:
        start, end = self.atom_offsets[index], self.atom_offsets[index + 1]
        return {name: array[start:end] for name, array in self.atoms.items()}


def condition_id_maps(data: RaggedInternalCoords, condition: Tuple[Sequence[str], Sequence[str]]) -> Tuple[np.ndarray, np.ndarray]:
    """Model condition ids of the loaded data (1 + index in the model's names; 0 = null for names it does not know).

    Args:
        data: loaded files.
        condition: (media, sources) of a conditioned model (ModelConfig.condition_media / condition_sources).
    Returns:
        (medium id of each `data.media_names()` entry, source id of each loaded file in `data.tables` order).
    """
    media, sources = (list(names) for names in condition)
    medium_ids = np.array([media.index(m) + 1 if m in media else 0 for m in data.media_names()], dtype=np.int64)
    source_ids = np.array([sources.index(t.source) + 1 if t.source in sources else 0 for t in data.tables], dtype=np.int64)
    return medium_ids, source_ids


def hydrogen_counts(parent: np.ndarray, n_heavy: int) -> np.ndarray:
    """(n,) hydrogens attached to each heavy atom (positions < n_heavy) and, for a hydrogen, to its parent."""
    hydrogens = parent[n_heavy:]
    per_heavy = np.bincount(hydrogens, minlength=n_heavy)
    return np.concatenate([per_heavy, per_heavy[hydrogens]]).astype(np.int64)


def hydrogen_ranks(parent: np.ndarray) -> np.ndarray:
    """1-based index of each hydrogen among the hydrogens of its parent; 0 for heavy atoms."""
    ranks = np.zeros(len(parent), dtype=np.int64)
    counts: Dict[int, int] = {}
    for i, p in enumerate(parent):
        if p >= 0:
            counts[p] = counts.get(p, 0) + 1
            ranks[i] = counts[p]
    return ranks


class InternalCoordsDataset(Dataset):
    """Dataset of (tokenized string, atom sequence, Z-matrix targets).

    Args:
        data: loaded ragged arrays.
        tokenizer: must match `data.mode`.
        indices: subset of molecule indices (e.g. a split); default all.
        exclude_hydrogens: keep only the heavy-atom prefix of every sequence (references
            of heavy atoms never point at hydrogens, so the prefix is self-contained).
        max_atoms / max_tokens: molecules exceeding either are dropped.
        graph_max_hop: if given, items also carry `token_hops` and `atom_hops` with this max_hop.
        condition: (media, sources) of a conditioned model (ModelConfig.condition_media / condition_sources): items
            carry `medium` and `source` ids (1 + index; 0 = null for names the model does not know).
        randomize_smiles: probability per item of rewriting the molecule under a random SMILES (augmentation.py; SMILES
            data without graph bias only); the item then carries the new string's tokens, sequence and Z-matrix, and the
            stored string where the rewrite fails or exceeds max_tokens / the vocabulary. Randomness from torch's RNG in
            the loader worker: with persistent workers the stream continues across epochs (other strings every epoch), is
            the same on every rank (one seed) and restarts with each job of a chain, so it is not reproducible by design.
        ring_targets: items also carry `ring_anchor` and `ring_bonds_left` (molecule_graph.ring_closure_targets, models with
            decoder_inputs = 3), from the item's string (the rewritten one under randomize_smiles).
    Items are indexed by position, or by `(position, medium)` with `medium` an index into `data.media_names()` chosen
    by a sampler (-1: the row's default medium, `RaggedInternalCoords.row_default_medium`).
    """

    def __init__(
        self,
        data: RaggedInternalCoords,
        tokenizer: SequenceTokenizer,
        indices: Optional[np.ndarray] = None,
        exclude_hydrogens: bool = False,
        max_atoms: Optional[int] = None,
        max_tokens: Optional[int] = None,
        graph_max_hop: Optional[int] = None,
        condition: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
        randomize_smiles: float = 0.0,
        ring_targets: bool = False,
    ):
        if tokenizer.mode != data.mode:
            raise ValueError(f"tokenizer mode {tokenizer.mode} != data mode {data.mode}")
        if not 0.0 <= randomize_smiles <= 1.0:
            raise ValueError(f"randomize_smiles is a probability, got {randomize_smiles}")
        if randomize_smiles > 0 and (data.mode != "smiles" or graph_max_hop is not None):
            raise ValueError("randomize_smiles needs SMILES data and no graph bias (hop matrices are built from the stored string)")
        if randomize_smiles > 0 and "cartesian" not in data.atoms:
            raise ValueError("randomize_smiles needs the stored Cartesians: RaggedInternalCoords.load(files, with_cartesian=True)")
        self.randomize_smiles = randomize_smiles
        self.ring_targets = ring_targets
        self.max_tokens = max_tokens
        self.data = data
        self.tokenizer = tokenizer
        self.exclude_hydrogens = exclude_hydrogens
        self.graph_max_hop = graph_max_hop
        indices = np.arange(len(data)) if indices is None else np.asarray(indices)
        if tokenizer.vocab_size > np.iinfo(np.uint16).max:
            raise ValueError(f"vocabulary of {tokenizer.vocab_size} tokens does not fit the uint16 token cache")
        # token ids of all kept molecules in one flat array (+ offsets), not one numpy array per molecule: millions of
        # small Python objects made every forked loader worker copy their pages when its garbage collector touched
        # them (OOM of the first fine-tuning smoke, 22884925: 8.7 M training molecules, 8 ranks)
        tokens, lengths, kept = array("H"), array("I"), []
        for i in indices:
            ids = tokenizer.encode(data.strings[i])
            n_atoms = data.n_heavy[i] if exclude_hydrogens else data.n_atoms[i]
            if (max_atoms is not None and n_atoms > max_atoms) or (max_tokens is not None and len(ids) > max_tokens):
                continue
            tokens.extend(ids)
            lengths.append(len(ids))
            kept.append(int(i))
        self.tokens = np.frombuffer(tokens, dtype=np.uint16).copy()
        self.token_offsets = np.concatenate([[0], np.cumsum(np.frombuffer(lengths, dtype=np.uint32), dtype=np.int64)])
        del tokens, lengths
        self.indices = np.asarray(kept, dtype=np.int64)
        self.n_dropped = len(indices) - len(kept)
        self.condition = condition
        if condition is not None:
            self.medium_ids, source_ids = condition_id_maps(data, condition)
            self.default_medium = data.row_default_medium()[self.indices]
            self.source_ids = source_ids[data.row_table()[self.indices]]

    def __len__(self) -> int:
        return len(self.indices)

    def token_ids(self, position: int) -> np.ndarray:
        """int64 token ids (<bos> ... <eos>) of the molecule at `position`."""
        return self.tokens[self.token_offsets[position] : self.token_offsets[position + 1]].astype(np.int64)

    def __getitem__(self, item: Union[int, Tuple[int, int]]) -> Dict[str, np.ndarray]:
        position, medium = (item if isinstance(item, tuple) else (item, -1))
        index = int(self.indices[position])
        mol = self.data.molecule(index)
        token_ids = self.token_ids(position)
        string = self.data.strings[index]
        if self.randomize_smiles > 0 and float(torch.rand(1)) < self.randomize_smiles:
            mol, token_ids, string = self._randomized(index, mol, token_ids)
        n = int(self.data.n_heavy[index]) if self.exclude_hydrogens else int(self.data.n_atoms[index])
        references = mol["references"][:n].astype(np.int64)
        item = {
            "index": index,
            "token_ids": token_ids,
            "atomic_numbers": mol["atomic_numbers"][:n].astype(np.int64),
            "token_positions": mol["token_positions"][:n].astype(np.int64) + SequenceTokenizer.BOS_OFFSET,
            "hydrogen_rank": hydrogen_ranks(mol["parent"][:n]),
            "hydrogen_count": hydrogen_counts(mol["parent"], int(self.data.n_heavy[index]))[:n],
            "references": np.where(references >= 0, references, 0),
            "reference_mask": references >= 0,
            "internal_coords": mol["internal_coords"][:n].astype(np.float32),
            "coord_mask": mol["coord_mask"][:n].astype(bool),
        }
        if self.graph_max_hop is not None:
            item["token_hops"], item["atom_hops"] = self.hop_matrices(position, mol["parent"], n)
        if self.ring_targets:
            try:
                item["ring_anchor"], item["ring_bonds_left"] = self.ring_target_arrays(string, mol["references"], n)
            except ValueError as error:  # never seen on 60 000 rows (round 20 review); one bad row must not end a 2-day run
                warnings.warn(f"molecule {index}: no ring targets ({error})")
                item["ring_anchor"], item["ring_bonds_left"] = np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.int64)
        if self.condition is not None:
            item["medium"] = int(self.medium_ids[self.default_medium[position] if medium < 0 else medium])
            item["source"] = int(self.source_ids[position])
        return item

    def _randomized(self, index: int, mol: Dict[str, np.ndarray], token_ids: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray, str]:
        """The molecule under a random SMILES (`augmentation.randomized_smiles_molecule`) with its tokens and string, or the
        stored one if that fails."""
        stored = self.data.strings[index]
        rewritten = randomized_smiles_molecule(stored, mol, int(self.data.n_heavy[index]), self.data.atom_order,
                                               int(torch.randint(0, 2**31 - 1, (1,))))
        if rewritten is None:
            return mol, token_ids, stored
        ids = np.asarray(self.tokenizer.encode(rewritten[0]), dtype=np.int64)
        if (ids == self.tokenizer.unk_id).any() or (self.max_tokens is not None and len(ids) > self.max_tokens):
            return mol, token_ids, stored
        return rewritten[1], ids, rewritten[0]

    def ring_target_arrays(self, string: str, references: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """`ring_closure_targets` of `string` for the first n sequence rows.

        Raises:
            ValueError: the heavy-atom references rebuilt from the string differ from the stored ones (wrong string).
        """
        parsed = parse_molecule(string, self.data.mode)
        sequence = build_atom_sequence(parsed, order=self.data.atom_order)
        n_heavy = sequence.n_heavy
        if not np.array_equal(sequence.references[:n_heavy], references[:n_heavy]):
            raise ValueError(f"{string!r}: heavy-atom references rebuilt from the string differ from the stored molecule")
        anchor, bonds_left = ring_closure_targets(parsed, sequence)
        out_anchor, out_bonds = np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.int64)
        out_anchor[: min(n, n_heavy)], out_bonds[: min(n, n_heavy)] = anchor[: min(n, n_heavy)], bonds_left[: min(n, n_heavy)]
        return out_anchor, out_bonds

    def hop_matrices(self, position: int, parent: np.ndarray, n: int):
        """Hop matrices of the molecule at dataset `position` (graph_distances.molecule_hop_matrices).

        The decoder graph is rebuilt from the string with the stored hydrogen counts per heavy atom
        (the 3D data's, which differ from the string's for ~3.5 % of molecules); hydrogens of one parent
        are interchangeable in the graph, so their stored order does not matter.

        Raises:
            ValueError: the rebuilt sequence or token list does not match the stored molecule.
        """
        index = int(self.indices[position])
        parsed = parse_molecule(self.data.strings[index], self.data.mode)
        n_heavy = int(self.data.n_heavy[index])
        order = self.data.atom_order
        placement = string_ranks(parsed, build_atom_sequence(parsed, order=order))
        stored_counts = np.bincount(parent[parent >= 0], minlength=n_heavy)  # in sequence order
        counts = np.zeros(n_heavy, dtype=np.int64)
        counts[placement] = stored_counts  # build_atom_sequence takes them in string order
        sequence = build_atom_sequence(parsed, counts, order=order)
        stored_elements = self.data.atoms["atomic_numbers"][self.data.atom_offsets[index] : self.data.atom_offsets[index + 1]]
        if (sequence.n_atoms != len(parent) or len(parsed.tokens) + 2 != self.token_offsets[position + 1] - self.token_offsets[position]
                or not np.array_equal(sequence.atomic_numbers, stored_elements)):
            raise ValueError(f"molecule {index}: graph rebuilt from the string does not match the stored data")
        return molecule_hop_matrices(parsed, sequence, self.graph_max_hop, n_atoms=n)


def _pad_stack(arrays: List[np.ndarray], pad_value, dtype) -> torch.Tensor:
    """Stack 1-D/2-D arrays along a new batch dim, padding the first axis."""
    max_len = max(len(a) for a in arrays)
    trailing = arrays[0].shape[1:]
    out = np.full((len(arrays), max_len, *trailing), pad_value, dtype=dtype)
    for b, a in enumerate(arrays):
        out[b, : len(a)] = a
    return torch.from_numpy(out)


def _pad_square(arrays: List[np.ndarray], size: int, pad_value, dtype) -> torch.Tensor:
    """Stack square 2-D arrays into (B, size, size), padding rows and columns."""
    out = np.full((len(arrays), size, size), pad_value, dtype=dtype)
    for b, a in enumerate(arrays):
        out[b, : len(a), : len(a)] = a
    return torch.from_numpy(out)


def collate_batch(items: List[Dict[str, np.ndarray]], pad_id: int) -> Dict[str, torch.Tensor]:
    """Pad a list of dataset items into batch tensors (layout in the module docstring)."""
    token_ids = _pad_stack([it["token_ids"] for it in items], pad_id, np.int64)
    n_atoms = torch.tensor([len(it["atomic_numbers"]) for it in items], dtype=torch.int64)
    atom_mask = torch.arange(int(n_atoms.max()))[None, :] < n_atoms[:, None]
    optional = {}
    if "token_hops" in items[0]:
        optional["token_hops"] = _pad_square([it["token_hops"] for it in items], token_ids.shape[1], HOP_NOT_ATOM, np.int8)
        optional["atom_hops"] = _pad_square([it["atom_hops"] for it in items], atom_mask.shape[1], HOP_NOT_ATOM, np.int8)
    if "ring_anchor" in items[0]:  # decoder_inputs = 3
        optional["ring_anchor"] = _pad_stack([it["ring_anchor"] for it in items], -1, np.int64)
        optional["ring_bonds_left"] = _pad_stack([it["ring_bonds_left"] for it in items], 0, np.int64)
    for key in ("medium", "source"):  # conditioned models only
        if key in items[0]:
            optional[key] = torch.tensor([it[key] for it in items], dtype=torch.int64)
    return {
        "index": torch.tensor([it["index"] for it in items], dtype=torch.int64),
        "token_ids": token_ids,
        "token_mask": token_ids != pad_id,
        "atomic_numbers": _pad_stack([it["atomic_numbers"] for it in items], 0, np.int64),
        "token_positions": _pad_stack([it["token_positions"] for it in items], 0, np.int64),
        "hydrogen_rank": _pad_stack([it["hydrogen_rank"] for it in items], 0, np.int64),
        "hydrogen_count": _pad_stack([it["hydrogen_count"] for it in items], 0, np.int64),
        "references": _pad_stack([it["references"] for it in items], 0, np.int64),
        "reference_mask": _pad_stack([it["reference_mask"] for it in items], False, bool),
        "internal_coords": _pad_stack([it["internal_coords"] for it in items], 0.0, np.float32),
        "coord_mask": _pad_stack([it["coord_mask"] for it in items], False, bool),
        "atom_mask": atom_mask,
        "n_atoms": n_atoms,
        **optional,
    }


class CollateWithPad:
    """Picklable collate wrapper for DataLoader workers."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, items):
        return collate_batch(items, self.pad_id)


def describe(data: RaggedInternalCoords) -> str:
    """One-line summary used in logs."""
    return json.dumps(
        {"mode": data.mode, "atom_order": data.atom_order, "n_molecules": len(data), "n_atoms_mean": float(data.n_atoms.mean()), "n_atoms_max": int(data.n_atoms.max())}
    )
