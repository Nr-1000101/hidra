"""Training-row sampler for conformer ensembles (fine-tuning, DESIGN_finetuning.md §3.2, decision D4).

A conformer file holds several rows (conformers) per molecule with Boltzmann weights per medium. Iterating over rows
would weight molecules by their number of conformers (GEOM-drugs: 17.6 per molecule) and ignore the weights, so an
epoch is one pass over molecules instead:

    for every ensemble molecule, once per epoch, in random order:
        medium ~ uniform over the media in which the molecule has weight      (ideas/10 risk 12)
        row    ~ weights[rows of the molecule, medium]
    plus single-structure rows (mol3d) so that a fraction `external_fraction` of every batch is ensemble data

Weights enter the sampling only, never the loss (no double counting, ideas/10 risk 7). External sources are balanced
by molecules (each ensemble molecule once per epoch, whatever its file). The single-structure rows are a fresh random
subset each epoch. Every draw is vectorised per file (cumulative weights + searchsorted), seeded by (seed, epoch), so
an epoch is reproducible and a resumed run continues the same sequence. Under DDP every rank draws the same epoch and
takes its own stride of each pool; all ranks get the same number of items (equal step counts).

Items are `(position, medium)` pairs for `InternalCoordsDataset.__getitem__`, medium an index into
`RaggedInternalCoords.media_names()` (-1 for single structures: their default medium).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
from torch.utils.data import Sampler

from dataset import InternalCoordsDataset


@dataclass
class _EnsembleFile:
    """Dataset positions of one ensemble file, sorted by molecule, with their weights."""

    positions: np.ndarray  # (m,) dataset positions, grouped by molecule
    weights: np.ndarray  # (m, k) float64 weights of those rows
    starts: np.ndarray  # (g + 1,) row offsets of the molecules in `positions`
    columns: np.ndarray  # (k,) index into media_names() of each weight column
    valid: np.ndarray  # (g, k) bool: the molecule has weight in that medium


def _ensemble_files(dataset: InternalCoordsDataset, excluded_media: Sequence[str] = ()) -> List[_EnsembleFile]:
    """Group the dataset's rows of every ensemble file by molecule.

    Args:
        excluded_media: media never drawn (`train.py --holdout_media`): their weight columns count as invalid.
    Raises:
        ValueError: a molecule without weight in any medium (the converters normalise every molecule's weights), or
            only in excluded media.
    """
    names = dataset.data.media_names()
    files = []
    for table in dataset.data.tables:
        if not table.is_ensemble:
            continue
        positions, starts = table.molecule_groups(dataset.indices)
        weights = table.weights[dataset.indices[positions] - table.start].astype(np.float64)
        totals = np.add.reduceat(weights, starts, axis=0) if len(starts) else np.zeros((0, weights.shape[1]))
        weightless = int((~(totals > 0).any(axis=1)).sum())
        if weightless:
            raise ValueError(f"{table.label}: {weightless} molecules without weight in any medium")
        valid = (totals > 0) & ~np.isin(np.array(table.media), list(excluded_media))[None, :]
        stranded = int((~valid.any(axis=1)).sum())
        if stranded:
            raise ValueError(f"{table.label}: {stranded} molecules have weight only in held-out media {list(excluded_media)}")
        files.append(_EnsembleFile(positions, weights, np.r_[starts, len(positions)],
                                   np.array([names.index(m) for m in table.media]), valid))
    return files


def draw_conformers(file: _EnsembleFile, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One (row, medium) per molecule of `file`: medium uniform over the valid media, row by its weight there.

    Returns:
        (positions, media): (g,) dataset positions and (g,) indices into media_names().
    """
    n_groups = len(file.starts) - 1
    # medium: the j-th valid column with j uniform in [0, n_valid)
    n_valid = file.valid.sum(axis=1)
    pick = np.floor(rng.random(n_groups) * n_valid).astype(np.int64)
    column = np.argmax(np.cumsum(file.valid, axis=1) > pick[:, None], axis=1)
    # row: inverse CDF of the chosen column's weights within the molecule
    group_of_row = np.repeat(np.arange(n_groups), np.diff(file.starts))
    chosen = file.weights[np.arange(len(group_of_row)), column[group_of_row]]
    cumulative = np.cumsum(chosen)
    base = np.r_[0.0, cumulative][file.starts[:-1]]
    total = cumulative[file.starts[1:] - 1] - base
    target = base + rng.random(n_groups) * total
    rows = np.minimum(np.searchsorted(cumulative, target, side="right"), file.starts[1:] - 1)
    # a target rounded up to the molecule's total lands past its last weighted row: step back to that row
    last_weighted = np.maximum.accumulate(np.where(chosen > 0, np.arange(len(chosen)), 0))
    rows = last_weighted[rows]
    return file.positions[rows], file.columns[column]


class ConformerGroupSampler(Sampler):
    """Epochs of one draw per ensemble molecule plus single-structure rows at a per-batch quota (module docstring).

    Args:
        dataset: training dataset; ensemble rows are grouped per file by `ConformerTable.groups`.
        external_fraction: fraction of the items (and of every batch, up to rounding) that are ensemble draws; the
            single-structure rows fill the rest. 1 (or no single-structure rows): ensemble draws only.
        seed: base seed; epoch e uses (seed, e).
        rank, world_size: DDP position.
        repeated: dataset positions to oversample (`train.py --ring_oversample`: rows whose largest ring has >= 9
            atoms), or None. A single-structure row in it enters the single-row pool `repeats` times (its share of
            the single-row quota rises like `RepeatedRowSampler`'s); an ensemble molecule with any row in it gets
            `repeats` independent draws per epoch (more ensemble items, and the single-row quota follows by
            external_fraction).
        repeats: visits per epoch of the `repeated` rows / molecules (>= 1; 1 = no oversampling, the same item
            sequence as without `repeated`).
        excluded_media: media names never drawn (`train.py --holdout_media`); the molecules stay and are drawn in
            their other media.
    Raises:
        ValueError: no ensemble molecule in `dataset`, external_fraction outside (0, 1], repeats < 1 or a repeated
            position outside the dataset.
    """

    def __init__(self, dataset: InternalCoordsDataset, external_fraction: float, seed: int, rank: int = 0, world_size: int = 1,
                 repeated: Optional[np.ndarray] = None, repeats: int = 1, excluded_media: Sequence[str] = ()):
        if not 0 < external_fraction <= 1:
            raise ValueError(f"external_fraction must be in (0, 1], got {external_fraction}")
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")
        repeated = np.zeros(0, dtype=np.int64) if repeated is None or repeats == 1 else np.asarray(repeated, dtype=np.int64)
        if len(repeated) and (repeated.min() < 0 or repeated.max() >= len(dataset)):
            raise ValueError("repeated positions outside the dataset")
        self.files = _ensemble_files(dataset, excluded_media)
        self.repeats = repeats
        # per file: molecules with a repeated row, drawn `repeats` times per epoch
        self.repeated_groups = [np.flatnonzero(np.add.reduceat(np.isin(f.positions, repeated), f.starts[:-1]) > 0)
                                if len(repeated) and len(f.positions) else np.zeros(0, dtype=np.int64) for f in self.files]
        self.n_ensemble = sum(len(f.starts) - 1 + (repeats - 1) * len(g) for f, g in zip(self.files, self.repeated_groups))
        if self.n_ensemble == 0:
            raise ValueError("ConformerGroupSampler needs ensemble rows (files with metadata/weights)")
        ensemble_positions = np.concatenate([f.positions for f in self.files])
        self.single = np.setdiff1d(np.arange(len(dataset)), ensemble_positions)
        self.single_pool = np.concatenate([self.single, np.repeat(np.intersect1d(self.single, repeated), repeats - 1)])
        self.n_single = 0 if len(self.single) == 0 else int(round(self.n_ensemble * (1 - external_fraction) / external_fraction))
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_ensemble // self.world_size + self.n_single // self.world_size

    def epoch_items(self) -> Tuple[np.ndarray, np.ndarray]:
        """This rank's (positions, media) of the current epoch, in iteration order."""
        rng = np.random.default_rng([self.seed, self.epoch])
        draws = [draw_conformers(f, rng) for f in self.files]
        for _ in range(self.repeats - 1):  # extra draws of the oversampled molecules (none when repeats == 1)
            draws += [tuple(a[g] for a in draw_conformers(f, rng)) for f, g in zip(self.files, self.repeated_groups) if len(g)]
        order = rng.permutation(self.n_ensemble)
        n_ensemble, n_single = self.n_ensemble // self.world_size, self.n_single // self.world_size
        positions = np.concatenate([p for p, _ in draws])[order][self.rank :: self.world_size][:n_ensemble]
        media = np.concatenate([m for _, m in draws])[order][self.rank :: self.world_size][:n_ensemble]
        cycles = -(-self.n_single // max(len(self.single_pool), 1))  # more single rows requested than the pool holds: cycle
        single = (np.concatenate([rng.permutation(self.single_pool) for _ in range(cycles)])[: self.n_single] if self.n_single
                  else self.single[:0])
        single = single[self.rank :: self.world_size][:n_single]
        # spread the ensemble items evenly: item k is an ensemble draw iff floor((k + 1) a / L) > floor(k a / L)
        length = n_ensemble + n_single
        k = np.arange(length)
        is_ensemble = (k + 1) * n_ensemble // length > k * n_ensemble // length
        out_positions = np.empty(length, dtype=np.int64)
        out_media = np.full(length, -1, dtype=np.int64)
        out_positions[is_ensemble], out_media[is_ensemble] = positions, media
        out_positions[~is_ensemble] = single
        return out_positions, out_media

    def __iter__(self) -> Iterator[Tuple[int, int]]:
        positions, media = self.epoch_items()
        return iter(zip(positions.tolist(), media.tolist()))


class RepeatedRowSampler(Sampler):
    """Epochs that visit every training row once and the rows in `repeated` `repeats` times (round 20: ring oversampling).

    Rows with a large ring are ~0.35 % of mol3d (largest ring >= 9 atoms); repeating them raises their share of the
    gradient steps without dropping or reweighting anything else (`train.py --ring_oversample`). Shuffled per epoch with
    (seed, epoch); under DDP every rank draws the same epoch and takes its stride, cut to equal lengths (like
    DistributedSampler with drop_last), so a resumed run continues the same sequence.

    Args:
        n_rows: dataset length.
        repeated: dataset positions to repeat.
        repeats: visits per epoch of those positions (>= 1; 1 = plain shuffling).
        seed: base seed; rank, world_size: DDP position.
    Raises:
        ValueError: repeats < 1 or a position outside the dataset.
    """

    def __init__(self, n_rows: int, repeated: np.ndarray, repeats: int, seed: int, rank: int = 0, world_size: int = 1):
        repeated = np.asarray(repeated, dtype=np.int64)
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")
        if len(repeated) and (repeated.min() < 0 or repeated.max() >= n_rows):
            raise ValueError("repeated positions outside the dataset")
        self.rows = np.concatenate([np.arange(n_rows, dtype=np.int64), np.repeat(repeated, repeats - 1)])
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows) // self.world_size

    def __iter__(self) -> Iterator[int]:
        order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.rows))
        return iter(self.rows[order][self.rank :: self.world_size][: len(self)].tolist())
