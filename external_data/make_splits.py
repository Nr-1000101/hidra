#!/usr/bin/env python
"""Assign train / val / test splits by Bemis-Murcko scaffold, consistently across all sources.

Scaffold groups up to `--max_scaffold_fraction` of all molecules stay whole: their split is a hash of the
scaffold (`common.split_of_scaffold`), so every molecule sharing the scaffold falls in the same split in every
converted file and in the mol3d sidecars. Larger groups (benzene alone is ~17 % of mol3d) are split by molecule
(a hash of the stereo-free canonical SMILES): kept whole they would put a large, common slice of chemistry in a
single split and make train / val / test differ in composition. Either way one molecule (all its stereoisomers,
conformers and sources) has one split, so identical strings never cross splits. This prevents leakage when
sources overlap (PubChem contains most of ChEMBL / ZINC, hence GEOM-drugs and ConfSolv molecules also appear in
Molecule3D). Group sizes are counted over all files of the call, so pass every file in one call.

Every row is keyed by its own string (2026-10-16): a converted file's molecule group (`metadata/molecule_key`, an
InChIKey) can hold several strings (tautomers, bond orders perceived per geometry: 9 352 groups), and keying the group
by its first row's string put the other strings in a split of their own choosing, so 438 identical strings crossed
splits between files. Now the keys of one group and identical keys in all files form one component (union-find),
and a component gets one split: the split of its smallest key under the rule above, or, with `--frozen_plain_files`,
the split the existing mol3d sidecars give its keys (they are read, not rewritten: a pretraining run on them keeps its
split). A component whose frozen keys disagree keeps each frozen key's split (reported as conflicts).
`--frozen_files` (2026-11-12) does the same for converted files that already carry a split: their `metadata/split` is read
as frozen, only files still unassigned (all -1, i.e. a newly converted source) get new splits, and the large scaffolds
are counted over the frozen files' molecules only, so a new file cannot move a scaffold across the 0.1 % limit and
re-split molecules of existing test sets (T1, T10k, T-macro, RL evaluation rows). This reproduces the earlier
large-scaffold set when the frozen files are the ones of the run that made the splits.
`--preprocessed_files` then copies the new splits into preprocessed files (`metadata/split` via `source_index`), so
they need not be preprocessed again.

  converted files (with metadata/): metadata/split is written in place.
  plain molecule files (mol3d_mil*.h5): a sidecar <name>_split.h5 with `split` (int8 per row).
The JSON report gives split sizes per file, the molecules shared between converted files and, per split, the
heavy-atom-count quantiles and the shares of the largest scaffolds (the distribution check).

Usage:
    python make_splits.py --files external/geom_drugs.h5 external/confsolv.h5 external/hessian_qm9.h5 \
        --plain_files ../mol3d_data/mol3d_mil1.h5 --report external/splits_report.json
"""

from __future__ import annotations

import argparse
import itertools
from functools import partial
import json
import math
import os
from collections import Counter
from collections.abc import Sequence

import h5py
import numpy as np

from common import SPLIT_NAMES, apply_to_each, molecule_identity, ordered_parallel_map, split_of_scaffold

TOP_SCAFFOLDS = 10  # largest scaffolds listed per split in the report
SPLIT_ATTRS = ("split_fractions", "split_salt", "split_method")  # the stamp dataset.SPLIT_STAMP_ATTRS compares


def _decode(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def identities_for(smiles: Sequence[str], n_workers: int) -> list[tuple[str, str, int]]:
    """`common.molecule_identity` of every SMILES, computed in parallel, in input order."""
    workers = n_workers if len(smiles) > 1000 else 1
    return list(ordered_parallel_map(partial(apply_to_each, molecule_identity), list(smiles), workers, 2000))


def large_scaffolds(scaffold_of_key: dict[str, str], max_fraction: float) -> set[str]:
    """Scaffolds shared by more than `max_fraction` of the unique molecules (split by molecule, not as a group).

    Args:
        scaffold_of_key: scaffold of every unique molecule key over all files.
        max_fraction: largest group kept whole, as a fraction of the unique molecules; <= 0 keeps every group whole.
    Returns:
        the scaffolds above the limit.
    """
    if max_fraction <= 0:
        return set()
    limit = max(1, math.ceil(max_fraction * len(scaffold_of_key)))
    return {scaffold for scaffold, n in Counter(scaffold_of_key.values()).items() if n > limit}


def split_of_molecule(scaffold: str, key: str, large: set[str], fractions, salt: str) -> int:
    """Split code of one molecule: its scaffold's hash, or its own key's hash when the scaffold group is large."""
    return split_of_scaffold(f"molecule:{key}" if scaffold in large else scaffold, fractions, salt)


class UnionFind:
    """Disjoint sets of hashable items (path halving, union by size)."""

    def __init__(self):
        self.parent: dict = {}
        self.size: dict = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        self.size.setdefault(item, 1)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            if self.size[a] < self.size[b]:
                a, b = b, a
            self.parent[b] = a
            self.size[a] += self.size[b]


def component_splits(base: dict[str, int], groups: Sequence[Sequence[str]], frozen: dict[str, int]) -> tuple[dict[str, int], dict]:
    """One split per component of keys linked by `groups` (module docstring).

    Args:
        base: split of every key under the scaffold / molecule rule.
        groups: keys that must share a split (the distinct row keys of each molecule group of a converted file).
        frozen: keys whose split is fixed (existing sidecars).
    Returns:
        (split of every key, {"merged_components": components with > 1 key, "conflicts": components whose frozen
        keys disagree}).
    """
    sets = UnionFind()
    for key in base:
        sets.find(key)
    for keys in groups:
        for other in keys[1:]:
            sets.union(keys[0], other)
    members: dict = {}
    for key in base:
        members.setdefault(sets.find(key), []).append(key)
    split_of_key, merged, conflicts = {}, 0, 0
    for keys in members.values():
        merged += len(keys) > 1
        fixed = sorted({frozen[k] for k in keys if k in frozen})
        conflicts += len(fixed) > 1
        if fixed:  # the smallest frozen key decides for the others
            code = frozen[min(k for k in keys if k in frozen)]
        else:
            code = base[min(keys)]
        for key in keys:
            split_of_key[key] = frozen.get(key, code)
    return split_of_key, {"merged_components": merged, "conflicts": conflicts}


def refresh_preprocessed(path: str) -> int:
    """Copy the split of every row's source row into a preprocessed file's `metadata/split` (and the split attrs).

    Returns:
        number of rows whose split changed.
    Raises:
        ValueError: no metadata/split, source_index or source_files in `path`.
    """
    with h5py.File(path, "r+") as h:
        if "metadata/split" not in h or "source_index" not in h or "source_files" not in h.attrs:
            raise ValueError(f"{path}: not a preprocessed converted file (metadata/split, source_index, source_files)")
        sources = json.loads(h.attrs["source_files"])
        file_index, row_index = h["source_file"][:], h["source_index"][:]
        old = h["metadata/split"][:]
        new = np.full(len(old), -1, dtype=np.int8)
        for k, source in enumerate(sources):
            rows = file_index == k
            with h5py.File(source, "r") as src:
                new[rows] = src["metadata/split"][:][row_index[rows]]
                attrs = {name: src["metadata"].attrs[name] for name in SPLIT_ATTRS if name in src["metadata"].attrs}
        h["metadata/split"][...] = new
        h["metadata"].attrs.update(attrs)
    return int((old != new).sum())


def distribution_report(identity_of_key: dict[str, tuple[str, int]], split_of_key: dict[str, int], large: set[str]) -> dict:
    """Per split over unique molecules: count, heavy-atom quantiles, share of split-by-molecule molecules, top scaffolds."""
    report = {}
    for code, name in enumerate(SPLIT_NAMES):
        keys = [k for k, s in split_of_key.items() if s == code]
        if not keys:
            report[name] = {"molecules": 0}
            continue
        heavy = np.array([identity_of_key[k][1] for k in keys])
        scaffolds = Counter(identity_of_key[k][0] for k in keys)
        report[name] = {
            "molecules": len(keys),
            "heavy_atoms_p10_p50_p90_mean": [*map(float, np.percentile(heavy, [10, 50, 90])), float(heavy.mean())],
            "share_in_large_scaffolds": sum(n for s, n in scaffolds.items() if s in large) / len(keys),
            "top_scaffolds": {s: round(n / len(keys), 5) for s, n in scaffolds.most_common(TOP_SCAFFOLDS)},
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="*", default=[], help="converted files (metadata/split written in place)")
    parser.add_argument("--plain_files", nargs="*", default=[], help="mol3d-style files (sidecar split files)")
    parser.add_argument("--fractions", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    parser.add_argument("--salt", default="hidra", help="changing it reshuffles all splits consistently")
    parser.add_argument("--max_scaffold_fraction", type=float, default=0.001,
                        help="scaffold groups above this fraction of the unique molecules are split by molecule (0: never)")
    parser.add_argument("--n_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--report", default=None)
    parser.add_argument("--frozen_plain_files", action="store_true",
                        help="read the existing sidecars of --plain_files instead of rewriting them (their splits are kept)")
    parser.add_argument("--frozen_files", action="store_true",
                        help="keep the existing metadata/split of --files that have one; only unassigned files (all -1) get "
                             "new splits; large scaffolds counted over the frozen files only (with already split files and "
                             "--plain_files, needs --frozen_plain_files)")
    parser.add_argument("--preprocessed_files", nargs="*", default=[],
                        help="preprocessed converted files whose metadata/split is refreshed from their source files")
    args = parser.parse_args(argv)
    if abs(sum(args.fractions) - 1.0) > 1e-6:
        parser.error("--fractions must sum to 1")

    # pass 1: identity (scaffold, key, heavy atoms) of every row's string; the molecule groups of converted files
    row_keys: dict[str, list[str]] = {}  # per file: the identity key of every row
    identity_of_key: dict[str, tuple[str, int]] = {}  # molecule key -> (scaffold, heavy atoms)
    group_keys: set[str] = set()  # keys counted for the large-scaffold limit: per group its first row's (as before 2026-10-16)
    groups: list[list[str]] = []  # distinct keys of each multi-string molecule group
    keys_by_file: dict[str, set[str]] = {}
    group_keys_by_file: dict[str, set[str]] = {}
    frozen_file_splits: dict[str, np.ndarray] = {}  # --frozen_files: converted files that already carry a split
    frozen_file_stamps: dict[str, tuple[str, ...]] = {}
    for path in [*args.files, *args.plain_files]:
        with h5py.File(path, "r") as h:
            smiles = _decode(h["smiles"][:])
            source_keys = _decode(h["metadata/molecule_key"][:]) if path in args.files else list(range(len(smiles)))
            if args.frozen_files and path in args.files:
                existing = h["metadata/split"][:]
                if (existing >= 0).all():
                    frozen_file_splits[path] = existing
                    frozen_file_stamps[path] = tuple(str(h["metadata"].attrs.get(name)) for name in SPLIT_ATTRS)
                elif (existing >= 0).any():
                    raise ValueError(f"{path}: partly assigned metadata/split; --frozen_files needs all rows set or none")
        unique = list(dict.fromkeys(smiles))
        identity_of = dict(zip(unique, identities_for(unique, args.n_workers), strict=True))
        row_keys[path] = [identity_of[s][1] for s in smiles]
        for scaffold, key, heavy in identity_of.values():
            identity_of_key.setdefault(key, (scaffold, heavy))
        keys_of_group: dict = {}
        for source_key, key in zip(source_keys, row_keys[path]):
            keys_of_group.setdefault(source_key, dict.fromkeys([key]))[key] = None
        group_keys_by_file[path] = {next(iter(keys)) for keys in keys_of_group.values()}
        group_keys.update(group_keys_by_file[path])
        groups += [list(keys) for keys in keys_of_group.values() if len(keys) > 1]
        if path in args.files:
            keys_by_file[path] = set(source_keys)
        print(f"{path}: {len(smiles)} rows, {len(keys_of_group)} molecules, "
              f"{sum(len(k) > 1 for k in keys_of_group.values())} with several strings", flush=True)

    if frozen_file_splits and args.plain_files and not args.frozen_plain_files:
        raise ValueError("--frozen_files with already split files needs --frozen_plain_files when --plain_files are given "
                         "(their sidecars would be rewritten under another large-scaffold set)")
    # pass 2: group sizes over all files (as before 2026-10-16, so the large scaffolds do not move), a split per key,
    # then one split per component of linked keys
    if args.frozen_files:  # count over the frozen files only: a new file must not move the 0.1 % limit
        frozen_sources = [*frozen_file_splits, *(args.plain_files if args.frozen_plain_files else [])]
        group_keys = set().union(*(group_keys_by_file[p] for p in frozen_sources)) if frozen_sources else group_keys
    large = large_scaffolds({k: identity_of_key[k][0] for k in group_keys}, args.max_scaffold_fraction)
    base = {k: split_of_molecule(v[0], k, large, args.fractions, args.salt) for k, v in identity_of_key.items()}
    method = (f"Bemis-Murcko scaffold hash; scaffolds above {args.max_scaffold_fraction} of the molecules split by "
              "molecule (external_data/make_splits.py)")
    attrs = {"split_fractions": json.dumps(list(args.fractions)), "split_salt": args.salt, "split_method": method}
    frozen: dict[str, int] = {}
    if args.frozen_plain_files:
        stamps = set()
        for path in args.plain_files:
            with h5py.File(os.path.splitext(path)[0] + "_split.h5", "r") as h:
                codes = h["split"][:]
                stamps.add(tuple(str(h.attrs.get(name)) for name in SPLIT_ATTRS))
                attrs = {name: h.attrs[name] for name in SPLIT_ATTRS if name in h.attrs}
            for key, code in zip(row_keys[path], codes.tolist()):
                if frozen.setdefault(key, code) != code:
                    raise ValueError(f"{path}: frozen sidecars give {key!r} two splits")
        if len(stamps) > 1:
            raise ValueError(f"frozen sidecars come from different make_splits runs: {stamps}")
    stamp = tuple(str(attrs.get(name)) for name in SPLIT_ATTRS)
    for path, file_stamp in frozen_file_stamps.items():
        if file_stamp != stamp:  # another salt / fractions / limit: frozen and new splits would follow different rules
            raise ValueError(f"{path}: split stamp {file_stamp} differs from this run's {stamp}; use the same --salt, "
                             "--fractions and --max_scaffold_fraction, or recompute without --frozen_files")
    frozen_disagreements = 0  # identical keys with different frozen splits (between files, or a file and a sidecar)
    for path, codes in frozen_file_splits.items():
        for key, code in zip(row_keys[path], codes.tolist()):
            frozen_disagreements += frozen.setdefault(key, code) != code
    if frozen_disagreements:  # a frozen file would be rewritten in place: refuse instead
        raise ValueError(f"{frozen_disagreements} rows of frozen files give an identical string another split than an "
                         "earlier frozen file or sidecar; recompute without --frozen_files (prepare.sh RESPLIT=1)")
    split_of_key, components = component_splits(base, groups, frozen)
    report = {"fractions": list(args.fractions), "salt": args.salt, "max_scaffold_fraction": args.max_scaffold_fraction,
              "unique_molecules": len(identity_of_key), "large_scaffolds": len(large), "multi_string_groups": len(groups),
              "frozen_plain_files": args.frozen_plain_files, "frozen_files": sorted(frozen_file_splits),
              "frozen_disagreements": frozen_disagreements, **components, "files": {}, "shared_molecules": {}}
    files_with_key = Counter(k for keys in row_keys.values() for k in set(keys))
    for path, keys in row_keys.items():
        split = np.array([split_of_key[k] for k in keys], dtype=np.int8)
        if path in args.files:
            with h5py.File(path, "r+") as h:
                changed = int((h["metadata/split"][:] != split).sum())
                h["metadata/split"][...] = split
                h["metadata"].attrs.update(attrs)
                h["metadata"].attrs["split_components"] = "rows keyed by their own string; molecule groups and identical keys share a split"
        elif args.frozen_plain_files:
            with h5py.File(os.path.splitext(path)[0] + "_split.h5", "r") as h:
                changed = int((h["split"][:] != split).sum())  # 0 unless a component's frozen keys conflict
        else:
            sidecar = os.path.splitext(path)[0] + "_split.h5"
            with h5py.File(sidecar + ".partial", "w") as out:  # renamed when complete: no half-written sidecar
                out.create_dataset("split", data=split)
                out.attrs.update({"source_file": os.path.abspath(path), **attrs})
            os.replace(sidecar + ".partial", sidecar)
            changed = None
        unique = np.array([split_of_key[k] for k in set(keys)], dtype=np.int8)
        report["files"][path] = {
            "rows": {name: int((split == i).sum()) for i, name in enumerate(SPLIT_NAMES)},
            "molecules": {name: int((unique == i).sum()) for i, name in enumerate(SPLIT_NAMES)},
            "rows_changed": changed,
            "new_molecules": sum(files_with_key[k] == 1 for k in set(keys)),  # in no other file of the call (mol3d included)
        }
        print(path, report["files"][path], flush=True)
    for a, b in itertools.combinations(keys_by_file, 2):
        report["shared_molecules"][f"{os.path.basename(a)} & {os.path.basename(b)}"] = len(keys_by_file[a] & keys_by_file[b])
    report["distribution"] = distribution_report(identity_of_key, split_of_key, large)
    report["preprocessed_rows_changed"] = {path: refresh_preprocessed(path) for path in args.preprocessed_files}
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report["shared_molecules"]))
    print(json.dumps(report["distribution"], indent=1))


if __name__ == "__main__":
    main()
