# External fine-tuning data

Download and convert three external datasets into the format the decoder's `preprocess.py` reads, with
conformer weights per medium and leak-free splits shared with the mol3d pretraining data.
They supply the conformer pool of the RL fine-tune (`rl.py pool_file`) and the conformer fine-tuning data.

**Status (2026-10-13, LUMI):** GEOM, ConfSolv and Hessian QM9 are converted, split and preprocessed (format 3 since
2026-10-14, string order). Converters use the crash-safe `ordered_parallel_map` from
`preprocess.py` (no `multiprocessing.Pool`: a worker segfault raises instead of hanging the job). The
report's vocabulary check uses `smiles_vocab_v2.json`; `smiles_vocab_v2.json` / `selfies_vocab_v2.json` cover every converted string, so fine-tuning needs no vocabulary change. The SELFIES constraints now live in `molecule_graph.SELFIES_CONSTRAINTS` (applied on import).

## At a glance

| dataset | what it gives | geometry level | media (weights) | source | license |
|---|---|---|---|---|---|
| GEOM-drugs / GEOM-QM9 | conformer ensembles, Boltzmann weights | GFN2-xTB (CREST) | vacuum | Dataverse doi:10.7910/DVN/JNGTDF, `rdkit_folder.tar.gz` | see Dataverse page |
| ConfSolv | DFT conformers, COSMO-RS free energies per solvent | gas-phase DFT | vacuum + ~40 non-ionic solvents | Zenodo 8292520, `full_dataset.zip` (11.4 GB) | CC BY 4.0 |
| Hessian QM9 | each molecule re-optimised in 4 media | ωB97X/6-31G* + SMD | vacuum, water, thf, toluene | Figshare 26363959 | CC BY-NC-ND 4.0: research only, don't share converted copies |

## Run on LUMI

From `external_data/`, after `bash ../lumi/setup.sh` (re-run it once: it now also installs `ase`,
`pandas`, `pyarrow`):

| step | command | where / time |
|---|---|---|
| 1. sizes | `LIST=1 bash download.sh` | login node, seconds |
| 2. download | `nohup bash download.sh > download.log 2>&1 &` | login node, hours; resumable, MD5-checked |
| 3. convert + split + preprocess | `sbatch prepare.sh` | LUMI-C, 1 node, ≤ 12 h |
| 4. check | `cat /scratch/[insert your project id]/hidra/external/*_report.json` and `.../splits_report.json` | |

Subsets: `DATASETS="geom" bash download.sh`, `DATASETS="geom_drugs confsolv" sbatch prepare.sh`.
SELFIES atom order: `MODE=selfies sbatch prepare.sh`.

| location | content |
|---|---|
| `/scratch/<project>/hidra/external_raw/<dataset>/` | downloads (GEOM stays packed; ConfSolv pickles extracted; Hessian QM9 archives extracted) |
| `/scratch/<project>/hidra/external/<name>.h5` | converted molecule files + `<name>_report.json` + `splits_report.json` |
| `../internal_coords_encoder_decoder/ic/external/<name>_<mode>_internal_coords.h5` | preprocessed training files (metadata included) |
| `../mol3d_data/mol3d_mil<k>_split.h5` | split sidecars for the pretraining files |

## Output format

Same core as `mol3d_data/mol3d_mil*.h5` (`smiles`, `selfies`, `atoms`, `coords`, `source_index`), so
`preprocess.py` reads it unchanged, plus `metadata/`, one row per conformer. `preprocess.py` copies
`metadata/` into its output, aligned with the rows that mapped.

| field | meaning |
|---|---|
| `molecule_key` | stereo-aware InChIKey of the row's SMILES |
| `group_label` | the source's molecule id (GEOM SMILES, ConfSolv mol_id, QM9 label): rows of one molecule |
| `conformer_id` | source conformer id (GEOM geom_id, ConfSolv conf_id; −1 for Hessian QM9) |
| `geometry_medium` | medium the geometry was optimised in (GEOM, ConfSolv: vacuum) |
| `relative_energy_kcal` | vs. the group's lowest kept row (vacuum energies; 0 for Hessian QM9) |
| `weights` (n, n_media) | Boltzmann weight of the row among its group's rows in each medium of `attrs["media"]`; columns sum to 1 per group; 0 where not applicable (Hessian QM9: one-hot on its own medium) |
| `split` | 0 train, 1 val, 2 test (−1 before `make_splits.py`) |
| attrs | `media`, `source`, `level_of_theory`, `license`, `citation`, conversion settings, split settings |

Media spellings are shared across sources (`common.MEDIUM_ALIASES`): ConfSolv `scf` → `vacuum`, `H2O` →
`water`, `THF` → `thf`, `Toluol` → `toluene`, others lower-cased.

Strings follow the mol3d convention: canonical kekulized isomeric SMILES with stereo from 3D, SELFIES from
the non-stereo SMILES with the mol3d SELFIES constraints. Bond orders come from the source's RDKit mol
(GEOM) or are perceived from xyz (ConfSolv, Hessian QM9; reproduces 98 % of mol3d's non-radical SMILES).

## Filters (defaults; flags on each converter)

| filter | default | why |
|---|---|---|
| conformer weight | keep if ≥ 1e-3 in some medium; each medium's most populated always kept | negligible conformers add rows, not information |
| conformers per molecule | GEOM ≤ 30, ConfSolv ≤ 32 (by largest weight) | balance between molecules |
| size | ≤ 128 atoms with H, ≤ 192 SMILES tokens | `train.py` limits |
| fragmented / unparsable conformers | dropped | failed optimisations (~0.18 % of GEOM-drugs) |
| graph or stereo differs from the molecule's majority | dropped | one group = one molecule |
| ionic ConfSolv "solvents" | excluded (`--include_ionic_solvents`) | salts, not solvents |

Each `_report.json` counts every drop by reason and checks SMILES-vocabulary coverage against
`smiles_vocab_v2.json`.

## Splits

`make_splits.py` hashes the Bemis-Murcko scaffold (acyclic molecules: their own canonical SMILES), so a scaffold
lands in the same split in every source and in the mol3d sidecars. Scaffold groups larger than
`--max_scaffold_fraction` (default 0.1 % of the unique molecules over all files of the call) are split by molecule
(hash of the stereo-free canonical SMILES) instead: benzene alone is ~17 % of mol3d and, kept whole, put a large
slice of common chemistry in one split (2026-10-14; `--max_scaffold_fraction 0` gives the pure scaffold split).
One molecule always has one split in every source, so identical strings never cross splits (the decoder's leak
check). Default 80/10/10; same `--salt`, same assignment. Pass all files in one call (group sizes are counted over
them). `splits_report.json` lists per file the rows and molecules per split, and per split the heavy-atom-count
quantiles, the share of molecules in split-by-molecule scaffolds and the ten largest scaffolds (distribution check).
Every row is keyed by its own string, and the keys of one molecule group (`metadata/molecule_key`, an InChIKey) are
linked with identical keys in all files into one component with one split (2026-10-16: 9 352 groups hold several
strings, tautomers or bond orders perceived per geometry; keyed by their first row they let 438 identical strings
cross splits between files, which the decoder's leak check refused when all eight files were loaded together).
`DATASETS=none PREPROCESS=0 sbatch prepare.sh` reruns only the splits (`RESPLIT=1` to recompute them); `ic/external/*` copy `metadata/split` at
preprocessing: re-preprocess them afterwards (`DATASETS=none SPLITS=0 MODES="smiles selfies" sbatch prepare.sh`) or
pass `SPLIT_ARGS="--preprocessed_files ../internal_coords_encoder_decoder/ic/external/*_internal_coords.h5"`, which
copies the new splits via `source_index`. `--frozen_plain_files` keeps the existing mol3d sidecars (a pretraining run
on them keeps its split) and fits the external splits to them.

**Existing splits are frozen by default (2026-11-12).** The 0.1 % limit is counted over all files of the call, so adding
a source used to move it and re-split molecules of already-split files: test molecules of stored sets (T1, T10k, T-macro,
RL evaluation rows) could land in the train split of trained checkpoints. `make_splits.py --frozen_files` keeps the
`metadata/split` of every converted file that has one, assigns only files still unassigned (all -1), and counts the
large scaffolds over the frozen files only (the earlier set, if they are the files of the earlier run). `prepare.sh`
passes `--frozen_files`, plus `--frozen_plain_files` when the mol3d sidecars exist, unless `RESPLIT=1`. The report
gives `rows_changed` (0 for frozen files) and `new_molecules` per file (keys in no other file of the call, mol3d
included). A scaffold that occurs only in the new file is never "large" (it has no count in the frozen files), so a big
new group (e.g. one peptide-macrocycle scaffold) lands whole in one split. Frozen files with another split stamp (salt,
fractions, limit), a partly assigned file, or an identical string with two frozen splits are refused (recompute with
`RESPLIT=1`). Keep stray copies of converted files out of `$HIDRA_EXTERNAL`: every `*.h5` there is split.

### Adding a source

1. Converter `convert_<name>.py` writing the `common.py` schema through its writer (`smiles`, `selfies`, `atoms`,
   `coords`, `metadata/molecule_key`, `weights`, `relative_energy_kcal`, `geometry_medium`, `attrs["level_of_theory"]`,
   `metadata/split` = -1), with drop counts per reason in `<name>_report.json`.
2. Download entry in `fetch.py` `SOURCES` / `download.sh`, and a case in `prepare.sh` (`DATASETS`).
3. `sbatch prepare.sh`: every `*.h5` in `$HIDRA_EXTERNAL` except `dimer_md.h5` is split (frozen) and preprocessed;
   check `rows_changed` = 0 for the old files and `new_molecules` of the new one in `splits_report.json`.
4. Training reads it only once it is listed in `train.sh EXTERNAL_SETS`; the RL pool only through `rl.py pool_file`.

## What the training code still needs

The decoder reads the splits (`train.py --split scaffold`: `metadata/split` and the mol3d sidecars, 2026-10-13).
Conformer sampling by weight, the medium/source conditioning and per-source metrics (phases 2–4 of
`../internal_coords_encoder_decoder/DESIGN_finetuning.md`) exist since 2026-10-16. The split files were recomputed from the current strings
on 2026-10-14 (the 2026-10-03 files predated the hydrogen repair and leaked 885 strings; backup in
`/scratch/[insert your project id]/hidra_backup/splits_20261014/`).

## Verify on the first real run

| assumption (from docs and source code, not yet seen on real files) | where it shows | if wrong |
|---|---|---|
| Dataverse lists `rdkit_folder.tar.gz`; pickles sit under `*/drugs/` and `*/qm9/` in it | `LIST=1 bash download.sh`; `geom_*_report.json` groups_seen ≈ 304k / 133k | adjust `SOURCES["geom"]` in `fetch.py` / `iter_tar_pickles` |
| ConfSolv tables: coords `mol_id, conf_id, mol`; energies `mol_id, conf_id, solvent, dG(solution)` in kcal/mol, gas = `scf` | converter fails with the actual column list; `energy_spread_within_molecule_kcal` in the report should be a few kcal/mol | `--energy_column`; a unit factor if the spread is ~4× (kJ) |
| ConfSolv solutes are neutral | `bond_perception_failed` count in the report | `--charge`, or accept the loss |
| Hessian QM9 folders named by medium, fields `label, atomic_numbers, positions` | converter raises with the real folder / column names | `find_medium_folders`, `COLUMNS` |
| ConfSolv fits in a 224 GB node (~520 M energy rows) | job killed for memory | **wrong**: OOM twice on 224 GB; peak RSS 889 GB on `largemem` (job 22516515). Run ConfSolv alone on `largemem` (`-p largemem -c 64 --mem=1000G`) |
| **Verified on LUMI 2026-10-03** | Dataverse/Zenodo/Figshare listings and MD5 as assumed; Hessian QM9 folders `vacuum, water, thf, toluene` with `label, atomic_numbers, positions` (converted: 160 831 rows); GEOM tar streams fine (≈ 280–360 mol/s, parent-bound); ConfSolv tables load in ~24 min (175 GB peak for the whole job); ConfSolv `conf_id` are **strings** (`conf00001`), now handled; ConfSolv energies are **kJ/mol** (`--energy_unit`, default kJ/mol; ConfSolv's evaluation code labels them so); `full_dataset` has **no gas-phase `scf` rows**: 42 solvent media, no vacuum weights, `relative_energy_kcal` NaN | `../lumi/RUN_LOG.md` |

## Files

| file | role |
|---|---|
| `common.py` | strings from 3D, bonds from xyz, Boltzmann weights, conformer selection, scaffold splits, writer, reports |
| `convert_geom.py` · `convert_confsolv.py` · `convert_hessian_qm9.py` | one converter per source (docstrings describe input layout and steps) |
| `make_splits.py` | scaffold splits across all files |
| `fetch.py` · `download.sh` | repository APIs, resumable MD5-checked downloads · login-node wrapper |
| `prepare.sh` | LUMI-C job: convert → split → preprocess |
| `reencode_selfies.py` | isomeric SELFIES for every molecule file (2026-10-04; `selfies_nostereo` keeps the old column) |
| `build_vocabularies.py` | append-only vocabulary extension covering given files (v1 → v2: `smiles_vocab_v2.json`, `selfies_vocab_v2.json`) |
| `repair_hydrogens.py` | 2026-10-07 mol3d string repair: strings describe exactly the 3D atoms (lost SDF charges had added hydrogens and radicals; `../internal_coords_encoder_decoder/DESIGN.md` §10). Applied to `mol3d_mil1..4.h5` in job 22593159; originals in `smiles_original` etc., backup in `/scratch/[insert your project id]/hidra_backup/mol3d_20261007/`. Not applied to the external files: their strings are consistent (64 GEOM conformers lack two H and are dropped by preprocess) |

## Sources

- GEOM: https://www.nature.com/articles/s41597-022-01288-4 · data https://doi.org/10.7910/DVN/JNGTDF · loading tutorials https://github.com/learningmatter-mit/geom
- ConfSolv: data https://zenodo.org/records/8292520 · code (table layout) https://github.com/PattanaikL/conf_solv · paper https://pubs.acs.org/doi/10.1021/acs.jpcb.3c05904
- Hessian QM9: https://www.nature.com/articles/s41597-024-04361-2 · data https://figshare.com/articles/dataset/_b_Hessian_QM9_Dataset_b_/26363959
- GEOM-drugs issues (fragmented molecules, kekulization): https://arxiv.org/html/2505.00169v1
