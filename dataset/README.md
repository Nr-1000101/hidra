# Curated mol3d

A cleaned fork of the Molecule3D dataset: 3 897 897 small molecules with B3LYP/6-31G\* geometries from PubChemQC, SMILES and
SELFIES strings, a scaffold split, and labels for symmetry, chirality, dimensionality and ring geometry. All HIDRA-GEN
models were trained on it.

**Download:** [doi:10.5281/zenodo.25868885](https://doi.org/10.5281/zenodo.25868885). Unzip the four parts into this
repository's `mol3d_data/` folder:

```bash
cd mol3d_data
for k in 1 2 3 4; do
    curl -L -o mol3d_mil$k.zip "https://zenodo.org/records/25868885/files/mol3d_mil$k.zip?download=1" && unzip mol3d_mil$k.zip && rm mol3d_mil$k.zip
done
```

## Files and columns

Each zip holds three row-aligned HDF5 files for part k = 1 … 4 (998 986, 999 562, 999 868 and 899 481 molecules).

**`mol3d_mil<k>.h5`: structures and strings**

| column | content |
|---|---|
| `atoms` | element symbols, `"C\|C\|O\|H…"`, in the order of `coords` |
| `coords` | flat x, y, z list in Å (float32) |
| `smiles` | canonical, kekulized, isomeric SMILES, repaired |
| `selfies` | isomeric SELFIES of `smiles`; `selfies_status`: 0 exact, 1 rerooted, 2 non-tetrahedral stereo removed, −1 failed (empty string) |
| `selfies_nostereo` | SELFIES without stereochemistry, repaired |
| `hydrogen_repair` | 0 unchanged, 1 rewritten as a closed-shell structure, 2 hydrogens corrected with radicals kept, −1 not repairable |
| `smiles_original`, `selfies_nostereo_original` | the strings before the repair |

Attribute `isomers`: JSON, SMILES → row indices.

**`mol3d_mil<k>_split.h5`:** `split`, 0 train (3 130 841 rows), 1 validation (396 319), 2 test (370 737); 80/10/10 by
Bemis-Murcko scaffold hash. Use these files to compare with the published results: recomputing the split from this dataset
alone gives another test set, because the scaffolds were counted together with other datasets. Preprocessing for the
encoder-decoder drops 746 rows, nearly all of them not repairable (`hydrogen_repair` −1).

**`mol3d_feat_mil<k>.h5`: labels**

| column | content |
|---|---|
| `dimensions` | 1D, almost 1D, 2D, almost 2D, 3D (principal component analysis) |
| `chiralities`, `symmetry_planes`, `point_groups` | chirality flag, number of symmetry planes, point group (SOFI) |
| `nrings` | number of rings (RDKit) |
| `rings` | atom indices of each ring, one row per ring, molecules in order |
| `errors` | per ring: sqrt(S / (N_mol − 1)) in Å, S the sum of squared distances from the ring plane, N_mol the atoms of the whole molecule. Multiply by sqrt((N_mol − 1) / n_ring) for the plain RMS distance |
| `plane_angles` | (i, j, angle in degrees) per pair of rings of a molecule, i < j |

## Which columns the released models used

| model | columns |
|---|---|
| hidragen_ground_state_base, hidragen_ground_state_rl | `smiles`, `atoms`, `coords`, `split` |
| `hidragen_all7props_smiles_8blocks` | `smiles_original` and the labels, random split |
| `hidragen_all7props_selfies_8blocks` | `selfies_nostereo_original` and the labels, random split |

The feature encoder code reads columns named `smiles` and `selfies`. To retrain the released models, copy the `_original`
columns over those names first.

## String repair

In October 2026 the strings were corrected. The source SDF files carry no formal charges, so RDKit had added hydrogens that are not in
the geometry (3.6 % of rows) or written closed-shell molecules as radicals. The repair changed the SMILES of 389 600
rows; atoms, coordinates, labels and row order are unchanged. `smiles` and `selfies` now describe exactly
the atoms of the geometry wherever a repair was possible. Code: `../external_data/repair_hydrogens.py`.

## Overview

<p align="center">
  <picture>
    <!-- Dark mode version -->
    <source srcset="images/example_output_dark_no_bg.png" media="(prefers-color-scheme: dark)">
    <!-- Light mode version (fallback) -->
    <img src="images/example_output.png" alt="example output"/>
  </picture>
</p>

<p align="center">
  <picture>
    <source srcset="images/dataset_info_dark_no_bg.png" media="(prefers-color-scheme: dark)">
    <img src="images/dataset_info.jpg" alt="dataset info"/>
  </picture>
</p>

<p align="center">
  <picture>
    <source srcset="images/molecule_atom_type_distribution_dark_no_bg.png" media="(prefers-color-scheme: dark)">
    <img src="images/molecule_atom_type_distribution.png" alt="molecule atom type distribution"/>
  </picture>
</p>

<p align="center">
  <picture>
    <source srcset="images/molecule_point_group_distribution_dark_no_bg.png" media="(prefers-color-scheme: dark)">
    <img src="images/molecule_point_group_distribution.png" alt="molecule point group distribution"/>
  </picture>
</p>

## Origin

This repository contains a fork of the Molecule3D dataset originally curated by Xu et al. in [Molecule3D: A Benchmark for Predicting 3D Geometries from Molecular Graphs](https://arxiv.org/abs/2110.01717), licensed under GPL-3.0. In this fork, entries containing only 1 atom, fragmented molecules and molecules with non-standard valences have been removed to improve data quality. Isomeric molecules were kept with a separate metadata column tracking the indices of molecules with the same canonical SMILES strings. SMILES strings for the molecules were computed using [RDKit](https://github.com/rdkit/rdkit), SELFIES representations using [SELFIES](https://github.com/aspuru-guzik-group/selfies) and point symmetry groups using [SOFI](https://github.com/mammasmias/IterativeRotationsAssignments) libraries together with some modifications and manual error corrections. Dimensional analysis was performed using [Principal Component Analysis (PCA)](https://en.wikipedia.org/wiki/Principal_component_analysis).
