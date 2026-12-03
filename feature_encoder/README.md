# HIDRA feature encoder: geometry properties from a molecular string

An encoder-only transformer that reads a SMILES or SELFIES string and predicts properties of the molecule's DFT
geometry, without computing a 3D structure. Prediction heads can attach to different encoder blocks (hierarchical
multi-task learning), with optional cross-attention feedback from earlier predictions to later blocks.

**Contents:** [Model](#model) · [Software stack](#software-stack) · [Install](#install) · [Input strings](#input-strings) ·
[Predict](#predict) · [Train](#train) · [Checkpoint format](#checkpoint-format) · [Tests](#tests) · [Citation](#citation)

## Model

| property | kind | output |
|---|---|---|
| `dimension` | classification, 5 classes | 1D / 2D / 3D … (PCA of the geometry) |
| `ring_count` | classification, 7 classes | 0 … 5, "6+" |
| `chirality` | binary | 0 achiral, 1 chiral |
| `n_symmetry_planes` | classification, 4 classes | 0, 1, 2, "3+" |
| `point_group` | classification, 15 classes | C1, Cs, C2v, … (rare groups → "Other") |
| `planar_fit_error` | per-ring regression (up to 15 rings) | Å, deviation of each ring from its best-fit plane |
| `ring_plane_angles` | per-ring-pair regression (up to 105 pairs) | degrees between ring planes, pairs (i, j) with i < j |

- **Architecture:** token and position embeddings, a stack of transformer encoder blocks (8 heads, FFN 2048,
  dropout 0.1), and one light head per property on a chosen block. The checkpoint records `d_model`, the number of
  blocks and where each head attaches.
- **Training data:** a curated Molecule3D fork (3.9 M molecules, PubChemQC B3LYP/6-31G\* geometries). Labels come from
  the DFT geometry: PCA dimensionality, symmetry by SOFI, rings from RDKit `GetRingInfo().AtomRings()` in that order.
- **Class definitions and binning:** `mol3d_data/label_specs.json`.
- **Tokenizer:** `mol3d_data/smiles_vocab.json` (v1, 166 tokens) or `mol3d_data/selfies_vocab.json` (109 tokens), with
  `feature_encoder/tokenizers.py`.
- **Weights** on [Google Drive](https://drive.google.com/drive/folders/1_sJkcARRjbuQdkclC0zKPkyn-_S9gcQW), two models with
  the same architecture (d_model 512, 8 encoder blocks, all seven heads on the last block, 33 M parameters; batch 256,
  OneCycle learning rate 3e-5 base):

  | file | input | vocabulary | trained epochs |
  |---|---|---|---|
  | `all7props_smiles_8blocks.pt` | kekulized isomeric SMILES | `smiles_vocab.json` (166) | 99 |
  | `all7props_selfies_8blocks.pt` | SELFIES without stereochemistry | `selfies_vocab.json` (109) | 100 |

  Each file (338 MB) also holds the optimizer state, so training can be resumed from it.

## Software stack

| | original environment | tested CPU install (2026-12-03) |
|---|---|---|
| Python | 3.12.3 | 3.11.7 |
| torch | 2.10.0+rocm7.0 (LUMI AI Factory container) | 2.10.0+cpu (PyPI) |
| numpy · h5py · selfies · scikit-learn | 2.3.5 · 3.16.0 · 2.2.0 · 1.9.0 | 2.3.5 · 3.16.0 · 2.2.0 · 1.9.1 |
| rdkit (input normalisation only) | 2026.3.6 | 2026.3.6 |

Full package lists: `../environment/`. Pinned set: `requirements-tested.txt`. All 117 tests pass on the tested install.

**Compatibility notes**
- **torch ≥ 2.6** loads with `weights_only=True` by default, which cannot read the checkpoint's pickled `LabelEncoder`.
  The code passes `weights_only=False`; do the same in your own loading code. Load only checkpoints you trust.
- **Module name `tokenizers`:** `feature_encoder/tokenizers.py` has the same name as the Hugging Face `tokenizers`
  package. Scripts in this repository find the local file first. If you import the encoder from other code where
  Hugging Face `tokenizers` is installed, put `feature_encoder/` first on `sys.path`.
- **Vocabulary:** always v1. The encoder-decoder's `smiles_vocab_v2.json` / `selfies_vocab_v2.json` do not fit these weights.
- **Devices:** CPU, CUDA and ROCm all work (`--device cuda`). Training runs in fp32 on one device.

## Install

```bash
git clone https://github.com/Nr-1000101/hidra && cd hidra
python -m venv fe-env && source fe-env/bin/activate      # Python >= 3.10
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0      # CPU; NVIDIA GPU: pip install torch==2.10.0
pip install -r feature_encoder/requirements-tested.txt
```

**Run everything from the repository root** (the `hidra/` folder): the scripts look for `mol3d_data/<mode>_vocab.json`
and `mol3d_data/label_specs.json` relative to the working directory.

Check that the weights match the vocabulary. `vocab_size` 166 means a SMILES model; 109 means a SELFIES model:

```python
import torch
ck = torch.load("all7props_smiles_8blocks.pt", map_location="cpu", weights_only=False)
print(ck["vocab_size"], ck["d_model"], ck["n_encoder_blocks"], [p["name"] for p in ck["property_configs"]])
```

## Input strings

The tokenizer does not normalise input. Unknown pieces are handled silently, without an error:

- **Aromatic lowercase atoms (`c`, `n`, `o`) are dropped.** The SMILES pattern matches upper-case element symbols only.
  Give kekulized SMILES (`C1=CC=CC=C1`, not `c1ccccc1`).
- **Tokens outside the vocabulary become `<unk>`.** The SMILES v1 vocabulary has no `#` (triple bond), `/` or `\` (E/Z
  bonds); they were `<unk>` in training too. The SELFIES model was trained on SELFIES *without* stereochemistry, so
  stereo tokens such as `[C@H1]` are `<unk>` for it.

`feature_encoder/predict_properties.py` rewrites SMILES input into each model's training form and reports the number of
`<unk>` tokens per molecule:
- SMILES model: canonical, kekulized, isomeric SMILES;
- SELFIES model: SELFIES encoded from the canonical, kekulized SMILES without stereochemistry (as in
  `dataset/scripts/data_mine.ipynb`), under the project's SELFIES constraints.

To do it yourself for the SMILES model:

```python
from rdkit import Chem
mol = Chem.MolFromSmiles("c1ccccc1O"); Chem.Kekulize(mol, clearAromaticFlags=True)
Chem.MolToSmiles(mol, kekuleSmiles=True)      # 'OC1=CC=CC=C1'
```

## Predict

**`feature_encoder/predict_properties.py`** (recommended) covers every property kind, normalises SMILES, takes many molecules, writes
JSON and works with both models. It tells them apart by their vocabulary size (166 SMILES, 109 SELFIES); `--mode`
overrides that.

```bash
python feature_encoder/predict_properties.py --model all7props_smiles_8blocks.pt --smiles "c1ccc2ccccc2c1" "C[C@H](N)C(=O)O" --json predictions.json
python feature_encoder/predict_properties.py --model all7props_smiles_8blocks.pt --input_file molecules.txt --json predictions.json
python feature_encoder/predict_properties.py --model all7props_selfies_8blocks.pt --smiles "c1ccc2ccccc2c1"      # SMILES in, converted
python feature_encoder/predict_properties.py --model all7props_selfies_8blocks.pt --selfies "[C][C][O]"           # SELFIES used as given
```

```python
import sys; sys.path.insert(0, "feature_encoder")        # from the repository root
from predict_properties import load_predictor, predict
predictor = load_predictor("all7props_smiles_8blocks.pt")   # or all7props_selfies_8blocks.pt
rows = predict(predictor, ["c1ccc2ccccc2c1"])              # SMILES; SELFIES: predict(..., input_mode="selfies")
rows[0]["point_group"]["label"], rows[0]["point_group"]["probabilities"]
rows[0]["planar_fit_error"]       # Å, one value per ring
rows[0]["ring_plane_angles"]      # degrees, one value per ring pair
rows[0]["unknown_tokens"]         # > 0: part of the string was not in the vocabulary
```

The per-ring heads always emit fixed-length vectors (15 and 105 values). Only the first n_rings (or
n_rings·(n_rings−1)/2) entries are meaningful. `predict_properties.py` cuts them using RDKit's ring count of the molecule.

**`feature_encoder/inference.py`**, the original one-molecule command line, has three limitations:
- It works only for models trained *without* `planar_fit_error` and `ring_plane_angles`. With them, which is the
  default property set, it stops with `RuntimeError: a Tensor with 105 elements cannot be converted to Scalar`.
- It does not normalise input.
- It assumes SMILES, because the training script does not store the input mode, so it cannot load the SELFIES model.

```bash
python feature_encoder/inference.py --model <model trained without the per-ring heads> --smiles "OC1=CC=CC=C1" --show-all-probs
```

## Train

The training data are in [hidra_data](https://drive.google.com/drive/folders/100Fku7WZTbbAmohWcq4ajOj_ZVA54HlF) on Google Drive; put its `mol3d_data/` files into this repository's
`mol3d_data/` folder. Training reads row-aligned pairs of `mol3d_mil<k>.h5` (datasets `smiles`, `selfies`)
and `mol3d_feat_mil<k>.h5` (the property labels).

```bash
mkdir -p runs/fe_full        # --save_dir must exist before training starts
python feature_encoder/transformer.py \
    --mol_files mol3d_data/mol3d_mil{1,2,3,4}.h5 --feat_files mol3d_data/mol3d_feat_mil{1,2,3,4}.h5 \
    --mode smiles --d_model 512 --n_encoder_blocks 4 --batch_size 64 --epochs 20 \
    --scheduler onecycle --save_dir runs/fe_full
```

This example uses the script's defaults. The settings of a trained checkpoint are stored in its `training_args`,
`d_model`, `n_encoder_blocks` and `property_configs`.

**Reproducing the released models.** Their checkpoints record 8 encoder blocks, d_model 512, batch 256, base learning
rate 3e-5 with the OneCycle schedule (10 % warm-up), 99 (SMILES) / 100 (SELFIES) epochs, and all seven heads on the last
block without cross-attention. Options not recorded in the checkpoint (loss function, early stopping) are assumed to
be the defaults.

```bash
python feature_encoder/transformer.py --mol_files ... --feat_files ... --mode smiles \
    --d_model 512 --n_encoder_blocks 8 --batch_size 256 --lr 3e-5 --scheduler onecycle --warmup_pct 0.1 --epochs 100 \
    --save_dir runs/fe_smiles
```

The released models were trained before the October 2026 string corrections of the data (inferred: they use the v1
vocabularies, and the feature-encoder code predates the corrections; the checkpoints do not record their input files).
They saw the strings now stored as `smiles_original` (SMILES model) and `selfies_nostereo_original` (SELFIES model,
without stereochemistry). `transformer.py` reads the `smiles` / `selfies` columns, which now hold the corrected
strings; the `selfies` column also carries stereochemistry, which the v1 SELFIES vocabulary does not have (about half
of the molecules would get `<unk>` tokens). To train on the strings the released models saw, put them under the column
names the script reads, in copies of the molecule files:

```python
import h5py, shutil
for k in (1, 2, 3, 4):
    copy = f"mol3d_data/fe_input/mol3d_mil{k}.h5"                     # create mol3d_data/fe_input/ first
    shutil.copy(f"mol3d_data/mol3d_mil{k}.h5", copy)
    with h5py.File(copy, "r+") as f:
        for target, source in (("smiles", "smiles_original"), ("selfies", "selfies_nostereo_original")):
            del f[target]
            f.copy(source, target)                              # same string type as the original column
```

Then pass `--mol_files mol3d_data/fe_input/mol3d_mil{1,2,3,4}.h5`. The label files are unchanged.

- Properties: `--properties` (default: all seven).
- Where heads attach: `--attach_at_block`, or per property `--property_attach_blocks dimension:0 ring_count:1 …`.
- Hierarchical feedback: `--enable_cross_attention`.
- Imbalanced classes: `--loss_fn focal --focal_gamma 2 --focal_alpha auto`; per-task weights with `--task_loss_weights`.
- Resume: `--resume_from runs/fe_full/last_checkpoint.pt [--additional_epochs N]`.
- Outputs: `best_model.pt` (best combined validation score), `last_checkpoint.pt`, `training_history.csv`,
  `val_metrics.json`, `test_metrics.json`, confusion matrices (`*.pkl`).
- All options: `python feature_encoder/transformer.py -h`.

Toy run (CPU, about 7 min, mostly file loading):

```bash
mkdir -p toy_fe
python feature_encoder/transformer.py --mol_files mol3d_data/mol3d_mil1.h5 --feat_files mol3d_data/mol3d_feat_mil1.h5 \
    --max_molecules 2000 --epochs 2 --d_model 64 --n_encoder_blocks 2 --batch_size 32 --save_dir toy_fe --device cpu
python feature_encoder/predict_properties.py --model toy_fe/best_model.pt --smiles "c1ccc2ccccc2c1"
```

## Checkpoint format

`torch.load(path, map_location="cpu", weights_only=False)` returns a dict with:
- `model_state_dict`;
- `property_configs` (name, task, number of classes, attachment block, cross-attention);
- `vocab_size`, `max_len`, `d_model`, `n_encoder_blocks`;
- `label_encoder`, a pickled `tokenizers.LabelEncoder` mapping class index to label per property, so
  `feature_encoder/` must be importable;
- `class_weights`, `val_property_metrics`, `epoch`, `training_args`;
- the optimizer, scheduler and early-stopping states for resuming.

## Tests

```bash
python feature_encoder/tests.py        # 117 tests; the data tests skip without mol3d_data/mol3d_mil1.h5
```

## Citation

<!-- TODO (paper): add the reference here once published, e.g.
Paper: [authors], [journal] [volume], [pages] ([year]), doi:[DOI]
Open-access version: [preprint link] -->

Data: Molecule3D (Xu et al., arXiv:2110.01717) and PubChemQC (Nakata & Shimazaki, J. Chem. Inf. Model. 57, 1300 (2017)).
License: GNU GPL v3.0, see `../LICENSE`.
