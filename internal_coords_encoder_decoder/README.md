# HIDRA-GEN encoder-decoder: SMILES → 3D molecular geometry, atom by atom

An encoder-decoder transformer that reads a SMILES string and builds the molecule's all-atom 3D structure one atom at a
time, hydrogens included. Each atom is placed as a Z-matrix entry: bond length r, angle θ and dihedral φ to earlier
atoms chosen from the bond graph. The model was trained on 3.9 million DFT structures (B3LYP/6-31G\*). It gives:

- one deterministic structure per molecule (point decoding),
- conformer samples drawn from its predicted dihedral distributions,
- a **checked starting geometry for DFT optimisations** (`--start`): the structure is checked against the string and
  repaired or replaced when it fails.

```
SMILES ──tokens──▶ Encoder ──memory──▶ Decoder (one step per atom) ──▶ [r, θ, φ]ᵢ ──NeRF──▶ xyz
```

**Contents:** [Model](#model) · [Results](#results) · [Software stack](#software-stack) · [Install](#install) ·
[Predict structures](#predict-structures) · [Python API](#python-api) · [Train](#train) · [Files](#files)

## Model

| | |
|---|---|
| released models | folder [hidra_model](https://drive.google.com/drive/folders/1k9opUXLRtr77vC5sCzTc2nyGYyFqqsZ6) on Google Drive: **hidragen_ground_state_rl** (`hidragen_ground_state_rl.pt`, the main model) and **hidragen_ground_state_base** (`hidragen_ground_state_base.pt`, the pretrained base model, closest to the DFT reference structures), 190 MB each (fp32), with their vocabulary, model card and `SHA256SUMS` |
| tokenizer | `mol3d_data/smiles_vocab_v2.json` (243 SMILES tokens) + `tokenizers.py` |
| architecture | pre-LN transformer, d_model 512, 8 heads, 6 encoder + 6 decoder layers, FFN 2048; binned output heads (r 960, θ 360, φ 720 bins, heads in fp32); 47.6 M parameters |
| input | one neutral molecule, ≤ 128 atoms with hydrogens, ≤ 192 tokens |
| training data | curated Molecule3D fork: PubChemQC B3LYP/6-31G\* geometries (no dispersion, vacuum), one structure per molecule for about 96 %; Bemis-Murcko scaffold split (3 130 201 train / 396 260 validation / 370 690 test) |

**How hidragen_ground_state_rl was made.**
1. *hidragen_ground_state_base*, pretraining: 350 epochs on 8 GPUs, AdamW (lr 3e-4, β 0.9/0.95, weight decay 0.05), warm-up 2 000 steps
   then cosine decay. Gaussian noise on the decoder inputs against exposure bias (0.008 Å / 1.5° / 3°), randomized
   SMILES (p 0.5), macrocycles oversampled ×4. Read at the validation-loss minimum (epoch 337).
2. *hidragen_ground_state_rl*, reinforcement fine-tune of hidragen_ground_state_base on its own samples, using a group-relative policy gradient over the
   sampled dihedrals.
   - 16 molecules × 16 samples per step.
   - Reward: valid structures first, then lower GFN2-xTB energy at the sample's MMFF minimum.
   - KL penalty to hidragen_ground_state_base (β 0.05) plus the supervised loss as an anchor; lr 1e-5.
   - The molecules it sampled came from the Molecule3D training split and from four conformer data sets (GEOM-drugs,
     GEOM-QM9, ConfSolv, Hessian QM9; their SMILES only, as prompts), enriched in macrocycles, molecules with ≥ 3 H-bond
     donors, single aromatic rings and halogens. Hessian QM9 is licensed CC BY-NC-ND 4.0, so hidragen_ground_state_rl is released for
     research use; hidragen_ground_state_base is trained on the Molecule3D fork only (model card in `hidra_model`).
   - Released state: step 57 000.

Vocabularies: `smiles_vocab_v2.json` (243 tokens) and `selfies_vocab_v2.json` (361) cover every string of the training
data. They extend the feature encoder's v1 files (`smiles_vocab.json`, `selfies_vocab.json`), keep the v1 ids and add
`#`, `/`, `\` and the bracket atoms of the repaired strings.

## Results

Single training run, single state; ± is the standard error over molecules.
<!-- TODO (paper): add "Details in [the paper](link)." once published -->

| test | hidragen_ground_state_rl | hidragen_ground_state_base | RDKit ETKDG+MMFF |
|---|---|---|---|
| heavy-atom RMSD to the DFT structure, 10 000 scaffold-test molecules: point / best of 8 / best of 32 (Å) | 0.757 / 0.458 / 0.343 | 0.735 / 0.423 / 0.298 | 0.959 / 0.565 / 0.422 |
| B3LYP/6-31G\* optimisation from the `--start` geometry, 170 molecules: DFT gradient evaluations relative to ETKDG+MMFF [95 % CI] | 0.75 [0.70, 0.81] | 0.74 [0.68, 0.79] (point) | 1 |
| same: final energy minus ETKDG+MMFF's (kcal/mol), mean [95 % CI] | −0.55 [−1.48, +0.75] (median −0.34, Wilcoxon p 5 × 10⁻⁵) | +0.47 [−0.55, +1.77] | 0 |

hidragen_ground_state_rl reaches lower DFT minima than hidragen_ground_state_base (−0.92 [−1.31, −0.56] kcal/mol) and is slightly further from the single
reference structure (+0.022 ± 0.004 Å point RMSD). The ETKDG+MMFF RMSDs are over the 9 931 molecules it embeds.

**Limitations.** Neutral molecules in vacuum at one DFT level. Samples cover conformers the model learned; they are not
a Boltzmann ensemble. Ring closure of macrocycles not seen in training is the weak spot: `--start` repairs these with
MMFF or falls back to ETKDG, and records which in its `source` field.

## Software stack

| | training and all reported results | tested CPU install (2026-12-03) |
|---|---|---|
| hardware | LUMI-G, AMD MI250X GPUs (ROCm) | Linux x86_64, CPU |
| Python | 3.12.3 | 3.11.7 |
| torch | 2.10.0+rocm7.0 | 2.10.0+cpu (PyPI) |
| numpy · h5py · rdkit · selfies | 2.3.5 · 3.16.0 · 2026.3.6 · 2.2.0 | 2.3.5 · 3.16.0 · 2026.3.6 · 2.2.0 |
| scikit-learn (feature encoder) · pandas · pyarrow (data conversion) | 1.9.0 · 2.3.3 · 25.0.0 | 1.9.1 · — · — |
| tblite (RL fine-tune only) | 0.7.0 | — |

Full package list of the tested install: `../environment/`. Pinned set: `requirements-tested.txt`. Python ≥ 3.10.

**Compatibility notes**
- The same checkpoint runs on CPU, NVIDIA (CUDA) and AMD (ROCm): the code uses the CUDA names, which ROCm builds of
  PyTorch also provide. Training uses bf16 autocast (`--no_bf16` on CPUs and older GPUs); inference runs in fp32.
- torch ≥ 2.6 loads checkpoints with `weights_only=True` by default. The code passes `weights_only=False`, because the
  checkpoint stores its configuration as Python objects. Load only checkpoints from a source you trust.
- Input SMILES are rewritten with RDKit (canonical, kekulized, isomeric). Another RDKit version can produce a different
  but equivalent string. The model was trained on randomized SMILES and tolerates this; use RDKit 2026.3.x to
  reproduce outputs exactly.
- float32 results differ slightly between PyTorch builds (different kernels, ~1e-4° in φ).
- On a cluster with its own PyTorch build or container, keep that torch: install the other packages without letting pip
  replace it.

## Install

```bash
git clone https://github.com/Nr-1000101/hidra && cd hidra
python -m venv hidra-env && source hidra-env/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0    # CPU; for an NVIDIA GPU: pip install torch==2.10.0
pip install -r internal_coords_encoder_decoder/requirements-tested.txt
```

Download the [hidra_model](https://drive.google.com/drive/folders/1k9opUXLRtr77vC5sCzTc2nyGYyFqqsZ6) folder from Google Drive (all files) and check it:
`cd hidra_model && sha256sum -c SHA256SUMS`.

## Predict structures

Run from `internal_coords_encoder_decoder/`:

```bash
cd internal_coords_encoder_decoder
W=[insert path to hidragen_ground_state_rl.pt]
V=../mol3d_data/smiles_vocab_v2.json

# one structure per molecule (point decoding)
python inference.py --checkpoint $W --vocab_file $V --strings "CCO" "CC(=O)Nc1ccc(O)cc1" --output_dir out/point --format sdf

# checked starting geometries for DFT, xyz with charge and multiplicity in the comment line
python inference.py --checkpoint $W --vocab_file $V --input_file molecules.txt --start --kv_cache --output_dir out/starts --format xyz
#   prints per molecule: "molecule 0 CC(=O)NC1=CC=C(O)C=C1: source point, topology_ok 1, stereo_ok 1, charge 0, multiplicity 1"

# conformer samples, one SDF record per sample
python inference.py --checkpoint $W --vocab_file $V --strings "CCCCO" --decoding sample --n_samples 10 --seed 0 --kv_cache \
    --output_dir out/samples --format sdf
```

- `--vocab_file` is required: the checkpoint stores only the file name of its vocabulary.
- Any valid SMILES is accepted, including aromatic forms such as `c1ccccc1`. It is rewritten to the training form first.
- `--input_file`: one SMILES per line. Output files are `molecule_<k>.<ext>`, numbered by input position.
- Formats: `xyz`, `sdf` (with bonds), `json` (Z-matrix, references, tokens and Cartesians per atom).
- A few molecules take about 5 s on a CPU, mostly model loading. `--kv_cache` makes generation several times faster
  with the same output up to rounding.
- **`--start`:** takes the point decoding if it passes the checks (the bonds perceived from the distances match the
  string, and the specified stereochemistry holds), or if its MMFF94 repair passes. Otherwise it tries up to 32 model
  samples, then RDKit ETKDG+MMFF. The `source` field records which was used.
- Inputs that are too large, contain several fragments, or use tokens outside the vocabulary are skipped with a message
  on stderr. A net charge prints a warning.
- All options: `python inference.py -h` and [REFERENCE.md](REFERENCE.md).

## Python API

```python
import sys, torch
sys.path.insert(0, "hidra/internal_coords_encoder_decoder")      # path to this folder
from inference import load_for_inference, model_strings, predict_geometries, sample_geometries, predict_starts

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer, exclude_h = load_for_inference("hidra_model/hidragen_ground_state_rl.pt", device,
                                                 vocab_file="hidra/mol3d_data/smiles_vocab_v2.json")

strings = model_strings(["CCO", "c1ccccc1O"], tokenizer)       # -> ['CCO', 'OC1=CC=CC=C1']
geoms = predict_geometries(model, tokenizer, strings, exclude_h, device, kv_cache=True)
geoms[1].sequence.symbols      # elements in placement order (heavy atoms in string order, then hydrogens by parent)
geoms[1].cartesian             # (n_atoms, 3) numpy array, Å
mol = geoms[1].to_rdkit_mol()  # RDKit molecule with bonds and one conformer

confs = sample_geometries(model, tokenizer, strings[:1], n_samples=10, temperature=1.0, seed=0,
                          exclude_hydrogens=exclude_h, device=device, kv_cache=True)   # [[PredictedGeometry] * 10]
starts = predict_starts(model, tokenizer, strings, exclude_h, device, kv_cache=True)    # [StartGeometry]
starts[0].mol, starts[0].source, starts[0].topology_ok, starts[0].stereo_ok, starts[0].charge_and_multiplicity()
```

The output atom order is the model's placement order, not that of your input string. To map atoms to your own
numbering, match through the bonds, for example `mol.GetSubstructMatch(your_mol)`.

**Checkpoint format.** `torch.load(path, map_location="cpu", weights_only=False)` returns a dict:
- `model`: the state dict.
- `configs`: `model` (architecture, rebuilt by `model.ModelConfig.from_dict`), `data`, `loss`, `train` and `rl` (the
  training settings; `rl` only in hidragen_ground_state_rl), `argv`, `code` (git commit).
- `state`: `rl_step` (hidragen_ground_state_rl) or `epoch` (hidragen_ground_state_base).
- `release`: provenance.

`inference.py` takes the vocabulary from `--vocab_file`. `evaluate.py` and `rl.py` read the file name stored in the
checkpoint (`smiles_vocab_v2.json`) relative to the working directory: copy `../mol3d_data/smiles_vocab_v2.json` into
`internal_coords_encoder_decoder/` before using them with a released checkpoint.

## Train

The training data are in [hidra_data](https://drive.google.com/drive/folders/100Fku7WZTbbAmohWcq4ajOj_ZVA54HlF) on Google Drive: the molecule files, their scaffold split files, the
vocabularies and `rl/limits.json`, with a README of what changed since the first published version. Put the
`mol3d_data/` files into this repository's `mol3d_data/` folder. The pipeline expects molecule files `mol3d_mil<k>.h5` with datasets `smiles`, `atoms` (`"C|C|O|H…"`) and `coords` (flat
xyz), row-aligned (format: [DESIGN.md](DESIGN.md) §5). Commands from the repository root:

```bash
# 1. scaffold split: already in hidra_data (mol3d_mil<k>_split.h5); recompute only for other data
#    (writes <name>_split.h5 next to each molecule file)
python external_data/make_splits.py --plain_files mol3d_data/mol3d_mil{1,2,3,4}.h5 --report splits_report.json

# 2. molecules -> internal coordinates
cd internal_coords_encoder_decoder
python preprocess.py --mol_files ../mol3d_data/mol3d_mil{1,2,3,4}.h5 --output_dir ic --mode smiles --n_workers 32

# 3. pretraining = hidragen_ground_state_base (8 GPUs; about 38 h on one 8-GPU node; resume with --resume_from .../last_checkpoint.pt)
torchrun --nproc_per_node 8 train.py --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 \
    --vocab_file ../mol3d_data/smiles_vocab_v2.json --mode smiles --output_dir results/ground_state_base \
    --epochs 350 --batch_size 64 --lr 3e-4 --warmup_steps 2000 --d_model 512 --n_heads 8 \
    --n_encoder_layers 6 --n_decoder_layers 6 --d_feedforward 2048 --split scaffold \
    --prefix_noise_r 0.008 --prefix_noise_theta_deg 1.5 --prefix_noise_phi_deg 3 --randomize_smiles 0.5 \
    --rtheta_head binned --phi_head binned --n_phi_bins 720 --phi_smoothing_deg 1.0 --ring_oversample 4 \
    --generate_eval_molecules 0 --sample_eval_molecules 0 --snapshot_every 10 --max_hours 23.5

# 4. RL fine-tune = hidragen_ground_state_rl (pip install tblite==0.7.0; one GPU + about 28 CPU cores). It starts from hidragen_ground_state_base: the
#    result of step 3, or hidragen_ground_state_base.pt from hidra_model (pass it to --checkpoint).
python rl.py calibrate --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 --n 10000 --workers 16 \
    --output results/ground_state_rl/limits.json      # or copy rl/limits.json from hidra_data (the values used)
python rl.py pool_file --files ic/external/{geom_drugs,confsolv,geom_qm9,hessian_qm9}_smiles_internal_coords.h5 \
    --output ic/external/rl_pool_train_smiles_internal_coords.h5        # conformer data sets: ../external_data/README.md
python rl.py train --checkpoint results/ground_state_base/best_model.pt --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 \
    --limits results/ground_state_rl/limits.json --output_dir results/ground_state_rl --workers 26 --resume --max_hours 23.5 \
    --pool_files ic/external/rl_pool_train_smiles_internal_coords.h5 --pool_mode enriched \
    --energy gfn2_mmff --reward_tau_kcal 1.0 --advantage_std_floor 0.1 --steps 130000
```

**Shell scripts.** The same steps with the settings as environment variables (listed at the top of each script):

```bash
bash preprocess.sh
RECIPE=sota_candidate EPOCHS=350 RUN_NAME=ground_state_base bash train.sh        # hidragen_ground_state_base's recipe, on all visible GPUs
RUN_NAME=ground_state_rl INIT=results/ground_state_base/best_model.pt LIMITS=<limits.json> EXTRA_ARGS="--pool_files ic/external/rl_pool_train_smiles_internal_coords.h5 \
    --pool_mode enriched --energy gfn2_mmff --reward_tau_kcal 1.0 --advantage_std_floor 0.1 --steps 130000" bash rl.sh
```

Running `train.sh` or `rl.sh` again with the same settings continues the run from its `last_checkpoint.pt`. On a cluster with
a time limit, call the script from your own job script and set `MAX_HOURS` slightly below the limit: the run stops cleanly,
and the next job continues it.

All training options: [REFERENCE.md](REFERENCE.md) and `python train.py -h`.

**Toy run (CPU, about 1 min)** on the 2 000-molecule preprocessed sample in `ic/`:

```bash
cd internal_coords_encoder_decoder
python train.py --data_files ic/mol3d_sample_2k_smiles_internal_coords.h5 --vocab_file ../mol3d_data/smiles_vocab_v2.json \
    --output_dir results/toy --epochs 2 --batch_size 32 --d_model 64 --n_heads 4 --n_encoder_layers 2 --n_decoder_layers 2 \
    --d_feedforward 128 --warmup_steps 20 --num_workers 0 --no_bf16 --rtheta_head binned --phi_head binned
python inference.py --checkpoint results/toy/last_checkpoint.pt --strings "CCO" --output_dir out/toy --format xyz
```

## Files

| file | role |
|---|---|
| `inference.py` | command line and Python API |
| `train.py`, `training.py` | training (AdamW, warm-up + cosine, bf16, multi-GPU) |
| `model.py`, `output_heads.py`, `distributions.py`, `cached_generation.py` | network, output heads, generation |
| `tokenizers.py`, `molecule_graph.py`, `zmatrix.py`, `atom_mapping.py`, `graph_distances.py` | tokens, atom order and Z-matrix references, coordinates |
| `preprocess.py`, `dataset.py`, `sampling.py`, `augmentation.py`, `ensembles.py` | data pipeline, randomized SMILES, conformer-ensemble data |
| `structure_checks.py`, `selection.py` | checks against the string, MMFF repair, choice among samples |
| `rl.py` | RL fine-tune (hidragen_ground_state_base → hidragen_ground_state_rl) |
| `evaluate.py` | test-set generation, RMSD scoring, paired comparison (also used by `rl.py`) |
| `thermal.py`, `forcefields/` | optional thermal motion at T kelvin (`--temperature_k`) |
| `preprocess.sh`, `train.sh`, `rl.sh` | wrappers around `preprocess.py`, `train.py` and `rl.py`, settings as environment variables |
| `ic/` | 2 000-molecule preprocessed toy sample |
| `REFERENCE.md`, `DESIGN.md`, `DESIGN_finetuning.md` | every option, design rationale and data layout, conformer fine-tuning |

Comments and docs sometimes cite labels such as "E25", "study X", "round 24", "RUN_LOG" or job numbers: entries of the project's research log,
which is not part of this repository.
