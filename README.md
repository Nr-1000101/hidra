# HIDRA-GEN

HIDRA-GEN (High-fidelity Inference of Descriptors, Rotamers and Atomic GEometries from Notation), previously HIDRA,
is a set of transformers that read a molecule as a SMILES or SELFIES string and predict its DFT geometry. They were trained on 3.9 million B3LYP/6-31G\*
structures from a curated fork of the Molecule3D dataset. The exact training data, with a README of what changed since the first
published version, are in [hidra_data](https://drive.google.com/drive/folders/100Fku7WZTbbAmohWcq4ajOj_ZVA54HlF) on Google Drive. The scripts that built the dataset and information
about it are in [dataset](https://github.com/Nr-1000101/hidra/tree/main/dataset).

| component | what it does | documentation | weights |
|---|---|---|---|
| [`internal_coords_encoder_decoder/`](internal_coords_encoder_decoder/) | SMILES → all-atom 3D structure, placed atom by atom as a Z-matrix. Single structures, conformer samples, and checked starting geometries for DFT optimisations. | [README](internal_coords_encoder_decoder/README.md) | [hidra_models](https://drive.google.com/drive/folders/1k9opUXLRtr77vC5sCzTc2nyGYyFqqsZ6) |
| [`feature_encoder/`](feature_encoder/) | SMILES / SELFIES → properties of the DFT geometry: dimensionality, ring count, chirality, symmetry planes, point group, ring planarity, angles between ring planes | [README](feature_encoder/README.md) | [mol3D_models](https://drive.google.com/drive/folders/1_sJkcARRjbuQdkclC0zKPkyn-_S9gcQW) |

Models (renamed in January 2027; copies downloaded earlier have the former names):

| model | former name | what it is |
|---|---|---|
| `hidragen_ground_state_rl` | `hidra2.0` | encoder-decoder after the RL fine-tune, the main model |
| `hidragen_ground_state_base` | `hidra1.0` | pretrained encoder-decoder |
| `hidragen_all7props_smiles_8blocks` | `all7props_smiles_8blocks` | feature encoder, SMILES input |
| `hidragen_all7props_selfies_8blocks` | `all7props_selfies_8blocks` | feature encoder, SELFIES input |

Each component README covers the model, the software stack it was trained and tested with, installation, prediction
and training.

## Quick start

```bash
git clone https://github.com/Nr-1000101/hidra && cd hidra
python -m venv hidra-env && source hidra-env/bin/activate                       # Python >= 3.10
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0      # or the CUDA build for an NVIDIA GPU
pip install -r internal_coords_encoder_decoder/requirements-tested.txt          # covers the feature encoder too

# 3D structure (hidragen_ground_state_rl weights: the hidra_model folder from Google Drive, next to this repository)
cd internal_coords_encoder_decoder
python inference.py --checkpoint ../../hidra_model/hidragen_ground_state_rl.pt --vocab_file ../mol3d_data/smiles_vocab_v2.json \
    --strings "CC(=O)Nc1ccc(O)cc1" --start --kv_cache --output_dir out --format xyz
cd ..

# geometry properties (feature encoder weights from Google Drive)
python feature_encoder/predict_properties.py --model hidragen_all7props_smiles_8blocks.pt --smiles "CC(=O)Nc1ccc(O)cc1"
```

## Repository layout

| path | content |
|---|---|
| `internal_coords_encoder_decoder/` | encoder-decoder: training, RL fine-tune, inference |
| `feature_encoder/` | feature encoder: training, inference, tests |
| `mol3d_data/` | tokenizer vocabularies, property label definitions (`label_specs.json`); the data files themselves are not in git |
| `external_data/` | scaffold splits, vocabulary building, download and conversion of the conformer data sets used by the RL fine-tune |
| `environment/` | full package list of the tested CPU environment |
| `dataset/` | how the dataset was built |

## Citation

<!-- TODO (paper): add the reference here once published, e.g.
Paper: [authors], [journal] [volume], [pages] ([year]), doi:[DOI]
Open-access version: [preprint link] -->

Data: Molecule3D (Xu et al., arXiv:2110.01717) and PubChemQC (Nakata & Shimazaki, J. Chem. Inf. Model. 57, 1300 (2017)); for
hidragen_ground_state_rl's RL fine-tune also GEOM, ConfSolv and Hessian QM9 (SMILES only; licences and research-use note in the
`hidra_model` model card).

## Acknowledgements

We acknowledge the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC supercomputers LUMI, hosted by
CSC (Finland) and the LUMI consortium, and LEONARDO, hosted by CINECA (Italy) and the LEONARDO consortium, through EuroHPC
access calls.

## License

GNU General Public License v3.0, see [LICENSE](LICENSE).
