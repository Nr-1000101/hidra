# Internal Coordinates Encoder-Decoder: full reference

All options of the training, inference and evaluation scripts. The introduction and tutorial are in
[README.md](README.md). Labels such as "E25", "study X" or "round 24" refer to the project's research log, which is not
part of this repository.

Autoregressive encoder-decoder transformer: SMILES/SELFIES → 3D geometry as a Z-matrix. For each
atom, in string order, it predicts bond length `r`, angle `θ` and dihedral `φ` relative to three
earlier atoms chosen from the bond graph.

```
SMILES/SELFIES ──tokens──▶ Encoder ──memory──▶ Decoder (one step per atom) ──▶ [r, θ, φ]ᵢ ──NeRF──▶ xyz
                                                   ▲
                       atom i's token state + element + hydrogen rank + previous atom's [r, θ, φ]
                       + Z-matrix reference offsets/elements (all derived from the string alone)
```

The output head either regresses `[r, θ, φ]` (default) or predicts distributions: a Gaussian for
`r`/`θ` and a von Mises mixture or 72 bins for `φ`. Distributions are trained by likelihood,
represent several valid dihedrals, and can be sampled for conformers (DESIGN §9).

## Docs map

| need | read |
|---|---|
| introduction, model, tutorial | [README.md](README.md) |
| why it is built this way, data format, sizing | [DESIGN.md](DESIGN.md) |
| running on LUMI (setup, jobs, troubleshooting) | [../lumi/README.md](../lumi/README.md) |

## Files

| file | purpose |
|---|---|
| `tokenizers.py` | SMILES/SELFIES tokenisation; the token list defines "token positions" everywhere |
| `molecule_graph.py` | graph-only logic shared by preprocessing and inference: atom order, hydrogen block, Z-matrix references |
| `atom_mapping.py` | exact alignment of HDF5 coordinates with the string's atom order (graph isomorphism + stereo + H counts) |
| `zmatrix.py` | Cartesian ↔ internal coordinates (NumPy), validity masks, Kabsch RMSD |
| `preprocess.py` | CLI: molecule HDF5 → ragged internal-coordinate HDF5 (multiprocessing, statistics) |
| `dataset.py` | RAM-resident dataset over the ragged layout, collate/padding, per-file conformer metadata (`ConformerTable`) |
| `sampling.py` | `ConformerGroupSampler`: fine-tuning epochs of one weighted conformer per ensemble molecule + mol3d rows (50/50 per batch) |
| `ensembles.py` | fine-tuning ensemble metrics per data set: COV / MAT / population TV / medium shift |
| `model.py` | `InternalCoordsTransformer`: pre-LN encoder-decoder, `ModelConfig`, `generate` (point or sampled decoding), medium / source `Conditioning` |
| `output_heads.py` | output heads: distributional (Gaussian r/θ + von Mises mixture φ: the `train.py` default; or binned φ) or regression, data-dependent init |
| `distributions.py` | pure tensor functions: von Mises (mixture) / Gaussian densities, binned φ, sampling, grid modes, HPD levels |
| `losses.py` | masked losses per head (scaled MSE, β-NLL, NLL, smoothed cross-entropy), MAE / NLL / calibration metrics |
| `training.py` | `Trainer`: AdamW, warmup+cosine, bf16, DDP (torchrun or srun), checkpoints, early stopping, AR evaluation |
| `train.py` · `inference.py` | training CLI · inference CLI/API (strings → Z-matrix → xyz/sdf/json; `--start`: checked DFT starting geometries) |
| `structure_checks.py` | is a 3D geometry the string's molecule (bonds from distances, specified stereo); ETKDG+MMFF and MMFF repair (RDKit only;) |
| `thermal.py` · `forcefields/` | classical harmonic thermal noise at T kelvin around decoded structures (OpenFF Sage 2.3.0 stiffness, `--temperature_k`) · its calibration CLI against the Hessian QM9 DFT Hessians · the vendored force-field file |
| `selection.py` | reference-free choice among the point decoding and the samples (study S, E23): clash / ring-closure / consensus features, rules `consensus` and `gate_consensus`; `gate_consensus_order` ranks `--start`'s candidates |
| `evaluate.py` | `generate` (checkpoint, EMA or raw weights → npz), `score`: generated Z-matrices (npz) → symmetric heavy-atom RMSD (point, best-of-1/8/32) and clash fractions vs the reference geometry, `compare`: paired differences of two scores |
| `rl.py` · `rl.sh` | reinforcement fine-tune on the model's own samples (valid first, then low GFN2 energy; GRPO-style), its LUMI job |
| `preprocess.sh` · `train.sh` | LUMI job scripts: LUMI-C preprocessing · LUMI-G training (8 GCDs); environment in `../lumi/` |

## Quick start (local, CPU or one GPU)

```bash
pip install torch numpy h5py rdkit selfies          # on LUMI: bash ../lumi/setup.sh instead
cd internal_coords_encoder_decoder
python train.py --data_files ic/mol3d_sample_2k_smiles_internal_coords.h5 --vocab_file ../mol3d_data/smiles_vocab_v2.json \
    --output_dir results/toy --epochs 20 --batch_size 32 --d_model 128 --n_encoder_layers 3 --n_decoder_layers 3 \
    --d_feedforward 256 --warmup_steps 100 --num_workers 0 --no_bf16          # --no_bf16 on CPU / pre-Ampere GPUs
python inference.py --checkpoint results/toy/best_generation.pt --strings "CCO" --output_dir predictions --format sdf
```

Python ≥ 3.10. RDKit is needed for preprocessing and inference, not for training. The code runs
unchanged on NVIDIA (CUDA) and AMD (ROCm) PyTorch builds.

## Preprocess

- Full data: `sbatch preprocess.sh` on LUMI-C, or `python preprocess.py --mol_files ../mol3d_data/mol3d_mil{1,2,3,4}.h5 --output_dir ic --mode smiles --n_workers <cores-1>`.
- `--atom_order string|dfs|bfs` (default `string`; LUMI: `ATOM_ORDER=dfs sbatch preprocess.sh`): heavy-atom placement order, string order, longest chain first, or breadth-first; hydrogens always follow all heavy atoms (DESIGN §2).
- Output: `ic/<name>_<mode>[_<order>]_internal_coords.h5` (layout in DESIGN §5; no suffix for the string order) and `ic/statistics_<mode>[_<order>].json`.
- Expect: ~100 % mapped; `r` 0.9–2.4 Å (every `ref1` bonded); molecules whose hydrogens differ from the string are dropped (after the 2026-10-07 string repair: 718 of 3.9 M mol3d rows, DESIGN §10); ≲ 0.1 % stereo inconsistencies. ~250 molecules/s per core.
- `--mode selfies` takes the atoms from the (isomeric) SELFIES string; its string order can differ from the SMILES order.

## Train

| launch | command |
|---|---|
| local / one GPU | `python train.py --data_files ... --vocab_file ...` |
| LUMI-G, one node, 8 GCDs | `sbatch train.sh` (srun, one task per GCD; `EPOCHS` default 350 and the default recipe, R0 noise + randomized SMILES p 0.5; a 350-epoch run is a chain of 24 h links, see ../lumi/README.md) |
| any node, all GPUs visible | `torchrun --nproc_per_node <n> train.py ...` |
| resume | same command + `--resume_from results/<run>/last_checkpoint.pt` (LUMI: `RUN_NAME=<run> sbatch train.sh` continues an existing run automatically): every model, loss, train and data field must match the checkpoint (only `--max_hours`, `--num_workers`, `--log_every`, `--compile`, `--ema_decay`, `--snapshot_every` may change; checked); the run's own `--init_from` may be repeated. Multi-day chains: `../lumi/README.md` |
| fine-tune (warm start) | same model flags + `--init_from results/<run>/last_checkpoint.pt [--init_weights raw\|ema]`: copies one weight set, fresh optimizer / LR schedule / epochs; prints the model fields that differ from the checkpoint (structural differences fail) |
| time-limited job | `--max_hours 23.5` (LUMI: `MAX_HOURS=23.5 sbatch -t 24:00:00 train.sh`): stops cleanly before an epoch would overrun; resume to continue the same LR schedule |

| option | default | meaning |
|---|---|---|
| `--d_model --n_heads --n_encoder_layers --n_decoder_layers --d_feedforward` | 512 / 8 / 6 / 6 / 2048 | ~45 M parameters ("base") |
| `--batch_size` | 128 | per process; effective = × processes (`train.sh` uses 64 × 8 = 512) |
| `--lr --warmup_steps --min_lr_ratio --weight_decay` | 3e-4 / 2000 / 0.05 / 0.05 | AdamW (0.9, 0.95), linear warmup, cosine decay |
| `--weight_r --weight_theta --weight_phi` | 1 / 1 / 1 | loss weights (terms pre-scaled to unit variance) |
| `--exclude_hydrogens` | off | heavy-atom prefix only |
| `--split` · `--train_ratio --val_ratio` | source (`train.sh`: scaffold, `SPLIT=`) · 0.9 / 0.05 | `source`: hash of the mol3d row (same split for every mode and atom order); `position` (runs before 2026-10-09); `scaffold`: Bemis-Murcko scaffold split of `external_data/make_splits.py` (mol3d `<source>_split.h5`, external `metadata/split`; its 80/10/10 fractions, ratios ignored), aborts if an identical string is in train and val/test |
| `--decoder_inputs` | 2 | 1: original step inputs · 2: adds hydrogen counts and the full record (element, H count/rank, reference offsets) of the placed atom (DESIGN §6); resume runs from before 2026-10-07 with 1 · 3 (round 20): adds the ring-closure target, the position of the earlier ring atom the ring has to close onto in the atom's local frame plus the bonds left (`molecule_graph.ring_closure_targets`; positions by NeRF from the decoder's own, prefix-noised inputs; zero-initialised) |
| `--phi_scan_bins` | 0 | φ-scan decoder input (round 21, arm A10): K probe positions where the atom would sit for dihedrals k · 360/K (r 1.5 Å, θ 110° in its frame), per probe a distance RBF of the nearest earlier-placed atom and N / O (`model.phi_scan_features`; positions of all earlier atoms by level-parallel NeRF from the decoder's own inputs; zero-initialised; +21 % step time); 0: off. Untested with `--compile` (the placement plan runs on the host in `forward`: a graph break) |
| `--graph_bias` · `--graph_max_hop` | off · 5 | learned self-attention bias per layer, head and graph hop distance (encoder and decoder; DESIGN §11) |
| `--graph_bias_type` · `--graph_adjacency_powers` | hops · 3 | `hops`: one weight per shortest-path class; `adjacency`: one weight per adjacency power A^k, k ≤ powers (walk counts) |
| `--max_atoms` / `--max_tokens` | 128 / 192 | drop longer molecules; sizes position embeddings |
| `--max_molecules` | all | first N molecules (smoke tests) |
| `--early_stop_patience` · `--generate_eval_molecules` | 0 (off) · 1000 | epochs without improvement · validation molecules point-decoded per epoch for AR metrics |
| `--prefix_noise_r` · `--prefix_noise_theta_deg` · `--prefix_noise_phi_deg` | 0 · 0 · 0 (off) | exposure-bias training: Gaussian noise (Å, °, °) on the decoder-input coordinates of training steps only; targets, validation and generation stay exact (DESIGN §7) |
| `--ema_decay` | 0 (off; 0.9999 before 2026-10-13) | EMA of the weights for validation, per-epoch generation metrics and checkpoint selection; raw weights generate better with the von Mises head (`results/ema_vs_raw_*`) |
| `--compile` · `--no_bf16` | off · bf16 on | `torch.compile` (test first) · disable bf16 autocast |
| `--max_hours` | 0 (off) | stop after the epoch that would exceed this budget (projected from mean epoch time + 10 %); decision agreed by all ranks |

Output heads (DESIGN §9; any combination; `train.py` defaults to Gaussian r/θ + von Mises φ since 2026-10-12, configs of older checkpoints load as the regression model):

| option | default | meaning |
|---|---|---|
| `--rtheta_head` | `gaussian` | `gaussian`: r and θ as Gaussians with learned σ · `binned`: bins + in-bin offset over [r_min, r_max] and [0, 180]° · `regression` |
| `--phi_head` | `von_mises` | `von_mises`: mixture of K von Mises · `binned`: 72 bins + in-bin offset · `regression` |
| `--no_head_fp32` | off | run the heads' output projections in bf16 under autocast, as before 2026-10-12 (quantises r/θ/φ) |
| `--n_components_phi` | 6 | von Mises mixture size (r/θ mixtures removed 2026-10-13) |
| `--kappa_min` · `--kappa_max` | 0.1 · 1e6 | von Mises concentration range (width ≈ 1/√κ: 1e6 ≈ 0.06°, 1e4 ≈ 0.6°) |
| `--sigma_min_r` · `--sigma_min_theta_deg` | 3e-4 Å · 0.02° | σ floors |
| `--n_phi_bins` · `--phi_smoothing_deg` · `--offset_loss_weight` | 72 · 2.5 · 1 | binned φ: bins, circular label smoothing, offset term |
| `--ring_oversample` | 1 | visits per epoch of the training molecules whose largest ring has ≥ 9 atoms (`sampling.RepeatedRowSampler`; ~0.35 % of mol3d; with conformer ensembles `ConformerGroupSampler` draws such mol3d rows and ensemble molecules k times, round 27); 1: off (round 20) |
| `--train_fraction` | 1.0 | train on a seeded random fraction of the training split; validation / test unchanged, the fractions of one seed are nested (12.5 % ⊂ 25 % ⊂ 50 %); single-structure data only (data-scaling study E22, round 21) |
| `--randomize_smiles` | 0 | probability per training molecule of a random SMILES of it (`augmentation.py`: the Z-matrix rebuilt from the stored Cartesians, as preprocessing that string would give, up to a symmetric relabelling (< 1e-3 Å)); SMILES, no graph bias; validation keeps the stored strings. `evaluate.py molecules --randomize_smiles_seed S` writes a test set under random strings |
| `evaluate.py generate --kv_cache` · `inference.predict_geometries / sample_geometries(kv_cache=True)` | off | cached generation (`cached_generation.py`): the new atom's row only, keys / values of earlier rows cached; same output up to rounding, several times faster; recorded in the npz |
| `evaluate.py generate --temperature --oversample --distinct_rmsd` · `ensembles --temperature` · `baseline --oversample --distinct_rmsd` | 1 · 1 · 0 | sampling temperature; distinct samples: draw oversample × n_samples, keep n_samples that are ≥ distinct_rmsd apart (fixed-order heavy RMSD, in draw order; `n_distinct`, `multiplicity` in the npz); recorded, and `compare` refuses scores of different settings (`--allow_mismatch`) |
| `--n_r_bins` · `--n_theta_bins` · `--r_smoothing` · `--theta_smoothing_deg` | 960 · 360 · 0.005 Å · 1.0° | binned r / θ: bins (2.5 mÅ, 0.5°), Gaussian label smoothing (≥ 2 bins above 180 bins); study H uses `--n_phi_bins 720 --phi_smoothing_deg 1.0` (`EXPERIMENTS.md`) |
| `--beta_nll` | 0.5 | Gaussian heads: β-NLL (0 = plain NLL) |
| `--init_marginal_molecules` | 20000 | training molecules whose pooled targets set the initial distributions (0: built-in mol3d statistics) |
| `--sample_eval_molecules` · `--sample_eval_n` | 256 · 8 | molecules × samples for best-of-N RMSD (distributional heads only) |

Regression and distributional loss terms have different units (scaled MSE vs nats), so in mixed
configurations (e.g. regression r/θ + von Mises φ) the loss weights are not comparable.

Outputs in `results/<run>/`: `training_log.jsonl`, `best_generation.pt` (lowest heavy-atom best-of-N
generation RMSD on 256 validation molecules, point RMSD for regression heads: a smoke metric, not a selection rule.
The per-epoch value moves by 0.04-0.08 Å between neighbouring epochs while the val loss falls monotonically, so its
minimum is a noise pick (round 24: `randsmiles_05_e350` minimum 0.678 Å at epoch 178, 0.732 at 350). Studies report
the last state; a long run that may overfit is read at the `--snapshot_every` snapshot with the lowest validation loss
(study X, EXPERIMENTS.md), never at a test-set minimum), `best_model.pt` (lowest teacher-forced val loss; only in runs without generation metrics, i.e.
`--generate_eval_molecules 0 --sample_eval_molecules 0`, since 2026-10-13; runs before have both; for a `RECIPE=sota_candidate` run
such as hidra1_0 the measured model is the study X state, the last checkpoint or the `snapshot_epoch<N>.pt` it names, not
necessarily `best_model.pt`),
`last_checkpoint.pt` (resume), `checkpoint_epoch<N>.pt` (the state at which a `--max_hours` job stopped: one per
job of a chain, for branching), `config.json` (the run's configs; on resume also `resumes`, one entry per later job). Per epoch the log has the teacher-forced loss and the
MAE of r/θ/φ (heavy vs H), plus the autoregressive `gen_mae_*` and `gen_rmsd`. Distributional heads
add `val_nll_*` (nats per Å / per rad), `val_hpd50_*` / `val_hpd90_*` (fraction of targets inside
the 50 % / 90 % highest-density region; calibrated ≈ 0.5 / 0.9), `val_phi_effective_components`
(≈ 1 means the mixture collapsed), `val_phi_width_deg`, and `gen_best_of_8_rmsd` /
`gen_sampled_mean_rmsd`. For multimodal φ, best-of-N RMSD is the primary generation metric: a
single decoding can pick a valid but different conformer.

## Fine-tune on conformer ensembles

GEOM, ConfSolv and Hessian QM9 (`ic/external/`, `../external_data/`) with a medium / source condition, warm-started
from a pretraining checkpoint; design and metrics in `DESIGN_finetuning.md` (§6: the LUMI command, `EXTERNAL=1`).

```bash
python train.py --data_files ic/mol3d_mil*_smiles_internal_coords.h5 ic/external/*_smiles_internal_coords.h5 \
    --vocab_file ../mol3d_data/smiles_vocab_v2.json --split scaffold --condition \
    --init_from results/pretrain_smiles_1014/checkpoint_epoch191.pt --lr 1e-4 --warmup_steps 500 ...
python inference.py --checkpoint results/<finetune run>/last_checkpoint.pt --strings "OCCO" --decoding sample \
    --n_samples 16 --medium water --source confsolv_dft --format sdf --output_dir conformers
```

## Reinforcement fine-tune (`rl.py`, 2026-11-10)

A trained binned-φ model samples conformers of training molecules; valid ones (`structure_checks` topology / stereo, ring
closure and limits calibrated on DFT references) are rewarded above invalid ones, lower GFN2-xTB energies above higher
ones; policy gradient on the sampled φ bins + KL to the initial model + the supervised loss as an anchor (module docstring).
Needs tblite (installed by `lumi/setup.sh`), one GCD + 28 cores per job; a run directory with `last_checkpoint.pt` is
continued.

```bash
../scripts/py.sh internal_coords_encoder_decoder rl.py calibrate --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 \
    --n 10000 --workers 16 --output results/rl_run/limits.json          # login node: GeometryLimits from DFT references
RUN_NAME=rl_run ../scripts/submit.sh --approved rl.sh         # 24 h; the same command again continues it
RUN_NAME=rl_run_v2 EXTRA_ARGS="--energy gfn2_mmff --reward_tau_kcal 1.0 --advantage_std_floor 0.1" ...
```

Problem-enriched pool (2026-11-11): `rl.py pool_file` writes one lowest-energy conformer per training-split molecule of the
converted conformer sets (`ic/external/rl_pool_train_smiles_internal_coords.h5`); `--pool_files` appends it after the
data files as pool molecules only (the anchor, the split and the held-out evaluation stay on the data files);
`--pool_mode enriched` takes every training molecule of the ENRICHED_SHARES groups plus `--background` others, drawn at
those shares; `rl.py pool` builds `pool.npz` on the login node. Pass the same `--pool_files` on every job of the run.
`pool.npz` records what it was built from (files, pool options, seed) and a run refuses a stored pool built from other
inputs (round 32).

```bash
../scripts/py.sh internal_coords_encoder_decoder rl.py pool_file --files ic/external/{geom_drugs,confsolv,geom_qm9,hessian_qm9}_smiles_internal_coords.h5 \
    --output ic/external/rl_pool_train_smiles_internal_coords.h5
../scripts/py.sh internal_coords_encoder_decoder rl.py pool --checkpoint results/hidra1_0/best_model.pt \
    --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 --pool_files ic/external/rl_pool_train_smiles_internal_coords.h5 \
    --pool_mode enriched --limits results/rl_hidra1/limits.json --output_dir results/rl_pool_enriched --workers 16
```

Outputs in `results/<run>/`: `rl_log.jsonl` (every step; held-out evaluation every 1 000 steps), `best_model.pt` (best
held-out objective), `snapshot_step<N>.pt`, `last_checkpoint.pt`, `pool.npz`, `rl_config.json`. All load like any
checkpoint (`inference.py --checkpoint`). The held-out energies in the log are energies of unrelaxed samples.

## Inference

```bash
python inference.py --checkpoint results/<run>/last_checkpoint.pt --strings "CCO" "c1ccccc1" --output_dir predictions --format sdf
python inference.py --checkpoint ... --input_file smiles.txt --format xyz
```

Any valid SMILES is rewritten in the training form first (RDKit canonical, kekulized, isomeric: the vocabularies have no
aromatic `c`/`n` tokens); `--input_mode smiles` feeds SMILES to a SELFIES checkpoint (converted). Strings with tokens
outside the vocabulary are refused instead of being encoded as `<unk>`.

```python
from inference import load_for_inference, model_strings, predict_geometries
model, tokenizer, exclude_h = load_for_inference("results/<run>/last_checkpoint.pt", device)
strings = model_strings(["CCO", "c1ccccc1O"], tokenizer)                        # training form; raises on unknown tokens
geometries = predict_geometries(model, tokenizer, strings, exclude_h, device)   # .cartesian, .sequence.symbols, .to_rdkit_mol()
```

Sampling conformers (distributional heads; a regression model returns copies of its point estimate):

```bash
python inference.py --checkpoint ... --strings "CCCCO" --decoding sample --n_samples 10 --temperature 1.0 --seed 0 \
    --output_dir conformers --format sdf      # one file per molecule: one SDF record per sample (property sample_index)
```

```python
from inference import sample_geometries
conformers = sample_geometries(model, tokenizer, ["CCCCO"], n_samples=10, temperature=1.0, seed=0,
                               exclude_hydrogens=exclude_h, device=device)       # [[PredictedGeometry] * 10]
```

| option | default | meaning |
|---|---|---|
| `--decoding` | `point` | `point`: deterministic (mixture mode / argmax bin); `sample`: draw from the distributions |
| `--n_samples` · `--temperature` · `--seed` | 1 · 1.0 · 0 | conformers per molecule · < 1 sharper, > 1 more diverse · reproducibility |
| `--sample_bond_geometry` | off | also sample r and θ (default: their point estimate; bond noise only adds jitter) |
| `--temperature_k` | 0 | classical thermal motion in kelvin around each decoded structure (`thermal.py`, below) |
| `--weights` | raw (since 2026-10-13; before: EMA if saved) | `ema` / `raw`: weight set of the checkpoint (EMA hurt von Mises generation by 0.06–0.13 Å, `results/ema_vs_raw_*`) |

**Thermal motion (`--temperature_k`, 2026-10-16).** The decoder predicts minimum-like structures. `--temperature_k T`
adds the motion of a classical harmonic molecule at T kelvin around each decoded structure: point decoding gives
`--n_samples` thermal copies of the point estimate, sampling one thermal draw per sampled conformer (`--seed` seeds
both). The stiffness of every bond, angle and torsion comes from the OpenFF Sage 2.3.0 force field (tabulated
parameters matched on the bond graph; UFF for bonds and angles Sage does not type), scaled per term kind by
`thermal.CALIBRATION` (fitted on the DFT Hessians of Hessian QM9); 0 K returns the decoded structure. At 300 K bonds move
by ~0.03 Å, angles by ~3-4°, dihedrals by ~5-7° (capped at 30°). Conformer changes are not thermal noise: use
`--decoding sample` and `--temperature` for those (`--temperature` only sharpens or flattens the model's own
distributions and has no physical unit). Needs a model trained with hydrogens. Details: DESIGN.md §12.

```bash
python inference.py --checkpoint ... --strings "CCCCO" --temperature_k 300 --n_samples 20 --seed 0 \
    --output_dir thermal --format sdf          # 20 thermal copies of the point estimate
```

With `--decoding sample`, xyz output is multi-frame (one frame per sample) and sdf one record per sample.
`--format json` writes one versioned record per molecule (`inference.geometry_record`, since 2026-10-14; before: a
dict for point and a list for sampled decoding): the string and its `tokens`, per atom in placement order `symbols`,
`atomic_numbers`, `token_positions` (the token behind the atom; hydrogens: their parent's), `parent`, `references`,
the `bonds` ([i, j, order]), and `samples` (one for point decoding) with `internal_coords` and `cartesian`.
**Atom-by-atom replay:** each atom is placed from earlier atoms only, so frame k is `cartesian[:k + 1]` of a sample
(heavy atoms first, then hydrogens by parent); placing atom k forms the bond to `references[k][0]`, and a ring
closes when both ends of a bond exist.

Mode, vocabulary, hydrogen setting, atom order and graph bias come from the checkpoint. A base model needs < 0.5 GB of GPU
memory; checkpoints trained on ROCm load on CUDA or CPU. Generation is O(n_atoms²) per molecule
without `--kv_cache` (cached generation, same output up to rounding; CPU, 8 threads: 4 point decodings 5.6 → 1.6 s), batched
over molecules. Inference generates in float32 (`--bf16`: the autocast setting of `evaluate.py generate`, where every reported
number comes from; on T1 they differ by +0.003 ± 0.003 Å point and +0.001 ± 0.002 best-of-8, and the cache by 0, EXPERIMENTS E25). Inputs the model cannot place (several fragments, tokens outside
the vocabulary, more atoms or tokens than `max_atoms` / `max_tokens`) are skipped with a message on stderr; a net charge is
warned about (the training molecules are neutral). Output files keep the input position (`molecule_<k>`); with `--start`, a
skipped input makes the run exit with status 1 after the other starts are written (round 25).

### DFT starting geometries (`--start`, round 22; point first by default since 2026-11-09)

```bash
python inference.py --checkpoint ... --input_file molecules.txt --start --kv_cache --output_dir starts --format xyz
# per molecule: "molecule 0 <string>: source point, topology_ok 1, stereo_ok 1, charge 0, multiplicity 1"
```

One all-atom geometry per molecule for a DFT (or other quantum-chemistry) optimisation, checked against the string
(`structure_checks.py`: the bonds perceived from the distances are the string's bonds, and the specified stereo holds).
Default rule `point_first` (since 2026-11-09): the point decoding when it or its MMFF94 repair passes (from the model's
geometry, hydrogens included: closes rings, fixes stretched bonds, keeps stereo); only when it fails, `--start_samples` model
samples (default 32, 0-256; drawn per molecule with `--seed`, so a molecule's start does not depend on the other inputs) are
tried in order, each as is, else repaired; else ETKDG+MMFF (seed 42). Why the point first: in study B (DFT B3LYP/6-31G*, 170
molecules) it needs 0.724 of ETKDG+MMFF's gradients against 0.791 for `gate_consensus` (paired 0.915, 0.875-0.955; a sample
replacing a valid point cost ×1.14 gradients), at +0.0135 Å on the T10k start RMSD. `--start_rule gate_consensus` (the
default 2026-10-29 to 11-09) ranks the point and every sample by `selection.py` (no clash and rings closed first, then the
lowest mean RMSD to the other candidates: E23, −0.024 Å on the T10k point RMSD with 32 samples) and tries them in that
order. The limit of 256 catches typos: the ranking needs C² Kabsch fits per molecule. A molecule left without a start
that passes the checks (source `none`: ETKDG cannot embed it either) gets no file and a warning on stderr, and the run
exits with status 1 after writing the others. Atom order: not the input's (the input is canonicalised first): heavy
atoms follow the canonical string, hydrogens follow their parent (model starts) or come after all heavy atoms (ETKDG
fallback); match atoms through the SDF bonds when a constraint needs your own numbering. The xyz comment line holds `charge <q> multiplicity <m> source <s> topology_ok
stereo_ok <string>` (ORCA: `* xyzfile <q> <m> molecule_00000.xyz`; Gaussian: the coordinate lines after the
charge / multiplicity line); SDF records carry the same as properties. API: `predict_starts`, and
`structure_checks.select_start` for stored geometries (no torch). Why: the point decoding fails the checks for 6.2 % of T10k molecules (3.7 % weighted;
ring-fusion stereocentres, E/Z bonds, macrocycle closure); DFT keeps such an error and ends in another isomer. With the
round-22 rule (point_first, k 8), on the first 2 000 T10k molecules of `randsmiles_05_e350` (stored bf16 generation,
`evaluate.py starts --rule point_first --n_samples 8 --limit 2000`, which prints these counts; every reference passes the checks): point 1 877, point+mmff 79, sample 9, sample+mmff 23, ETKDG+MMFF 7, none 5
(stereo-dense polycycles ETKDG cannot embed either); 0.25 % without a valid start. gate_consensus, k 32, on
`heads_binned_e350`: 99.88 % of T10k with a checked start (RUN_LOG 2026-10-30, R3). Applicability, sizes and what is missing for a
standalone release: `../ideas/11_applications_and_end_product.md`.

## Evaluate a checkpoint

A versioned molecule set of the scaffold test split (same files, split and seed → same molecules; any checkpoint
trained on these files, pretrained or fine-tuned, is then scored on it):

```bash
python evaluate.py molecules --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 --split scaffold --subset test \
    --n 1000 --seed 0 --output results/<dir>/molecules_scaffold_test_1000.npz
# the start `inference.py --start` delivers, replayed on a stored generation (round 24): score it like any gen npz
python evaluate.py starts results/<dir>/gen_<run>_T10k.npz --n_samples 32 [--rule point_first] --workers 16 \
    --output results/<dir>/gen_<run>_T10kS32.npz
# macrocycle set: every scaffold-test molecule whose largest ring has >= 9 atoms
python evaluate.py molecules --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 --n 100000 --min_ring 9 --workers 16 \
    --output results/<dir>/molecules_scaffold_test_macro.npz
```

Stratified test set over chemistry space (10 000 molecules, at least 300 per subset: ring systems, elements, radicals, charges,
stereo; the rest even over size × flexibility; `score` adds `weighted` means and `by_tag` tables, `compare` `by_tag`):

```bash
python evaluate.py molecules --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 --split scaffold --subset test \
    --n 10000 --seed 0 --stratified --min_per_tag 300 --workers 16 --output results/<dir>/molecules_scaffold_test_10000_stratified_smiles.npz
```

RDKit baseline on the same molecules (ETKDGv3 + MMFF94, fixed seed ≥ 1; `point` = the first conformer, as in the
2026-10-09 audit), written as a gen npz and scored like a model (~0.6 s per molecule and core for 32 conformers):

```bash
python evaluate.py baseline --molecules results/<dir>/molecules_scaffold_test_1000.npz --n_samples 32 --seed 42 --workers 8 \
    --output results/<dir>/gen_etkdg_mmff.npz
python evaluate.py score results/<dir>/gen_etkdg_mmff.npz --output results/<dir>/score_etkdg_mmff.json --workers 8
```

Conformer ensembles (fine-tuning data; `DESIGN_finetuning.md` §3.5): symmetric COV / MAT recall and precision,
population TV, medium shift and discrimination per molecule of the test split, for any checkpoint (pretrained ones
sample the same distribution in every medium), paired with `compare`:

```bash
python evaluate.py ensembles results/<run>/snapshot_epoch100.pt --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 \
    ic/external/{confsolv,geom_drugs,geom_qm9,hessian_qm9}_smiles_internal_coords.h5 --weights raw --n 200 \
    --output results/<dir>/ens_<run>_e100.json
python evaluate.py compare results/<dir>/ens_<run>_e100.json results/<dir>/ens_day1.json
```

Fine-tuned (conditioned) checkpoints are generated under `--medium` / `--source` (default vacuum / `mol3d_b3lyp`).
Same molecules and reference geometries as an existing gen npz (e.g. the set above, or the 1 000 source-split test
molecules of `results/runs_1009/eval/gen_<run>.npz`), one checkpoint and one weight set per file:

```bash
python evaluate.py generate results/<run>/last_checkpoint.pt --molecules results/runs_1009/eval/gen_r1009_smiles_vonmises.npz \
    --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 \
    --weights raw --n_samples 32 --output results/<dir>/gen_<run>_raw.npz      # GPU: ~minutes; CPU: ~9 s per molecule
python evaluate.py score results/<dir>/gen_<run>_raw.npz --output results/<dir>/score_<run>_raw.json --workers 8
python evaluate.py compare results/<dir>/score_<run>_ema.json results/<dir>/score_<run>_raw.json  # paired A − B ± s.e.
# stratified sets (T10k): compare also reports weighted differences (mean_diff_weighted ± se_weighted) and by_ring_size
```

`--weights ema` fails on checkpoints saved without EMA (e.g. `attn24h_*`). `--data_files` (the files the npz indices refer to) is needed only for npz files without stored strings; a
string that does not give the reference's atom count stops the run. Generation runs under bf16 autocast unless
`--no_bf16`; the setting changes point RMSD by up to ~0.09 Å per molecule set, so compare runs only at the same
setting (both are recorded in the npz and in the score JSON's `inputs`). Score reports point / best-of-1, 8, 32 /
teacher-forced (old npz files) symmetric heavy-atom RMSD and clash fractions, and the error decomposition: point RMSD
with the reference φ (`point_rmsd_gold_phi_mean`: what bond lengths and angles leave), and per torsion class
(rotatable: RDKit's rotatable-bond query; ring; other) the φ MAE and the share of dihedrals off by > 30°
(`point_phi_rotatable_large_fraction`, the same for the best sample) — the mechanism metric of architecture arms
(`EXPERIMENTS.md` §1). `compare` pairs `point_rmsd_gold_phi` and the per-molecule rotatable share.
Checkpoints of any atom order (string / dfs / bfs) use the same molecule npz: when the orders differ, `generate`
rewrites the heavy-atom reference in the model's order (exact; recorded as `gold_atom_order`) and keeps the npz's
indices, so the scores pair with those of other orders.
`compare` matches the molecules of two score files by index and reports, per metric, the mean difference
A − B, its standard error and the fraction of molecules where A is lower; differences between models are
only meaningful paired (per-molecule spread is far larger than the model differences).

## Known limitations

- One conformer per molecule in the data: sampled conformers cover modes the model learned across
  similar molecules, not a Boltzmann ensemble.
