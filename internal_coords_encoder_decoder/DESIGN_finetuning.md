# Fine-tuning on external conformer data: design

> Labels such as "E25", "study X", "round 24" or "PENDING 4a", and links to `ideas/`, `analysis/`, `EXPERIMENTS.md` or
> `benchmark_dft/`, refer to the project's research log and analysis tools, which are not part of this repository.

Status (2026-11-04, round 27): decisions D1–D6 are made (`../trimurti/archive/PENDING_decided_2026-10-04_to_2026-11-18.md`); phases 1–5 and the warm
start are done (phases 2–4 on 2026-10-16, decoder CHANGELOG; smokes and runs in `../lumi/RUN_LOG.md`); the next fine-tune starts
from the base model hidra1.0 (§6).
The medium input is a learned embedding per medium until PENDING F2 decides on physical descriptors. Rewritten in Trimurti round 7 to the decided state; the superseded
proposal (prefix tokens, a vocabulary extension with embedding growth) is in git history. Inputs: `../external_data/README.md`,
`../ideas/10_conformers_and_media_risks.md` (conditioning and risks), decoder DESIGN §9 (distributional heads).

## 1. What changes

Pretraining on mol3d gives one B3LYP vacuum geometry per molecule. Fine-tuning adds GEOM (CREST/xTB vacuum
ensembles), ConfSolv (gas-phase DFT conformers with COSMO-RS weights in 42 solvents) and Hessian QM9 (ωB97X/SMD
geometries in 4 media). The model then learns a distribution of conformers per (molecule, medium, source). It needs:
- the distributional φ head (done: Gaussian r/θ + von Mises φ);
- leak-free splits shared across all sources (phase 1, done);
- sampling of training rows by conformer weight (phase 2);
- a medium and source condition (phase 3);
- per-source and per-medium ensemble metrics (phase 4).

## 2. Decisions (summary; the rows in PENDING_DECISIONS are authoritative)

| # | decided |
|---|---|
| D1 | the final pretraining run uses the scaffold split (`--split scaffold`), so no external val/test scaffold is seen in pretraining |
| D2 | one zero-initialised conditioning vector `c = MLP(SMD solvent descriptors) + E_source[source]` (+ dropped-out per-solvent residual), added to every encoder token and every decoder step through zero-initialised projections; null condition ~10 % of the time; no prefix tokens, token positions unchanged (ideas/10 §1–2) |
| D3 | the ConfSolv medium labels the ensemble weights; geometries stay gas-phase DFT |
| D4 | 50 % mol3d / 50 % external per batch, external sources balanced by molecules; revisit after the first fine-tune |
| D5 | `smiles_vocab_v2` / `selfies_vocab_v2` cover every external string: no vocabulary change, no embedding growth |
| D6 | the 2026-10-16 fine-tunes started from the pretraining chain's states (`checkpoint_epoch191.pt` / `382.pt` SMILES, `193.pt` / `385.pt` SELFIES; user 2026-10-14 / 16); the next one starts from hidra1.0 (`results/hidra1_0/best_model.pt`, epoch 337; user 2026-11-04, §6) |

## 3. Design

### 3.1 Splits (phase 1, done 2026-10-13)
`--split scaffold` (`dataset.scaffold_split_codes`): converted files read `metadata/split` (copied per row by
`preprocess.py`), mol3d files read the sidecar `<source>_split.h5` at row `source_index`. Fractions are the
sidecar's 80/10/10 by scaffold (`--train_ratio/--val_ratio` ignored). `check_split_leaks` aborts when an identical
string is in train and in val/test. The split files were recomputed from the current strings on 2026-10-14 (the
2026-10-03 files predated the hydrogen repair and leaked 885 strings), with scaffold groups above 0.1 % of the
molecules split by molecule so that train / val / test have similar composition (`../external_data/README.md`
"Splits"; per-split distributions in `external/splits_report.json`). Loading mol3d and all external files together
(first fine-tuning smoke, 2026-10-16) found 438 strings across splits between files: molecule groups with several
strings (tautomers) were keyed by their first row. `make_splits.py` now links them; the external splits were recomputed
with the mol3d sidecars frozen (PENDING F3, job 22884701: 0 strings across splits). Remaining (round 27): 19 molecule keys
(InChIKeys) hold rows in two splits (GEOM-QM9 16, GEOM-drugs 2, Hessian QM9 1; tautomer strings such as `OC1=NC(O)=NC=C1`
val vs `O=C1C=CNC(=O)N1` test), ≈ 0.004 % of the ensemble molecules; no identical string crosses splits.

### 3.2 Conformer sampling (phase 2, done 2026-10-16)
`sampling.ConformerGroupSampler`, used automatically when a loaded file carries `metadata/weights`; one epoch = one
pass over the ensemble molecules: per molecule (rows grouped by `metadata/molecule_key` within a file) a medium uniform
over the media with non-zero weight, then a row with probability `weights[:, medium]`. mol3d rows fill the batches to
the D4 quota (`--external_fraction 0.5`): a fresh random subset of as many mol3d rows as ensemble molecules per epoch,
spread evenly so every batch holds half and half (±1). External sources are balanced by molecules (each ensemble
molecule once per epoch, GEOM-drugs does not count 17.6×). Vectorised per file (cumulative weights + `searchsorted`;
0.07 s per epoch for Hessian QM9 + ConfSolv), seeded by (seed, epoch), each rank takes its stride of the same draw (equal
lengths). `--ring_oversample k` (round 27; hidra1.0's recipe uses 4): mol3d rows whose largest ring has ≥ 9 atoms enter the
mol3d pool k times, and ensemble molecules with such a ring get k independent draws per epoch (large-ring share of rows:
mol3d 0.36 %, GEOM-drugs 0.22 %, ConfSolv 0.01 %); without it the fine-tune's mol3d half would see ~5× fewer large rings than
hidra1.0's training did (E21: the 2026-10-16 fine-tune lost +0.10 Å on macrocycles). Weights enter sampling only, not the loss. Items are `(position, medium)`; the dataset turns the medium into
the model's condition id. A molecule without weight in any medium raises (the converters normalise every molecule). `RaggedInternalCoords.tables` holds the per-file
metadata (`ConformerTable`: label, source, media, weights, molecule index).

### 3.3 Conditioning (phase 3, done 2026-10-16)
`train.py --condition`: `model.Conditioning`, c = E_medium[medium] + E_source[source] (id 0 = learned null entry),
added to every token embedding and every decoder step input through zero-initialised projections. The names behind
the ids are `ModelConfig.condition_media` / `condition_sources`, and every consumer maps by name (from the data files:
media in order of appearance with vacuum first; sources in file order, `metadata.attrs["source"]` mapped by
`dataset.CONFORMER_SOURCES` to `mol3d_b3lyp`, `confsolv_dft`, `geom_xtb`, `hessian_wb97x_smd` for train.sh's order; a
conditioned `--init_from` checkpoint's lists are kept so ids keep their meaning, and train.py warns about data names it
lacks, which train under the null id). The source is the level-of-theory axis; trained (medium, source) cells with
train.sh `EXTERNAL=1` (Hessian QM9 left out, PENDING 15b): `mol3d_b3lyp` and `geom_xtb` vacuum only, `confsolv_dft` the
42 solvents only, plus the dropout nulls. `--holdout_media a,b` (round 28) leaves media out of the model (no id: null)
and out of the training draws (`ConformerGroupSampler(excluded_media)`) and out of the per-epoch ensemble pairs
(`build_cases(excluded_media)`, so `ens_*` measure trained media); validation rows whose largest weight is in a held-out
medium are scored under null. The unseen-solvent test for the descriptor stage (PENDING F2) is a separate readout. Null condition: medium and source
are replaced by id 0 independently with probability `--condition_dropout 0.1`. The medium enters as a learned
embedding only: the D2 descriptor MLP waits for a verified descriptor table (PENDING F2). `load_initial_weights`
accepts exactly the missing `conditioning.*` parameters of an unconditioned checkpoint (refuses a conditioned checkpoint
with other media / sources). Inference and `evaluate.py generate`: `--medium` / `--source`, default vacuum /
`mol3d_b3lyp`; a medium other than vacuum without `--source` takes the null source (no source has both vacuum and
solvent data; round 28), `null` for the unknown condition; the generate npz stores the names. Tests: `TestConditioning` (zero-init identity incl. `generate`, every
step depends on the condition, null = absent keys), `TestModel.test_load_initial_weights_warm_start`.

### 3.4 Warm start (done 2026-10-13, round 6)
`--init_from <checkpoint> --init_weights raw|ema`: weights only, fresh optimizer and schedule (proposed: lr 1e-4,
warmup 500); `WARM_START_FIXED_FIELDS` refuses semantic model changes (atom order, decoder inputs, heads).
The exposure-bias flags (`--prefix_noise_*`) apply to fine-tuning as to pretraining.

### 3.5 Evaluation (phase 4, done 2026-10-16)
With several data sets (file labels `mol3d`, `geom_drugs`, `geom_qm9`, `confsolv`, `hessian_qm9`) the validation split
is capped at `--val_rows_per_dataset 20000` random rows per set and evaluated per set: `val_<label>_<metric>` (loss,
MAE, NLL, HPD); `val_<metric>` is the unweighted mean over the sets; all from one pass over the capped validation rows
(row groups, `evaluate_teacher_forced(groupings=...)`; the per-(set, medium) `val_media` cells were removed in round 28:
a row's cell was its largest-weight medium, so cells differed by conformer difficulty, not by the medium input). The per-epoch
generation metrics (`gen_*`) use the mol3d validation rows, comparable with pretraining. Ensemble metrics
(`ensembles.py`, keys `ens_<label>_<metric>`, computed on all ranks and summed): 64 fixed random validation molecules per
ensemble set, 2 × the weighted reference conformers sampled per (molecule, medium) under that condition (equal counts in
both media of a pair), heavy-atom RMSD best over the graph automorphisms (round 12; fixed-order Kabsch inflated 36 % of
GEOM-drugs reference pairs by > 0.1 Å, so the smoke values in RUN_LOG 2026-10-16 are not comparable): COV@δ / MAT recall
and precision (`cov`, `mat`, `cov_p`, `mat_p`; δ 0.75 Å GEOM-drugs / ConfSolv, 0.5 Å otherwise), population TV (samples
assigned to the closest reference conformer within δ vs the reference weights; ideas/10 risk 4; floor ~0.17 for a
perfect sampler at 2 samples per conformer), the medium shift (sampled vs reference TV between the two media whose
reference populations differ most, among pairs that reweight shared conformers: ConfSolv) and the discrimination
D = TV(s_a, w_b) + TV(s_b, w_a) − TV(s_a, w_a) − TV(s_b, w_b) (≈ 0 for a medium-blind sampler, 0.74 for a perfect one on
300 ConfSolv test molecules; the shift alone gives a blind sampler ~half the reference value), and the sampling-free
swap likelihood (round 28) `swap_ll` = Σ_rows (w_a − w_b)(ℓ_a − ℓ_b), ℓ_m the teacher-forced log p(conformer | m): 0 for a
blind model, the Jeffreys divergence `swap_jeffreys` of the two weight vectors for a perfect one; `swap_ratio` = their
ratio of means (0 blind, 1 perfect, no sampling noise). Hessian QM9 has one
re-optimised structure per medium and gets one random medium per molecule. The same code scores checkpoints on the test
split: `evaluate.py ensembles` (one row per molecule, `compare` pairs two checkpoints; ETKDG baseline: BACKLOG). Tests:
`TestConformerData` (toy ConfSolv-style file).

### 3.6 Throughput and memory
Rows: GEOM-drugs 5.33 M (17.6 per molecule), GEOM-QM9 0.84 M, ConfSolv 0.68 M, Hessian QM9 0.16 M. An epoch by
molecules is ~0.4 M external molecules plus as many mol3d molecules (D4). Node memory with mol3d and all external files on
8 ranks: MaxRSS 381 GiB without and 476 of 480 GiB with the Cartesians that `--randomize_smiles` needs (smoke 23141270;
mol3d alone 121 GB, job 22668148): if a job runs out of memory, `NUM_WORKERS=4`.
Checkpoints are per epoch; if fine-tuning epochs get long, add step checkpoints.

Coverage of pretraining vs the conformer data (round 10, preserver; mol3d measured on mil1 only): atoms per molecule
p99 46 (mol3d) vs 74 (GEOM-drugs), tokens p99 42 vs 77, largest 122 vs 128 atoms; no iodine in mil1 (ConfSolv: 64 k
I atoms); tokens such as `[NH+]` (GEOM-drugs) never seen in pretraining. Fine-tuning has to learn these (element
embedding, decoder positions 60–128); they limit transfer but need no change to pretraining (`max_atoms 128 /
max_tokens 192` match the converters).

### 3.7 Partial fine-tuning (2026-10-17)
Why: the first full fine-tune (`finetune_smiles_1016`, lr 1e-4, all 46.0 M parameters; 10-epoch window means,
RUN_LOG 2026-10-17 readout) improves mol3d (val loss −3.013 at epochs 1-10 → −3.079 at 271-280) and the teacher-forced
loss of ConfSolv, GEOM-drugs and GEOM-QM9 throughout; Hessian QM9 is best at epochs 91-100 (−2.661), then +0.04. The
over-fit is in calibration: φ HPD90 falls on every ensemble set (271-280: confsolv 0.848, geom_drugs 0.835, geom_qm9
0.839, hessian_qm9 0.787; 0.876-0.886 at 1-10), the φ mixtures lose modes and narrow (effective components 1.72 →
1.59, width 0.93 → 0.67°), and in-training COV is flat after epoch ~50. Each ensemble molecule is drawn once per
epoch (~280 times by then). Fewer trainable parameters should over-fit less; a frozen base also cannot forget mol3d.

`train.py --trainable` (TrainConfig.trainable; a resume must keep it; needs `--init_from`):

| scheme | trains (the rest frozen: no gradient, not in the optimizer, no weight decay) | base model, trainable |
|---|---|---|
| `all` | everything (default; the 2026-10-16 runs) | 46.0 M (100 %) |
| `decoder` | everything except `encoder.*` (token embeddings, encoder layers): step embedding, decoder, head, conditioning | 26.9 M (58 %) |
| `lora` | low-rank adapters W + (α/r)·BA on the 6 matrices of every decoder layer (self- and cross-attention in/out, both feed-forward), head, conditioning; `--lora_rank 16 --lora_alpha 32` | 1.9 M (4 %; 1.1 M adapters) |
| `heads` | output head and conditioning | 0.8 M (1.8 %) |

The output head and the conditioning train in every scheme: the conditioning is new on a warm start, and the head is
where the predicted distributions (width, number of modes) are formed. In the frozen schemes the condition still
reaches every step (its encoder term flows through the frozen encoder; gradients pass through frozen layers to it).
Dropout in frozen modules stays active (as in pretraining). Adapters live in the model (`ModelConfig.lora_rank`,
`lora_alpha`; torch.nn.utils.parametrize), so checkpoints and snapshots of a `lora` run load in `evaluate.py`,
`inference.py` and as `--init_from` (same rank) without merging; B starts at zero, so the warm-started model equals the
checkpoint. `generate` computes the adapted matrices once per call (`parametrize.cached`). Tests:
`TestPartialFineTuning` (start identity, adapter shapes and scale, parameter selection per scheme, frozen tensors
bit-identical under AdamW with weight decay, checkpoint round trip / rank mismatch, generate replay),
`TestConformerData.test_partial_finetune_end_to_end` (each scheme through train.py, resume refuses another scheme,
inference and `evaluate.py ensembles` on the result), `test_two_process_partial_finetune` (DDP, every scheme).

Judging the schemes (round 14, before launch): the baseline is the full fine-tune's best snapshot, not its last state.
Each scheme runs the full fine-tune's command plus `--trainable` (same EPOCHS, lr, warm-up, seed: the cosine, the
validation rows and the ensemble molecules are identical, so snapshot N pairs with the control's snapshot N; `best_generation.pt`
selects on mol3d generation and says nothing here). Scored with `evaluate.py ensembles` (scaffold test, same seed and
molecules) + `compare` against the control at matched epochs. A scheme replaces full fine-tuning if at its best
snapshot, against the control's best snapshot: COV ≥ control − 1 paired s.e. and MAT ≤ control + 1 s.e. (pooled over
the 4 sets), φ HPD90 ≥ 0.87 on every ensemble set (validation, 25-epoch window), and ConfSolv medium discrimination ≥
control − 0.02; mol3d checked for forgetting (`evaluate.py generate` / `score` on the scaffold-test molecule set). If no
scheme qualifies, the remedy is a shorter full fine-tune (EPOCHS ~100); the user kept all three schemes for later
comparisons (PENDING 8b, 2026-10-20). Per-set φ mode count and width are logged (`val_<set>_phi_effective_components`, `_phi_width_deg`).

## 4. Phases

| phase | content | state / tests |
|---|---|---|
| 1 | `--split scaffold` + leak check | done; `TestDatasetUtilities.test_scaffold_split_*`, `test_split_leak_check` |
| 2 | `ConformerGroupSampler` + DDP + D4 quota | done 2026-10-16: frequencies ≈ weights (4 000 draws), deterministic per epoch, ranks disjoint, 2 of 4 per batch |
| 3 | conditioning vector, `inference.py --medium/--source`, warm start with `conditioning.*` missing | done 2026-10-16: zero-init identity, null condition, strict otherwise |
| 4 | per-data-set / per-medium metrics, COV / MAT / TV / shift, generation on mol3d | done 2026-10-16: perfect samples give COV 1, MAT 0, TV 0; end-to-end toy fine-tune |
| 5 | dev-g smoke on mol3d + all external files from the day-1 checkpoint, then the ideas/10 §4 checks | smoke: RUN_LOG 2026-10-16 |

## 5. Prerequisites outside the training code
- Split files recomputed from the current strings (2026-10-14, job 22841483).
- `ic/external/*` re-preprocessed in format 3, string order (2026-10-14, jobs 22842043 / 44).
- The final pretraining run on the scaffold split (D1): running since 2026-10-14; day-1 states saved.

## 6. Running it
`EXTERNAL=1` in `train.sh` adds the external files (ConfSolv, GEOM-drugs, GEOM-QM9; Hessian QM9 left out since 2026-11-05,
PENDING 15b) to the mol3d files of `MODE`; the recipe's flags (`RECIPE`, train.sh) apply
as in pretraining, randomized SMILES included (PENDING 11c, `test_finetune_with_randomized_smiles`). `--condition`, `--init_from`,
the learning rate and the warm-up come through `EXTRA_ARGS`; train.py warns when ensemble data train without `--condition`, and
prints loss settings that differ from the `--init_from` checkpoint's (a binned checkpoint needs the same `RECIPE`, else the warm
start stops on the head fields). Measured (smoke 22885313, von Mises): an epoch is 408 334 ensemble molecules + as many mol3d rows
(1 595 steps of 512), 204 s (train 129, validate 18, generation 41, ensembles 16).

**From hidra1.0** (user 2026-11-04: 100 epochs first, a longer run later if needed; §3.7 remedy, decision 8a). Same recipe as the
base model, so the binned heads, `--phi_smoothing_deg 1.0`, ring oversampling 4 and snapshots every 10 epochs carry over. Four
ConfSolv solvents are held out (user 2026-11-05, round 28 creator C1): one per solvent family, each with a close trained
neighbour (dmf / dma, isopropanol / ethanol, chloroform / dichlormethan, cyclohexan / isooctane), so the run also gives the
unseen-solvent baseline (null) for the descriptor stage:
```bash
cd internal_coords_encoder_decoder
RUN_NAME=finetune_hidra1_<date> MODE=smiles RECIPE=sota_candidate EXTERNAL=1 EPOCHS=100 MAX_HOURS=23.5 \
EXTRA_ARGS="--condition --holdout_media dmf,isopropanol,chloroform,cyclohexan --init_from results/hidra1_0/best_model.pt --lr 1e-4 --warmup_steps 500" \
  ../scripts/submit.sh --approved -t 12:00:00 train.sh
```
A dev-g smoke of the same command with `EPOCHS=1 MAX_HOURS=0.45` (`-p dev-g -t 00:30:00`) comes first: epoch time with the binned
heads and memory (RUN_LOG). Judging the result: `evaluate.py ensembles` on the snapshots and on hidra1.0 (paired `compare`), and
`evaluate.py generate` / `score` / `starts` on T10k and T-macro with `--source mol3d_b3lyp` for forgetting (D-085: the carried-forward
state is chosen on the test split, not per-epoch metrics; with generation readout off, `best_model.pt` is the lowest unweighted
validation loss over the four sets). The 2026-10-16 / 17 commands (from the pretraining chain, partial schemes) are in
`../lumi/RUN_LOG.md` (2026-10-16, 2026-10-17); a job that stops on `MAX_HOURS` is continued by the same command (`RUN_NAME` with
a `last_checkpoint.pt`; chains: `../lumi/README.md` "Multi-day runs"). Order of the stages (mol3d first) and the joint alternative:
EXPERIMENTS.md study C.
