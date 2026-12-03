# Design notes

> Labels such as "E25", "study X", "round 24" or "PENDING 4a", and links to `ideas/`, `analysis/`, `EXPERIMENTS.md` or
> `benchmark_dft/`, refer to the project's research log and analysis tools, which are not part of this repository.

This document explains the decisions behind the code: how atoms are ordered so that
the Z-matrix follows the string, how the Z-matrix references are chosen, how the 3D
data is aligned with the string exactly, the model, the training recipe, the sizing
for the target hardware and the distributional output heads (§9).

## 1. Why the previous pipeline had to be replaced

The former `generate_internal_coords.py` aligned HDF5 atoms with the SMILES order by
a distance-based heuristic (element-wise grouping, "most constrained" greedy assignment,
Hungarian fallback). Its "100 % verified" round trip only checked Cartesian ↔ Z-matrix
consistency, not whether the assignment was right. The resulting `ic/*.h5` files
contained bond lengths up to 25 Å (e.g. molecule 0 of `mol3d_mil1`: the carbonyl carbon
of `O=C(O)/C=C/...` at r = 5.5 Å from the oxygen it is bonded to). Models trained on
those files could not do better than MAE r ≈ 0.22 Å / φ ≈ 63°. Those files must be
regenerated with the new `preprocess.py`.

## 2. Atom order and hydrogens

The generation sequence of a molecule is

```
[heavy atoms in placement order] + [hydrogens, grouped by parent heavy atom, parents in sequence order]
```

The heavy-atom placement order (`preprocess.py --atom_order`, stored as the file attribute `atom_order`
and in `ModelConfig.atom_order`, so inference builds the same order) is one of (`molecule_graph.heavy_atom_order`,
2026-10-07):

* `string` (default, the only order before 2026-10-07): the order of the atom tokens in the string.
* `dfs`, longest chain first: start at one end of the longest chain (a graph-diameter end: the atom farthest
  from the first atom of the string), place the whole chain to the farthest atom, then the branches of each
  chain atom in chain order, longest branch first, each branch again chain first. In rings the "chain" is the
  longest shortest path, so a ring is entered along one side and closed by a branch.
* `bfs`: breadth-first from the same first atom.

Ties are broken by string position, so the order depends only on the string (SMILES and SELFIES of one molecule
may differ in ties). Every heavy atom after the first has an earlier bonded heavy atom, so graph-based Z-matrix
references always exist (§3). `build_atom_sequence(..., hydrogen_counts=...)` takes hydrogen counts in string
order whatever the placement; `molecule_graph.string_ranks` gives the placement permutation.

* `parse_molecule` (molecule_graph.py) builds an RDKit molecule with
  `SmilesParserParams.removeHs = False`, so RDKit atom `k` is the k-th atom token of the
  string, and records `atom_token_positions[k]` (index into `tokenize(string)`). For
  SELFIES the string is decoded with `selfies.decoder(..., attribute=True)`, which maps
  each atom of the decoded SMILES back to the SELFIES symbol that created it (index
  symbols after `[Branch]`/`[Ring]` are not atoms).
* Explicit bracket hydrogens such as `[H]/N=C(...)` are moved to the hydrogen block (their
  parent is their heavy neighbour); heavy atoms never count them.
* Hydrogen counts come from the string at inference (`GetTotalNumHs`) and from the 3D
  data during preprocessing. Since 2026-10-07 they must agree on every heavy atom: molecules
  that differ are dropped (`preprocess.HYDROGEN_MISMATCH`), because the string would describe
  another molecule than the geometry. The mol3d strings were repaired so that this almost never
  happens (§10).
* Hydrogens of one parent are interchangeable in the graph. To give the model a
  deterministic target, `order_hydrogens` sorts them by their dihedral in the parent's
  frame (then angle, then distance): the three methyl hydrogens get dihedrals in
  ascending order, so hydrogen rank 1/2/3 corresponds to a distinct dihedral slot. The
  decoder receives the rank as an embedding.

Heavy atoms only ever reference heavy atoms, so `--exclude_hydrogens` simply truncates
every sequence to its heavy-atom prefix.

## 3. Z-matrix references

Chosen from the bond graph alone (`select_zmatrix_references`), so preprocessing and
inference agree exactly. All references precede the atom in the sequence.

| | Rule | Why |
|---|---|---|
| `ref1` (bond length) | latest earlier bonded neighbour | In SMILES every atom after the first is bonded to an earlier atom (chain parent or ring closure), so `r` is always a real bond length (0.9–2.4 Å in the data). |
| `ref2` (angle vertex) | earlier bonded neighbour of `ref1`; prefer heavy over H, non-sp over sp, then latest | Heavy preference gives all hydrogens of one parent a common frame; sp-avoidance keeps the dihedral defined (C≡N, allenes). |
| `ref3` (dihedral) | earlier bonded neighbour of `ref2` with the same preference; if `ref2` is sp, a neighbour of `ref1` instead | A proper dihedral along a bonded chain when possible. |
| fallback | latest earlier atom not already used | Only for degenerate graphs (e.g. the 2nd H of water); flagged in `reference_is_bonded`. |

Atom 0 has no coordinates, atom 1 only `r`, atom 2 `r, θ`. `coordinate_validity_mask`
additionally masks `φ` where atom-`ref1`-`ref2` or `ref1`-`ref2`-`ref3` is within 2° of
collinear (0.4 % of entries) because the dihedral plane is undefined there; those entries
are excluded from the loss and the metrics.

## 4. Exact alignment of the 3D data (atom_mapping.py)

1. `connectivity_from_xyz`: RDKit `DetermineConnectivity` (covalent radii) gives a bond
   graph for the HDF5 atoms (element symbols + coordinates in SDF order).
2. `match_heavy_atoms`: the string's heavy-atom graph (elements + bonds; bond orders,
   charges, radicals and aromaticity stripped) is matched as a substructure of the
   perceived heavy-atom graph (`GetSubstructMatches`, `uniquify=False`). Extra perceived
   bonds from close contacts are tolerated, missing ones are not (0 failures on 2 000
   sampled molecules).
3. Graph automorphisms (the two oxygens of a carboxylate, the arms around a chiral
   centre, symmetric substituents) give several candidate assignments. Candidates are
   scored by (a) whether every heavy atom carries the number of hydrogens implied by the
   string and (b) whether `AssignStereochemistryFrom3D` on the candidate coordinates
   reproduces the string's stereo tags (compared as canonical isomeric SMILES, with tags
   the string leaves unspecified ignored). The first candidate satisfying both wins.
4. Hydrogens are attached to their nearest heavy atom and ordered as in §2.
5. `internal_to_cartesian(cartesian_to_internal(x))` must reproduce all pairwise
   distances to 1e-3 Å (observed 1e-12); the check is a proper-rotation superposition,
   so mirror images fail it.

Data quality observed on the 2 000-molecule sample: 100 % mapped, 1 stereo
inconsistency (SMILES tags vs coordinates), 3.5 % hydrogen-count mismatches.

## 5. Dataset file layout

Ragged layout (`preprocess.py` docstring has the full field list): per-molecule arrays
`smiles, selfies, n_atoms, n_heavy, n_tokens, atom_offsets, source_index, *flags` and
per-atom arrays `atomic_numbers, token_positions, parent, references (n,3),
internal_coords (n,3), coord_mask (n,3), cartesian (n,3)` concatenated over molecules.
About 36 bytes per atom → ~4.1 GB in RAM for all 3.9 M molecules (113 M atoms), which
`RaggedInternalCoords.load` holds as NumPy arrays; `__getitem__` is a slice.
Format 3 (2026-10-07) adds the attribute `atom_order` (files without it are string order) and drops
hydrogen-count mismatches; file names carry the order unless it is `string`
(`mol3d_mil1_smiles_dfs_internal_coords.h5`). Files of different orders cannot be mixed.

Converted external datasets (`../external_data/`) carry a per-row `metadata/` group:
`molecule_key`, `group_label`, `conformer_id`, `geometry_medium`, `relative_energy_kcal`,
`weights (n, n_media)`, `split`, plus attrs such as `media`. `preprocess.copy_row_metadata` copies it into
the output's `metadata/`, restricted to the molecules that mapped and in output row order (`source_index`).
The dataset and training code don't read it yet (fine-tuning design, `DESIGN_finetuning.md`, stage 8). mol3d
files have no `metadata/`, so their outputs are unchanged.

## 6. Model

`InternalCoordsTransformer` (model.py): pre-LayerNorm encoder-decoder built from
`nn.TransformerEncoderLayer/DecoderLayer(norm_first=True, activation="gelu")` so that
PyTorch's fused scaled-dot-product attention is used.

Decoder input for step *i* (`AtomStepEmbedding`), all summed in `d_model`:

| Signal | Source at training / inference |
|---|---|
| encoder state at the atom's token (`token_positions`) | string |
| element embedding, hydrogen-rank embedding, atom position embedding | string |
| previous atom's `[r, θ, sin φ, cos φ]` + validity flags (`coordinate_features`), learned start vector at *i* = 0 | teacher forcing / own output |
| for `ref1..3`: embedding of the sequence offset *i* − ref (clipped at 64) and of the reference's element | string |
| `decoder_inputs = 2`: hydrogen count of atom *i* (for a hydrogen: of its parent) | string |
| `decoder_inputs = 2`: record of the atom placed at step *i* − 1, added to its coordinates: element, hydrogen count and rank, offsets of its own references | string |

With `decoder_inputs = 2` (2026-10-07, `train.py` default; configs without the field load as 1) step *i* holds the
identity of the atom to place and the complete record of the last placed atom (type, hydrogens, frame, coordinates),
so causal attention over steps 0..*i* sees every earlier atom with its coordinates. The sequence stays one step
per atom: atom 0 has no coordinates, so the shift costs nothing.

Causal self-attention over steps, cross-attention to the full token memory. Default
(regression) head: `r = r_min + (r_max − r_min)·σ`, `θ = 180·σ`, `φ = atan2` of an
L2-normalised (sin, cos) pair — continuous across ±180°. Distributional heads: §9. `generate` re-runs the decoder per step with
the generated prefix (no KV cache) and zeroes positionally undefined entries.

Loss (losses.py): `Σ_k w_k · masked_mean(residual_k²) / scale_k²` with residuals in Å
(scale 0.1), radians (scale 0.15) and sin/cos units (scale 0.5); the scales put the
terms on a common footing so no coordinate starves the others of gradient. Metrics:
MAE in Å / deg / circular deg, separately for heavy atoms and hydrogens, plus Kabsch
RMSD of autoregressively generated geometries.

Why regression is the bottleneck: dihedrals are multimodal (gauche/anti rotamers),
and any single-valued head trained with a mean-seeking loss predicts the conditional
mean. On the full data (LUMI job 22488727, 30 epochs) the teacher-forced φ MAE reached
5.5° while the autoregressive φ MAE stayed at ~30° and the RMSD at ~1.3 Å from epoch 5 on.
§9 describes the distributional heads that replace the point prediction.

## 7. Training recipe

AdamW (β = 0.9/0.95, weight decay 0.05 on matrices only), linear warmup (2 000 steps)
then cosine decay to 5 % of the peak, gradient clipping at 1.0, bf16 autocast,
`torch.compile` optional, `DistributedDataParallel` via `torchrun` or `srun`. Split: `--split scaffold` (the
sidecar `mol3d_data/mol3d_mil<k>_split.h5` and the external `metadata/split`, recomputed 2026-10-14; mol3d train /
val / test 3 130 201 / 396 260 / 370 690 = 80.3 / 10.2 / 9.5 %; `train.sh` default since 2026-10-20); the older
`source` split (deterministic 90/5/5 by molecule) is train.py's default for old checkpoints. No early stopping by
default (`--early_stop_patience 0`, 2026-10-09): the cosine horizon `--epochs` sets the length. Non-finite losses
abort the run instead of silently poisoning the weights.

**Exposure bias (2026-10-13, `--prefix_noise_*`, `--init_from`).** Teacher forcing feeds the exact DFT prefix, and
the model learns to read it at a precision it never has in generation. Measured on the 1 000 test molecules
(teacher-forced point estimate, symmetric heavy-atom RMSD, noise on the decoder inputs only): r1009 vM raw clean
0.301 Å; r 5 mÅ + θ 1° + φ 2° (below its own generation error, r 6.6 mÅ, θ 1.25°) 0.639 Å; r and θ noise alone
0.569 Å; φ 15° alone 0.786 Å; generation (point) 0.807 Å. attn24h_plain: 0.243 → 0.641 Å (κ_max 3000, no EMA:
equally sensitive). About two thirds of the teacher-forced to generated gap is this sensitivity, mostly in r and θ,
which is why validation loss keeps falling while generation stays flat (§8). `--prefix_noise_*` trains on perturbed
inputs (`model.perturb_prefix`: defined entries only, φ wrapped, θ clamped); `--init_from` fine-tunes an existing
run with a fresh schedule. First test: round 6 (RUN_LOG 2026-10-13), three arms from r1009_smiles_vonmises raw.

## 8. Sizing for the hardware (LUMI)

**LUMI-G node:** 4 × AMD MI250X = 8 GCDs, each a separate 64 GB GPU to PyTorch; 64-core
EPYC "Trento" of which 56 cores are usable; 480 GB usable RAM; Slingshot-11 (one NIC per
MI250X). `standard-g` ≤ 48 h (full nodes), `small-g` ≤ 72 h, `dev-g` ≤ 3 h.
**LUMI-C node:** 2 × 64-core EPYC, 224 GB usable.

| Config | d_model / heads / enc+dec / FFN | Params | Memory per GCD, batch 64 (estimate) | Notes |
|---|---|---|---|---|
| base (default) | 512 / 8 / 6+6 / 2048 | 45.5 M | ≈ 4–6 GB (bf16) | 8 GCDs × 64 = effective batch 512; ≈ 6.8 k steps/epoch for 3.5 M training molecules; 0.06 s/step. |
| large | 768 / 12 / 8+8 / 3072 | 134.7 M | not measured | 0.10 s/step (1.6× base, job 22770972); `--lr 2e-4`. 25 epochs (`size_large_e25` at lr 2e-4 against `size_base_e25` at 3e-4, no prefix noise) not better than base: raw point / best-of-8 0.853 / 0.504 vs 0.841 / 0.478 Å (source split, RUN_LOG 2026-10-14, D-073); a clean pair is in `EXPERIMENTS.md`. |
| toy (laptop) | 128 / 8 / 3+3 / 256 | 1.2 M | < 1 GB | Sanity checks on the 2 k sample (the toy command keeps the default 8 heads). |

Other sizes need no code: `train.sh` passes `EXTRA_ARGS` after its size flags and the last value wins, e.g.
`RUN_NAME=large_smiles EXTRA_ARGS="--d_model 768 --n_heads 12 --n_encoder_layers 8 --n_decoder_layers 8
--d_feedforward 3072 --lr 2e-4 --rtheta_head gaussian --phi_head von_mises" sbatch train.sh`. Set `RUN_NAME` (the
default is `base_*`) and compare against base at equal epochs with `evaluate.py compare` on the same molecules.
Evidence against expecting much from size (an early experiment): over 150 epochs the base model's
teacher-forced fit keeps improving (vM val loss −3.32 → −3.86, TF φ MAE 8.3° → 5.4°) while generation does not
(gen RMSD 1.10 → 1.12 Å, AR φ MAE 33°), and train loss falls below val loss for the regression and binned heads.

One node is enough for these model sizes; data-parallel scaling beyond 8 GCDs would only add
RCCL traffic over Slingshot. Measure seconds/step in a `dev-g` smoke test before sizing the
number of epochs per 48 h job (the scripts resume from `last_checkpoint.pt`).

Memory: every rank loads the ragged dataset into RAM (≈ 36 bytes per atom ≈ 4 GB for
113 M atoms, plus tokenised strings ≈ 2 GB), so ≈ 50 GB for 8 ranks plus copy-on-write growth
in the loader workers — comfortably inside 480 GB. Use 5 workers per rank (7 cores per task).

MI250X supports bf16 matrix instructions, so `--bf16` (default) applies unchanged; there is
no TF32 mode on this hardware. `torch.compile` works on ROCm through Triton but the first
compilation is slow; leave it off until a smoke test shows a worthwhile speed-up. Attention
sequences are short (≤ 192 tokens, ≤ 128 atoms), so the attention kernel choice is minor.

Sequence lengths: `max_tokens 192` and `max_atoms 128` cover the whole dataset except
a handful of molecules (max 122 atoms in mil1, 53 elsewhere).
Inference memory (job 22770972, MI250X, `evaluate.py generate`, 1 000 test molecules × 32 samples, ≤ 78 atoms;
peak allocated / reserved GiB over checkpoint loading and generation; weights stay fp32, bf16 is autocast):

| model | weights (fp32) | 32 rows fp32 | 32 rows bf16 | 256 rows fp32 | 256 rows bf16 | time, 256 rows bf16 |
|---|---|---|---|---|---|---|
| base 45.5 M | 174 MB | 0.31 / 0.35 | 0.37 / 0.39 | 0.73 / 1.50 | 0.66 / 1.02 | 137 s |
| large 134.7 M | 514 MB | 0.67 / 0.84 | 0.89 / 0.95 | 1.30 / 2.50 | 1.32 / 1.92 | 199 s |

Both fit a 2 GB GPU at `--batch_size 32` (rows = molecules × samples) and a 4 GB GPU at the evaluate.py default
256; add the runtime context (~0.3–0.5 GB) to these numbers. `generate` keeps no KV cache (it re-runs the decoder
over all placed atoms per step), so memory grows with rows × atoms². Checkpoints are loaded on the CPU and only the
chosen weight set moves to the GPU: a checkpoint holds raw + EMA weights + Adam state (≈ 4× the weights: 728 MB
base, 2.16 GB large). Checkpoints saved on ROCm load on CUDA or CPU; CPU inference is also practical at these sizes.

Preprocessing on one 128-core LUMI-C node (127 workers, ≈ 250 molecules/s/core) takes on
the order of minutes per file for the RDKit work. Input rows are read as contiguous column
slices: per-row h5py reads (~0.7 ms each for variable-length data) would otherwise make the
single reading process ~20× slower than the workers. Memory stays below ~10 GB per file.

## 9. Distributional output heads

Pitfalls at the end of this section. The regression head learns the conditional mean, which for a
multimodal φ lies between real modes. The distributional heads predict a density per coordinate,
are trained by negative log-likelihood, and can be sampled.

**Switches** (`ModelConfig`, CLI flags in README): `rtheta_head ∈ {regression, gaussian}` ×
`phi_head ∈ {regression, von_mises, binned}`. Both `regression` → `RegressionHead`, the original
module (`head.projection`), so old checkpoints and default runs are unchanged (verified:
identical `training_log.jsonl` on a toy run). Otherwise `DistributionalHead`: shared
Linear + GELU, then one output Linear per active part; only active parts exist (DDP rejects
parameters without gradients). Head and loss math run in float32 under bf16 autocast.

| part | outputs per component | parameterisation |
|---|---|---|
| Gaussian r (Å) / θ (rad), K = 1 default | logit, mean_raw, σ_raw | mean = lo + (hi − lo)·sigmoid (r: [r_min, r_max], θ: [0, π]); σ = σ_min + softplus (floors 0.002 Å, 0.2°) |
| von Mises φ, K = 6 | logit, u, v, κ_raw | direction (u, v), μ = atan2(u, v); κ = exp(log κ_min + (log κ_max − log κ_min)·sigmoid(κ_raw)), κ ∈ [0.1, 3000] |
| binned φ, 72 × 5° | logit_j, offset_raw_j | φ = c_j + (w/2)·tanh(offset_raw_j), c_j = −π + (j + ½)w |

**Losses** (`losses.zmatrix_loss`; targets at masked positions are replaced before any math
because NaN·0 = NaN):
- Gaussian: β-NLL (Seitzer et al., 2022), NLL·stop_grad(σ)^{2β} with β = 0.5. Plain NLL lets
  badly fitted, large-σ regions receive vanishing gradient. r and θ are single Gaussians (the K > 1
  mixtures were removed on 2026-10-13: never trained, and β-NLL has no mixture form).
- von Mises: NLL with the stable density `κ(cos(φ − μ) − 1) − log(2π·i0e(κ))` (I₀ itself
  overflows float32 near κ ≈ 90). cos(φ − μ) = (v cos φ + u sin φ)/√(u² + v² + 1e-8), so the
  loss never calls atan2, whose gradient is undefined at u = v = 0. Mixture by logsumexp.
- binned: cross-entropy against circularly smoothed targets q_j ∝ exp(κ_s(cos(c_j − φ) − 1)),
  κ_s = 1/σ_s², σ_s = 2.5° (must be ≥ w/2; 5° until 2026-10-03, which left the head underconfident:
  HPD50/90 0.78 / 0.99 on the full data), plus `offset_loss_weight`·((offset_j* − (φ − c_j*))/w)²
  at the true bin j* only.
- The `scale_*` constants apply to regression terms only. Regression terms (scaled MSE) and
  likelihood terms (nats) have different units, so mixed configurations are allowed but their
  weights are not comparable.

**Initialisation** (`reset_parameters`, called after the generic init, which zeroes every bias).
This follows Bishop's MDN recipe (as in Netlab's `mdninit`): output biases make every input
predict the unconditional target distribution at step 0, and output weights start at std 1e-3
so that this holds for every input. `train.py` collects the pooled targets of 20 000 training
molecules (`TargetMarginals`; `--init_marginal_molecules`, not stored in checkpoints):

| part | from data | without data (pooled mol3d constants) |
|---|---|---|
| Gaussian | mean, std of the targets | r 1.26 ± 0.20 Å, θ 114.7 ± 7.9° |
| von Mises | means at −π + k·2π/K (K = 6: 180, ±120, ±60, 0°, the peaks of the pooled φ distribution: 180° 33 %, 0° 12 %, ±60° 16 % each); weights = share of targets nearest each mean; κ = 4 (width ≈ 29°) | same means, uniform weights |
| binned | logits = log of the φ histogram (+1 smoothing), the class-prior init of Lin et al. (2017) | uniform |

This deviates from the brief (§4.1–4.2 there: σ 0.05 Å / 5°, means ±30, ±90, ±150°) after a
literature check. The data-based σ is 4× wider for r, which avoids huge initial NLL for
outliers. Evenly spread, broad components also guard against dead components, i.e. components
whose weight → 0 and then never receive gradient (Kreutz et al., 2024; Makansi et al., 2019).

**Decoding** (`InternalCoordsTransformer.generate(batch, decoding, temperature, generator,
sample_bond_geometry)`). The head's `point_estimate` / `sample` act on the step-i slice only,
never on (B, N) grids.

| | point | sample (temperature T) |
|---|---|---|
| Gaussian | mean | point estimate unless `sample_bond_geometry`; then x ~ N(μ, Tσ²), clamped to the support |
| von Mises | mode of the mixture density on a 720-point (0.5°) grid; not the heaviest component, whose mean can sit in a density hole | component ~ Cat(w^{1/T}), φ ~ vM(μ, κ/T) (Best–Fisher rejection, own `torch.Generator`) |
| binned | c_j + offset_j at the argmax bin | j ~ Cat(softmax(logits/T)), φ = c_j + offset_j |

Known limitation of the binned point estimate: a mode that sits on a bin edge is reported at the
argmax bin's conditional mean. In the ±60° toy test (60° is a bin edge) this gives ≈ 58°; the
von Mises mode is exact. Sampling is unaffected in distribution.

The sampling temperature T has no physical unit: the learned widths measure model uncertainty, not bond stiffness
(round 13: at T = 1 they match ~30 K for heavy-atom bonds and 2-3 K for X-H bonds, rank correlation with the classical
300 K widths of the Hessian QM9 Hessians -0.06 to 0.37), and one T scales both the widths and the mixture weights. A
physical temperature is a separate post-processing step (§12).

**Metrics** (`losses.distribution_metrics`; sums and counts, so batches and ranks combine
exactly):
- `nll_*`: plain NLL in nats per Å / per rad; uniform φ = log 2π = 1.84.
- `hpd50_*` / `hpd90_*`: fraction of targets inside the 50 % / 90 % highest-density region.
  Gaussian K = 1 has a closed form erf(|z|/√2); the other heads use grids, and bins count ties
  with half their mass. Calibrated ≈ 0.50 / 0.90; lower means overconfident.
- `phi_effective_components`: exp(entropy of the weights); ≈ 1 means collapsed.
  `phi_effective_bins` is the binned analogue.
- `phi_width_deg`: median 1/√κ of the most probable component, from a log-spaced histogram.
- Generation: `gen_best_of_{N}_rmsd` and `gen_sampled_mean_rmsd` over `sample_eval_molecules` ×
  `sample_eval_n` sampled decodings (fixed seed per evaluation, so epochs are comparable). For
  multimodal φ a single point decoding can choose a valid but different conformer, so best-of-N is
  the primary generation metric. Regression heads skip it (their samples equal the point estimate).

Pitfalls (from the 2026-10-03 implementation brief; each caused real bugs elsewhere):
1. Head bias init overwritten by the generic `_init_weights` → `reset_parameters()` runs after `apply`.
2. `atan2` has a NaN gradient at (0, 0) → no `atan2` in the loss.
3. NaN targets under masks → `torch.where` before computing.
4. bf16 under autocast → head and loss math in float32 (`head_fp32` also runs the output projection in float32).
5. Unused sub-heads trigger DDP "unused parameters" → build only the active parts.
6. Units: degrees on disk, radians inside; NLL is per Å or per radian, so compare NLL of the same quantity only.
7. Wrong-mode spikes with large κ (target opposite a sharp component: NLL ≈ 2κ) → κ cap, κ ≈ 4 at init, gradient
   clipping; if spikes persist, an optional κ_max warm-up (log-linear 100 → 3000 over the LR warm-up).
8. Grid mode on full (B, N) tensors in `generate` blows up memory → slice step i first.
9. The mode is not necessarily the heaviest component.
10. Old checkpoints: the regression head keeps its `head.projection` parameter names.

## 10. String integrity and the mol3d string repair (2026-10-07)

Audit of every string of mol3d and the four external sets (`results/audit_v2/string_audit_v2.py`, jobs
22592723 and 22593159): every SMILES tokenizes back to itself and passes RDKit sanitization; every atom maps to
its own token with the right element, charge, isotope, bracket hydrogen count and aromaticity, in SMILES and
SELFIES; both SELFIES columns decode to the SMILES molecule; no string has several fragments.

Two artefacts of the source data were found in mol3d (not in the external sets): Molecule3D's SDF files carry no
formal charges, so RDKit (dataset/scripts/data_mine.ipynb) filled "missing" valence with hydrogens that are not
in the geometry (3.6 % of rows, e.g. sulfonium `[S+]` → `[SH]`) and wrote closed-shell molecules as radicals
(~12 % of molecules, e.g. `CS(=O)O` → `C[S]([O])O`, CO → `[C]=O`). The original PubChemQC calculations were
neutral, so `../external_data/repair_hydrogens.py` rewrote these strings without guessing charges: the string's
heavy-atom graph with exactly the 3D hydrogens, then a closed-shell neutral structure if one exists (charges only
in bonded +/− pairs, `S(=O)` rather than `[S+][O-]`), otherwise the original bond orders with radicals; stereo
from the coordinates. 353 398 rows got a closed-shell structure, 36 202 corrected hydrogens with a radical kept
(odd electron count), 718 (0.018 %) could not be repaired and are dropped by preprocessing. Originals are kept in
`smiles_original` etc. and a backup in `/scratch/[insert your project id]/hidra_backup/mol3d_20261007/`.

Code fixes from the audit: the SMILES tokenizer accepts only `Cl`/`Br` as two-letter tokens outside brackets
(`Sn`, `Sb`, `Pb` split S/P + aromatic n/b wrongly); the SELFIES constraints (`molecule_graph.SELFIES_CONSTRAINTS`)
are applied whenever molecule_graph is imported, so decoding uses the constraints the strings were encoded with;
`parse_molecule` rejects multi-fragment strings (selfies' attribution skips `.`). Vocabularies covering every
string after the repair: `smiles_vocab_v2.json` (243 tokens) and `selfies_vocab_v2.json` (361), both appending to
the v1 files (ids kept).

## 11. Graph attention bias (2026-10-06, `--graph_bias`)

`model.GraphAttentionBias` adds a learned w[layer, head, hop class] to the self-attention logits of the encoder
(token pairs, from `token_hops`) and the decoder (atom pairs, `atom_hops`); classes: not an atom, other fragment,
self, 1 .. `graph_max_hop` bonds, farther. The hop matrices come from `graph_distances.py` (exact capped
shortest-path distances, BFS; a batched adjacency-power construction gave identical matrices and was removed on
2026-10-12). Weights start at zero (the model starts identical to one without the bias); the lookup is a one-hot
GEMM because the gather's backward used atomic adds that took half of a training step on MI250X. Cost +8.7 % per
step; no flash kernel accepts an arbitrary bias (AOTriton's memory-efficient kernel does, with correct gradients),
and attention is ~9 % of a step. The dataset computes the matrices per item from the string for now; precomputing
them would be an optimisation.

**Bias types (2026-10-07, `--graph_bias_type hops|adjacency`).** `hops` (default, above) learns one value per
shortest-path class. `adjacency` learns one weight per adjacency power: bias_ij = sum_k w[layer, head, k] (A^k)_ij,
k = 1 .. `--graph_adjacency_powers` (default 3), with A = (hops == 1) the bond adjacency of the token grid (encoder,
SMILES or SELFIES atom tokens; non-atom tokens have zero rows) or of the decoder atom list (heavy atoms and every
hydrogen). The powers count walks, so they are not distance classes: (A^2)_ii is the degree, (A^3)_ij is nonzero for
bonded pairs and marks 3-rings; this is the representation the comparison tests against `hops`. Both types read the
same `token_hops` / `atom_hops` batch keys (computed in the loader workers), the powers are two batched matmuls on the
GPU per batch, in float32 with autocast off (walk counts above 256 are not exact in bfloat16). Unlike hop classes,
powers carry information about paths through later atoms of the decoder sequence; that is graph structure known from
the string at inference, not target leakage. The bias tables are not weight-decayed (one scalar per layer, head and
class or power, like an embedding).

**Outcome (2026-10-12): off by default (user decision, `../lumi/PENDING_DECISIONS.md` 4d).** At equal epochs (r1009,
regression head, 150 epochs, one seed) both types improve teacher-forced validation consistently: val loss 2–4 %,
r and θ MAE 4–8 % (SMILES regression / +adjacency / +hops: 0.2639 / 0.2571 / 0.2534; SELFIES 0.2594 / 0.2538 /
0.2550), φ MAE unchanged. Generated geometries do not improve reliably: paired point-RMSD difference bias − none on
the same 1 000 test molecules (`evaluate.py compare`, jobs 22755320/21) is −0.011 … −0.029 ± 0.014 Å for SMILES and
−0.034 … +0.019 ± 0.014 Å for SELFIES depending on the type and the weight set (EMA / raw). attn24h (von Mises) gave
no gain either, but its biased runs early-stopped at epochs 54 / 60 (best epochs 46 / 52) against 170 for the plain run. The trained
tables are far from zero (attn24h_hops encoder layer 1, mean over heads: self −4.75, 1 bond −0.90, 2 −0.10,
3 −2.24, 5 −5.10, farther −5.90), so the models use the connectivity; the measured generation error comes from
autoregressive compounding (teacher-forced RMSD 0.25–0.36 Å vs 0.77–0.94 Å generated). Shortest-path counts
(the remaining untested variant) differ from these features only inside rings, which the encoder already reads
(`results/input_study/report.md`). Revisit with a variant that shows a paired generation gain beyond ~2 s.e.

## 12. Thermal noise at a temperature in kelvin (2026-10-16, `thermal.py`, `inference.py --temperature_k`)

**Question.** The training geometries are energy minima (B3LYP, one structure per molecule for ~96 %) and carry no
temperature, so a model cannot be trained on T. What can be added is the thermal motion around a decoded structure:
bond flexibility at T, without vibrations as such and without changing conformers.

**Physics.** Classical statistical mechanics: the distribution of geometries is exp(-V/kT); the atomic masses only enter
the momenta and drop out, so mass is not a stiffness proxy (Hessian QM9 classical 300 K spreads: 0.028 Å for heavy-atom
bonds, 0.030 Å for X-H bonds, despite the 12-fold mass ratio). Masses matter only for quantum zero-point motion, where
0 K would not be the minimum; the classical limit was chosen (T = 0 returns the input). Harmonic: around a structure,
Var(q) = kT (H^+)_qq.

**Stiffness from tabulated constants, not computed per molecule.** Benchmark (round 13, 200 Hessian QM9 vacuum test
molecules, 10 038 Z-matrix entries, classical 300 K spreads vs the DFT Hessians, method Hessians at the DFT geometry;
ratio method / DFT, median):

| source | r heavy / H | θ heavy / H | φ heavy / H |
|---|---|---|---|
| MMFF94 constants, diagonal | 1.02 / 1.06 | 1.31 / 1.16 | — |
| UFF constants, diagonal | 0.93 / 1.09 | 0.94 / 1.00 | — |
| OpenFF Sage 2.3.0, Gauss-Newton Hessian of its bonded terms | 1.14 / 1.07 | 1.22 / 1.05 | 1.52 / 1.54 |
| MMFF94 / UFF full Hessians (non-minimum geometry: 9-19 negative modes per molecule) | 5.4 / 10.1 | 1.7 / 1.5 | 1.7 / 1.75 |

A Z-matrix dihedral is not one force-field term (rings, rotors and angle bending move together), so the coupled Hessian is
needed; Sage ranks the dihedral spreads best (rank correlation 0.71-0.76). Its torsions are too soft by ~1.5 because Sage
fits them together with 1-4 non-bonded terms, which need partial charges that are not computed here. GFN2-xTB, MACE-OFF,
AIMNet2 and ANI-2x install in a trial venv (with torch pinned to its full local version) but compute a Hessian per
molecule; tabulated constants were preferred.

**Construction.** Typing: Sage SMIRKS matched with RDKit on the molecule from the string (charges, radicals kept;
MDL aromaticity, Sage's model: RDKit's default calls oxazole-like rings aromatic, which left 15 of 200 molecules with
untyped bonds), last match wins; UFF for bonds and angles without a Sage match (e.g. boron). Hessian: H = sum over
terms of k grad(q) grad(q)^T at the decoded geometry (Gauss-Newton: positive semi-definite and independent of how far
the model's bond lengths and angles are from Sage's reference values; torsion curvature at the actual dihedral, clipped
at 0), times one multiplier per term kind (`thermal.CALIBRATION`). Covariance: kT H^+ with rigid-body motions removed,
modes softer than 0.05 kcal/mol/Å² left without noise, mapped to the Z-matrix by its exact Jacobian; dihedral standard
deviations capped at 30° (a harmonic well is no description of a torsion beyond that; conformer changes are the
model's job). Noise is drawn on (r, θ, φ) and rebuilt with `internal_to_cartesian`, so rotations stay rotations and the
hydrogens of a methyl move together through the covariance.

**Calibration** (`thermal_calibration.py --fit`, a script of the research repository, not included here): the multipliers minimise the per-class mean squared log ratio force field / DFT (six classes r, θ, φ × heavy, H, equal weight) over 1 000 train-split molecules;
reported on 500 test-split molecules:

multipliers bond 1.22, angle 1.33, proper torsion 4.28 (the missing 1-4 stiffness), improper 0.88.

| class (test, n) | before: median ratio [10-90 %] · in 0.8-1.25 · rank corr | calibrated |
|---|---|---|
| r heavy (3 919) | 1.13 [1.03, 1.27] · 0.89 · 0.51 | 1.02 [0.93, 1.14] · 0.96 · 0.50 |
| r H (4 854) | 1.07 [1.03, 1.10] · 1.00 · 0.34 | 0.97 [0.93, 0.99] · 1.00 · 0.33 |
| θ heavy (3 418) | 1.21 [0.98, 1.40] · 0.58 · 0.76 | 1.02 [0.83, 1.20] · 0.88 · 0.74 |
| θ H (4 854) | 1.05 [0.87, 1.44] · 0.79 · 0.11 | 0.90 [0.73, 1.20] · 0.74 · −0.05 |
| φ heavy (2 794) | 1.53 [1.16, 2.78] · 0.17 · 0.72 | 1.07 [0.72, 1.65] · 0.59 · 0.63 |
| φ H (4 789) | 1.54 [1.10, 2.21] · 0.26 · 0.73 | 0.96 [0.72, 1.37] · 0.69 · 0.56 |

Centring only the class medians (first fit) drove the improper multiplier to the search bound (20) and lowered the
dihedral rank correlation to 0.48 / 0.53; tying improper to proper was worse on φ heavy (0.53 in band). Bonds and
angles are within a few per cent of DFT; individual dihedrals are good to about ±40 % (10-90 %).

**Limits.** Harmonic and classical; small molecules only in the calibration (QM9: at most 9 heavy atoms of C, N, O, F),
so the transfer to drug-sized molecules is assumed, not measured; Sage covers H C N O F P S Cl Br I, other elements
fall back to UFF for bonds and angles and have no torsion terms.
