# LUMI guide

Everything needed to run HIDRA on LUMI (AMD MI250X GPUs, ROCm). No code changes are
needed between NVIDIA and AMD: ROCm builds of PyTorch keep `torch.cuda.*`, device `"cuda"`
and backend `"nccl"` (= RCCL).

## At a glance

| | LUMI-G (training) | LUMI-C (preprocessing) |
|---|---|---|
| per node | 4 × MI250X = **8 GCDs**, each one 64 GB GPU to PyTorch | 2 × 64-core EPYC |
| CPU / RAM usable | **56 cores**, **480 GB** | 128 cores, 224 GB |
| partitions | `standard-g` (full nodes, ≤ 48 h) · `small-g` (≤ 72 h) · `dev-g` (≤ 3 h) | `standard` (full node, ≤ 48 h) · `small` · `debug` (≤ 30 min) |
| billing | `standard-g`: 4 GPU-h per node-hour · `small-g`/`dev-g`: 0.5 GPU-h per GCD-hour | `standard`: 128 core-h per node-hour |

**Access.** Log in with your LUMI account. On your own computer, `~/.ssh/config`:

```
Host lumi
    HostName [insert your login host]
    User [insert your username]
    IdentityFile [insert path to your SSH private key]
```

then `ssh lumi`, and `rsync -av <files> lumi:/scratch/[insert your project id]/…` for transfers.
Check the budget with `lumi-allocations` and disk with `lumi-quota`.

## Files here

| file | role |
|---|---|
| `env.sh` | **edit once**: project id, container image, venv path; loads the container bindings; defines `hidra_container` |
| `entry.sh` | runs inside the container: activates the venv, sets `ROCR_VISIBLE_DEVICES=$SLURM_LOCALID` per task |
| `setup.sh` | one-time: builds the venv (incl. tblite for the RL fine-tune), checks the ROCm torch and the imports |

Job scripts live with the code they run: `internal_coords_encoder_decoder/{preprocess,train}.sh`.

## One-time setup

1. **Configure.** `lumi/env.sh` and the `#SBATCH --account` lines of
   `internal_coords_encoder_decoder/preprocess.sh`, `train.sh` and `external_data/prepare.sh` and `rl.sh`
   name the project: replace `[insert your project id]` with yours. `HIDRA_SIF` is pinned to a dated image (the one `…-latest.sif` resolved to on
   2026-10-03); after changing it, rebuild the venv. `HIDRA_VENV` lives under `/project/<id>/`, not `$HOME`.
2. **Copy.** Repository to `/project/<id>/hidra`. `mol3d_data/*.h5` into `hidra/mol3d_data/`
   (or keep it on `/scratch/<id>/` and symlink). `ic/` and `results/` are large: symlink them
   to `/scratch/<id>/`.
3. **Build the environment** on a login node: `bash lumi/setup.sh`. Creates a venv on top of the
   LUMI AI Factory PyTorch container with `--system-site-packages`, installs only rdkit, selfies
   and h5py, pins the container's torch and numpy so pip cannot replace them, asserts the HIP
   build, runs the decoder test suite on CPU.
4. **Check a GPU** (a few minutes of `dev-g`):
   ```bash
   source lumi/env.sh
   srun -A $HIDRA_PROJECT -p dev-g -N 1 --gpus-per-node=1 -t 00:10:00 \
       singularity exec $HIDRA_SIF bash $HIDRA_LUMI_DIR/entry.sh \
       python -c "import torch; print(torch.cuda.is_available(), torch.version.hip, torch.cuda.get_device_name(0))"
   ```

## Internal-coordinates decoder

Run from `internal_coords_encoder_decoder/`.

| step | command | notes |
|---|---|---|
| preprocess | `mkdir -p ic && sbatch preprocess.sh` | LUMI-C, 127 workers; `MODE=selfies sbatch preprocess.sh` for SELFIES |
| smoke test | `mkdir -p results && EXTRA_ARGS="--max_molecules 200000 --epochs 1" sbatch -p dev-g -t 01:00:00 train.sh` | expect 8 ranks, RCCL init lines, s/step, memory |
| train | `sbatch train.sh` | `standard-g`, 1 node, 8 GCDs, batch 64/GCD = 512, ≤ 48 h |
| resume | `RUN_NAME=<run> sbatch train.sh` with the first job's `EPOCHS`, `MODE`, `ATOM_ORDER`, `RECIPE`, `EXTRA_ARGS` (`SPLIT=source` for a run started before 2026-10-20 without `--split scaffold`; `RECIPE=none` for a run started before 2026-10-23, when train.sh began adding the default recipe: R0 prefix noise + `--randomize_smiles 0.5` for SMILES without graph bias or `EXTERNAL=1`) | an existing `results/<run>/last_checkpoint.pt` is always continued (`RESUME=` overrides the path); epoch count, LR schedule and `best_generation.pt` continue; train.py refuses any changed model/loss/train/data field except `--max_hours --num_workers --log_every --compile --ema_decay --snapshot_every --output_dir` (`training.RESUME_FREE_FIELDS`); to train longer, a new run with `--init_from` |
| fine-tune | `RUN_NAME=<run> EXTERNAL=1 EPOCHS=400 MAX_HOURS=23.5 EXTRA_ARGS="--split scaffold --condition --init_from <pretraining checkpoint> --lr 1e-4 --warmup_steps 500 ... [--trainable decoder\|lora\|heads]" ../scripts/submit.sh --approved -t 24:00:00 train.sh` | conformer ensembles + mol3d; recipes, partial fine-tuning and how the runs are judged: `internal_coords_encoder_decoder/DESIGN_finetuning.md` §3.7, §6 |
| monitor | `squeue --me` · `tail -f results/train_<jobid>.out` · `results/<run>/training_log.jsonl` | one JSON line per epoch |

`EXTRA_ARGS` is appended last, and argparse keeps the last value, so `--epochs` there overrides
the script's default. Command-line `sbatch -p/-t` override the `#SBATCH` lines.

### Multi-day runs (a chain of 24 h jobs)

`EPOCHS` is the length of the whole run (the cosine LR schedule spans all jobs; ~8 min per base epoch with
generation metrics, ~175 epochs per 24 h). Each job stops cleanly before `MAX_HOURS`, writes `last_checkpoint.pt`
every epoch (atomically), and the next job continues it. Submit all links at once with the same environment:

```bash
export RUN_NAME=<run> EPOCHS=<total> MAX_HOURS=23.5 MODE=smiles ATOM_ORDER=<order> EXTRA_ARGS="<flags>"
dep=()
for link in 1 2 3; do
    jid=$(../scripts/submit.sh --approved --parsable -t 24:00:00 "${dep[@]}" train.sh | tail -n 1)
    [[ "${jid}" =~ ^[0-9]+$ ]] || { echo "link ${link} not submitted: ${jid}"; break; }
    echo "link ${link}: ${jid}"; dep=(--dependency=afterany:${jid})
done
```

The guard matters: a refused submission (e.g. `AssocMaxSubmitJobLimit`: dev-g accepts one job per project)
would otherwise chain the next link to an empty dependency.

`afterany`, not `afterok`: a link that ends by node failure or time limit is continued from its last epoch. A link
that starts after the run reached `EPOCHS` loads the data and exits (~2 min); a configuration error fails every
link within minutes. Extend the chain later with the same command (`--dependency=afterany:<last job>`). Each job
that stops for `MAX_HOURS` also keeps its end state as `results/<run>/checkpoint_epoch<N>.pt` (~0.5 GB for base): to
branch, e.g. fine-tuning from the state after day 1, start a new run with `--init_from` on that file
(`last_checkpoint.pt` keeps changing).

## Feature encoder

Single-GPU CLI with flat imports: run it from inside `feature_encoder/`. No job script yet; one GCD
on `small-g` is enough:

```bash
cd feature_encoder && source ../lumi/env.sh
srun -A $HIDRA_PROJECT -p small-g -N 1 -n 1 --gpus-per-node=1 --cpus-per-task=7 --mem=60G -t 12:00:00 \
    singularity exec $HIDRA_SIF bash $HIDRA_LUMI_DIR/entry.sh \
    python -u transformer.py --mol_files ../mol3d_data/mol3d_mil1.h5 --feat_files ../mol3d_data/mol3d_feat_mil1.h5 \
    --device cuda        # further options: python transformer.py -h
```

## What the scripts configure, and why

| setting | where | why |
|---|---|---|
| `--gpus-per-node=8`, one task per GCD, `ROCR_VISIBLE_DEVICES=$SLURM_LOCALID` | `train.sh`, `entry.sh` | LUMI's recommended binding (`--gpus-per-task` isolates tasks in cgroups and hurts GPU-to-GPU traffic); each task sees `cuda:0` |
| `RANK`/`WORLD_SIZE`/`LOCAL_RANK` from `SLURM_PROCID`/`SLURM_STEP_NUM_TASKS`/`SLURM_LOCALID` | `training.distributed_init` | `srun` does not set torchrun's variables |
| `MASTER_ADDR` = first node, `MASTER_PORT` from job id | `train.sh` | rendezvous; job-dependent port avoids collisions |
| `--cpu-bind=mask_cpu:fe…` (7 cores per task) | `train.sh` | pairs each task with the CCD closest to its GCD (GCD and NUMA numbering differ) |
| `NCCL_SOCKET_IFNAME=hsn0..3`, `NCCL_NET_GDR_LEVEL=PHB` | `train.sh` | RCCL over Slingshot (matters across nodes; harmless on one) |
| `CXI_FORK_SAFE=1`, `CXI_FORK_SAFE_HP=1`, `FI_CXI_DISABLE_CQ_HUGETLB=1` | `train.sh` | DataLoader workers fork after the network library initialises |
| MIOpen / Triton / Inductor caches in `/tmp` | `train.sh` | Lustre file locking breaks these caches |
| `HDF5_USE_FILE_LOCKING=FALSE` | `env.sh` | HDF5 locking on Lustre can fail on open |
| `OMP_NUM_THREADS=1` | job scripts | CPU work runs in loader / pool workers |

## Troubleshooting

| symptom | likely cause | fix |
|---|---|---|
| `torch.cuda.is_available()` is False in a job | pip replaced torch with a PyPI (CUDA) wheel, or no GPU requested | check `torch.version.hip`; rebuild venv with `lumi/setup.sh`; request `--gpus-per-node` |
| ranks 1–7 fail with invalid device | old launch code, or `HIDRA_ONE_GPU_PER_TASK=0` with srun per GCD | current `training.distributed_init` + `entry.sh` handle it |
| 8 identical runs writing the same checkpoint | launched with srun but `SLURM_STEP_NUM_TASKS` ≤ 1 | launch through `train.sh` (srun inside the job) |
| `RuntimeError: MASTER_ADDR must be exported` | multi-task run without the job script's rendezvous exports | use `train.sh`, or export both variables |
| hang at start-up across nodes | RCCL on the wrong interface | keep `NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3` |
| `unable to lock file` from h5py | HDF5 file locking on Lustre | `HDF5_USE_FILE_LOCKING=FALSE` (set in `env.sh`) |
| `ImportError` for `tokenizers` symbols | Hugging Face `tokenizers` in the container shadowing our module | run scripts from their own directory (they put it first on `sys.path`); don't import `transformers` alongside |
| job rejected: too many CPUs | requested 64 cores on LUMI-G | max 56 per node (7 per task) |

## Sources

- AI software environment (LAIF containers): https://docs.lumi-supercomputer.eu/laif/software/ai-environment/
- LUMI-G job examples, CPU binding: https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/lumig-job/
- LUMI-G hardware: https://docs.lumi-supercomputer.eu/hardware/lumig/
- Billing: https://docs.lumi-supercomputer.eu/runjobs/lumi_env/billing/
- Slurm on LUMI (partitions, GPU binding): https://lumi-supercomputer.github.io/LUMI-training-materials/2day-20250602/201-Slurm/
- Python packages on LUMI: https://docs.lumi-supercomputer.eu/software/installing/python/
- PyTorch in the LUMI Software Library: https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/p/PyTorch/
- Distributed learning walk-through: https://lumi-supercomputer.github.io/LUMI-training-materials/2day-20240502/Demo2/
- RCCL environment variables: https://klust.github.io/LUMI-tips-and-tricks/06_ROCm/06_01_RCCL/
- CXI fork-safety example (TalTech): https://docs.hpc.taltech.ee/lumi/examples.html
