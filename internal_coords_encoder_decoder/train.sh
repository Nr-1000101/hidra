#!/bin/bash
#SBATCH --job-name=hidra_ic_train
#SBATCH --account=[insert your project id]      # <-- your LUMI project (same as HIDRA_PROJECT in lumi/env.sh)
#SBATCH --partition=standard-g           # full nodes, <= 48 h; use dev-g (<= 3 h) for smoke tests
#SBATCH --nodes=1                        # a 45M-parameter model (base) does not need more than one node
#SBATCH --ntasks-per-node=8              # one task per GCD (4 x MI250X = 8 GCDs, 64 GB each)
#SBATCH --gpus-per-node=8                # LUMI: allocate per node, bind per task (see ../lumi/entry.sh)
#SBATCH --cpus-per-task=7                # 56 usable cores / 8 tasks
#SBATCH --mem=480G                       # all usable memory; each task holds the dataset in RAM
#SBATCH --time=48:00:00
#SBATCH --output=results/train_%j.out
#SBATCH --error=results/train_%j.err

# Train the internal-coordinate encoder-decoder on one LUMI-G node (8 GCDs) with srun. Guide: ../lumi/README.md
# Run from internal_coords_encoder_decoder/:  mkdir -p results && sbatch train.sh
# Resume: RUN_NAME=<run> sbatch train.sh with the same EPOCHS, ATOM_ORDER, MODE, RECIPE and EXTRA_ARGS as the first job: a run
#   directory with a last_checkpoint.pt is always continued (RESUME=<checkpoint> overrides), and train.py refuses
#   a resume whose configuration differs. Multi-day runs: a chain of 24 h jobs, ../lumi/README.md "Multi-day runs".
# Time-limited job that stops cleanly and can be continued:  MAX_HOURS=23.5 sbatch -t 24:00:00 train.sh
# Fine-tuning on conformer ensembles (DESIGN_finetuning.md): EXTERNAL=1 adds ic/external/*_<mode>_internal_coords.h5,
#   e.g. EXTERNAL=1 EXTRA_ARGS="--condition --init_from <pretraining checkpoint> --lr 1e-4 --warmup_steps 500 ..."
# Billing (standard-g): 4 GPU-hours per node-hour, i.e. 192 GPU-hours for a full 48 h job.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ../lumi/env.sh

# --- configuration ---
MODE="${MODE:-smiles}"
ATOM_ORDER="${ATOM_ORDER:-string}"   # string | dfs | bfs: which preprocessed files (preprocess.sh ATOM_ORDER=...)
RUN_NAME="${RUN_NAME:-base_${MODE}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID}}"   # job id: jobs started in the same second never share a directory
SPLIT="${SPLIT:-scaffold}"   # scaffold split files (since 2026-10-20); SPLIT=source resumes a run started without --split scaffold
SUFFIX="${MODE}"; if [[ "${ATOM_ORDER}" != "string" ]]; then SUFFIX="${MODE}_${ATOM_ORDER}"; fi
MOL3D_DIR="${MOL3D_DIR:-ic}"   # folder of the preprocessed mol3d files
DATA_FILES=(${MOL3D_DIR}/mol3d_mil1_${SUFFIX}_internal_coords.h5 ${MOL3D_DIR}/mol3d_mil2_${SUFFIX}_internal_coords.h5
            ${MOL3D_DIR}/mol3d_mil3_${SUFFIX}_internal_coords.h5 ${MOL3D_DIR}/mol3d_mil4_${SUFFIX}_internal_coords.h5)
if [[ "${EXTERNAL:-0}" == "1" ]]; then   # Hessian QM9 left out (CC BY-NC-ND; PENDING 15b, user 2026-11-05)
    # EXTERNAL_SETS="geom_drugs geom_qm9": vacuum conformer ensembles only (ConfSolv has solvent weights only)
    for set_name in ${EXTERNAL_SETS:-confsolv geom_drugs geom_qm9}; do
        DATA_FILES+=(ic/external/${set_name}_${SUFFIX}_internal_coords.h5)
    done
fi
# Vocabularies v2 cover every string of mol3d + external files after the 2026-10-07 string repair (v1, the feature
# encoder's, lacks '#', '/', '\' and the repaired bracket atoms). Resuming an older run:
# pass its VOCAB_FILE and EXTRA_ARGS="--decoder_inputs 1" (train.py defaults to the new decoder inputs).
if [[ "${MODE}" == "smiles" ]]; then DEFAULT_VOCAB="../mol3d_data/smiles_vocab_v2.json"; else DEFAULT_VOCAB="../mol3d_data/selfies_vocab_v2.json"; fi
VOCAB_FILE="${VOCAB_FILE:-${DEFAULT_VOCAB}}"
EPOCHS="${EPOCHS:-350}"   # LR schedule horizon: cosine decay ends here; 350 = the full-run length of the studies (E19, user 2026-10-25)
BATCH_SIZE=64             # per GCD -> effective 512 on 8 GCDs
LR=3e-4
WARMUP_STEPS=2000
NUM_WORKERS=5             # 7 cores per task: 1 training process + 5 loader workers + slack
D_MODEL=512; N_HEADS=8; N_ENC=6; N_DEC=6; D_FF=2048     # "base", 45.5M params; other sizes via EXTRA_ARGS (DESIGN.md §8)
EXTRA_ARGS="${EXTRA_ARGS:-}"                             # e.g. "--exclude_hydrogens" or "--compile" (test first)
# Default training recipe (EXPERIMENTS.md E19, 3-seed selection 2026-10-23): R0 prefix noise, plus randomized-SMILES
# augmentation p 0.5 for SMILES runs, fine-tuning (EXTERNAL=1) included since 2026-10-25 (user, PENDING 11c; tested on
# ensemble data in round 21); not with --graph_bias, which needs the stored string.
# Placed before EXTRA_ARGS, so a flag there overrides it. RECIPE=none: no recipe flags (runs started before 2026-10-23
# resume with RECIPE=none and their own EXTRA_ARGS, or train.py refuses the changed configuration).
# RECIPE=sota_candidate (round 24, opt-in; study X in EXPERIMENTS.md decides whether it becomes the SOTA run): the default
# recipe plus the binned r / theta / phi head (E19: point -0.027 A over 3 seeds), ring oversampling (E26: large rings, +0.7 %
# step time), no per-epoch generation readout (rank 0 only, ~10 % of node time; best_model.pt at the lowest validation loss
# instead of the noise-selected best_generation.pt) and a snapshot every 10 epochs (read at the lowest validation loss).
RECIPE="${RECIPE:-default}"
RECIPE_ARGS=""
if [[ "${RECIPE}" == "default" || "${RECIPE}" == "sota_candidate" ]]; then
    RECIPE_ARGS="--prefix_noise_r 0.008 --prefix_noise_theta_deg 1.5 --prefix_noise_phi_deg 3"
    if [[ "${MODE}" == "smiles" && " ${EXTRA_ARGS} " != *" --graph_bias "* ]]; then
        RECIPE_ARGS+=" --randomize_smiles 0.5"
    fi
    if [[ "${RECIPE}" == "sota_candidate" ]]; then
        RECIPE_ARGS+=" --rtheta_head binned --phi_head binned --n_phi_bins 720 --phi_smoothing_deg 1.0 --ring_oversample 4"
        RECIPE_ARGS+=" --generate_eval_molecules 0 --sample_eval_molecules 0 --snapshot_every 10"
    fi
elif [[ "${RECIPE}" != "none" ]]; then
    echo "RECIPE must be default, sota_candidate or none, got ${RECIPE}" >&2; exit 2
fi
RESUME="${RESUME:-}"
MAX_HOURS="${MAX_HOURS:-0}"                             # stop before an epoch would overrun (set ~0.5 h below -t)

# --- distributed rendezvous (training.distributed_init reads SLURM_PROCID / SLURM_LOCALID) ---
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"

# --- RCCL / Slingshot (needed across nodes, harmless on one) and fork safety for DataLoader workers ---
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_NET_GDR_LEVEL=PHB
export CXI_FORK_SAFE=1 CXI_FORK_SAFE_HP=1 FI_CXI_DISABLE_CQ_HUGETLB=1

# --- caches on node-local /tmp (Lustre file locking breaks them; HDF5 locking is disabled in lumi/env.sh) ---
export MIOPEN_USER_DB_PATH="/tmp/${USER}-miopen-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
export TRITON_CACHE_DIR="/tmp/${USER}-triton-${SLURM_JOB_ID}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/${USER}-inductor-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=1   # CPU work happens in the loader workers

# --- CPU binding: task i -> 7 cores of the CCD closest to GCD i (LUMI-G topology) ---
CPU_BIND="mask_cpu:fe000000000000,fe00000000000000,fe0000,fe000000,fe,fe00,fe00000000,fe0000000000"

mkdir -p "results/${RUN_NAME}"
echo "Job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}: run=${RUN_NAME} mode=${MODE} atom order=${ATOM_ORDER} split=${SPLIT} recipe=${RECIPE} (${RECIPE_ARGS}) started $(date)"
srun --ntasks=1 --nodes=1 singularity exec "${HIDRA_SIF}" rocm-smi --showproductname --showmeminfo vram || true

# an existing run is continued, never restarted over its checkpoints (every job of a chain runs this same script)
if [[ -z "${RESUME}" && -f "results/${RUN_NAME}/last_checkpoint.pt" ]]; then RESUME="results/${RUN_NAME}/last_checkpoint.pt"; fi
RESUME_ARG=()
if [[ -n "${RESUME}" ]]; then RESUME_ARG=(--resume_from "${RESUME}"); echo "Resuming from ${RESUME}"; fi

srun --cpu-bind="${CPU_BIND}" singularity exec "${HIDRA_SIF}" bash "${HIDRA_LUMI_DIR}/entry.sh" \
    python -u train.py \
    --data_files "${DATA_FILES[@]}" --vocab_file "${VOCAB_FILE}" --mode "${MODE}" \
    --output_dir "results/${RUN_NAME}" --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" --warmup_steps "${WARMUP_STEPS}" \
    --d_model "${D_MODEL}" --n_heads "${N_HEADS}" --n_encoder_layers "${N_ENC}" --n_decoder_layers "${N_DEC}" \
    --d_feedforward "${D_FF}" --num_workers "${NUM_WORKERS}" --log_every 200 --max_hours "${MAX_HOURS}" --split "${SPLIT}" \
    ${RECIPE_ARGS} ${EXTRA_ARGS} "${RESUME_ARG[@]}"

echo "Finished $(date)"
