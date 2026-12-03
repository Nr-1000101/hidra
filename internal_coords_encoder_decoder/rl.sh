#!/bin/bash
#SBATCH --job-name=hidra_rl
#SBATCH --account=[insert your project id]      # <-- your LUMI project (same as HIDRA_PROJECT in lumi/env.sh)
#SBATCH --partition=small-g              # one GCD; dev-g (<= 3 h) for the smoke run
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1                # rl.py is single-process: one GCD for rollouts and gradients
#SBATCH --cpus-per-task=28               # scoring pool (checks + GFN2 single points); billed as 4 GCDs = 2 GPU-h per hour
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=results/rl_%j.out
#SBATCH --error=results/rl_%j.err

# Reinforcement fine-tune of a trained decoder on its own samples (rl.py). Needs tblite (GFN2-xTB) in the venv:
# lumi/setup.sh installs it.
# Run from internal_coords_encoder_decoder/, in this order (one run directory):
#   calibrate (login node, a few minutes, no GPU):  ../scripts/py.sh internal_coords_encoder_decoder rl.py calibrate \
#       --data_files <the 4 files> --n 10000 --workers 16 --output results/rl_hidra1/limits.json
#   RUN_NAME=rl_hidra1 sbatch rl.sh       the RL loop; a run directory with last_checkpoint.pt is continued
# hidra2.0 (enriched pool, GFN2 energy at the MMFF minimum): EXTRA_ARGS="--pool_files ic/external/rl_pool_train_smiles_internal_coords.h5
#   --pool_mode enriched --energy gfn2_mmff --reward_tau_kcal 1.0 --advantage_std_floor 0.1 --steps 130000"
# Smoke:  RUN_NAME=rl_smoke EXTRA_ARGS="--max_steps 60 --eval_every 30 --save_every 60 --eval_molecules 64" sbatch -p dev-g -t 01:00:00 rl.sh
# Long runs: chains of 24 h jobs (MAX_HOURS=23.5 default): the same command again (e.g. --dependency=afterany:<job>) continues
# the run from last_checkpoint.pt; best_model.pt (held-out objective) and last_checkpoint.pt are kept.
# Billing (small-g / dev-g): 0.5 GPU-h per GCD-hour, a share of cores / memory counting as GCDs: 28 cores = 4 GCDs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ../lumi/env.sh   # container, venv (with tblite), project

RUN_NAME="${RUN_NAME:-rl_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID}}"
INIT="${INIT:-results/hidra1_0/best_model.pt}"
MAX_HOURS="${MAX_HOURS:-23.5}"
WORKERS="${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-8} - 2 ))}"   # two cores for the main process (rollouts, anchor batches)
EXTRA_ARGS="${EXTRA_ARGS:-}"
MOL3D_DIR="${MOL3D_DIR:-ic}"   # folder of the preprocessed mol3d files
DATA_FILES=(${MOL3D_DIR}/mol3d_mil1_smiles_internal_coords.h5 ${MOL3D_DIR}/mol3d_mil2_smiles_internal_coords.h5
            ${MOL3D_DIR}/mol3d_mil3_smiles_internal_coords.h5 ${MOL3D_DIR}/mol3d_mil4_smiles_internal_coords.h5)
OUT="results/${RUN_NAME}"
LIMITS="${LIMITS:-${OUT}/limits.json}"
mkdir -p "${OUT}"
echo "Job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}: run=${RUN_NAME} init=${INIT} workers=${WORKERS} started $(date)"

run() { srun --ntasks=1 singularity exec "${HIDRA_SIF}" bash "${HIDRA_LUMI_DIR}/entry.sh" python -u rl.py "$@"; }
common=(--checkpoint "${INIT}" --data_files "${DATA_FILES[@]}" --limits "${LIMITS}" --output_dir "${OUT}" --workers "${WORKERS}")
resume=(); if [[ -f "${OUT}/last_checkpoint.pt" ]]; then resume=(--resume); echo "Resuming ${OUT}"; fi
run train "${common[@]}" "${resume[@]}" --max_hours "${MAX_HOURS}" ${EXTRA_ARGS}
echo "Finished $(date)"
