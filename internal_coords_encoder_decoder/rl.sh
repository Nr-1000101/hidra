#!/usr/bin/env bash
# Reinforcement fine-tune of a trained decoder on its own samples (rl.py): one GPU plus CPU cores for the scoring
# (about 28 were used for the released model). Needs tblite (pip install tblite==0.7.0).
#
# Usage, from any folder, in this order:
#   python rl.py calibrate --data_files ic/mol3d_mil{1,2,3,4}_smiles_internal_coords.h5 --n 10000 --workers 16 \
#       --output results/ground_state_rl/limits.json         # a few minutes, no GPU
#   RUN_NAME=ground_state_rl bash rl.sh        # the same command again continues from last_checkpoint.pt
# Recipe of hidragen_ground_state_rl (enriched pool, GFN2 energy at the MMFF minimum):
#   EXTRA_ARGS="--pool_files ic/external/rl_pool_train_smiles_internal_coords.h5 --pool_mode enriched \
#       --energy gfn2_mmff --reward_tau_kcal 1.0 --advantage_std_floor 0.1 --steps 130000"
# Smoke test: RUN_NAME=rl_smoke EXTRA_ARGS="--max_steps 60 --eval_every 30 --save_every 60 --eval_molecules 64" bash rl.sh
#
# Settings (environment variables):
#   INIT        initial model                 (default results/ground_state_base/best_model.pt)
#   LIMITS      calibrate output              (default results/<run>/limits.json)
#   MAX_HOURS   time budget of this start     (default 23.5; rl.py needs one, or --max_steps)
#   WORKERS     scoring processes             (default: CPU cores - 2)
#   MOL3D_DIR   preprocessed mol3d files      (default ic)
#   RUN_NAME, EXTRA_ARGS, PYTHON
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python}"
RUN_NAME="${RUN_NAME:-rl_$(date +%Y%m%d_%H%M%S)_$$}"
INIT="${INIT:-results/ground_state_base/best_model.pt}"
MAX_HOURS="${MAX_HOURS:-23.5}"
CORES="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
WORKERS="${WORKERS:-$(( CORES > 3 ? CORES - 2 : 1 ))}"   # two cores for the main process (rollouts, anchor batches)
EXTRA_ARGS="${EXTRA_ARGS:-}"
MOL3D_DIR="${MOL3D_DIR:-ic}"
OUT="results/${RUN_NAME}"
LIMITS="${LIMITS:-${OUT}/limits.json}"
DATA_FILES=()
for k in 1 2 3 4; do DATA_FILES+=("${MOL3D_DIR}/mol3d_mil${k}_smiles_internal_coords.h5"); done

mkdir -p "${OUT}"
RESUME_ARG=(); if [[ -f "${OUT}/last_checkpoint.pt" ]]; then RESUME_ARG=(--resume); echo "Resuming ${OUT}"; fi
echo "run=${RUN_NAME} init=${INIT} workers=${WORKERS} started $(date)"
# shellcheck disable=SC2086  # EXTRA_ARGS is a word list on purpose
"${PYTHON}" -u rl.py train --checkpoint "${INIT}" --data_files "${DATA_FILES[@]}" --limits "${LIMITS}" \
    --output_dir "${OUT}" --workers "${WORKERS}" ${RESUME_ARG[@]+"${RESUME_ARG[@]}"} --max_hours "${MAX_HOURS}" ${EXTRA_ARGS}
echo "Finished $(date)"
