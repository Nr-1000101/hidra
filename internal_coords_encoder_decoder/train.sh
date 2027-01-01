#!/usr/bin/env bash
# Train the internal-coordinate encoder-decoder on one machine: torchrun on several GPUs, a single process otherwise.
#
# Usage, from any folder:
#   RECIPE=sota_candidate RUN_NAME=ground_state_base bash train.sh      # recipe of hidragen_ground_state_base
#   N_GPUS=1 BATCH_SIZE=32 bash train.sh
#   RUN_NAME=<run> bash train.sh               # continues results/<run>/last_checkpoint.pt if it exists
#   MAX_HOURS=23.5 RUN_NAME=<run> bash train.sh          # stops cleanly before the time limit; run again to continue
#   EXTERNAL=1 EXTRA_ARGS="--condition --init_from <checkpoint> --lr 1e-4 --warmup_steps 500" bash train.sh
#                                              # fine-tuning on conformer ensembles (DESIGN_finetuning.md)
# A resume needs the EPOCHS, ATOM_ORDER, MODE, RECIPE and EXTRA_ARGS of the first start: train.py refuses others.
#
# Settings (environment variables):
#   N_GPUS        GPUs to use                  (default: all visible; 0 = CPU, then add EXTRA_ARGS="--no_bf16")
#   BATCH_SIZE    per GPU                      (default 64; the released models used 64 x 8 GPUs = 512)
#   NUM_WORKERS   loader workers per GPU       (default 5)
#   EPOCHS        length of the cosine schedule (default 350)
#   MODE          smiles | selfies             (default smiles)
#   ATOM_ORDER    string | dfs | bfs           (default string; as preprocessed)
#   SPLIT         scaffold | source            (default scaffold)
#   RECIPE        default | sota_candidate | none (see below)
#   MAX_HOURS     time budget                  (default 0: none)
#   RESUME        checkpoint to continue from  (default: the run's last_checkpoint.pt)
#   MOL3D_DIR     preprocessed mol3d files     (default ic)
#   EXTERNAL, EXTERNAL_SETS   add ic/external/<set>_*.h5 (default sets: confsolv geom_drugs geom_qm9)
#   VOCAB_FILE, EXTRA_ARGS    vocabulary; further train.py flags (the last value of a flag wins)
#   MASTER_PORT   port of the multi-GPU launch (default 29500; change it for a second run on the same machine)
#   PYTHON        Python interpreter           (default python)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python}"
MODE="${MODE:-smiles}"
ATOM_ORDER="${ATOM_ORDER:-string}"
RUN_NAME="${RUN_NAME:-base_${MODE}_$(date +%Y%m%d_%H%M%S)_$$}"   # process id: two starts in one second stay apart
SPLIT="${SPLIT:-scaffold}"
MOL3D_DIR="${MOL3D_DIR:-ic}"
EPOCHS="${EPOCHS:-350}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-5}"
MAX_HOURS="${MAX_HOURS:-0}"
RESUME="${RESUME:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
VOCAB_FILE="${VOCAB_FILE:-../mol3d_data/${MODE}_vocab_v2.json}"
N_GPUS="${N_GPUS:-$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count())')}"
LR=3e-4
WARMUP_STEPS=2000
D_MODEL=512; N_HEADS=8; N_ENC=6; N_DEC=6; D_FF=2048     # "base"; other sizes via EXTRA_ARGS (DESIGN.md §8)

SUFFIX="${MODE}"; if [[ "${ATOM_ORDER}" != "string" ]]; then SUFFIX="${MODE}_${ATOM_ORDER}"; fi
DATA_FILES=()
for k in 1 2 3 4; do DATA_FILES+=("${MOL3D_DIR}/mol3d_mil${k}_${SUFFIX}_internal_coords.h5"); done
if [[ "${EXTERNAL:-0}" == "1" ]]; then
    for set_name in ${EXTERNAL_SETS:-confsolv geom_drugs geom_qm9}; do
        DATA_FILES+=("ic/external/${set_name}_${SUFFIX}_internal_coords.h5")
    done
fi

# RECIPE=default: prefix noise on the decoder inputs, plus randomized SMILES (p 0.5) in SMILES mode; the latter not with
#   --graph_bias, which needs the stored string.
# RECIPE=sota_candidate: default plus binned r / theta / phi heads and ring oversampling; no generation metrics per epoch
#   (best_model.pt is then the lowest validation loss) and a snapshot every 10 epochs.
# RECIPE=none: no recipe flags. EXTRA_ARGS come last and override the recipe.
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

OUT="results/${RUN_NAME}"
mkdir -p "${OUT}"
# an existing run is continued, never restarted over its checkpoints
if [[ -z "${RESUME}" && -f "${OUT}/last_checkpoint.pt" ]]; then RESUME="${OUT}/last_checkpoint.pt"; fi
RESUME_ARG=()
if [[ -n "${RESUME}" ]]; then RESUME_ARG=(--resume_from "${RESUME}"); echo "Resuming from ${RESUME}"; fi

LAUNCHER=("${PYTHON}" -u)
if (( N_GPUS > 1 )); then LAUNCHER=("${PYTHON}" -m torch.distributed.run --nproc_per_node "${N_GPUS}"
              --master_addr 127.0.0.1 --master_port "${MASTER_PORT:-29500}"); fi
export OMP_NUM_THREADS=1   # CPU work happens in the loader workers

echo "run=${RUN_NAME} gpus=${N_GPUS} mode=${MODE} atom order=${ATOM_ORDER} split=${SPLIT} recipe=${RECIPE} (${RECIPE_ARGS}) started $(date)"
# shellcheck disable=SC2086  # RECIPE_ARGS and EXTRA_ARGS are word lists on purpose
"${LAUNCHER[@]}" train.py \
    --data_files "${DATA_FILES[@]}" --vocab_file "${VOCAB_FILE}" --mode "${MODE}" \
    --output_dir "${OUT}" --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" --warmup_steps "${WARMUP_STEPS}" \
    --d_model "${D_MODEL}" --n_heads "${N_HEADS}" --n_encoder_layers "${N_ENC}" --n_decoder_layers "${N_DEC}" \
    --d_feedforward "${D_FF}" --num_workers "${NUM_WORKERS}" --log_every 200 --max_hours "${MAX_HOURS}" --split "${SPLIT}" \
    ${RECIPE_ARGS} ${EXTRA_ARGS} ${RESUME_ARG[@]+"${RESUME_ARG[@]}"}
echo "Finished $(date)"
