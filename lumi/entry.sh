#!/bin/bash
# Runs inside the container: activate the venv, give each srun task its own GPU, exec the command.
#
# LUMI's recommended GPU binding: allocate with --gpus-per-node (not --gpus-per-task), run one task
# per GCD and set ROCR_VISIBLE_DEVICES=$SLURM_LOCALID. Each task then sees exactly one GPU as cuda:0;
# training.distributed_init handles that. HIDRA_ONE_GPU_PER_TASK=0 keeps all GPUs visible
# (e.g. torchrun inside a single task).
set -e
if [[ -n "${HIDRA_VENV:-}" && -f "${HIDRA_VENV}/bin/activate" ]]; then
    source "${HIDRA_VENV}/bin/activate"
fi
if [[ "${HIDRA_ONE_GPU_PER_TASK:-1}" == "1" && "${SLURM_STEP_NUM_TASKS:-1}" -gt 1 && -n "${SLURM_LOCALID:-}" ]]; then
    export ROCR_VISIBLE_DEVICES="${SLURM_LOCALID}"
fi
exec "$@"
