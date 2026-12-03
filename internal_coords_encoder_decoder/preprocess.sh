#!/bin/bash
#SBATCH --job-name=hidra_ic_preprocess
#SBATCH --account=[insert your project id]      # <-- your LUMI project (same as HIDRA_PROJECT in lumi/env.sh)
#SBATCH --partition=standard             # LUMI-C CPU node (2 x 64 cores); preprocessing needs no GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=ic/preprocess_%j.out
#SBATCH --error=ic/preprocess_%j.err

# Convert all molecule files to internal-coordinate datasets on one LUMI-C node. Guide: ../lumi/README.md
# Run from internal_coords_encoder_decoder/:  mkdir -p ic && sbatch preprocess.sh
# SELFIES variant:  MODE=selfies sbatch preprocess.sh
# Atom order (string | dfs | bfs, default string):  ATOM_ORDER=dfs sbatch preprocess.sh
# Billing (standard): 128 core-hours per node-hour.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ../lumi/env.sh

MODE="${MODE:-smiles}"
ATOM_ORDER="${ATOM_ORDER:-string}"
DATA_DIR="../mol3d_data"
OUTPUT_DIR="ic"
N_WORKERS=$(( SLURM_CPUS_PER_TASK - 1 ))
export OMP_NUM_THREADS=1

echo "Job ${SLURM_JOB_ID} on $(hostname), mode=${MODE}, atom order=${ATOM_ORDER}, workers=${N_WORKERS}, started $(date)"
# One process per file: inside one process memory grows from file to file (OOM at the 4th file, job 22599962,
# 336 GB vs 14 GB for a file alone); preprocess.py merges the per-file entries into one statistics file.
for k in 1 2 3 4; do
    hidra_container python -u preprocess.py \
        --mol_files "${DATA_DIR}/mol3d_mil${k}.h5" \
        --output_dir "${OUTPUT_DIR}" --mode "${MODE}" --atom_order "${ATOM_ORDER}" --n_workers "${N_WORKERS}"
done
echo "Finished $(date)"
ls -lh "${OUTPUT_DIR}"
