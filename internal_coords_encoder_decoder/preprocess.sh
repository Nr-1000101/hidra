#!/usr/bin/env bash
# Convert the four molecule files to internal-coordinate datasets (CPU only).
#
# Usage, from any folder:
#   bash preprocess.sh
#   MODE=selfies bash preprocess.sh            # atoms in the order of the SELFIES string
#   ATOM_ORDER=dfs N_WORKERS=16 bash preprocess.sh
#
# Settings (environment variables):
#   MODE        smiles | selfies              (default smiles)
#   ATOM_ORDER  string | dfs | bfs            (default string)
#   N_WORKERS   worker processes              (default: CPU cores - 1)
#   DATA_DIR    folder of mol3d_mil<k>.h5     (default ../mol3d_data)
#   OUTPUT_DIR  output folder                 (default ic)
#   PYTHON      Python interpreter            (default python)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python}"
MODE="${MODE:-smiles}"
ATOM_ORDER="${ATOM_ORDER:-string}"
DATA_DIR="${DATA_DIR:-../mol3d_data}"
OUTPUT_DIR="${OUTPUT_DIR:-ic}"
CORES="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
N_WORKERS="${N_WORKERS:-$(( CORES > 1 ? CORES - 1 : 1 ))}"
export OMP_NUM_THREADS=1

echo "mode=${MODE}, atom order=${ATOM_ORDER}, workers=${N_WORKERS}, started $(date)"
# One process per file: inside one process memory grows from file to file (336 GB at the 4th file, 14 GB for a file
# alone); preprocess.py merges the per-file entries into one statistics file.
for k in 1 2 3 4; do
    "${PYTHON}" -u preprocess.py \
        --mol_files "${DATA_DIR}/mol3d_mil${k}.h5" \
        --output_dir "${OUTPUT_DIR}" --mode "${MODE}" --atom_order "${ATOM_ORDER}" --n_workers "${N_WORKERS}"
done
echo "Finished $(date)"
ls -lh "${OUTPUT_DIR}"
