#!/bin/bash
# Download GEOM, ConfSolv and Hessian QM9 into /scratch. Run on a LUMI login node (compute jobs are
# not needed for downloads); it takes hours, so detach it:
#   cd external_data && nohup bash download.sh > download.log 2>&1 &      (or inside tmux)
#   LIST=1 bash download.sh             # only print file names and sizes
#   DATASETS="geom" bash download.sh    # a subset: geom confsolv hessian_qm9
# Re-running resumes partial files and skips finished ones. Guide: README.md
set -euo pipefail
cd "$(dirname "$0")"
source ../lumi/env.sh

export HIDRA_EXTERNAL_RAW="${HIDRA_EXTERNAL_RAW:-/scratch/${HIDRA_PROJECT}/hidra/external_raw}"
DATASETS="${DATASETS:-geom confsolv hessian_qm9}"
mkdir -p "${HIDRA_EXTERNAL_RAW}"
echo "Downloading ${DATASETS} to ${HIDRA_EXTERNAL_RAW}, started $(date)"
# shellcheck disable=SC2086  # DATASETS is a word list on purpose
hidra_container python -u fetch.py --datasets ${DATASETS} --dest "${HIDRA_EXTERNAL_RAW}" ${LIST:+--list}
echo "Finished $(date)"
du -sh "${HIDRA_EXTERNAL_RAW}"/* 2>/dev/null || true
