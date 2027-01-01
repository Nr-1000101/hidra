#!/usr/bin/env bash
# Download GEOM, ConfSolv and Hessian QM9. Takes hours, so detach it:
#   nohup bash download.sh > download.log 2>&1 &
#   LIST=1 bash download.sh             # only print file names and sizes
#   DATASETS="geom" bash download.sh    # a subset: geom confsolv hessian_qm9
# Re-running resumes partial files and skips finished ones. Guide: README.md
#
# Settings (environment variables): HIDRA_EXTERNAL_RAW download folder (default external_data/raw), PYTHON (default python)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python}"
RAW="${HIDRA_EXTERNAL_RAW:-raw}"
DATASETS="${DATASETS:-geom confsolv hessian_qm9}"
mkdir -p "${RAW}"
echo "Downloading ${DATASETS} to ${RAW}, started $(date)"
# shellcheck disable=SC2086  # DATASETS is a word list on purpose
"${PYTHON}" -u fetch.py --datasets ${DATASETS} --dest "${RAW}" ${LIST:+--list}
echo "Finished $(date)"
du -sh "${RAW}"/* 2>/dev/null || true
