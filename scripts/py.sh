#!/usr/bin/env bash
# Usage: ./scripts/py.sh <project_dir> <script.py | -m module> [args]
# Runs Python from <project_dir> (relative to the repo root; the projects use flat imports). On LUMI the
# command runs in the project container (lumi/env.sh: hidra_container); elsewhere (the Windows PC, Git Bash)
# with the `python` on PATH. Exit status is Python's.
set -uo pipefail
if (( $# < 2 )); then echo "usage: $0 <project_dir> <script.py | -m module> [args]" >&2; exit 2; fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project_dir="$1"; shift
cd "$root/$project_dir" || exit 2
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-16}"

if command -v singularity >/dev/null 2>&1 && [[ -f "$root/lumi/env.sh" ]]; then
    source "$root/lumi/env.sh"
    hidra_container python "$@"
else
    python "$@"
fi
