# LUMI environment shared by all HIDRA job scripts. Source it: `source <repo>/lumi/env.sh`.
# Edit the three settings once (or export them before sourcing). See lumi/README.md.

# --- settings ---
export HIDRA_PROJECT="${HIDRA_PROJECT:-[insert your project id]}"                                  # LUMI project id (billing)
export HIDRA_SIF="${HIDRA_SIF:-/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20260807_115122/lumi-multitorch-full-u24r70f21m50t210-20260807_115122.sif}"  # pinned: = latest.sif on 2026-10-03, venv built on it
export HIDRA_VENV="${HIDRA_VENV:-/project/${HIDRA_PROJECT}/hidra-venv}"                     # rdkit/selfies/h5py on top of the container

# --- paths ---
export HIDRA_LUMI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # <repo>/lumi
export HIDRA_ROOT="$(dirname "${HIDRA_LUMI_DIR}")"                       # <repo>

# --- container bindings (/project, /scratch, /flash, ROCm/RCCL network libraries) ---
# Lmod's `module` can reference unset variables, so relax `set -u` (used by the job scripts) around it.
_hidra_nounset=0; [[ $- == *u* ]] && _hidra_nounset=1; set +u
module --quiet purge   # --quiet: drop the "sticky modules not unloaded" notice from every job's .err
if ! module load Local-LAIF lumi-aif-singularity-bindings 2>/dev/null; then
    export SINGULARITY_BIND="/pfs,/scratch,/projappl,/project,/flash,/appl"   # fallback bind list
fi
(( _hidra_nounset )) && set -u; unset _hidra_nounset

# --- file-system hygiene for all jobs ---
export HDF5_USE_FILE_LOCKING=FALSE   # Lustre does not support HDF5's default file locking reliably

# Run one command inside the container with the venv active (single process, e.g. tests, preprocessing).
# For multi-task GPU runs call `srun ... singularity exec "$HIDRA_SIF" bash "$HIDRA_LUMI_DIR/entry.sh" ...` (see train.sh).
# entry.sh is always run via `bash`, so it needs no executable bit (files committed from Windows have none).
hidra_container() {
    singularity exec "${HIDRA_SIF}" bash "${HIDRA_LUMI_DIR}/entry.sh" "$@"
}
