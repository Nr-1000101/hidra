#!/bin/bash
#SBATCH --job-name=hidra_external
#SBATCH --account=[insert your project id]      # <-- your LUMI project (same as HIDRA_PROJECT in lumi/env.sh)
#SBATCH --partition=standard             # LUMI-C CPU node (2 x 64 cores); no GPU needed
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=224G
#SBATCH --time=12:00:00
#SBATCH --output=prepare_%j.out

# Convert the downloaded datasets, assign scaffold splits, and run preprocess.py on the results.
# Run from external_data/ after download.sh finished:  sbatch prepare.sh
#   DATASETS="geom_drugs confsolv" sbatch prepare.sh   # subset of: geom_drugs geom_qm9 confsolv hessian_qm9
#   MOL3D_SPLITS=0 sbatch prepare.sh                   # skip split sidecars for the mol3d files
#   MODES="smiles selfies" ATOM_ORDER=bfs sbatch prepare.sh   # preprocess modes and heavy-atom order (string|dfs|bfs)
#   DATASETS=none PREPROCESS=0 sbatch prepare.sh       # recompute the splits only (all converted + mol3d files)
#   DATASETS=none SPLITS=0 sbatch prepare.sh           # re-preprocess only (e.g. after the splits changed)
#   RESPLIT=1 SPLIT_ARGS="--frozen_plain_files --preprocessed_files ../internal_coords_encoder_decoder/ic/external/*_internal_coords.h5" \
#     DATASETS=none PREPROCESS=0 sbatch prepare.sh     # recompute external splits, keep the mol3d sidecars, refresh ic/external
#   CONVERT_ONLY=1 DATASETS="geom_drugs geom_qm9" sbatch -p small -c 32 --mem=64G prepare.sh
#                                                      # convert only (GEOM keeps ~9 cores busy: no full node)
# Splits and preprocess always cover every converted file present in $HIDRA_EXTERNAL (*.h5 except dimer_md.h5), not only DATASETS.
# Existing splits are frozen by default (2026-11-12): files and mol3d sidecars that already carry a split keep it, only a
# newly converted source is assigned (make_splits.py --frozen_files); RESPLIT=1 recomputes every split from scratch.
# ConfSolv peaks at ~890 GB RSS (job 22516515): run it on largemem, e.g.
#   DATASETS=confsolv sbatch -p largemem -c 64 --mem=1000G -t 02:00:00 prepare.sh
# Outputs: $HIDRA_EXTERNAL/<name>.h5 + <name>_report.json, splits_report.json;
#          ../internal_coords_encoder_decoder/ic/external/<name>_<mode>_internal_coords.h5
# A failing dataset is reported and skipped; the others continue. Guide: README.md
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ../lumi/env.sh

RAW="${HIDRA_EXTERNAL_RAW:-/scratch/${HIDRA_PROJECT}/hidra/external_raw}"
OUT="${HIDRA_EXTERNAL:-/scratch/${HIDRA_PROJECT}/hidra/external}"
IC_OUT="../internal_coords_encoder_decoder/ic/external"
DATASETS="${DATASETS:-geom_drugs geom_qm9 confsolv hessian_qm9}"   # "none": no conversion
MODES="${MODES:-${MODE:-smiles}}"
ATOM_ORDER="${ATOM_ORDER:-string}"
VOCAB="../mol3d_data/smiles_vocab_v2.json"   # coverage report; v1 lacks '#', '/', '\'
N_WORKERS=$(( SLURM_CPUS_PER_TASK - 1 ))
export OMP_NUM_THREADS=1
mkdir -p "${OUT}" "${IC_OUT}"
echo "Job ${SLURM_JOB_ID} on $(hostname): ${DATASETS}, raw=${RAW}, out=${OUT}, started $(date)"

failed=()
run() {  # run <name> <command...>: log, time, and remember failures without stopping the job
    local name=$1; shift
    echo "=== ${name} $(date +%H:%M:%S)"
    if ! "$@"; then failed+=("${name}"); echo "=== ${name} FAILED"; fi
}

for dataset in ${DATASETS}; do
    case "${dataset}" in
        none) ;;
        geom_drugs|geom_qm9)
            run "${dataset}" hidra_container python -u convert_geom.py --tar "${RAW}/geom/rdkit_folder.tar.gz" \
                --subset "${dataset#geom_}" --output "${OUT}/${dataset}.h5" --n_workers "${N_WORKERS}" --vocab "${VOCAB}" ;;
        confsolv)
            coords=$(find "${RAW}/confsolv" -name '*coords*.pkl*' | head -n 1)
            energies=$(find "${RAW}/confsolv" -name '*free_energ*.pkl*' | head -n 1)
            run confsolv hidra_container python -u convert_confsolv.py --coords_pickle "${coords}" \
                --energies_pickle "${energies}" --output "${OUT}/confsolv.h5" --n_workers "${N_WORKERS}" --vocab "${VOCAB}" ;;
        hessian_qm9)
            run hessian_qm9 hidra_container python -u convert_hessian_qm9.py --root "${RAW}/hessian_qm9" \
                --output "${OUT}/hessian_qm9.h5" --n_workers "${N_WORKERS}" --vocab "${VOCAB}" ;;
        *) echo "unknown dataset ${dataset}"; failed+=("${dataset}") ;;
    esac
done

if [[ "${CONVERT_ONLY:-0}" == "1" ]]; then
    echo "Finished (convert only) $(date)"; ls -lh "${OUT}"
    if (( ${#failed[@]} )); then echo "FAILED: ${failed[*]}"; exit 1; fi
    exit 0
fi

shopt -s nullglob  # no file -> empty list, not a literal pattern
converted=()  # every converted file present, so splits and preprocess stay consistent across separate jobs
for file in "${OUT}"/*.h5; do [[ "$(basename "${file}")" != dimer_md.h5 ]] && converted+=("${file}"); done  # dimer MD: no splits
plain=()
if [[ "${MOL3D_SPLITS:-1}" == "1" ]]; then plain=(../mol3d_data/mol3d_mil[1-4].h5); fi
freeze=()
if [[ "${RESPLIT:-0}" != "1" ]]; then
    freeze=(--frozen_files)
    sidecars=(../mol3d_data/mol3d_mil[1-4]_split.h5)
    if (( ${#plain[@]} )) && (( ${#sidecars[@]} == ${#plain[@]} )); then freeze+=(--frozen_plain_files); fi
fi
if (( ${#converted[@]} )) && [[ "${SPLITS:-1}" == "1" ]]; then
    run splits hidra_container python -u make_splits.py --files "${converted[@]}" --plain_files "${plain[@]}" \
        --n_workers "${N_WORKERS}" --report "${OUT}/splits_report.json" "${freeze[@]}" ${SPLIT_ARGS:-}
fi
if (( ${#converted[@]} )) && [[ "${PREPROCESS:-1}" == "1" ]]; then
    # one process per file: memory grows from file to file inside one process (decoder preprocess.sh)
    for mode in ${MODES}; do
        for file in "${converted[@]}"; do
            run "preprocess ${mode} $(basename "${file}")" hidra_container python -u ../internal_coords_encoder_decoder/preprocess.py \
                --mol_files "${file}" --output_dir "${IC_OUT}" --mode "${mode}" --atom_order "${ATOM_ORDER}" --n_workers "${N_WORKERS}"
        done
    done
fi

echo "Finished $(date)"
ls -lh "${OUT}" "${IC_OUT}"
if (( ${#failed[@]} )); then echo "FAILED: ${failed[*]}"; exit 1; fi
