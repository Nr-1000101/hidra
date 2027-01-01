#!/usr/bin/env bash
# Convert the downloaded datasets, assign scaffold splits, and run preprocess.py on the results (CPU only).
#
# Usage, from any folder, after download.sh finished:
#   bash prepare.sh
#   DATASETS="geom_drugs confsolv" bash prepare.sh     # subset of: geom_drugs geom_qm9 confsolv hessian_qm9
#   MOL3D_SPLITS=0 bash prepare.sh                     # skip split sidecars for the mol3d files
#   MODES="smiles selfies" ATOM_ORDER=bfs bash prepare.sh     # preprocess modes and heavy-atom order (string|dfs|bfs)
#   DATASETS=none PREPROCESS=0 bash prepare.sh         # recompute the splits only (all converted + mol3d files)
#   DATASETS=none SPLITS=0 bash prepare.sh             # re-preprocess only (e.g. after the splits changed)
#   RESPLIT=1 SPLIT_ARGS="--frozen_plain_files --preprocessed_files ../internal_coords_encoder_decoder/ic/external/*_internal_coords.h5" \
#     DATASETS=none PREPROCESS=0 bash prepare.sh       # recompute external splits, keep the mol3d sidecars, refresh ic/external
#   CONVERT_ONLY=1 DATASETS="geom_drugs geom_qm9" bash prepare.sh     # convert only (GEOM keeps ~9 cores busy)
# Splits and preprocess always cover every converted file present in the output folder (*.h5 except dimer_md.h5), not
# only DATASETS. Existing splits are frozen by default: files and mol3d sidecars that already carry a split keep it, only
# a newly converted source is assigned (make_splits.py --frozen_files); RESPLIT=1 recomputes every split from scratch.
# ConfSolv needs about 890 GB of RAM: convert it alone on a large-memory machine.
#
# Settings (environment variables):
#   HIDRA_EXTERNAL_RAW  downloads                (default external_data/raw)
#   HIDRA_EXTERNAL      converted files: <name>.h5, <name>_report.json, splits_report.json (default external_data/converted)
#   N_WORKERS           worker processes         (default: CPU cores - 1)
#   PYTHON              Python interpreter       (default python)
# Preprocessed output: ../internal_coords_encoder_decoder/ic/external/<name>_<mode>_internal_coords.h5
# A failing dataset is reported and skipped; the others continue. Guide: README.md
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

PYTHON="${PYTHON:-python}"
RAW="${HIDRA_EXTERNAL_RAW:-raw}"
OUT="${HIDRA_EXTERNAL:-converted}"
IC_OUT="../internal_coords_encoder_decoder/ic/external"
DATASETS="${DATASETS:-geom_drugs geom_qm9 confsolv hessian_qm9}"   # "none": no conversion
MODES="${MODES:-${MODE:-smiles}}"
ATOM_ORDER="${ATOM_ORDER:-string}"
VOCAB="../mol3d_data/smiles_vocab_v2.json"   # coverage report; v1 lacks '#', '/', '\'
CORES="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
N_WORKERS="${N_WORKERS:-$(( CORES > 1 ? CORES - 1 : 1 ))}"
export OMP_NUM_THREADS=1
mkdir -p "${OUT}" "${IC_OUT}"
echo "${DATASETS}, raw=${RAW}, out=${OUT}, workers=${N_WORKERS}, started $(date)"

failed=()
run() {  # run <name> <command...>: log, time, and remember failures without stopping
    local name=$1; shift
    echo "=== ${name} $(date +%H:%M:%S)"
    if ! "$@"; then failed+=("${name}"); echo "=== ${name} FAILED"; fi
}

for dataset in ${DATASETS}; do
    case "${dataset}" in
        none) ;;
        geom_drugs|geom_qm9)
            run "${dataset}" "${PYTHON}" -u convert_geom.py --tar "${RAW}/geom/rdkit_folder.tar.gz" \
                --subset "${dataset#geom_}" --output "${OUT}/${dataset}.h5" --n_workers "${N_WORKERS}" --vocab "${VOCAB}" ;;
        confsolv)
            coords=$(find "${RAW}/confsolv" -name '*coords*.pkl*' | head -n 1)
            energies=$(find "${RAW}/confsolv" -name '*free_energ*.pkl*' | head -n 1)
            run confsolv "${PYTHON}" -u convert_confsolv.py --coords_pickle "${coords}" \
                --energies_pickle "${energies}" --output "${OUT}/confsolv.h5" --n_workers "${N_WORKERS}" --vocab "${VOCAB}" ;;
        hessian_qm9)
            run hessian_qm9 "${PYTHON}" -u convert_hessian_qm9.py --root "${RAW}/hessian_qm9" \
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
converted=()  # every converted file present, so splits and preprocess stay consistent across separate runs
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
    run splits "${PYTHON}" -u make_splits.py --files "${converted[@]}" --plain_files "${plain[@]}" \
        --n_workers "${N_WORKERS}" --report "${OUT}/splits_report.json" "${freeze[@]}" ${SPLIT_ARGS:-}
fi
if (( ${#converted[@]} )) && [[ "${PREPROCESS:-1}" == "1" ]]; then
    # one process per file: memory grows from file to file inside one process (decoder preprocess.sh)
    for mode in ${MODES}; do
        for file in "${converted[@]}"; do
            run "preprocess ${mode} $(basename "${file}")" "${PYTHON}" -u ../internal_coords_encoder_decoder/preprocess.py \
                --mol_files "${file}" --output_dir "${IC_OUT}" --mode "${mode}" --atom_order "${ATOM_ORDER}" --n_workers "${N_WORKERS}"
        done
    done
fi

echo "Finished $(date)"
ls -lh "${OUT}" "${IC_OUT}"
if (( ${#failed[@]} )); then echo "FAILED: ${failed[*]}"; exit 1; fi
