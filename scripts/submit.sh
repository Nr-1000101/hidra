#!/usr/bin/env bash
# Usage: ./scripts/submit.sh [--dry-run] [--approved] [sbatch options] <job_script> [script args]
# Submits a LUMI job with sbatch after bounding its cost: time limit x billed resources x array tasks, from the
# script's #SBATCH lines overridden by the command-line options (billing as in lumi/README.md). Jobs bounded by
# 2 GPU-h (LUMI-G) or core-h (LUMI-C) are submitted directly. Larger jobs need --approved, which means
# the user agreed to this job in the current conversation; it is refused when TRIMURTI_UNATTENDED=1 (set by
# scripts/loop.sh), so unattended rounds put larger jobs under "Awaiting you" instead.
# --dry-run prints the bound and the sbatch command without submitting. Run from the job's directory.
set -euo pipefail
approval_limit=2  # lower case: an upper-case name would overwrite a job variable such as MAX_HOURS (sbatch exports the environment)

dry_run=0; approved=0; args=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=1 ;;
    --approved) approved=1 ;;
    *) args+=("$arg") ;;
  esac
done

# Split sbatch options from the job script and its arguments.
no_value="--exclusive --hold --test-only --parsable -Q --quiet --requeue --no-requeue -W --wait"
options=(); script=""; i=0
while (( i < ${#args[@]} )); do
  a="${args[$i]}"
  if [[ "$a" != -* ]]; then script="$a"; break; fi
  options+=("$a")
  if [[ "$a" != *=* && " $no_value " != *" $a "* ]]; then i=$((i + 1)); options+=("${args[$i]:-}"); fi
  i=$((i + 1))
done
if [[ -z "$script" || ! -f "$script" ]]; then echo "submit.sh: job script not found: '${script}'" >&2; exit 2; fi

# Resource options: #SBATCH lines first, command line last (later values win, as in sbatch).
declare -A opt=()
set_option() {  # set_option <name> [value]
  local name="$1" value="${2:-}"
  if [[ "$name" == *=* ]]; then value="${name#*=}"; name="${name%%=*}"; fi
  case "$name" in
    -p|--partition) opt[partition]="$value" ;;
    -t|--time) opt[time]="$value" ;;
    -N|--nodes) opt[nodes]="$value" ;;
    -n|--ntasks) opt[ntasks]="$value" ;;
    --ntasks-per-node) opt[ntasks_per_node]="$value" ;;
    -c|--cpus-per-task) opt[cpus]="$value" ;;
    --gpus-per-node) opt[gpus_per_node]="${value##*:}" ;;
    -G|--gpus) opt[gpus]="${value##*:}" ;;
    --mem) opt[mem]="$value" ;;
    -a|--array) opt[array]="$value" ;;
    --exclusive) opt[exclusive]=1 ;;
  esac
}
while read -r line; do
  read -r -a words <<< "${line#\#SBATCH}"
  set_option "${words[0]:-}" "${words[1]:-}"
done < <(grep -E '^#SBATCH[[:space:]]+-' "$script")
i=0
while (( i < ${#options[@]} )); do
  a="${options[$i]}"
  if [[ "$a" != *=* && " $no_value " != *" $a "* ]]; then set_option "$a" "${options[$((i + 1))]}"; i=$((i + 2))
  else set_option "$a"; i=$((i + 1)); fi
done

partition="${opt[partition]:-}"; time_limit="${opt[time]:-}"
if [[ -z "$partition" || -z "$time_limit" ]]; then
  echo "submit.sh: set --partition and --time explicitly (in the script or on the command line)" >&2; exit 2
fi
nodes="${opt[nodes]:-1}"; nodes="${nodes##*-}"
# Array: number of tasks in specs like 0-9, 1,3,5, 0-9:2, 0-9%2.
tasks=1
if [[ -n "${opt[array]:-}" ]]; then
  tasks=$(awk -v spec="${opt[array]%%%*}" 'BEGIN { n = 0; k = split(spec, parts, ",")
    for (j = 1; j <= k; j++) { split(parts[j], r, ":"); step = (r[2] == "" ? 1 : r[2]); split(r[1], ab, "-")
      n += (ab[2] == "" ? 1 : int((ab[2] - ab[1]) / step) + 1) } print n }')
fi

# Time limit in hours: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS.
hours=$(awk -v t="$time_limit" 'BEGIN { d = 0; if (index(t, "-")) { d = substr(t, 1, index(t, "-") - 1)
    t = substr(t, index(t, "-") + 1); n = split(t, p, ":"); h = p[1]; m = p[2]; s = p[3] }
  else { n = split(t, p, ":"); if (n == 3) { h = p[1]; m = p[2]; s = p[3] } else { h = 0; m = p[1]; s = p[2] } }
  print d * 24 + h + m / 60 + s / 3600 }')
# Memory per node in GB (default unit MB).
mem_gb=$(awk -v m="${opt[mem]:-0}" 'BEGIN { u = toupper(substr(m, length(m))); v = m + 0
  f = (u == "K") ? 1 / 1048576 : (u == "G") ? 1 : (u == "T") ? 1024 : 1 / 1024; print v * f }')
if [[ -n "${opt[ntasks_per_node]:-}" ]]; then cpus_per_node=$(( opt[ntasks_per_node] * ${opt[cpus]:-1} ))
else cpus_per_node=$(( ${opt[ntasks]:-1} * ${opt[cpus]:-1} / nodes )); fi
(( cpus_per_node > 0 )) || cpus_per_node=1
gpus_per_node="${opt[gpus_per_node]:-$(( ${opt[gpus]:-0} / nodes ))}"
exclusive="${opt[exclusive]:-0}"

# Billed units per node-hour (lumi/README.md): LUMI-G 0.5 GPU-h per GCD (8 per node; a share of the node's
# 56 cores / 480 GB counts as GCDs), LUMI-C 1 core-h per core (128 per node; 2 GB per core).
case "$partition" in
  standard-g) unit="GPU-h"; per_node=4 ;;
  small-g|dev-g)
    unit="GPU-h"
    if (( exclusive )); then per_node=4; else
      per_node=$(awk -v g="$gpus_per_node" -v c="$cpus_per_node" -v m="$mem_gb" 'BEGIN {
        n = g; if (int((c + 6) / 7) > n) n = int((c + 6) / 7); if (m / 60 > n) n = int(m / 60 + 0.999)
        if (n < 1) n = 1; if (n > 8) n = 8; print 0.5 * n }')
    fi ;;
  standard) unit="core-h"; per_node=128 ;;
  small|debug|largemem)
    unit="core-h"
    if (( exclusive )); then per_node=128; else
      per_node=$(awk -v c="$cpus_per_node" -v m="$mem_gb" 'BEGIN { n = c; if (m / 2 > n) n = int(m / 2 + 0.999); print n }')
    fi ;;
  *) echo "submit.sh: unknown partition '$partition'" >&2; exit 2 ;;
esac
bound=$(awk -v h="$hours" -v p="$per_node" -v n="$nodes" -v t="$tasks" 'BEGIN { printf "%.2f", h * p * n * t }')
over=$(awk -v b="$bound" -v m="$approval_limit" 'BEGIN { print (b > m) ? 1 : 0 }')

echo "submit.sh: $script on $partition: ≤ $bound $unit (time $time_limit × $per_node $unit/node-h × $nodes node(s) × $tasks task(s)); limit without approval $approval_limit"
echo "submit.sh: sbatch ${args[*]}"
if (( over )); then
  if [[ "${TRIMURTI_UNATTENDED:-}" == "1" ]]; then
    echo "submit.sh: refused: above $approval_limit $unit in unattended mode; put the command under 'Awaiting you'" >&2; exit 3
  fi
  if (( ! approved )); then
    echo "submit.sh: refused: above $approval_limit $unit; ask the user, then rerun with --approved (or shorten --time)" >&2; exit 3
  fi
fi
if (( dry_run )); then exit 0; fi
sbatch "${args[@]}"
