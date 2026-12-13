#!/usr/bin/env bash
# Run one node/slot partition and retain status for each assigned PI case.
set -u
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "${1:?Usage: run_pi_batch.sh NODE_CASE_DIR VISIBLE_GPU CPU_THREADS}" && pwd) || exit
gpu=${2:?Provide a visible GPU index}
threads=${3:?Provide a thread count}
shopt -s nullglob
cases=("$root"/*/config.json)
if (( ${#cases[@]} == 0 )); then
    echo "No PI case directories under $root" >&2
    exit 2
fi
exec 7> "$root/.batch.lock"
flock -n 7 || exit 2
printf 'mol_id\tstatus\ttg_K\ttg_C\tT0_K\tq_nm_inv\ttg_file\n' > "$root/pi_summary.tsv"
rc=0
for config in "${cases[@]}"; do
    case_dir=${config%/config.json}
    fit="$case_dir/presq/results/tg.json"
    if [[ ! -s "$fit" ]]; then
        bash "$script_dir/run_pi.sh" "$case_dir" "$gpu" "$threads" >"$case_dir/workflow.log" 2>&1 || true
    fi
    if [[ -s "$fit" ]] && values=$(python -c '
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
if d.get("tau_target_s") != 100: sys.exit(1)
print(d["tg_k"], d["tg_c"], d["t0_k"], d["q_nm_inv"], sep="\t")
' "$fit"); then
        printf '%s\tsuccess\t%s\t%s\n' "${case_dir##*/}" "$values" "$fit" >> "$root/pi_summary.tsv"
    else
        printf '%s\tfailed\t\t\t\t\t\n' "${case_dir##*/}" >> "$root/pi_summary.tsv"
        rc=1
    fi
done
exit "$rc"
