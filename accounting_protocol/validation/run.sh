#!/usr/bin/env bash
# Run from accounting_protocol with the combined demo environment.
# Keep the entire private root outside the checkout.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
dev=$1 node=$2 bank=$3 root=$4 action=$5
shift 5
: "${POE_BOARD_LABEL:?set the anonymised board label}"
export PYTHONPATH="$PWD/live:$PWD/src" TORCH_CUDA_ARCH_LIST=9.0
mkdir -p "$root/logs" "$root/replay" "$root/endpoints"
run_job() {
    local label=$1
    shift
    local log="$root/logs/$label.log"
    test ! -e "$log"
    live/job.sh "$dev" numactl --membind="$node" python -u "$@" >"$log" 2>&1 || {
        status=$?
        head -1 "$log"
        echo "See private log for $label" >&2
        exit "$status"
    }
    grep -E '^(job |Ready |Completed |All checks|Recreated|Matched |Setup )' "$log"
}
for name in "$@"; do
    echo "$(date -u +%T) $action $name"
    [[ $name =~ ^[pd][1-9]$ ]]
    if [[ $name == p* ]]; then
        unit=prefill
        args=(--requests 64 --submission-window 2)
        launcher=(coverage_lab/replay_prefill.py)
    else
        unit=decode
        args=(--requests 48)
        launcher=()
    fi
    calibration="results/coverage_demo/reference/${name:0:1}c02.json"
    if [[ $action == live ]]; then
        test ! -e "$root/$name"
        run_job "$name" validation/serve_combined.py "$bank" "$root/$name" --unit "$unit" "${args[0]}" "${args[1]}" \
            --rate 4 --mode live --combined --coverage "${args[@]:2}" \
            --account profile --calibration "$calibration"
        python live/combined_endpoints.py "$root/endpoints" "$root/$name"
    elif [[ $action == verify ]]; then
        test ! -e "$root/replay/$name.json"
        receipt=$(python - "$root/endpoints/$name.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["receipt"])
PY
)
        run_job "verify-$name" "${launcher[@]}" coverage_lab/full_replay.py "$root/$name" \
            "$root/replay/$name.json" --unit "$unit" --receipt "$receipt" --bank "$bank" --calibration "$calibration"
    else
        exit 2
    fi
done
