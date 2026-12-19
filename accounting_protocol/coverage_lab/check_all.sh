#!/usr/bin/env bash
# Keep the receipts exported at prover shutdown separate from the private run
# directories. In this single-node demo the local witness shares the machine.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=$1 node=$2 bank=$3 private=$4 rows=$5
shift 5
umask 077
mkdir -p "$private/logs" "$rows/replay"
for name in "$@"; do
    [[ $name =~ ^[pd][cl][0-9]+$ ]]
    if [[ ${name:0:1} == p ]]; then
        unit=prefill calibration=${PREFILL_REF:-pc01}
    else
        unit=decode calibration=${DECODE_REF:-dc01}
    fi
    extra=()
    launcher=()
    dest=reference
    if [[ ${name:1:1} == l ]]; then
        dest=rounds
        extra=(--calibration "$rows/reference/$calibration.json")
        if [[ $unit == prefill ]]; then launcher=(coverage_lab/replay_prefill.py); fi
    fi
    receipt=$(python - "$rows/$dest/$name.json" "$rows/endpoints/$name.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f, open(sys.argv[2]) as g:
    row, ends = json.load(f), json.load(g)
if ends["job_id"] != row["meta"]["job_id"] or row["protocol"]["receipt"] != ends["receipt"]:
    raise SystemExit("different receipts")
print(ends["receipt"])
PY
)
    out="$rows/replay/$name.json"
    log="$private/logs/verify-$name${ATTEMPT:-}.log"
    test ! -e "$out" && test ! -e "$log" || exit 3
    echo "$(date -u +%T) replay $name"
    live/job.sh "$dev" numactl --membind="$node" python -u "${launcher[@]}" coverage_lab/full_replay.py \
        "$private/$name" "$out" --unit "$unit" --receipt "$receipt" --bank "$bank" \
        "${extra[@]}" >"$log" 2>&1 || {
        code=$?
        head -1 "$log"
        tail -n 25 "$log" | cut -c1-220
        exit "$code"
    }
    grep -E '^(Receipt accepted|All checks passed)' "$log"
done
