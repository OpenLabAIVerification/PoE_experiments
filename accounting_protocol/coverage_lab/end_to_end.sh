#!/usr/bin/env bash
# Independent workers for calibration and paired runs. The ordinary responder
# and per-step clocks are sufficient. No CUPTI, kernel trace, or extra barriers.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=$1 node=$2 bank=$3 private=$4 rows=$5
shift 5
umask 077
mkdir -p "$private/logs" "$rows"/{reference,rounds,endpoints}
for name in "$@"; do
    [[ $name =~ ^[pd][cbl][0-9]+$ ]]
    if [[ ${name:0:1} == p ]]; then
        unit=prefill count=64 calibration=${PREFILL_REF:-pc01}
        window=(--submission-window 2)
    else
        unit=decode count=48 calibration=${DECODE_REF:-dc01}
        window=()
    fi
    extra=()
    dest=rounds
    entry=tails/warm.py
    mode=live
    case ${name:1:1} in
        c) dest=reference; extra=(--combined --coverage --check "${window[@]}") ;;
        l) extra=(--combined --coverage "${window[@]}" --account profile
                  --calibration "$rows/reference/$calibration.json")
           test -s "$rows/reference/$calibration.json" ;;
        b) mode=bare; entry=live/serve.py ;;
    esac
    log="$private/logs/$name.log"
    test ! -e "$log" && test ! -e "$private/$name" && test ! -e "$rows/$dest/$name.json" || exit 3
    echo "$(date -u +%T) starting $name"
    live/job.sh "$dev" numactl --membind="$node" python -u "$entry" "$bank" "$private/$name" \
        --unit "$unit" --requests "$count" --rate 4 --mode "$mode" "${extra[@]}" >"$log" 2>&1 || {
        code=$?
        head -1 "$log"
        tail -n 25 "$log" | cut -c1-220
        exit "$code"
    }
    grep '^Completed ' "$log"
    CUDA_VISIBLE_DEVICES='' python live/filler_rows.py "$rows/$dest" "$private/$name"
    if [[ $mode == live ]]; then
        CUDA_VISIBLE_DEVICES='' python live/combined_endpoints.py "$rows/endpoints" "$private/$name"
        python - "$rows/$dest/$name.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
s, d = r["protocol"], r["dispatch_check"]
print("checks", d["mismatches"], "commitments", s["commitments"], "reply ms", s["reply_ms"], s["max_reply_ms"])
if not s["setup_memory"]["ok"] or d["mismatches"]:
    raise SystemExit("inspect allocation or missing dispatches before continuing")
PY
    fi
done
