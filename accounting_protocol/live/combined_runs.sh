#!/usr/bin/env bash
# Serial, fresh vLLM engines. Example after the reduced checks:
# live/combined_runs.sh GPU BANK PRIVATE RESULTS pc02 dc01 pb1 pl1 pl2 pb2 dl1 db1 db2 dl2
# p/d = role, b/l = stock/live, c = calibration, v = synchronous V1 control.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=$1 bank=$2 private=$3 results=$4
shift 4
umask 077
mkdir -p "$private/logs"
for name in "$@"; do
    [[ $name =~ ^[pd][blcv][0-9]+$ ]]
    if [[ ${name:0:1} == p ]]; then
        unit=prefill count=64 calibration=${PREFILL_REF:-pc02}
        window=(--submission-window 2)
    else
        unit=decode count=48 calibration=${DECODE_REF:-dc01}
        window=()
    fi
    extra=()
    dest=rounds
    case ${name:1:1} in
        b) mode=bare ;;
        v) mode=control; dest=validation ;;
        c) mode=live; dest=reference; extra=(--combined --check "${window[@]}") ;;
        l) mode=live; extra=(--combined "${window[@]}" --account profile
                             --calibration "$results/reference/$calibration.json")
           test -f "$results/reference/$calibration.json" ;;
    esac
    log="$private/logs/$name.log"
    test ! -e "$log" && test ! -e "$private/$name" && test ! -e "$results/$dest/$name.json" || exit 3
    if lslocks -no PATH | grep -E 'live-lock-[0-9]+$'; then
        echo 'A board is reserved. Stopping before the next run.' >&2
        exit 2
    fi
    echo "$(date -u +%T) starting $name"
    live/job.sh "$dev" python -u live/serve.py "$bank" "$private/$name" --unit "$unit" \
        --requests "$count" --rate 4 --mode "$mode" "${extra[@]}" >"$log" 2>&1 || {
        code=$?
        tail -n 15 "$log" | cut -c1-180
        exit "$code"
    }
    grep '^Completed ' "$log"
    CUDA_VISIBLE_DEVICES='' python live/filler_rows.py "$results/$dest" "$private/$name"
done
