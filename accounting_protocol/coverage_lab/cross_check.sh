#!/usr/bin/env bash
# Independent window checks and accounting-disabled decode controls.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=$1 node=$2 bank=$3 private=$4 rows=$5
shift 5
umask 077
mkdir -p "$private/logs" "$rows"/{audits,controls}
for name in "$@"; do
    case "$name" in
        default|grouped|grouped2|default2)
            dest="$rows/controls/$name.json"
            args=(live/decode_control.py "$bank" "$private/dl2" "$dest")
            if [[ "$name" == grouped* ]]; then args+=(--grouped); fi
            ;;
        clear|gates|gates2|clear2)
            dest="$rows/controls/$name.json"
            args=(coverage_lab/decode_cost.py "$bank" "$private/dl2" "$dest")
            if [[ "$name" == gates* ]]; then args+=(--gates); fi
            ;;
        [pd]l[23])
            dest="$rows/audits/$name.json"
            if [[ $name == p* ]]; then
                unit=prefill calibration=${PREFILL_REF:-pc01}
            else
                unit=decode calibration=${DECODE_REF:-dc01}
            fi
            # One independent random draw and the slowest reply in each run.
            # Add boundary cases once per role, when actually observed.
            pick=$(CUDA_VISIBLE_DEVICES='' PYTHONPATH=coverage_lab:live:src \
                     python - "$rows" "$name" <<'PY'
from pathlib import Path
import sys
import demo_tables as t

t.ROOT = Path(sys.argv[1])
name = sys.argv[2]
row, _, _, _ = t.booked(name)
print(row["protocol"]["receipt"])
for label in t.audit_targets(name):
    print(label)
PY
)
            mapfile -t selection <<<"$pick"
            [[ ${selection[0]} =~ ^[a-f0-9]{64}$ && ${selection[1]} == slowest ]] || exit 4
            args=(live/audit.py "$private/$name" "$dest" --unit "$unit" --receipt "${selection[0]}"
                  --bank "$bank" --calibration "$rows/reference/$calibration.json"
                  --sample 1 --cover "${selection[@]:1}")
            if [[ $unit == prefill ]]; then args=(coverage_lab/replay_prefill.py "${args[@]}"); fi
            ;;
        *) echo "Unknown control or live run"; exit 2 ;;
    esac
    log="$private/logs/cross-$name${ATTEMPT:-}.log"
    test ! -e "$dest" && test ! -e "$log" || exit 3
    echo "$(date -u +%T) checking $name"
    live/job.sh "$dev" numactl --membind="$node" python -u "${args[@]}" >"$log" 2>&1 || {
        code=$?
        head -1 "$log"
        tail -n 25 "$log" | cut -c1-220
        exit "$code"
    }
    head -1 "$log"
    grep -E '^(Matched |Setup and receipt accepted|Verified )' "$log" | cut -c1-88
done
