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
        tail -n 25 "$log" | cut -c1-220
        exit "$status"
    }
    grep -E '^(job |Ready |Completed |Sampled |Receipt |All checks|Recreated|Matched |Setup )' "$log"
}
for name in "$@"; do
    echo "$(date -u +%T) $action $name"
    if [[ $action == repeat ]]; then
        [[ $name =~ ^r[23][su]$ || $name == r2h || $name == r2d ]]
        ref="pl${name:1:1}"
        script=condition blocks=36
        extra=()
        if [[ $name == *s ]]; then extra=(--sampled); fi
        if [[ $name == r2h ]]; then script=history blocks=18; extra=(--sampled); fi
        if [[ $name == r2d ]]; then script=history blocks=18; fi
        test ! -e "$root/$name"
        run_job "$name" "answer_time/$script.py" "${DEMO_PRIVATE:?}/$ref" "$root/$name" \
            --selection "$ref" --bank "$bank" --blocks "$blocks" --seed "${SEED:-701}" "${extra[@]}"
        continue
    fi
    [[ $name =~ ^[pd][mkubv][1-9]$ || $name =~ ^p[afnqwxyz][1-9]$ || $name =~ ^p[eh][1-4]$ ]]
    rate=4
    if [[ $name == pf[2-9] || $name == p[xyeh]* ]]; then rate=16; fi
    if [[ $name == p[anwq]* ]]; then rate=48; fi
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
        case "$name" in
            pm1) entry=(answer_time/clock_live.py) ;;
            ?m*) entry=(answer_time/probe_live.py --witness) ;;
            ?k*) entry=(answer_time/probe_live.py --witness --limit) ;;
            ?b*) entry=(answer_time/balance.py --sampled) ;;
            ?v*) entry=(answer_time/balance.py) ;;
            ?u*) entry=(tails/warm.py) ;;
            pf*) entry=(answer_time/feed.py) ;;
            px*) entry=(answer_time/relay_live.py last) ;;
            py*) entry=(answer_time/relay_live.py first) ;;
            pz*) entry=(answer_time/candidate.py) ;;
            pw*) entry=(answer_time/launch_live.py) ;;
            pq*) entry=(answer_time/post_live.py) ;;
            pa*) entry=(answer_time/allocation.py) ;;
            pn*) entry=(answer_time/allocation.py --prime-small) ;;
            p[eh]*)
                entry=(answer_time/entry.py)
                if [[ $name == ph* ]]; then entry+=(--open); fi
                if [[ $name == p[eh][23] ]]; then entry+=(--hold-us 18000); fi
                ;;
        esac
        run_job "$name" "${entry[@]}" "$bank" "$root/$name" --unit "$unit" "${args[0]}" "${args[1]}" \
            --rate "$rate" --mode live --combined --coverage "${args[@]:2}" \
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
