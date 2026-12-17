#!/usr/bin/env bash
# The two filler sources on one board, same work, interleaved in ABBA order per pair of rounds, each run in a fresh
# process: live/serve.py --mode live --filler host|bf512. Waits while the device is reserved or busy.
# Usage: live/fillers.sh GPU BANK OUT UNIT REQUESTS RATE [FIRST=host] [ROUNDS=2] [extra serve.py options]
# FIRST_ROUND (environment, default 1) numbers the rounds from there, to add rounds to an earlier OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=$1 bank=$2 out=$3 unit=$4 count=$5 rate=$6 first=${7:-host} rounds=${8:-2}
shift $(( $# < 8 ? $# : 8 ))
[[ $first = host || $first = bf512 ]]
other=bf512
if [[ $first = bf512 ]]; then other=host; fi
umask 077
mkdir -p "$out"
start=${FIRST_ROUND:-1}
for r in $(seq "$start" $((start + rounds - 1))); do
    for filler in "$first" "$other"; do
        run="$out/$r-$filler"
        until live/job.sh "$dev" python -u live/serve.py "$bank" "$run" --mode live --unit "$unit" \
                --requests "$count" --rate "$rate" --filler "$filler" "$@" >"$run.log" 2>&1; do
            grep -q "device reserved\|device busy" "$run.log" || exit 1
            sleep 60
        done
        tail -n 1 "$run.log"
    done
    tmp=$first; first=$other; other=$tmp
done
