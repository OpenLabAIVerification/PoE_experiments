#!/usr/bin/env bash
# Paired, interleaved runs on a single board, without reusing the vLLM process.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=$1 bank=$2 out=$3 unit=$4 count=$5 first=${6:-bare}
[[ $first = bare || $first = live ]]
other=live
if [[ $first = live ]]; then other=bare; fi
umask 077
mkdir "$out"
for r in 1 2; do
    for mode in "$first" "$other"; do
        run="$out/$r-$mode"
        live/job.sh "$dev" python -u live/serve.py "$bank" "$run" --mode "$mode" --unit "$unit" \
            --requests "$count" >"$run.log" 2>&1
        tail -n 1 "$run.log"
    done
    tmp=$first; first=$other; other=$tmp
done
