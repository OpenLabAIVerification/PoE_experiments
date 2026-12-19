#!/usr/bin/env bash
# Run from accounting_protocol with an already allocated board and a private scratch directory.
# Never start the worker here. Record fixtures and the activation reference already exist.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${GPU:?set GPU to the allocated device index}"
: "${POE_BOARD_LABEL:?set the anonymized board label}"
: "${POE_MODEL_CACHE:?set the hub cache for live/job.sh}"
: "${POE_SCRATCH:?set the private working directory}"
: "${XDG_CACHE_HOME:?set the demo cache root}"
CT=${CT:-"$POE_SCRATCH/commit-timing"}
for unit in p1 d1; do
    for file in summary.json index.bin steps.bin; do
        test -r "$CT/$unit/$file" || { echo "missing $unit/$file" >&2; exit 1; }
    done
done
unset B3K_DB
export MAX_JOBS=${MAX_JOBS:-4}
export POE_INTERRUPT_ROWS=${POE_INTERRUPT_ROWS:-"$(mktemp -d "$POE_SCRATCH/interrupt-XXXXXXXX")"}
dst="$POE_INTERRUPT_ROWS"
test -d "$dst" && test -z "$(ls -A "$dst")" || { echo "use an empty directory for results" >&2; exit 1; }
echo "Writing rows to $dst"

lab_check() {
    local name=$1 script=$2
    shift 2
    live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
        python -u "interrupt_lab/$script.py" "$dst/$name.json" "$@"
}
lab_measure() {
    local name=$1 script=$2
    shift 2
    live/job.sh "$GPU" python -u "interrupt_lab/$script.py" "$dst/$name.json" "$@"
}

lab_check rcheck01 records/check
lab_measure pi01 records/bench --run "$CT/p1" --kind prefill_import --chunks 1056,1584,2112 --rounds 15 --trials 16
plain=(--build plain --chunks 528,1056,1584,2112 --rounds 21 --trials 24)
lab_measure di01 records/bench --run "$CT/d1" --kind decode_import "${plain[@]}"
lab_measure pn01 records/bench --run "$CT/p1" --kind prefill_new "${plain[@]}"
lab_measure ph01 decode/holdout --run "$CT/p1" --kind prefill_import --chunk 2112
lab_measure dh01 decode/holdout --run "$CT/d1" --kind decode_import --chunk 2112
lab_measure nh01 decode/holdout --run "$CT/p1" --kind prefill_new --chunk 2112
lab_measure pn02 new_rows/ablation --run "$CT/p1" --chunk 2112

lab_check acheck01 activation/bench --check
lab_measure a01 activation/bench
lab_check aoptcheck01 activation/optimized --check
lab_measure aopt01 activation/optimized
lab_check gcheck01 resume/bench --small
lab_measure g01 resume/bench
lab_check icheck01 initial/bench --check
lab_measure i01 initial/bench
lab_check ixcheck01 initial/column_bench --check
lab_measure ix01 initial/column_bench
lab_check iycheck02 initial/ahead_bench --check
lab_measure iy01 initial/ahead_bench
lab_check izcheck01 initial/fixed_bench --check --cross
lab_measure iz01 initial/fixed_bench --cross
lab_check gpcheck01 resume/pp_bench --small --first ahead
lab_measure gp01 resume/pp_bench --first ahead
lab_check gfcheck01 resume/pp_bench --small --first mma3
lab_measure gf01 resume/pp_bench --first mma3
python interrupt_lab/tables.py
