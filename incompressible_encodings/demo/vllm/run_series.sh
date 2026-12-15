#!/bin/bash
# run_series.sh TAG ROUNDS FIRST_ROUND VARIANT...: interleaved timing launches, the variant order rotated per round.
# A variant is plain | copy | s2w | copy@SCHED | s2w@SCHED | ...p (pipelined), e.g. s2w@16 = fixed 16 MiB panels;
# without @ the plugin uses S2W_PANEL_MIB from the environment. Output results/raw/TAG_r<R>_<variant>.json with
# '@' -> 'P', ':' -> '-', ',' -> '+'. Each launch goes through run_gpu.sh (free check right before the launch,
# foreign-process poll). Stops at the first busy GPU, VOID run or failure. Extra bench.py arguments: $BENCH_ARGS.
cd "$(dirname "$0")"
TAG=$1; R=$2; R0=$3; shift 3
V=("$@"); NV=${#V[@]}
for r in $(seq $R0 $((R0 + R - 1))); do
  for i in $(seq 0 $((NV - 1))); do
    v=${V[$(( (i + r) % NV ))]}
    mode=${v%%@*}; sched=""; pipe=0
    [[ "$v" == *@* ]] && sched=${v#*@}
    [[ "$mode" == *p ]] && { pipe=1; mode=${mode%p}; }
    [[ "$sched" == *p ]] && { pipe=1; sched=${sched%p}; }
    vn=$(echo "$v" | tr '@,:' 'P+-')
    [ -n "$vn" ] || { echo "empty variant name"; exit 2; }
    name=${TAG}_r${r}_${vn}
    [ -f "results/raw/$name.json" ] && { echo "skip $name (exists)"; continue; }
    env ${sched:+S2W_PANEL_MIB=$sched} S2W_PIPE=$pipe ./run_gpu.sh "$name" python bench.py --mode "$mode" --task timing \
      --round "$r" --out "results/raw/$name.json" $BENCH_ARGS
    rc=$?
    if [ $rc = 3 ]; then echo "STOP: GPU C4 busy before $name"; exit 3; fi
    if [ $rc = 4 ]; then echo "VOID: $name (foreign process)"; exit 4; fi
    if [ $rc != 0 ]; then echo "FAILED: $name rc=$rc"; exit $rc; fi
    grep -E "^  (dec|mix|pre)" "logs/$name.log" | awk -v n="$name" '{print n": "$0}'
  done
done
echo "series $TAG done"
