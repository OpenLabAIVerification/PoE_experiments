#!/bin/bash
# Launcher of the H100 NVL constants study. Usage: run.sh BUS STEP [STEP ...]   (BUS: 87 or C4)
# Before every step: the GPU must be free (memory.used < 1024 MiB and no compute process on its bus id), else STOP.
# Each step runs under numactl on NUMA node 1 (the node of both GPUs), with an nvidia-smi log every 100 ms.
# Placeholders (README.md, "Running it"): NVC_ENV, the environment script; TMPDIR, a folder for temporary files.
set -uo pipefail
need() {                                   # a placeholder: stop with a message if the variable is unset
  if [ -z "${!1:-}" ]; then echo "$1 is not set. It must point to $2; see 'Running it' in README.md." >&2; exit 2; fi
}
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
need NVC_ENV "a shell script that sets up this study's environment (Python with torch and pynvml, nvcc, SANITIZER)"
source "$NVC_ENV"
need TMPDIR "a folder for temporary files on a local disk"
case "${1:-}" in
  87) UUID=GPU-10 ;;
  C4) UUID=GPU-12 ;;
  *) echo "usage: run.sh 87|C4 STEP..."; exit 2 ;;
esac
BUS=$1; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID TMPDIR
NUMA="numactl --cpunodebind=1 --membind=1"
cd $D
free_check() {
  local used apps
  used=$(nvidia-smi --id=$UUID --query-gpu=memory.used --format=csv,noheader,nounits)
  apps=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | grep -ci "00000000:$BUS:00.0" || true)
  case "$used$apps" in ''|*[!0-9]*) echo STOP; exit 3 ;; esac
  if [ "$used" -ge 1024 ] || [ "$apps" -ne 0 ]; then echo STOP; exit 3; fi
}
step() {
  local name=$1; shift
  free_check
  nvidia-smi --id=$UUID --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,clocks_event_reasons.active,temperature.gpu,memory.used \
    --format=csv -lms 100 > $D/logs/smi_${BUS}_$name.csv 2>&1 &
  local L=$!
  echo "== $(date -u +%FT%TZ) start $name (GPU $BUS) pid $$ smi-logger $L" | tee -a $D/logs/runs.log
  timeout --signal=TERM ${TMO:-5400} "$@" > $D/logs/${BUS}_$name.log 2>&1
  local rc=$?
  kill $L 2>/dev/null; wait $L 2>/dev/null
  echo "== $(date -u +%FT%TZ) end $name rc=$rc" | tee -a $D/logs/runs.log
  if [ $rc -ne 0 ]; then echo "STOP: $name failed (rc=$rc)"; tail -8 $D/logs/${BUS}_$name.log; exit $rc; fi
  tail -3 $D/logs/${BUS}_$name.log
}
for s in "$@"; do
  Q=""; base=$s
  case $s in *_quick) Q="--quick"; base=${s%_quick} ;; esac
  case $base in
    build)     step build     $NUMA python -c "import nvc; nvc.ext(verbose=True); print('built', nvc.build_dir())" ;;
    sass)      step sass      python sass.py ;;
    san_mem)   step san_mem   $NUMA $SANITIZER --tool memcheck --error-exitcode 9 python check.py small ;;
    san_race)  step san_race  $NUMA $SANITIZER --tool racecheck --error-exitcode 9 python check.py small ;;
    san_sync)  step san_sync  $NUMA $SANITIZER --tool synccheck --error-exitcode 9 python check.py small ;;
    check_big) step check_big $NUMA python check.py big ;;
    int)       step $s $NUMA python item1_int.py $Q ;;
    tc)        step $s $NUMA python item3_tc.py $Q ;;
    hbm)       step $s $NUMA python reads.py hbm $Q ;;
    l2)        step $s $NUMA python reads.py l2 $Q ;;
    mix)       step $s $NUMA python item5_mix.py $Q ;;
    mix80)     step $s $NUMA python item5_mix.py --region-gib 80 $Q ;;
    host)      step $s $NUMA python item6_host.py $Q ;;
    diag)      step diag $NUMA python diag/diag_single.py ;;
    *) echo "unknown step $s"; exit 2 ;;
  esac
done
echo "ALL DONE $(date -u +%FT%TZ)"
