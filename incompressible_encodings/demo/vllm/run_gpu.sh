#!/bin/bash
# run_gpu.sh NAME cmd [args...]: run one command on GPU C4 only, if the GPU is free right now; record its pid; poll
# every ~5 s for compute processes on C4 that are not this command's (or its children's); if one appears, stop this
# command (by the recorded pid only) and mark the run VOID. nvidia-smi log next to the command's log.
# Placeholders (see 'Running it' in README.md): S2W_GPU_UUID, S2W_VLLM_ENV, POE_SCRATCH; unset, the script stops.
UUID=${S2W_GPU_UUID:?S2W_GPU_UUID is not set. It must be the UUID of the GPU to run on (nvidia-smi -L); see README.md}
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=$1; shift
source "${S2W_VLLM_ENV:?S2W_VLLM_ENV is not set. It must point to a shell script that activates the vLLM environment; see README.md}"
: "${POE_SCRATCH:?POE_SCRATCH is not set. It must point to a local disk for large intermediate outputs; see README.md}"
mkdir -p "$POE_SCRATCH/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID TMPDIR=$POE_SCRATCH/tmp PYTHONDONTWRITEBYTECODE=1 \
  VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 VLLM_CACHE_ROOT=$POE_SCRATCH/vllm_s2w_demo \
  TORCHINDUCTOR_CACHE_DIR=$POE_SCRATCH/vllm_s2w_demo/inductor TRITON_CACHE_DIR=$POE_SCRATCH/vllm_s2w_demo/triton
mkdir -p "$HERE/logs"
used=$(nvidia-smi --id=$UUID --query-gpu=memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi --id=$UUID --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 1024 ] || [ "$apps" -ne 0 ]; then echo "STOP: GPU C4 busy (used $used MiB, $apps apps)"; exit 3; fi
nvidia-smi --id=$UUID --query-gpu=timestamp,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,clocks_event_reasons.active \
  --format=csv -lms 500 > "$HERE/logs/$NAME.smi.csv" 2>&1 &
SMI=$!
"$@" > "$HERE/logs/$NAME.log" 2>&1 &
PID=$!
echo "$(date -u +%FT%TZ) start $NAME pid $PID: $*" | tee -a "$HERE/logs/launches.txt"
is_mine() {  # is $1 the recorded pid or one of its descendants?
  local p=$1
  while [ -n "$p" ] && [ "$p" -gt 1 ]; do
    [ "$p" = "$PID" ] && return 0
    p=$(awk '/^PPid:/{print $2}' /proc/$p/status 2>/dev/null)
  done
  return 1
}
VOID=0
while kill -0 $PID 2>/dev/null; do
  for p in $(nvidia-smi --id=$UUID --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    if ! is_mine "$p"; then
      echo "$(date -u +%FT%TZ) FOREIGN process $p on C4: stopping my run pid $PID, round VOID" | tee -a "$HERE/logs/launches.txt" "$HERE/logs/$NAME.log"
      kill $PID; VOID=1; break 2
    fi
  done
  sleep 5
done
wait $PID; rc=$?
kill $SMI 2>/dev/null
[ $VOID = 1 ] && { touch "$HERE/logs/$NAME.VOID"; rc=4; }
echo "$(date -u +%FT%TZ) end $NAME rc=$rc" | tee -a "$HERE/logs/launches.txt"
exit $rc
