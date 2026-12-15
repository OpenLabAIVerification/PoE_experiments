#!/bin/bash
# Run one step on GPU 07 only. Usage: run.sh NAME CMD [ARGS...]   (log: logs/NAME.log; launches: logs/runs.log)
# The free check below stops the whole command (exit 3) if the GPU is in use. The Python side (common.py) also checks
# at start and polls NVML every 2 s for foreign compute processes (then it stops itself: VOID).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
UUID=GPU-11
: "${S2W_VLLM_ENV:?S2W_VLLM_ENV is not set. It must point to a shell script that activates the Python environment (torch with CUDA, numpy, safetensors, nvidia-ml-py); see Running it in README.md}"
: "${POE_SCRATCH:?POE_SCRATCH is not set. It must point to a local disk for large intermediate outputs; see the Placeholders section of the repository README.md}"
source "$S2W_VLLM_ENV"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID TMPDIR=$POE_SCRATCH/tmp PYTHONPATH=$D PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
NAME=$1; shift
cd $D; mkdir -p logs
used=$(nvidia-smi --id=$UUID --query-gpu=memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi --id=$UUID --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$used" -ge 1024 ] || [ "$apps" -ne 0 ]; then echo "STOP: GPU 07 busy (used=$used MiB, apps=$apps)"; exit 3; fi
numactl --cpunodebind=0 --membind=0 "$@" > logs/$NAME.log 2>&1 &
PID=$!
echo "$(TZ=Europe/Berlin date '+%F %T CET') launch $NAME pid $PID: $*" >> logs/runs.log
wait $PID; rc=$?
echo "$(TZ=Europe/Berlin date '+%F %T CET') end $NAME pid $PID rc=$rc" >> logs/runs.log
tail -n ${TAILN:-40} logs/$NAME.log
exit $rc
