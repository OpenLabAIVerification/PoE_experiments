#!/bin/bash
# Run one baseline script on one GPU, only if that GPU is free (< 1 GiB used, no compute process), with an
# nvidia-smi log next to the script's own log.
#   GPU_UUID=GPU-... bash baseline/run_gpu.sh LOGNAME baseline/ceilings.py [args]
# The GPU is selected by UUID (CUDA_DEVICE_ORDER=PCI_BUS_ID); nothing else on the node is touched.
U=${GPU_UUID:?set GPU_UUID to the UUID of a free GPU}
used=$(nvidia-smi --id=$U --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c $U)
if [ "$used" -ge 1024 ] || [ "$apps" -ne 0 ]; then echo STOP; exit 3; fi
HERE=$(cd "$(dirname "$0")" && pwd)
STUDY=$(dirname "$HERE")
NAME=$1; shift
# the study's environment must be active (README, "Running it")
export CUDA_VISIBLE_DEVICES=$U CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HERE/logs"
nvidia-smi --id=$U --query-gpu=timestamp,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu \
  --format=csv -lms 500 > "$HERE/logs/$NAME.smi.csv" 2>&1 &
SMI=$!
cd "$STUDY"
python "$@" 2>&1 | tee "$HERE/logs/$NAME.out"
rc=${PIPESTATUS[0]}
kill $SMI
exit $rc
