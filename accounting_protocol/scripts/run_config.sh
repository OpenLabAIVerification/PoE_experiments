#!/bin/bash
# run_config.sh GPU NAME [vllm_memory.py args...]: one vLLM configuration on one free GPU (UUID or index), with an
# nvidia-smi log. Needs the vLLM 0.28.1 environment active, with usage reporting off (VLLM_NO_USAGE_STATS=1,
# DO_NOT_TRACK=1) and HF_HUB_OFFLINE=1.
set -uo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"
GPU=$1; NAME=$2; shift 2
if [ "${VLLM_NO_USAGE_STATS:-}" != 1 ] || [ "${DO_NOT_TRACK:-}" != 1 ]; then echo "STOP: vLLM usage reporting not off"; exit 3; fi
python -c "import vllm" 2>/dev/null || { echo "STOP: no vLLM in this environment"; exit 3; }
if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
OUT=${RUNS_DIR:-$D/runs}/$NAME; mkdir -p "$OUT"     # RUNS_DIR: another output root
export CUDA_VISIBLE_DEVICES=$GPU
nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv -lms 500 > "$OUT/smi.csv" 2>&1 &
L=$!
echo "== $(date -u +%H:%M:%S) UTC start $NAME"
python "$D/scripts/vllm_memory.py" --config "$NAME" --out "$OUT" "$@" > "$OUT/run.log" 2>&1; rc=$?
kill $L 2>/dev/null
echo "== $(date -u +%H:%M:%S) UTC end $NAME rc=$rc"
exit $rc
