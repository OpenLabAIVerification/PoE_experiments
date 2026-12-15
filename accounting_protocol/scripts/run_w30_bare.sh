#!/bin/bash
# run_w30_bare.sh GPU [ROUNDS] [extra args]: the 30-minute workloads bare in vLLM's default configuration (V2 runner,
# async scheduling auto) on one free GPU (UUID or index): one discarded warm-up start, then ROUNDS (default 2) rounds,
# each one fresh process running both workloads. Rows: results/vllm_config/w30_default_r<k>/ (startup, summary,
# provenance, run.log with local paths replaced by placeholders, smi.csv: nvidia-smi every 500 ms). Needs the vLLM
# environment, VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1, HF_HUB_OFFLINE=1; POE_SCRATCH for the warm-up's output; ROWS: another
# folder for the rounds (development runs).
set -uo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"; cd "$D"
GPU=$1; ROUNDS=${2:-2}; shift; shift || true
if [ "${VLLM_NO_USAGE_STATS:-}" != 1 ] || [ "${DO_NOT_TRACK:-}" != 1 ]; then echo "STOP: vLLM usage reporting not off"; exit 3; fi
if [ -n "${VLLM_USE_V2_MODEL_RUNNER:-}" ]; then echo "STOP: VLLM_USE_V2_MODEL_RUNNER set (the default configuration leaves it to vLLM)"; exit 3; fi
export CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1
VCR=$(python -c "import vllm.envs as e; print(e.VLLM_CACHE_ROOT)"); VENV=$(python -c "import sys; print(sys.prefix)")
sanitize() { sed -e "s#${POE_MODEL_CACHE:-/nonexistent}#<POE_MODEL_CACHE>#g" -e "s#$VCR#<VLLM_CACHE_ROOT>#g" \
                 -e "s#${TMPDIR:-/tmp}#<TMPDIR>#g" -e "s#${POE_SCRATCH:-/nonexistent}#<POE_SCRATCH>#g" -e "s#$D#<STUDY>#g" \
                 -e "s#$VENV#<VLLM_ENV>#g" -e "s#${XDG_CACHE_HOME:-$HOME/.cache}#<XDG_CACHE_HOME>#g" -e "s#$HOME#<HOME>#g"; }
run() {   # name out role [args]
  local name=$1 out=$2 role=$3; shift 3
  if ! gpu_free "$GPU"; then echo "STOP: GPU busy before $name"; exit 3; fi
  sleep 30
  if ! gpu_free "$GPU"; then echo "STOP: GPU busy before $name"; exit 3; fi
  mkdir -p "$out"
  nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv -lms 500 > "$out/smi.csv" 2>&1 &
  local L=$!
  echo "== $(date -u +%H:%M:%S) UTC start $name"
  python scripts/vllm_w30_bare.py --config "$name" --out "$out" --role "$role" --bare --async-scheduling auto "$@" > "$out/run.raw.log" 2>&1; local rc=$?
  kill $L 2>/dev/null
  sanitize < "$out/run.raw.log" > "$out/run.log"; rm -f "$out/run.raw.log"
  echo "== $(date -u +%H:%M:%S) UTC end $name rc=$rc"
  if [ $rc -ne 0 ]; then echo "STOP: $name failed (rc $rc); see $out/run.log"; exit $rc; fi
}
run w30_default_warmup "$POE_SCRATCH/runs/w30/w30_default_warmup" "warm-up start (discarded): warms the compile cache" --warmup "$@"
for r in $(seq 1 "$ROUNDS"); do
  run "w30_default_r$r" "${ROWS:-results/vllm_config}/w30_default_r$r" "round $r of $ROUNDS (warm compile cache)" --round "r$r" "$@"
done
