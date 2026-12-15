#!/bin/bash
# run_trace_unit.sh GPU UNIT [extra args]: the tracing run of one emulated unit of disaggregated serving (UNIT prefill
# or decode; scripts/vllm_trace_v1.py --workloads w30 --unit UNIT) on one free GPU (UUID or index). Rows:
# results/vllm_trace_v1_w30_<UNIT>/ (vllm_trace_v1.py's files, run.log with local paths replaced by placeholders,
# smi.csv: nvidia-smi every 500 ms). Needs the vLLM environment, VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1,
# HF_HUB_OFFLINE=1; ROWS: another folder for the rows (development runs).
set -uo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"; cd "$D"
GPU=$1; UNIT=$2; shift 2
case "$UNIT" in prefill|decode) ;; *) echo "STOP: UNIT is prefill or decode"; exit 3;; esac
if [ "${VLLM_NO_USAGE_STATS:-}" != 1 ] || [ "${DO_NOT_TRACK:-}" != 1 ]; then echo "STOP: vLLM usage reporting not off"; exit 3; fi
if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
export CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1
VCR=$(python -c "import vllm.envs as e; print(e.VLLM_CACHE_ROOT)"); VENV=$(python -c "import sys; print(sys.prefix)")
sanitize() { sed -e "s#${POE_MODEL_CACHE:-/nonexistent}#<POE_MODEL_CACHE>#g" -e "s#$VCR#<VLLM_CACHE_ROOT>#g" \
                 -e "s#${TMPDIR:-/tmp}#<TMPDIR>#g" -e "s#${POE_SCRATCH:-/nonexistent}#<POE_SCRATCH>#g" -e "s#$D#<STUDY>#g" \
                 -e "s#$VENV#<VLLM_ENV>#g" -e "s#${XDG_CACHE_HOME:-$HOME/.cache}#<XDG_CACHE_HOME>#g" -e "s#$HOME#<HOME>#g"; }
OUT=${ROWS:-results}/vllm_trace_v1_w30_$UNIT
mkdir -p "$OUT"
nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv -lms 500 > "$OUT/smi.csv" 2>&1 &
L=$!
echo "== $(date -u +%H:%M:%S) UTC start $UNIT"
python scripts/vllm_trace_v1.py --out "$OUT" --workloads w30 --unit "$UNIT" --fingerprint 200 --spot 100 "$@" \
    > "$OUT/run.raw.log" 2>&1; rc=$?
kill $L 2>/dev/null
sanitize < "$OUT/run.raw.log" > "$OUT/run.log"; rm -f "$OUT/run.raw.log"
echo "== $(date -u +%H:%M:%S) UTC end $UNIT rc=$rc"
exit $rc
