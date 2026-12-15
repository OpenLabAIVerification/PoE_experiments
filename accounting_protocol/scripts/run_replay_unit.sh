#!/bin/bash
# run_replay_unit.sh GPU UNIT WORKLOAD [SAMPLE]: the revision of 2026-12-15 (night) on one unit's trace: the prover
# (scripts/run_replay.py prove, the unit's kv_age, witness at 1 Hz), then the verifier on the same GPU (verify; every
# challenge, or a random sample of SAMPLE), into runs/replay_v1/UNIT_WORKLOAD, with an nvidia-smi log of each. GPU: an
# index; the GPU's UUID goes to CUDA_VISIBLE_DEVICES and is not recorded. Harness environment (.venv-gpu) active.
set -uo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"; cd "$D"
GPU=$1; UNIT=$2; W=$3; SAMPLE=${4:-}
OUT=runs/replay_v1/${UNIT}_$W
if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
for mode in prove verify; do
  nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu \
    --format=csv -lms 500 > "$OUT/smi_$mode.csv" 2>&1 &
  L=$!
  echo "== $(date -u +%H:%M:%S) UTC start $mode $UNIT $W"
  if [ $mode = prove ]; then
    python scripts/run_replay.py prove "$OUT" --trace results/vllm_trace_v1_w30_$UNIT --workload "$W" --rate 1 \
      > "$OUT/prove.out" 2>&1; rc=$?
  else
    python scripts/run_replay.py verify "$OUT" ${SAMPLE:+--sample $SAMPLE} > "$OUT/verify.out" 2>&1; rc=$?
  fi
  kill $L 2>/dev/null
  echo "== $(date -u +%H:%M:%S) UTC end $mode rc=$rc: $(grep -h 'verdict\|^prover:' "$OUT/$mode.out" | cut -c1-160)"
  [ $rc = 0 ] || exit $rc
done
