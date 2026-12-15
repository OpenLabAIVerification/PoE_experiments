#!/bin/bash
# run_replay_tests.sh GPU NAME...: short runs of scripts/run_replay.py (honest and cheating provers), each proved then
# verified on the same GPU, every challenge verified, into runs/replay_v1/tests/NAME. Names: q_prefill (prefill mixed,
# 30 steps, 5 Hz), q_decode (decode mixed, 1,000 steps, kv_age 0 so that resets and restores occur, 2 Hz), c_keep,
# c_unannounced, c_hide, c_garbage (prefill mixed, 12 steps, 20 Hz, the cheat at step 5), c_keep_decode (decode
# mixed, kv_age 0, 400 steps, 5 Hz, keep at step 292, whose boundary resets 1,364 slots). GPU: an index; its UUID
# goes to CUDA_VISIBLE_DEVICES and is not recorded. Harness environment (.venv-gpu) active.
set -uo pipefail
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"; cd "$D"
GPU=$1; shift
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
P=results/vllm_trace_v1_w30_prefill; Q=results/vllm_trace_v1_w30_decode
for name in "$@"; do
  case $name in
    q_prefill) args="--trace $P --workload mixed --steps 30 --rate 5";;
    q_decode) args="--trace $Q --workload mixed --steps 1000 --kv-age 0 --rate 2";;
    c_keep|c_unannounced|c_hide|c_garbage) args="--trace $P --workload mixed --steps 12 --rate 20 --cheat ${name#c_} --cheat-at 5";;
    c_keep_decode) args="--trace $Q --workload mixed --steps 400 --kv-age 0 --rate 5 --cheat keep --cheat-at 292";;
    *) echo "unknown test $name"; exit 2;;
  esac
  if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
  OUT=runs/replay_v1/tests/$name; rm -rf "$OUT"
  python scripts/run_replay.py prove "$OUT" $args > "$OUT.prove.out" 2>&1 || { echo "== $name: prove failed"; exit 4; }
  python scripts/run_replay.py verify "$OUT" > "$OUT.verify.out" 2>&1 || { echo "== $name: verify failed"; exit 4; }
  echo "== $(date -u +%H:%M:%S) UTC $name: $(grep -h verdict "$OUT/verify.log" | cut -c1-220)"
done
