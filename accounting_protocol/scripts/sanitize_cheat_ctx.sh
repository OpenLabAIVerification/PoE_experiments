#!/bin/bash
# sanitize_cheat_ctx.sh GPU: compute-sanitizer gate for src/cheat_ctx.py's module (1 MiB array): memcheck, racecheck,
# synccheck (harness environment active; SANITIZER defaults to compute-sanitizer on the PATH)
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"
GPU=$1; SANITIZER=${SANITIZER:-compute-sanitizer}
for tool in memcheck racecheck synccheck; do
  if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
  echo "== $tool"
  CUDA_VISIBLE_DEVICES=$GPU $SANITIZER --tool $tool --target-processes all python "$D/scripts/cheat_ctx_test.py" 1 2>&1 | grep -v Warning | tail -4
done
