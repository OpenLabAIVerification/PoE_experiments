#!/bin/bash
# sanitize_all.sh GPU [LOGDIR]: compute-sanitizer (memcheck, racecheck, synccheck) on every custom kernel at reduced
# size (src/b3k.py self-test, the challenge kernels against their host replay, the pause gate), then the context-cheat
# module; summary row results/sanitizer.json. Harness environment active; SANITIZER defaults to compute-sanitizer.
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"; cd "$D"
GPU=$1; L=${2:-logs/sanitize}; SAN=${SANITIZER:-compute-sanitizer}
mkdir -p "$L" runs/sanitize
export CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1
for tool in memcheck racecheck synccheck; do
  for t in "b3k python src/b3k.py" "chal python scripts/chal_test.py small 0 16 1" \
           "chal_kb python scripts/chal_kb_test.py runs/sanitize/chal_kb_$tool --small" "gate python scripts/gate_test.py sanitize"; do
    set -- $t; k=$1; shift
    if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
    echo "== sanitizer $tool $k"
    timeout 1800 $SAN --tool $tool --error-exitcode 9 "$@" > "$L/${k}_$tool.out" 2>&1; echo "rc $?" >> "$L/${k}_$tool.out"
  done
done
scripts/sanitize_cheat_ctx.sh "$GPU" > "$L/cheat_ctx.out" 2>&1
python scripts/sanitizer_summary.py "$L" results/sanitizer.json
