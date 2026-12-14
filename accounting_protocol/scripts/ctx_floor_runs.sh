#!/bin/bash
# ctx_floor_runs.sh GPU OUTDIR N [extra ctx_floor.py args]: context floor over process starts, N starts per
# module-loading mode, prealloc style, fixed limits (harness environment active)
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"
GPU=$1; OUT=$2; N=$3; shift 3
mkdir -p "$OUT"
for i in $(seq 1 "$N"); do
  for mode in EAGER LAZY; do
    if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
    CUDA_VISIBLE_DEVICES=$GPU CUDA_MODULE_LOADING=$mode python "$D/scripts/ctx_floor.py" \
      "$OUT/${mode}_$i.json" --style prealloc --limits "$@" 2>&1 | grep "context floor" | sed "s/^/$mode $i: /"
  done
done
