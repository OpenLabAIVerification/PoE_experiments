#!/bin/bash
# Correctness runs with the real decoder: s2w (load-time check of every panel + post-run check against the
# checkpoint), copy, plain (batched), plain (solo: each prompt alone).
cd "$(dirname "$0")"
export S2W_DECODER=real S2W_PANEL_MIB=${S2W_PANEL_MIB:-0:32,1024:64}
T=${1:-correct}
S2W_VERIFY=1 ./run_gpu.sh ${T}_s2w python bench.py --mode s2w --task correct --postcheck --out results/raw/${T}_s2w || exit $?
./run_gpu.sh ${T}_copy python bench.py --mode copy --task correct --out results/raw/${T}_copy || exit $?
./run_gpu.sh ${T}_plain python bench.py --mode plain --task correct --out results/raw/${T}_plain || exit $?
./run_gpu.sh ${T}_plain_solo python bench.py --mode plain --task correct --solo --out results/raw/${T}_plain_solo || exit $?
echo "correctness runs done"
