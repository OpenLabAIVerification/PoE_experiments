#!/bin/bash
# Build the S2-64 kernels: nvcc 13.4 -> sm_90a SASS cubin (no PTX; the driver is CUDA 13.2), plus SASS listing and
# ptxas resource usage. Output: build/s2w.cubin (loaded by the s2w package), build/s2w.sass, build/ptxas.txt.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
: "${POE_SCRATCH:?POE_SCRATCH is not set. It must point to a local disk for large intermediate outputs; see the Placeholders section of the repository README.md}"
export TMPDIR="$POE_SCRATCH/tmp"; mkdir -p "$TMPDIR"
NVCC=nvcc                                     # CUDA 13.4 on PATH
mkdir -p "$D/build"
$NVCC -arch=sm_90a -cubin -O3 -lineinfo -Xptxas=-v -std=c++17 -o "$D/build/s2w.cubin.tmp" "$D/kernels/s2w.cu" \
  2> "$D/build/ptxas.txt" || { cat "$D/build/ptxas.txt"; exit 1; }
mv "$D/build/s2w.cubin.tmp" "$D/build/s2w.cubin"
cuobjdump -sass "$D/build/s2w.cubin" > "$D/build/s2w.sass"
sha256sum "$D/kernels/s2w.cu" "$D/build/s2w.cubin" > "$D/build/sha256.txt"
awk "/Compiling entry function/ {match(\$0, /'[^']+'/); n=substr(\$0, RSTART+1, RLENGTH-2)} /bytes stack frame/ {st=\$0; sub(/.*: +/, \"\", st)} /Used [0-9]+ registers/ {u=\$0; sub(/.*: +/, \"\", u); printf \"%-20s %s | %s\\n\", n, u, st}" \
  "$D/build/ptxas.txt" > "$D/build/resources.txt"
cat "$D/build/resources.txt"
