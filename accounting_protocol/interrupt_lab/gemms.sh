#!/usr/bin/env bash
# Only isolated projection microbenchmarks. Use one already allocated device.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${GPU:?set GPU to the allocated device index}"
: "${POE_BOARD_LABEL:?set the anonymized board label}"
: "${POE_MODEL_CACHE:?set the cache for live/job.sh}"
: "${POE_SCRATCH:?set the private working directory}"
unset B3K_DB
export MAX_JOBS=${MAX_JOBS:-4}
root=$(mktemp -d "$POE_SCRATCH/gemms-XXXXXXXX")
echo "Writing rows to $root"

gemm_check() {
    local name=$1 script=$2
    shift 2
    live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
        python -u "interrupt_lab/$area/$script.py" "$POE_INTERRUPT_ROWS/$name.json" "$@"
}
gemm_measure() {
    local name=$1 script=$2
    shift 2
    live/job.sh "$GPU" python -u "interrupt_lab/$area/$script.py" "$POE_INTERRUPT_ROWS/$name.json" "$@"
}

area=interval
export POE_INTERRUPT_ROWS="$root/$area"
mkdir "$POE_INTERRUPT_ROWS"
gemm_check imcheck01 run --small --variant mma3
gemm_measure im01 run --variant mma3
gemm_check ilcheck01 run --small --variant late
gemm_measure il01 run --variant late
gemm_check itcheck01 run --module direct --variant tail --periods 2 4 --small
gemm_measure it01 run --module direct --variant tail --periods 2 4
gemm_check ixcheck02 run --module direct --variant linear --periods 2 4 --small
gemm_measure ix02 run --module direct --variant linear --periods 2 4
gemm_measure it02 run --module direct --variant tail --periods 2 --rounds 61 --trials 256
python interrupt_lab/interval/tables.py

area=vocab
export POE_INTERRUPT_ROWS="$root/$area"
mkdir "$POE_INTERRUPT_ROWS"
gemm_measure vid01 identify
gemm_check vbcheck01 bench --check
gemm_measure vb01 bench
blocked=(--impl blocked --groups 1 6 --sizes 2 15 23 27)
gemm_check vtcheck01 bench --check "${blocked[@]}"
gemm_measure vt01 bench "${blocked[@]}" --rounds 15 --trials 24
gemm_check vrcheck02 replay --check
gemm_measure vr01 replay

gemm_pair() {
    local label=$1 script=$2
    shift 2
    gemm_check "${label}check01" "$script" "$@" --check
    gemm_measure "${label}01" "$script" "$@"
}
gemm_pair vs replay --module relay --variants s32 s64 s128 s4 wide narrow
gemm_pair vm replay --module bulk --variants a b c d e f g h
gemm_pair vp replay --module pipeline --variants u v w x y z j k l m
gemm_pair vall replay --module pipeline --variants k v \
    --sizes 4 24 17 26 10 19 16 6 13 1 18 14 9 25 11 8 7 21 5 20 3 22 12 15 27 2 23 \
    --seed 21567 --trials 64 --rounds 31
probe=(--sizes 27 2 23 15 --seed 4871 --trials 96 --rounds 61)
gemm_pair vw watch --module stride --variants k p8 p4 n32 n16 n8 "${probe[@]}"
gemm_pair vq watch --module sparse --variants k q32 q64 q128 r64 r128 "${probe[@]}"
gemm_pair vlong watch --module stride --variants k \
    --sizes 5 18 2 17 1 11 19 24 6 22 21 9 20 26 10 27 3 12 13 7 15 16 25 4 14 23 8 \
    --seed 7883 --trials 96 --rounds 241
gemm_pair vg watch --module shared --variants k g3 g4 g6 g7 w3 w4 "${probe[@]}"
gemm_check vacheck02 ablate --check
gemm_measure va01 ablate
python interrupt_lab/vocab/tables.py
