#!/bin/bash
# setup_batch.sh GPU [NAME [extra run_harness.py args]]: setup-only harness runs (image, account check) into
# runs/NAME/ (default setup), one after another, GPU check before each (harness environment active). GPU: nvidia-smi
# index; the run selects the card by its UUID (read here, not written anywhere). Profiles: auto (account.select: the
# profile measured for the run's configuration, extra args included); default_m160 is a test of the check itself (no
# allocation-free setup, 160 MiB margin: no profile holds for it), so it names one with --profile-mismatch-test.
D=$(cd "$(dirname "$0")/.." && pwd); source "$D/scripts/gpu_free.sh"; cd "$D"
GPU=$1; NAME=${2:-setup}; shift; [ $# -gt 0 ] && shift
COMMON="--quick --elements 128 --mid 1 --ws-chain --kind lane128 --setup-only $*"
P1="--prealloc --limits --margin-mib 4 --account-profile auto"
run() {  # name loading args...
  name=$1; mode=$2; shift 2
  if ! gpu_free "$GPU"; then echo "STOP: GPU busy"; exit 3; fi
  CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU") CUDA_MODULE_LOADING=$mode python scripts/run_harness.py runs/$NAME/$name $COMMON "$@" > logs/${NAME}_$name.out 2>&1
  echo "== $name (rc $?)"; grep -E "memory at setup|account check|Traceback|Error" logs/${NAME}_$name.out | cut -c1-420
}
mkdir -p runs/$NAME logs
run honest_1 LAZY $P1
run honest_2 LAZY $P1
run cheat_devarray256 LAZY $P1 --cheat-ctx devarray:256
run cheat_stack256 LAZY $P1 --cheat-ctx stack:256
run cheat_devarray64 LAZY $P1 --cheat-ctx devarray:64
run eager_honest EAGER $P1
run default_m160 LAZY --account-profile h100nvl_prealloc_lazy_stack1k --profile-mismatch-test
