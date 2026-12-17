#!/usr/bin/env bash
# One local job per idle device. Index is the index in nvidia-smi.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/gpu_free.sh
dev=$1; shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$dev" --query-gpu=uuid --format=csv,noheader)"
mkdir -p "${POE_SCRATCH:?}"
exec 9>"$POE_SCRATCH/live-lock-$dev"
flock -n 9 || { echo "device reserved"; exit 2; }
gpu_free "$CUDA_VISIBLE_DEVICES" || { echo "device busy"; exit 2; }
export POE_JOB_ID="${SLURM_JOB_ID:-local-$(date -u +%Y%m%d-%H%M%S)-$$}"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 HF_HUB_CACHE="${POE_MODEL_CACHE:?}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$PWD/live:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST=9.0 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
echo "job $POE_JOB_ID"
exec "$@"
