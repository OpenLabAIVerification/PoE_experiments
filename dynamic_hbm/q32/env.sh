# Source from anywhere. Keep generated files under this copy of the study.
if [[ -n "${POE_VLLM_VENV:-}" ]]; then
    export POE_PYTHON="$POE_VLLM_VENV/bin/python"
fi
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export Q32="$POE_DIR/q32"
export BLAKE3_C_DIR="${BLAKE3_C_DIR:-$Q32/standalone/vendor/blake3}"
export PYTHONPATH="$Q32/src:$PYTHONPATH"
export POE_MODEL="${POE_MODEL_32:-${POE_MODEL_CACHE:+$POE_MODEL_CACHE/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137}}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
export PYTHONUNBUFFERED=1
export RAY_TMPDIR="$POE_DIR/scratch/ray" MPLCONFIGDIR="$POE_DIR/cache/matplotlib"
export NUMBA_CACHE_DIR="$POE_DIR/cache/numba" NCCL_DEBUG=WARN
mkdir -p "$POE_DIR"/{logs,scratch,private}/q32
chmod 700 "$POE_DIR/private/q32"
