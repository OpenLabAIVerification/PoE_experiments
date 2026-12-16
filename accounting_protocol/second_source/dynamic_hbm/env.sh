# Source from bash. No installs, and all writable caches live inside this project.
export POE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TMPDIR="$POE_DIR/scratch" TMP="$POE_DIR/scratch" TEMP="$POE_DIR/scratch"
mkdir -p "$POE_DIR"/{scratch,build,logs,cache}
export XDG_CACHE_HOME="$POE_DIR/cache" PIP_CACHE_DIR="$POE_DIR/cache/pip" UV_CACHE_DIR="$POE_DIR/cache/uv"
export HF_HOME="$POE_DIR/cache/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$POE_DIR/cache/triton" CUDA_CACHE_PATH="$POE_DIR/cache/cuda" TORCH_EXTENSIONS_DIR="$POE_DIR/cache/extensions" TORCHINDUCTOR_CACHE_DIR="$POE_DIR/cache/inductor"
export VLLM_CACHE_ROOT="$POE_DIR/cache/vllm" VLLM_CONFIG_ROOT="$POE_DIR/cache/vllm_config" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$POE_DIR/src:$POE_DIR"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export POE_PYTHON="${POE_PYTHON:-$(command -v python3)}"
export PATH="$(dirname "$POE_PYTHON"):$PATH"
export VLLM_RPC_BASE_PATH="$POE_DIR/scratch" VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}" TORCH_HOME="$POE_DIR/cache/torch" FLASHINFER_WORKSPACE_BASE="$POE_DIR/cache/flashinfer"
export PLAYWRIGHT_BROWSERS_PATH="$POE_DIR/cache/playwright" RUFF_CACHE_DIR="$POE_DIR/cache/ruff"
