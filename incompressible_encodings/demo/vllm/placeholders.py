"""Machine-specific locations of the vLLM demo. Each one is an environment variable with no default, read the way
common/paths.py reads its placeholders: if it is unset, the code stops with a message that names it. README.md
("Running it") lists them; run_gpu.sh checks its own (S2W_VLLM_ENV, S2W_GPU_UUID, POE_SCRATCH) the same way.
"""
import os

VARS = {
    "POE_MODEL_CACHE": "the Hugging Face hub cache that holds the Qwen/Qwen3-32B snapshot (e.g. ~/.cache/huggingface/hub)",
}


def get(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. It must point to {VARS[name]}; see 'Running it' in README.md.")
    return value
