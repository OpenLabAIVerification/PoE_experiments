"""Machine-specific locations, each a placeholder: an environment variable with no default (as the repository's
common/paths.py). If a variable is unset, the code stops with a message that names it.

  POE_MODEL_CACHE  the Hugging Face hub cache that holds the Qwen3-32B snapshot (revision REV below)
  POE_SCRATCH      a local disk for kernel builds and large outputs (builds go to <POE_SCRATCH>/build/)
The recorded vLLM trace the harness replays is part of the study: results/vllm_trace_v1 (the tracing run on real
vLLM, trace_dir). The harness rows made before it replayed the earlier recording, which their commands name
(--trace runs/trace_graphs_r2: results/vllm_trace).
"""
import os
import sys

STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the study folder (src/, scripts/, results/)
MODEL = "Qwen/Qwen3-32B"
REV = "9216db5781bf21249d130ec9da846c4624c16137"

VARS = {
    "POE_MODEL_CACHE": "the Hugging Face hub cache with the Qwen3-32B snapshot (e.g. ~/.cache/huggingface/hub)",
    "POE_SCRATCH": "a local disk for kernel builds and large outputs",
}


def need(var):
    v = os.environ.get(var)
    if not v:
        sys.exit(f"set {var}: {VARS[var]}")
    return v


def model_snapshot():
    return os.path.join(need("POE_MODEL_CACHE"), "models--" + MODEL.replace("/", "--"), "snapshots", REV)


def build_dir(name):
    d = os.path.join(need("POE_SCRATCH"), "build", name)
    os.makedirs(d, exist_ok=True)
    return d


def trace_dir():
    return os.path.join(STUDY, "results", "vllm_trace_v1")
