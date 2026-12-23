"""Accounting Protocol v3 — Standalone Qwen3-32B FP8 vLLM engine & KV copy helpers (zero V2 imports)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import torch

from accounting_protocol.kernels import schedule_v3 as s3

MODEL = "Qwen/Qwen3-32B"
REV = "9216db5781bf21249d130ec9da846c4624c16137"
VLLM = "0.28.1rc1.dev472+gd9105ea80"

LAYERS, SLOT, BS, HIDDEN = s3.LAYERS, s3.SLOT, s3.BS, s3.HIDDEN
BLOCKS = s3.BLOCKS
CONTEXT, BATCH, STEP = s3.CONTEXT, s3.BATCH, s3.STEP
INGRESS_CHUNK, INGRESS_GATES = s3.INGRESS_CHUNK, 999

PROFILE = dict(
    model=MODEL,
    revision=REV,
    tokenizer_revision=REV,
    dtype="bfloat16",
    quantization="fp8_per_tensor",
    kv_cache_dtype="fp8",
    attention_backend="FLASH_ATTN",
    block_size=BS,
    max_model_len=CONTEXT,
    max_num_seqs=BATCH,
    max_num_batched_tokens=STEP,
    enable_prefix_caching=False,
    enable_chunked_prefill=True,
    disable_cascade_attn=True,
    seed=0,
    kv_cache_memory_bytes=BLOCKS * BS * LAYERS * SLOT,
)


UNIT_ENGINE_OVERRIDES = {
    "prefill": dict(
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        compilation_config={"cudagraph_mode": "NONE"},
    ),
    "decode": dict(
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 48, 64]},
    ),
}


def unit_profile(unit: str | None = None) -> dict:
    """Return canonical vLLM engine profile for a worker role (tight per-unit VRAM budget)."""
    base = dict(PROFILE)
    if unit in UNIT_ENGINE_OVERRIDES:
        base.update(UNIT_ENGINE_OVERRIDES[unit])
    return base


def runner_of(llm):
    return llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner


def close_llm(llm) -> None:
    core = llm.llm_engine.engine_core.engine_core
    core.shutdown()
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()


def open_engine(
    unit: str | None = None,
    *,
    baseline: bool = False,
    connector: bool = True,
    engine_profile: dict | None = None,
):
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("set VLLM_ENABLE_V1_MULTIPROCESSING=0 for in-process V1 worker")
    if baseline:
        os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    else:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import vllm
    if not vllm.__version__.startswith(VLLM):
        raise RuntimeError(f"review worker API for vLLM {vllm.__version__}, expected {VLLM}")
    prof = dict(engine_profile) if engine_profile is not None else unit_profile(unit)
    opts = {} if baseline else {"async_scheduling": False}
    if connector:
        opts["kv_transfer_config"] = dict(
            kv_connector="HostKVConnectorV3",
            kv_connector_module_path="accounting_protocol.live.transfer_v3",
            kv_role="kv_both",
        )
    return vllm.LLM(**prof, **opts)


def pool_view(caches) -> torch.Tensor:
    tensors = [caches[f"model.layers.{i}.self_attn.attn"] for i in range(LAYERS)]
    storage = tensors[0].untyped_storage()
    stride = BLOCKS * BS * SLOT
    if storage.nbytes() != LAYERS * stride:
        raise ValueError(f"KV pool size {storage.nbytes()}, expected {LAYERS * stride}")
    for i, t in enumerate(tensors):
        if (
            tuple(t.shape) != (BLOCKS, 8, 16, 256)
            or t.stride() != (32768, 256, 2048, 1)
            or t.dtype != torch.uint8
            or not t.is_cuda
            or t.data_ptr() != storage.data_ptr() + i * stride
        ):
            raise ValueError(f"unsupported layer {i} of LBNHC pool: {t.shape} {t.stride()} {t.dtype}")
    return torch.empty(0, dtype=torch.uint8, device="cuda").set_(storage).view(LAYERS, -1, SLOT)


def pool(llm) -> torch.Tensor:
    ctx = llm.llm_engine.vllm_config.compilation_config.static_forward_context
    return pool_view({name: layer.kv_cache for name, layer in ctx.items() if hasattr(layer, "kv_cache")})


def corpus(llm) -> np.ndarray:
    root = Path(__file__).resolve().parent.parent.parent / "common" / "corpus"
    tok = llm.get_tokenizer()
    return np.concatenate([
        np.asarray(tok.encode(f.read_text(), add_special_tokens=False), np.int32)
        for f in sorted(root.glob("*.txt"))
    ])


def chunks(n: int, chunk: int):
    if not chunk:
        return [(0, n)] if n else []
    return [(a, min(a + chunk, n)) for a in range(0, n, chunk)]


def chunk_pieces(lengths, chunk: int):
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)].tolist()
    for k, (a, b) in enumerate(chunks(offsets[-1], chunk), 1):
        yield k, [
            (p, lo - offsets[p], hi - offsets[p])
            for p in range(len(lengths))
            for lo, hi in [(max(a, offsets[p]), min(b, offsets[p + 1]))]
            if lo < hi
        ]


def ingress_gates(n: int, chunk: int):
    return range(1, min(len(chunks(n, chunk)), INGRESS_GATES) + 1) if chunk else range(0)


def runs(slots):
    if len(slots):
        offsets = np.r_[0, np.flatnonzero(np.diff(slots) != 1) + 1, len(slots)].tolist()
        for i, j in zip(offsets, offsets[1:]):
            yield i, int(slots[i]), j - i


_copy = None


def copy_slots(dst, di: int, src, si: int, count: int, layers: int = LAYERS) -> None:
    global _copy
    if _copy is None:
        lib = ctypes.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        _copy = lib.cudaMemcpy2DAsync
        _copy.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
        ]
        _copy.restype = ctypes.c_int
    if not (
        dst.is_cuda != src.is_cuda
        and (src if dst.is_cuda else dst).is_pinned()
        and 0 <= layers <= min(len(dst), len(src))
        and count > 0
    ):
        raise ValueError("expected GPU and pinned host arrays")
    for x, i in ((dst, di), (src, si)):
        if i < 0 or i + count > x.shape[1] or x.dtype != torch.uint8 or x.stride()[1:] != (SLOT, 1) or x.shape[2] != SLOT:
            raise ValueError("invalid KV copy")
    rc = _copy(
        dst.data_ptr() + di * SLOT, dst.stride(0),
        src.data_ptr() + si * SLOT, src.stride(0),
        count * SLOT, layers, 1 if dst.is_cuda else 2,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"cudaMemcpy2DAsync failed ({rc})")
