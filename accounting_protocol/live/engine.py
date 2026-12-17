"""The shared FP8 engine profile, corpus and benchmark transfer path."""
import ctypes
import os
from pathlib import Path

import numpy as np
import torch

import paths

LAYERS, SLOT, BS, HIDDEN = 64, 2048, 16, 5120
BLOCKS = 24576
CONTEXT, BATCH, STEP = 32768, 256, 8192
VLLM = "0.28.1rc1.dev472+gd9105ea80"
PROFILE = dict(model=paths.MODEL, revision=paths.REV, tokenizer_revision=paths.REV,
               dtype="bfloat16", quantization="fp8_per_tensor", kv_cache_dtype="fp8",
               attention_backend="FLASH_ATTN", block_size=BS, max_model_len=CONTEXT,
               max_num_seqs=BATCH, max_num_batched_tokens=STEP, enable_prefix_caching=False,
               enable_chunked_prefill=True, disable_cascade_attn=True, seed=0,
               kv_cache_memory_bytes=BLOCKS * BS * LAYERS * SLOT)


def open_engine(*, baseline=False, connector=True):
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("run in-process via job.sh")
    if baseline:
        os.environ.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    else:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import vllm
    if not vllm.__version__.startswith(VLLM):
        raise RuntimeError(f"review the worker API for vLLM {vllm.__version__}, expected {VLLM}")
    opts = {} if baseline else {"async_scheduling": False}
    if connector:
        opts["kv_transfer_config"] = dict(kv_connector="HostKVConnector",
                                          kv_connector_module_path="transfer", kv_role="kv_both")
    return vllm.LLM(**PROFILE, **opts)


def pool_view(caches):
    """The actual model's allocation in physical order, with no repack."""
    tensors = [caches[f"model.layers.{i}.self_attn.attn"] for i in range(LAYERS)]
    storage = tensors[0].untyped_storage()
    stride = BLOCKS * BS * SLOT
    if storage.nbytes() != LAYERS * stride:
        raise ValueError(f"KV pool size {storage.nbytes()}, expected {LAYERS * stride}")
    for i, t in enumerate(tensors):
        if (tuple(t.shape) != (BLOCKS, 8, 16, 256) or t.stride() != (32768, 256, 2048, 1)
                or t.dtype != torch.uint8 or not t.is_cuda or t.data_ptr() != storage.data_ptr() + i * stride):
            raise ValueError(f"unsupported layer {i} of LBNHC pool: {t.shape} {t.stride()} {t.dtype}")
    return torch.empty(0, dtype=torch.uint8, device="cuda").set_(storage).view(LAYERS, -1, SLOT)


def pool(llm):
    ctx = llm.llm_engine.vllm_config.compilation_config.static_forward_context
    return pool_view({name: layer.kv_cache for name, layer in ctx.items() if hasattr(layer, "kv_cache")})


def corpus(llm):
    """Real prose tokenized once, outside the measurement."""
    root = Path(paths.STUDY).parent / "common" / "corpus"
    tok = llm.get_tokenizer()
    return np.concatenate([np.asarray(tok.encode(f.read_text(), add_special_tokens=False), np.int32)
                           for f in sorted(root.glob("*.txt"))])


# Incoming KV (a decode unit's received prompt KV) is copied in chunks of INGRESS_CHUNK rows (one row: one slot, all
# layers), the step's received rows taken in announced row order, with a pause gate after each chunk: gate k
# (1 <= k <= INGRESS_GATES, SPEC 6.3: no layer written yet, position k) follows rows [0, k*chunk). The size used is
# stated in the public record (engine.ingress_chunk; absent: 0, one copy and no such gates).
INGRESS_CHUNK, INGRESS_GATES = 256, 999


def chunks(n, chunk):
    """Row ranges [a, b) of a step's n received rows, one per chunk (chunk 0: a single range)."""
    if not chunk:
        return [(0, n)] if n else []
    return [(a, min(a + chunk, n)) for a in range(0, n, chunk)]


def chunk_pieces(lengths, chunk):
    """Per chunk k (from 1): the pieces (part, start, stop) of the parts' rows it covers, rows counted within each
    part; the parts are the step's received requests in announced order, of the given lengths."""
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)].tolist()
    for k, (a, b) in enumerate(chunks(offsets[-1], chunk), 1):
        yield k, [(p, lo - offsets[p], hi - offsets[p]) for p in range(len(lengths))
                  for lo, hi in [(max(a, offsets[p]), min(b, offsets[p + 1]))] if lo < hi]


def ingress_gates(n, chunk):
    """The incoming-KV gates of a step with n received rows."""
    return range(1, min(len(chunks(n, chunk)), INGRESS_GATES) + 1) if chunk else range(0)


def runs(slots):
    """Sequential slot ranges in input order. Return source, physical slot and count."""
    if len(slots):
        offsets = np.r_[0, np.flatnonzero(np.diff(slots) != 1) + 1, len(slots)].tolist()
        for i, j in zip(offsets, offsets[1:]):
            yield i, int(slots[i]), j - i


_copy = None


def copy_slots(dst, di, src, si, count, layers=LAYERS):
    """Strided, asynchronous PCIe copy. Avoid a 1–3 GiB GPU staging tensor."""
    global _copy
    if _copy is None:
        lib = ctypes.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        _copy = lib.cudaMemcpy2DAsync
        _copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                          ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        _copy.restype = ctypes.c_int
    if not (dst.is_cuda != src.is_cuda and (src if dst.is_cuda else dst).is_pinned()
            and 0 <= layers <= min(len(dst), len(src)) and count > 0):
        raise ValueError("expected GPU and pinned host arrays")
    for x, i in ((dst, di), (src, si)):
        if (i < 0 or i + count > x.shape[1] or x.dtype != torch.uint8
                or x.stride()[1:] != (SLOT, 1) or x.shape[2] != SLOT):
            raise ValueError("invalid KV copy")
    rc = _copy(dst.data_ptr() + di * SLOT, dst.stride(0), src.data_ptr() + si * SLOT, src.stride(0),
               count * SLOT, layers, 1 if dst.is_cuda else 2, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"cudaMemcpy2DAsync failed ({rc})")
