"""Interruptible FP8 prefill inside vLLM's opaque attention op.

The worker writes the entire layer's KV before this op. Each pass reads
only the prefix ending at its last query. A gate separates the interruptible
pass from replay of exactly those tiles whose epilogue was suppressed.
"""
from collections import Counter
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import engine
import fa3_replay
import rowmeta


FA3 = Path(__file__).resolve().parents[1] / "fa3_stop"
SOURCES = [FA3 / f for f in ("build.py", "schedule.py", "one_wave.py", "launch.cu", "stop.cuh")]
CHUNK = 256
HEADS = 64
ROW = HEADS * 128


def _generator(name):
    spec = importlib.util.spec_from_file_location("_live_fa3_" + name, FA3 / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sources():
    # The benchmark scripts use sibling imports. Isolate those generic
    # module names from the installed worker and from other experiments.
    build = _generator("build")
    with patch.dict(sys.modules, build=build):
        sys.modules["schedule"] = _generator("schedule")
        one_wave = _generator("one_wave")
    path = build.tree()
    files = one_wave.sources(path, "combined")
    # The live allocation is LBNHC. In the benchmark H and N are reversed.
    # Q/K/V descales are separate broadcast scalars in the live model.
    launch = files["launch.cu"]
    for old, new in (
        ("std::array<U, 12>", "std::array<U, 14>"),
        ("queries < 9", "queries < 1"),
        ("pages > 2568", f"pages > {engine.BLOCKS}"),
        ("p.k_row_stride = p.v_row_stride = 256;", "p.k_row_stride = p.v_row_stride = 8 * 256;"),
        ("p.k_head_stride = p.v_head_stride = 16 * 256;", "p.k_head_stride = p.v_head_stride = 256;"),
        ("p.q_descale_ptr = p.k_descale_ptr = p.v_descale_ptr = (float*)a[5];",
         "p.q_descale_ptr = (float*)a[5];\n    p.k_descale_ptr = (float*)a[12];\n    p.v_descale_ptr = (float*)a[13];"),
    ):
        launch = build.once(launch, old, new)
    files["launch.cu"] = launch
    return build, path, files


def compile_live():
    # build.module keys the private scratch directory by the complete
    # generated sources, compiler and flags, including our live binding.
    build, path, files = sources()
    return build.module(path, files)


def partition(offsets, lengths):
    """Return (request, first packed row, query count, visible KV length)."""
    if len(offsets) != len(lengths) + 1 or offsets[0] != 0:
        raise ValueError("offsets")
    parts = []
    for i, keys in enumerate(lengths):
        first, end = offsets[i], offsets[i + 1]
        if end < first or not end - first <= keys <= engine.CONTEXT:
            raise ValueError("lengths")
        # A chunk starts on the same packed-GQA tile as in the original
        # request. Its bottom-right causal diagonal stays at keys - end.
        for start in range(first, end, CHUNK):
            stop = min(start + CHUNK, end)
            parts.append((i, start, stop - start, keys - (end - stop)))
    if not 0 < len(parts) < 800:
        raise ValueError("gate_count")
    return parts


def _schedule(q, k):
    # flash_prepare_scheduler.cu, single split, no sorting, PackGQA=8,
    # 192-key FP8 blocks. First nine words are FA3's aligned metadata.
    # Append cu_seqlens_q and seqused_k for one request to the same copy.
    blocks = (k + 191) // 192
    capacity = (32 * 1024**2 // 8) // (192 * 256)
    group = next(h for h in (8, 4, 2, 1) if h == 1 or blocks * h <= capacity)
    return (q * 8, 0, 0, 0, group, 0, 0, 0, 0, 0, q, k)


def _single_split(md, batch):
    # For 1..256 causal requests the pinned FA3 always uses two vectors
    # plus a semaphore, and adds a third vector for dynamic SplitKV.
    # Inspect the shape only. Never fetch a scheduler word from the GPU.
    if md.max_num_splits == 1:
        return True
    sm = md.scheduler_metadata
    return (md.max_num_splits == 0 and sm is not None
            and sm.shape == (2 * ((batch + 3) // 4 * 4) + 1,))


class PrefillStop:
    def __init__(self, gate, ptr, *, repeat=False):
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

        self._stock = FlashAttentionImpl.forward  # captured before Cut.install wraps it
        self._gate = gate
        if gate is None and ptr is None:
            self._quiet = torch.zeros(4 if repeat else 1, dtype=torch.int32, pin_memory=True)
            ptr = self._quiet.data_ptr()
        elif gate is None or not ptr:
            raise ValueError("expected both gate and mapped request pointer")
        self._ptr = ptr
        self._repeat = repeat
        self._ext, self._build = compile_live()
        self._sources = rowmeta.hashes(__file__, SOURCES + ([fa3_replay.__file__] if repeat else []))
        self._counts = Counter()
        self._fallback = Counter()
        # One in-process worker, ordered on its forward stream. Scratch is
        # reused by the next chunk only after replay on that same stream.
        if repeat:
            if self._ext.words != fa3_replay.WORDS:
                raise RuntimeError("unexpected FA3 cursor layout")
            self._work = torch.zeros((fa3_replay.MAX_GROUPS, fa3_replay.STRIDE), dtype=torch.int32, device="cuda")
            self._status = torch.empty_like(self._work, device="cpu", pin_memory=True)
        else:
            self._work = torch.empty(self._ext.words, dtype=torch.int32, device="cuda")
        self._lse = torch.empty(HEADS * CHUNK, dtype=torch.float32, device="cuda")
        self._device = self._work.device
        props = torch.cuda.get_device_properties(self._device)
        if (props.major, props.minor, props.multi_processor_count) != (9, 0, 132):
            raise RuntimeError("live FA3 binding requires a 132-SM Hopper")

    def prepare(self, builder, md, cm):
        md._prefill_parts = None
        self._counts["batches"] += 1
        b = cm.num_reqs
        table = md.block_table
        # Upstream chooses 64x96 for an entire batch whose max Q <= 8.
        # Shorter rows within a larger batch use the same 128x192 as here.
        if not (1 <= b <= engine.BATCH and 9 <= md.max_query_len <= engine.STEP):
            self._fallback["batch_shape"] += 1
            return
        if (md.causal is not True or md.use_cascade or builder.dcp_world_size != 1
                or md.mm_prefix_query_range_tensor is not None or md.rswa_prefix_lens is not None):
            self._fallback["attention_mode"] += 1
            return
        if not _single_split(md, b):
            self._fallback["split_or_unknown"] += 1
            return
        # Async speculative decoding has only an upper bound on the CPU.
        # Use the exact CPU copy from the synchronous worker, never a D2H.
        lens = cm._seq_lens_cpu
        cu = cm.query_start_loc_cpu
        if (lens is None or lens.device.type != "cpu" or cu.device.type != "cpu"
                or lens.numel() < b or cu.numel() < b + 1):
            self._fallback["no_cpu_lengths"] += 1
            return
        offsets, lengths = cu[:b+1].tolist(), lens[:b].tolist()
        if (table.device != self._device or table.dtype != torch.int32 or table.ndim != 2
                or table.size(0) < b or table.stride(1) != 1 or table.size(1) * 16 < max(lengths)
                or offsets[-1] > md.num_actual_tokens or max(lengths) > md.max_seq_len):
            self._fallback["batch_layout"] += 1
            return
        try:
            parts = partition(offsets, lengths)
        except ValueError as exc:
            self._fallback[str(exc)] += 1
            return
        # A single asynchronous upload per metadata build. The pinned
        # allocator tracks the copy, and md owns the device buffer.
        host = torch.tensor([_schedule(q, k) for _, _, q, k in parts], dtype=torch.int32,
                            device="cpu", pin_memory=True)
        dev = md._prefill_metadata = host.to(self._device, non_blocking=True)
        base, stride = dev.data_ptr(), 4 * dev.stride(0)
        bt, step = table.data_ptr(), 4 * table.stride(0)
        md._prefill_parts = tuple((start * ROW, q, k, bt + i * step, base + j * stride)
                                  for j, (i, start, q, k) in enumerate(parts))
        if self._repeat:
            md._prefill_tiles = fa3_replay.active(md._prefill_parts)
        sizes = [r - l for l, r in zip(offsets, offsets[1:])]
        self._counts.update(prepared=1, requests=sum(n > 0 for n in sizes), chunks=len(parts),
                            queries=offsets[-1], mixed=int(1 in sizes and max(sizes) > 1),
                            padded=int(0 in sizes or offsets[-1] < md.num_actual_tokens))

    def _unsupported(self, impl, md, query, output, cache, scales, args, kwargs):
        if (impl.vllm_flash_attn_version != 3 or impl.attn_type != "decoder"
                or impl.dcp_world_size != 1 or impl.num_heads != HEADS or impl.num_kv_heads != 8
                or impl.head_size != 128 or impl.scale != 128**-0.5 or impl.sliding_window != (-1, -1)
                or impl.alibi_slopes is not None or impl.logits_soft_cap or impl.sinks is not None
                or impl.kv_cache_dtype not in ("fp8", "fp8_e4m3") or not impl.supports_quant_query_input
                or any(x is not None for x in args) or any(x is not None for x in kwargs.values())):
            return "implementation"
        if (query.dtype != torch.float8_e4m3fn or output.dtype != torch.bfloat16
                or any(x.device != self._device or x.shape[1:] != (HEADS, 128)
                       or x.size(0) < md.num_actual_tokens or x.stride() != (ROW, 128, 1)
                       or x.data_ptr() % 16 for x in (query, output))):
            return "query_output"
        if (cache.device != self._device or cache.dtype != torch.uint8 or cache.data_ptr() % 16
                or cache.shape[1:] != (8, 16, 256) or not (md.max_seq_len <= cache.size(0) * 16 <= engine.BLOCKS * 16)
                or cache.stride() != (32768, 256, 2048, 1)):
            return "cache"
        if any(s is None or s.device != self._device or s.dtype != torch.float32 or s.numel() != 1
               for s in scales):
            return "scales"
        return None

    def forward(self, impl, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
        md = attn_metadata
        scales = (layer._q_scale, layer._k_scale, layer._v_scale)
        reason = self._unsupported(impl, md, query, output, kv_cache, scales, args, kwargs)
        if reason:
            self._fallback["forward_" + reason] += 1
            return self._stock(impl, layer, query, key, value, kv_cache, md, output, *args, **kwargs)
        gid = 1000 * (int(layer.layer_name.split(".")[2]) + 1)
        stream = torch.cuda.current_stream().cuda_stream
        q0, o0, kv = query.data_ptr(), output.data_ptr(), kv_cache.data_ptr()
        sq, sk, sv = (s.data_ptr() for s in scales)
        lse, work, pages = self._lse.data_ptr(), self._work.data_ptr(), kv_cache.size(0)
        launch = self._ext.launch
        if self._repeat and not torch.cuda.is_current_stream_capturing():
            groups = len(md._prefill_parts)

            def submit(i, pos):
                offset, q, k, table, meta = md._prefill_parts[i]
                slot = work + i*4*fa3_replay.STRIDE
                a = (q0 + offset, kv, kv + 128, o0 + 2 * offset, lse, sq, meta + 36, meta + 44,
                     table, meta, self._ptr, slot, sk, sv)
                launch(a, stream, q, k, pages, 1, 1, 0)
                if self._gate is not None:
                    self._gate(self._ptr, gid+pos)

            def read():
                host = self._status[:groups]
                host.copy_(self._work[:groups], non_blocking=True)
                torch.cuda.current_stream().synchronize()
                return host.numpy()

            passes, calls = fa3_replay.run(md._prefill_tiles, submit, read)
            self._counts.update(layer_calls=1, chunk_calls=calls, additional_passes=passes-1,
                                repeated_chunks=calls-groups)
            return output
        if self._repeat:
            self._fallback["captured_single_resume"] += 1
        for pos, (offset, q, k, table, meta) in enumerate(md._prefill_parts, 1):
            a = (q0 + offset, kv, kv + 128, o0 + 2 * offset, lse, sq, meta + 36, meta + 44,
                 table, meta, self._ptr, work, sk, sv)
            launch(a, stream, q, k, pages, 1, 1, 0)
            if self._gate is not None:
                self._gate(self._ptr, gid + pos)
            launch(a, stream, q, k, pages, 2, 1, 0)
        self._counts["layer_calls"] += 1
        self._counts["chunk_calls"] += len(md._prefill_parts)
        return output

    def report(self):
        return dict(counts=dict(self._counts), fallback=dict(self._fallback),
                    build=self._build, script_sha256=self._sources)
