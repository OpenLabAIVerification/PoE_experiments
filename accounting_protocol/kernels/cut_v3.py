"""Standalone V3 grouped decode attention cut + combined prefill/GEMM/fused/vocab wiring (zero V2 imports)."""
from __future__ import annotations

import copy
import functools
import os

import numpy as np

from . import schedule_v3 as s3

KINDS = {"requests": "size", "equal": "groups", "tokens": "groups"}
AFTER = 800
FA3_DECODE_BLOCK_N = 96


def static_bounds(n: int, k: int):
    if n < 0 or k < 1:
        raise ValueError("invalid group size")
    return list(range(0, n, k)) + [n] if n else [0, 0]


def balanced_bounds(ctx, groups: int):
    ctx = [int(c) for c in ctx]
    if groups < 1 or any(c < 0 for c in ctx):
        raise ValueError("invalid grouping")

    def cut(cap: int):
        bounds, total = [0], 0
        for i, c in enumerate(ctx):
            if total + c > cap and i > bounds[-1]:
                bounds.append(i)
                total = 0
            total += c
        return bounds

    lo, hi = max(ctx, default=0), sum(ctx)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(cut(mid)) <= groups:
            hi = mid
        else:
            lo = mid + 1
    bounds = cut(lo) if ctx else [0]
    return bounds + [len(ctx)] * (groups + 1 - len(bounds))


def fa3_splits(ctx, num_sm: int, heads_kv: int = 8, block_n: int = FA3_DECODE_BLOCK_N, max_splits: int = 32):
    nb = [-(-int(c) // block_n) for c in ctx if c > 0]
    if not nb:
        return []
    bps = int(np.ceil(np.float32(sum(nb)) * np.float32(1.1) * np.float32(heads_kv) / np.float32(num_sm)))
    return [max(min(-(-n // bps), max_splits), 1) for n in nb]


def split_cap(ctx, num_sm: int, heads_kv: int = 8, block_n: int = FA3_DECODE_BLOCK_N, max_splits: int = 32) -> int:
    s = fa3_splits(ctx, num_sm, heads_kv, block_n, max_splits)
    c = max_splits
    while c > 2 and heads_kv * sum(min(x, c) for x in s) > num_sm:
        c -= 1
    return c


def parse(text: str):
    body, *flags = text.split("+")
    kind, _, n = body.partition(":")
    if (
        kind not in KINDS
        or not n.isdigit()
        or int(n) < 1
        or not set(flags) <= {"cap", "gemm"}
        or len(set(flags)) != len(flags)
    ):
        raise ValueError(f"invalid decode attention cut {text!r}")
    plan = {
        "grouping": kind,
        KINDS[kind]: int(n),
        "split_cap": "one wave" if "cap" in flags else "fa3",
        "gate_after_attention": AFTER,
    }
    if "gemm" in flags:
        plan["gemm_gates"] = True
    return plan


def check_plan(plan):
    if s3.enabled(plan):
        return s3.validate_plan(plan)
    return plan


def max_groups(plan, max_batch: int) -> int:
    check_plan(plan)
    g = -(-max_batch // plan["size"]) if plan["grouping"] == "requests" else plan["groups"]
    if g >= AFTER:
        raise ValueError("more groups than gate positions before the gate after attention")
    return g


def bounds(plan, contexts):
    B = len(contexts)
    if plan["grouping"] == "requests":
        return static_bounds(B, plan["size"])
    if plan["grouping"] == "equal":
        return static_bounds(B, -(-B // plan["groups"]))
    n = B - int(np.count_nonzero(np.asarray(contexts)[::-1].cumsum() == 0))
    return balanced_bounds(list(contexts)[:n], min(plan["groups"], B)) if B else [0, 0]


def _schedule(builder, md, cu, seq, splits):
    return builder._get_scheduler_metadata(
        aot_schedule=md.scheduler_metadata is not None, batch_size=len(seq), cu_query_lens=cu,
        max_query_len=1, seqlens=seq, max_seq_len=md.max_seq_len, causal=md.causal,
        max_num_splits=splits,
    )


def _group_metadata(md, cu, seq, schedule, *, block_table=None, num_actual_tokens=None, decode_slice=None):
    group = copy.copy(md)
    group.query_start_loc, group.seq_lens, group.scheduler_metadata = cu, seq, schedule
    if block_table is not None:
        group.block_table = block_table
    if num_actual_tokens is not None:
        group.num_actual_tokens = num_actual_tokens
    group._decode_slice = decode_slice
    group._decode_groups = None
    return group


def _clamped_decode_qsl(qsl, B: int) -> bool:
    if len(qsl) != B + 1 or qsl[0] != 0:
        return False
    active = qsl[B]
    if not 0 <= active <= B:
        return False
    return all(qsl[i] == i for i in range(1, active + 1)) and all(
        qsl[i] == active for i in range(active + 1, B + 1)
    )


class Cut:
    def __init__(self, plan):
        self.plan = check_plan(dict(plan))
        self.calls = 0
        self._gate = self._ptr = None
        self._patched = None
        self.prefill = None
        self.fused = self.vocabulary = None

    def install(self, gate=None, ptr=None):
        from vllm.v1.attention.backends import flash_attn as fa
        if self._patched is not None or hasattr(fa.FlashAttentionImpl.forward, "_v3_decode_cut"):
            raise RuntimeError("V3 decode attention cut already installed")
        self._gate, self._ptr = gate, ptr
        build, forward = fa.FlashAttentionMetadataBuilder.build, fa.FlashAttentionImpl.forward
        self._patched = (build, forward)
        cut = self
        if s3.enabled(self.plan):
            from .prefill_stop_v3 import PrefillStop
            self.prefill = (
                PrefillStop(gate, ptr, repeat=True)
                if self.plan["prefill"] == "one_wave_eager_retry"
                else PrefillStop(gate, ptr)
            )

        @functools.wraps(build)
        def grouped_build(builder, common_prefix_len, common_attn_metadata, fast_build=False):
            cm = common_attn_metadata
            md = build(builder, common_prefix_len, cm, fast_build)
            if cm.max_query_len == 1 and not md.use_cascade and builder.dcp_world_size == 1:
                md._decode_groups = cut._groups(builder, md, cm)
            elif cut.prefill is not None and cm.max_query_len > 1 and not md.use_cascade and builder.dcp_world_size == 1:
                cut.prefill.prepare(builder, md, cm)
            return md

        @functools.wraps(forward)
        def grouped_forward(impl, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
            if (
                cut.fused is not None
                and cut._gate is not None
                and getattr(attn_metadata, "max_query_len", 0) > 1
            ):
                gid = 1000 * (int(layer.layer_name.split(".")[2]) + 1)
                cut._gate(cut._ptr, gid + 1)
            if cut.prefill is not None and getattr(attn_metadata, "_prefill_parts", None):
                return cut.prefill.forward(impl, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
            groups = getattr(attn_metadata, "_decode_groups", None)
            if not groups:
                return forward(impl, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
            gid = 1000 * (int(layer.layer_name.split(".")[2]) + 1)
            for p, m in enumerate(groups):
                if p and cut._gate is not None:
                    cut._gate(cut._ptr, gid + p)
                sl = getattr(m, "_decode_slice", None)
                if sl is None:
                    forward(impl, layer, query, key, value, kv_cache, m, output, *args, **kwargs)
                else:
                    lo, hi = sl
                    if query.size(0) < hi or output.size(0) < hi:
                        raise RuntimeError("decode group slice exceeds query/output tensor rows")
                    forward(impl, layer, query[lo:hi], key, value, kv_cache, m, output[lo:hi], *args, **kwargs)
            cut.calls += 1
            return output

        grouped_forward._v3_decode_cut = self
        fa.FlashAttentionMetadataBuilder.build = grouped_build
        fa.FlashAttentionImpl.forward = grouped_forward
        if self.plan.get("gemm_gates"):
            from . import gemm_gates_v3
            gemm_gates_v3.install(
                gate, ptr, interrupt=s3.enabled(self.plan), repeat=self.plan.get("gemm") == "repeat"
            )
            if self.plan.get("fused"):
                try:
                    from .prefill_fused_v3 import Fused
                    from .vocabulary_v3 import Vocabulary
                    if fa.FlashAttentionBackend.forward_includes_kv_cache_update is not False:
                        raise RuntimeError("expected separate KV insertion")
                    os.environ["VLLM_CACHE_ROOT"] = os.path.join(os.environ["VLLM_CACHE_ROOT"], "v3_coverage")
                    stop = gemm_gates_v3._state["stop"]
                    fused = Fused(stop.gate, stop.ptr)
                    fused.install()
                    self.fused = fused
                    vocab = Vocabulary(stop.gate, stop.ptr)
                    vocab.install()
                    self.vocabulary = vocab
                except BaseException:
                    self.uninstall()
                    raise
        return self

    def uninstall(self) -> None:
        from vllm.v1.attention.backends import flash_attn as fa
        if getattr(fa.FlashAttentionImpl.forward, "_v3_decode_cut", None) is not self:
            raise RuntimeError("current attention patch is not this cut's")
        fa.FlashAttentionMetadataBuilder.build, fa.FlashAttentionImpl.forward = self._patched
        self._patched = None
        if self.vocabulary is not None:
            self.vocabulary.uninstall()
            self.vocabulary = None
        if self.fused is not None:
            self.fused.uninstall()
            self.fused = None
        if self.plan.get("gemm_gates"):
            from . import gemm_gates_v3
            gemm_gates_v3.uninstall()

    def validate(self, *, require_cut: bool = True) -> None:
        if require_cut:
            prefill_ran = bool(self.prefill is not None and self.prefill._counts.get("batches", 0) > 0)
            if self.plan.get("gemm") == "repeat":
                if not prefill_ran and not self.calls:
                    raise RuntimeError("V3 prefill attention cut never ran")
            elif not self.calls:
                raise RuntimeError("V3 decode attention cut never ran")
        if self.plan.get("gemm_gates"):
            from . import gemm_gates_v3
            gemm_gates_v3.validate(s3.LAYERS)

    def report(self):
        from . import gemm_gates_v3
        out = dict(
            grouped_decode_calls=self.calls,
            prefill=self.prefill.report() if self.prefill else None,
            projections=gemm_gates_v3.report() if self.plan.get("gemm_gates") else None,
        )
        if self.fused is not None:
            out.update(fused=self.fused.report(), vocabulary=self.vocabulary.report())
        return out

    def _buffers(self, builder):
        import torch
        buf = getattr(builder, "_v3_decode_cut_buffers", None)
        if buf is None:
            props = torch.cuda.get_device_properties(builder.device)
            cfg = builder.vllm_config
            bmax = max(cfg.scheduler_config.max_num_seqs, builder.max_cudagraph_size or 0)
            g = max_groups(self.plan, bmax)
            md = 1 + -(-bmax // 4) * 4 * 4
            dev = builder.device
            buf = dict(
                bmax=bmax, groups=g, arch=(props.major, props.minor), num_sm=props.multi_processor_count,
                host=torch.zeros((g, 2 * bmax + 1), dtype=torch.int32, pin_memory=True),
                dev=torch.zeros((g, 2 * bmax + 1), dtype=torch.int32, device=dev),
                md=torch.zeros((g, md), dtype=torch.int32, device=dev), copied=None,
            )
            builder._v3_decode_cut_buffers = buf
        return buf

    def _groups(self, builder, md, cm):
        import torch
        buf = self._buffers(builder)
        B = cm.num_reqs
        if B > buf["bmax"]:
            raise RuntimeError("decode batch beyond the cut's buffers")
        if self._can_reuse(builder, md, buf, B):
            qsl = cm.query_start_loc_cpu[:B + 1].tolist()
            if _clamped_decode_qsl(qsl, B):
                return self._fixed_groups(builder, md, cm, buf, B, qsl)
        qsl = cm.query_start_loc_cpu[:B + 1].numpy()
        ctx = cm.seq_lens_cpu_upper_bound[:B].numpy()
        b = bounds(self.plan, ctx.tolist())
        if buf["copied"] is not None:
            buf["copied"].synchronize()
        host = buf["host"].numpy()
        idx = np.arange(B)
        for g, (s0, s1) in enumerate(zip(b, b[1:])):
            host[g, :B + 1] = np.clip(qsl, qsl[s0], qsl[s1])
            host[g, B + 1:2 * B + 1] = np.where((idx >= s0) & (idx < s1), ctx, 0)
        G = len(b) - 1
        buf["dev"][:G].copy_(buf["host"][:G], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        buf["copied"] = ev
        out = []
        for g in range(G):
            cu, seq = buf["dev"][g, :B + 1], buf["dev"][g, B + 1:2 * B + 1]
            splits = md.max_num_splits
            if self.plan["split_cap"] == "one wave" and splits > 1:
                splits = split_cap(host[g, B + 1:2 * B + 1], buf["num_sm"], max_splits=splits)
            sm = _schedule(builder, md, cu, seq, splits)
            if sm is not None:
                n = sm.shape[0]
                buf["md"][g, :n] = sm
                buf["md"][g, n:] = 0
                sm = buf["md"][g, :n]
            out.append(_group_metadata(md, cu, seq, sm))
        return out

    def _can_reuse(self, builder, md, buf, B):
        # Restrict the optimization to the pinned SM90 FA3 decode geometry.
        bt = getattr(md, "block_table", None)
        num_tok = getattr(md, "num_actual_tokens", B)
        return (
            self.plan == s3.COVERAGE["decode"] and 0 < B <= 64 and buf["arch"] == (9, 0)
            and md.scheduler_metadata is not None and md.max_num_splits > 1
            and md.causal is True and builder.aot_sliding_window == (-1, -1)
            and builder.block_size == 16 and builder.cache_config.cache_dtype == "fp8"
            and builder.headdim == 128 and builder.num_heads_q == 64 and builder.num_heads_kv == 8
            and builder.dcp_world_size == 1
            and getattr(md, "mm_prefix_query_range_tensor", None) is None
            and getattr(md, "rswa_prefix_lens", None) is None
            and bt is not None and bt.ndim == 2 and bt.size(0) >= B and bt.stride(-1) == 1
            and num_tok is not None and num_tok >= B
        )

    def _fixed_groups(self, builder, md, cm, buf, B, qsl):
        """Slice each fixed decode group to <=size rows and reuse unchanged FA3 schedules.

        For this pinned decode path, pure-decode query offsets are clamped
        0..active..active, so each group [lo, hi) owns contiguous query[lo:hi],
        output[lo:hi], and block_table[lo:hi] with batch size k = hi - lo <= size.
        FA3's prepare_varlen_num_blocks uses seqused_k only via ceil(length / kBlockN),
        as does split_cap. Each new schedule comes from FA3; its semaphore is mutable,
        so keep a pristine copy off the replay path.
        """
        import torch
        size = self.plan["size"]
        ctx = cm.seq_lens_cpu_upper_bound[:B].tolist()
        if "s_dev" not in buf:
            gmax = buf["groups"]
            smd = 1 + -(-size // 4) * 4 * 4
            dev = buf["dev"].device
            buf["s_host"] = torch.zeros((gmax, 2 * size + 1), dtype=torch.int32, pin_memory=True)
            buf["s_dev"] = torch.zeros((gmax, 2 * size + 1), dtype=torch.int32, device=dev)
            buf["s_md"] = torch.zeros((gmax, smd), dtype=torch.int32, device=dev)
            buf["s_clean"] = torch.zeros((gmax, smd), dtype=torch.int32, device=dev)
            buf["s_cached"] = [(None, None)] * gmax
            buf["s_copied"] = torch.cuda.Event()
        else:
            buf["s_copied"].synchronize()

        b = static_bounds(B, size)
        G = len(b) - 1
        host = buf["s_host"].numpy()
        cached = buf["s_cached"]
        specs = []
        for g, (lo, hi) in enumerate(zip(b, b[1:])):
            k = hi - lo
            base_q = qsl[lo]
            cu_local = tuple(q - base_q for q in qsl[lo:hi + 1])
            lengths = ctx[lo:hi]
            host[g, :k + 1] = cu_local
            host[g, size + 1:size + 1 + k] = lengths
            specs.append((g, lo, hi, k, cu_local, lengths))

        buf["s_dev"][:G].copy_(buf["s_host"][:G], non_blocking=True)
        buf["s_copied"].record()

        out = []
        for g, lo, hi, k, cu_local, lengths in specs:
            cu = buf["s_dev"][g, :k + 1]
            seq = buf["s_dev"][g, size + 1:size + 1 + k]
            tiles = tuple(-(-length // FA3_DECODE_BLOCK_N) for length in lengths)
            gkey = (k, md.max_num_splits, cu_local, tiles)
            prev, view = cached[g]
            if prev != gkey:
                splits = split_cap(lengths, buf["num_sm"], max_splits=md.max_num_splits)
                sm = _schedule(builder, md, cu, seq, splits)
                n = sm.shape[0]
                buf["s_clean"][g, :n].copy_(sm)
                buf["s_clean"][g, n:].zero_()
                view = buf["s_md"][g, :n]
                cached[g] = (gkey, view)
            out.append(_group_metadata(
                md, cu, seq, view,
                block_table=md.block_table[lo:hi],
                num_actual_tokens=k,
                decode_slice=(lo, hi),
            ))
        buf["s_md"][:G].copy_(buf["s_clean"][:G])
        return out
