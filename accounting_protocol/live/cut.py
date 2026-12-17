"""Decode attention in groups of requests, with a pause gate between groups (SPEC §6.3: positions inside a layer).

A plan, recorded with the dispatch settings of the setup record (image.py: public["engine"]["decode_attention_cut"]):

    {"grouping": "tokens", "groups": G}     G groups of consecutive requests with the smallest largest sum of context
                                            lengths (balanced_bounds), recomputed for every forward
    {"grouping": "requests", "size": k}     groups of k consecutive requests of the batch as vLLM pads it (static)
    {"grouping": "equal", "groups": G}      G groups of equal size of the batch as vLLM pads it (static)

and "split_cap": "fa3" (FA3's own split count per request) or "one wave" (split_cap: capped so that a group's call
fits in one wave of SMs; FA3 caps by tiles otherwise and a group call can take two waves); "gemm_gates": true adds a
gate after every linear layer's GEMM (gemm_gates.py).

It applies to forwards whose queries are all one token long (decode; vLLM's full decode CUDA graphs), not to
prefill chunks or mixed batches. vLLM's FlashAttention metadata builder still builds the whole batch's metadata; for
each group it also writes the group's query offsets (the batch's own, clamped to the group: every other request has an
empty query), its context lengths (zero outside the group) and FA3's scheduler metadata for them into persistent
buffers. FlashAttentionImpl.forward then runs once per group on the whole query, output, block table and KV cache,
with the batch's longest context as the key bound, as vLLM's one call does. A full CUDA graph captures the group calls
of its batch size; the builder refills the buffers for every forward before the replay. The KV write is a separate op
and stays whole, so every gate inside the attention has the same layer count as the gate after it.

Gate ids (GateBank in gates.py places them), increasing in the order of the forward: 1000 * (layer index + 1) +
position, positions 1 .. G - 1 between groups (position p after group p), then AFTER (800) for the gate after the
whole attention op (the demo's layer gate, position 0 without a cut), then the GEMM gates (gemm_gates.py, 801-804).
The plan records AFTER ("gate_after_attention"). The output
bits depend on the plan:
FA3's split count follows each group's total keys, so the offline replay installs the same plan before the engine
starts (audit.py).
"""
import copy
import functools

import combined

import numpy as np


def static_bounds(n, k):
    """Groups of k consecutive requests of a batch of n (the last one shorter): n + 1 boundaries or fewer."""
    if n < 0 or k < 1:
        raise ValueError("invalid group size")
    return list(range(0, n, k)) + [n] if n else [0, 0]


def balanced_bounds(ctx, groups):
    """At most `groups` groups of consecutive requests with the smallest largest sum of context lengths (the work of
    a decode attention call), filled from the front; empty groups at the end. Returns groups + 1 boundaries."""
    ctx = [int(c) for c in ctx]
    if groups < 1 or any(c < 0 for c in ctx):
        raise ValueError("invalid grouping")

    def cut(cap):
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


def fa3_splits(ctx, num_sm, heads_kv=8, block_n=96, max_splits=32):
    """FA3's split count per request of one decode call (vLLM's FA3 build, hopper/flash_prepare_scheduler.cu):
    min(ceil(n_blocks / blocks_per_sm), max_splits), blocks_per_sm = ceil(total_blocks * 1.1 * kv_heads / SMs) in
    float32, n_blocks = ceil(context / 96) (the FP8 head-dim-128 decode tile). Empty requests get none."""
    nb = [-(-int(c) // block_n) for c in ctx if c > 0]
    if not nb:
        return []
    bps = int(np.ceil(np.float32(sum(nb)) * np.float32(1.1) * np.float32(heads_kv) / np.float32(num_sm)))
    return [max(min(-(-n // bps), max_splits), 1) for n in nb]


def split_cap(ctx, num_sm, heads_kv=8, block_n=96, max_splits=32):
    """The largest cap on FA3's splits (>= 2: a cap of 1 changes FA3's metadata layout) with which the call's tiles,
    kv heads times the splits of every request, fit in one wave of SMs."""
    s = fa3_splits(ctx, num_sm, heads_kv, block_n, max_splits)
    c = max_splits
    while c > 2 and heads_kv * sum(min(x, c) for x in s) > num_sm:
        c -= 1
    return c


KINDS = {"requests": "size", "equal": "groups", "tokens": "groups"}
AFTER = 800                     # position of the gate after the attention op with a cut; groups take 1 .. AFTER - 1


def parse(text):
    """Command line form KIND:N[+cap][+gemm]: requests:k (groups of k requests of the padded batch), equal:G (G
    groups of equal size of the padded batch), tokens:G (G groups balanced by context tokens); +cap: FA3's splits
    capped so that every group's call is one wave of SMs (split_cap); +gemm: also a gate after every linear layer's
    GEMM (gemm_gates.py)."""
    body, *flags = text.split("+")
    kind, _, n = body.partition(":")
    if kind not in KINDS or not n.isdigit() or int(n) < 1 or not set(flags) <= {"cap", "gemm"} \
            or len(set(flags)) != len(flags):
        raise ValueError(f"invalid decode attention cut {text!r}")
    plan = {"grouping": kind, KINDS[kind]: int(n), "split_cap": "one wave" if "cap" in flags else "fa3",
            "gate_after_attention": AFTER}
    if "gemm" in flags:
        plan["gemm_gates"] = True
    return plan


def text(plan):
    kind = plan.get("grouping")
    flags = {"one wave": "+cap", "fa3": ""}.get(plan.get("split_cap"), "?") + ("+gemm" if plan.get("gemm_gates") else "")
    return f"{kind}:{plan.get(KINDS.get(kind, ''), 0)}{flags}"


def check_plan(plan):
    if combined.enabled(plan):
        return combined.validate(plan)
    try:
        ok = plan == parse(text(plan))
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"invalid decode attention cut {plan!r}")
    return plan


def max_groups(plan, max_batch):
    check_plan(plan)
    g = -(-max_batch // plan["size"]) if plan["grouping"] == "requests" else plan["groups"]
    if g >= AFTER:
        raise ValueError("more groups than gate positions before the gate after attention")
    return g


def bounds(plan, contexts):
    """Group boundaries of a (padded) batch: the contexts of its requests, zero for padding. The number of groups
    depends on the padded size only (a CUDA graph holds a fixed number of calls)."""
    B = len(contexts)
    if plan["grouping"] == "requests":
        return static_bounds(B, plan["size"])
    if plan["grouping"] == "equal":
        return static_bounds(B, -(-B // plan["groups"]))
    n = B - int(np.count_nonzero(np.asarray(contexts)[::-1].cumsum() == 0))   # without the padding
    return balanced_bounds(list(contexts)[:n], min(plan["groups"], B)) if B else [0, 0]


def legal_gates(plan, depth, max_batch, stride=1):
    """Every gate id a forward can report with this plan (layer gates every `stride` layers and the last)."""
    from gemm_gates import gate_ids
    layers = [k for k in range(1, depth + 1) if k % stride == 0 or k == depth]
    inside = range(1, max_groups(plan, max_batch)) if plan else ()
    if combined.enabled(plan):
        # The grouped prefill path may emit one gate for each query chunk.
        inside = range(1, AFTER)
    ids = {1000 * k + p for k in layers for p in (*inside, plan["gate_after_attention"] if plan else 0)}
    if combined.enabled(plan):
        ids.update(combined.RESET_IDS)
        if plan.get("ingress") == "pull":
            ids.update(combined.PULL_IDS)
        if plan.get("vocabulary"):
            ids.add(combined.VOCAB_GATE)
    return frozenset(ids | (gate_ids(depth) if plan and plan.get("gemm_gates") else set()))


class Cut:
    """Install before the engine is built and keep alive until it is gone (graphs hold its buffers)."""

    def __init__(self, plan):
        self.plan = check_plan(dict(plan))
        self.calls = 0                   # cut attention calls issued (graph captures included)
        self._gate = self._ptr = None
        self._patched = None
        self.prefill = None
        self.fused = self.vocabulary = None

    def install(self, gate=None, ptr=None):
        from vllm.v1.attention.backends import flash_attn as fa
        if self._patched is not None or hasattr(fa.FlashAttentionImpl.forward, "_decode_cut"):
            raise RuntimeError("decode attention cut already installed")
        self._gate, self._ptr = gate, ptr
        build, forward = fa.FlashAttentionMetadataBuilder.build, fa.FlashAttentionImpl.forward
        self._patched = (build, forward)
        cut = self
        if combined.enabled(self.plan):
            from prefill_stop import PrefillStop
            self.prefill = (PrefillStop(gate, ptr, repeat=True) if self.plan["prefill"] == "one_wave_eager_retry"
                            else PrefillStop(gate, ptr))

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
            if (cut.fused is not None and cut._gate is not None
                    and getattr(attn_metadata, "max_query_len", 0) > 1):
                # The pinned backend has a separate KV writer. Its entire
                # layer is visible here, before any attention output.
                gid = 1000 * (int(layer.layer_name.split(".")[2]) + 1)
                cut._gate(cut._ptr, gid+1)
            if cut.prefill is not None and getattr(attn_metadata, "_prefill_parts", None):
                return cut.prefill.forward(impl, layer, query, key, value, kv_cache, attn_metadata, output,
                                           *args, **kwargs)
            groups = getattr(attn_metadata, "_decode_groups", None)
            if not groups:
                return forward(impl, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
            gid = 1000 * (int(layer.layer_name.split(".")[2]) + 1)
            for p, m in enumerate(groups):
                if p and cut._gate is not None:
                    cut._gate(cut._ptr, gid + p)
                forward(impl, layer, query, key, value, kv_cache, m, output, *args, **kwargs)
            cut.calls += 1
            return output

        grouped_forward._decode_cut = self
        fa.FlashAttentionMetadataBuilder.build = grouped_build
        fa.FlashAttentionImpl.forward = grouped_forward
        if self.plan.get("gemm_gates"):
            # in the compiled graph: the offline replay installs them too (no gate kernel without a control word)
            import gemm_gates
            gemm_gates.install(gate, ptr, interrupt=combined.enabled(self.plan), repeat=self.plan.get("gemm") == "repeat")
            if self.plan.get("fused"):
                try:
                    import os
                    from prefill_fused import Fused
                    from vocabulary import Vocabulary
                    if fa.FlashAttentionBackend.forward_includes_kv_cache_update is not False:
                        raise RuntimeError("expected separate KV insertion")
                    os.environ["VLLM_CACHE_ROOT"] = os.path.join(os.environ["VLLM_CACHE_ROOT"], "coverage_v3")
                    # The verifier's projection control is permanently clear.
                    stop = gemm_gates._state["stop"]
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

    def uninstall(self):
        from vllm.v1.attention.backends import flash_attn as fa
        if getattr(fa.FlashAttentionImpl.forward, "_decode_cut", None) is not self:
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
            import gemm_gates
            gemm_gates.uninstall()

    def validate(self):
        """After startup: the full decode graphs were captured with the cut."""
        if not self.calls:
            raise RuntimeError("the decode attention cut never ran")
        if self.plan.get("gemm_gates"):
            import engine
            import gemm_gates
            gemm_gates.validate(engine.LAYERS)

    def report(self):
        import gemm_gates
        out = dict(grouped_decode_calls=self.calls, prefill=self.prefill.report() if self.prefill else None,
                   projections=gemm_gates.report() if self.plan.get("gemm_gates") else None)
        if self.fused is not None:
            out.update(fused=self.fused.report(), vocabulary=self.vocabulary.report())
        return out

    def _buffers(self, builder):
        import torch
        buf = getattr(builder, "_decode_cut_buffers", None)
        if buf is None:
            self._num_sm = torch.cuda.get_device_properties(builder.device).multi_processor_count
            cfg = builder.vllm_config
            bmax = max(cfg.scheduler_config.max_num_seqs, builder.max_cudagraph_size or 0)
            g = max_groups(self.plan, bmax)
            md = 1 + -(-bmax // 4) * 4 * 4             # FA3 scheduler metadata of bmax requests (vLLM's sizing)
            dev = builder.device
            buf = dict(bmax=bmax, groups=g,
                       host=torch.zeros((g, 2 * bmax + 1), dtype=torch.int32, pin_memory=True),
                       dev=torch.zeros((g, 2 * bmax + 1), dtype=torch.int32, device=dev),
                       md=torch.zeros((g, md), dtype=torch.int32, device=dev), copied=None)
            builder._decode_cut_buffers = buf
        return buf

    def _groups(self, builder, md, cm):
        import torch
        buf = self._buffers(builder)
        B = cm.num_reqs
        if B > buf["bmax"]:
            raise RuntimeError("decode batch beyond the cut's buffers")
        qsl = cm.query_start_loc_cpu[:B + 1].numpy()
        ctx = cm.seq_lens_cpu_upper_bound[:B].numpy()
        b = bounds(self.plan, ctx.tolist())
        if buf["copied"] is not None:
            buf["copied"].synchronize()            # the previous forward's copy of the staging rows is done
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
            splits = md.max_num_splits                   # vLLM's: 32 in full CUDA graphs, else 0 (FA3 decides)
            if self.plan["split_cap"] == "one wave" and splits > 1:
                splits = split_cap(host[g, B + 1:2 * B + 1], self._num_sm, max_splits=splits)
            sm = builder._get_scheduler_metadata(
                aot_schedule=md.scheduler_metadata is not None, batch_size=B, cu_query_lens=cu,
                max_query_len=1, seqlens=seq, max_seq_len=md.max_seq_len, causal=md.causal,
                max_num_splits=splits)
            if sm is not None:                       # persistent, as vLLM's own (_store_scheduler_metadata)
                n = sm.shape[0]
                buf["md"][g, :n] = sm
                buf["md"][g, n:] = 0
                sm = buf["md"][g, :n]
            m = copy.copy(md)
            m.query_start_loc, m.seq_lens, m.scheduler_metadata = cu, seq, sm
            m._decode_groups = None
            out.append(m)
        return out
