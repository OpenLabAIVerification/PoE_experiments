"""One Qwen3-32B decoder layer built from this vLLM build's own kernels, with pause gates and cutting options.

Microbenchmark only (no vLLM engine): synthetic FP8 weights and KV at the live demo's shapes. The kernels are the
ones the engine runs for the profile of live/engine.py (pause_lab/profile_vllm.py lists them): CUTLASS FP8 GEMMs with
static per-tensor weight scales and dynamic per-token activation scales (torch.ops._C.cutlass_scaled_mm), FP8 KV in
vLLM's layout written by reshape_and_cache_flash, FlashAttention 3 with an FP8 query and vLLM's scheduler metadata.
The small fused kernels (norm and quantization, q/k norm and rope, SiLU and quantization) are vLLM's CUDA custom ops,
where the engine runs Inductor-generated Triton kernels for the same work.

Options (a plan):
  gemm      {"qkv"|"o"|"gu"|"down": P}: cut a GEMM into P pieces along tokens (M); along N in decode (M is tiny);
            P = "i": the interruptible CUTLASS GEMM (pause_lab/igemm.cu) with vLLM's tile configuration, a gate after
            it and the resume launch; "i0": the same with the 128x128 pingpong configuration for every GEMM
  attn      ("q", Q): prefill attention in Q query chunks (one KV split each); ("qh", Q): the same with FA3's split
            heuristic; ("kv", S): the keys in S ranges, partial outputs merged
            with their log-sum-exp (vLLM's merge_attn_states); ("qkv", Q, S): both; ("splits", N): FA3's own split-KV
            in one launch (num_splits=N); ("seq", G): decode attention in G groups of sequences; the live demo's
            decode cut (live/cut.py) on a batch padded as vLLM pads it: ("seqk", k): groups of k requests of the
            padded batch, ("seqg", G): G groups of equal size, ("tok", G): G groups balanced by context tokens;
            a third element True: FA3's splits capped so that every call is one wave of SMs
  ew        gemm["ew"] = E: the elementwise kernels (norms, quantization, rope, SiLU) in E row pieces (prefill)
  gates     "layer": a gate after each layer's attention (as the live demo); "kernel": after every kernel;
            "piece": after every kernel and between pieces; "groups": the layer gate and gates between pieces;
            "gemm": those and a gate after every GEMM; "all": like "piece" with gates inside the two paired
            elementwise steps as well (rope + quantization, SiLU + quantization)
Gates are the live demo's gate kernel (src/b3k.py, gate_kernel). A gate between pieces parks with every earlier
piece complete and no later piece started.
"""
import math

import torch

import b3k

H, I, NQ, NKV, D = 5120, 25600, 64, 8, 128
QKV = (NQ + 2 * NKV) * D
FP8 = torch.float8_e4m3fn
EPS = 1e-6
BS = 16
SCALE = 1.0 / math.sqrt(D)


def row_edges(n, pieces):
    # Reduced, ragged checks can have fewer whole tiles than pieces. Rounding the penultimate
    # edge upwards must never create a range past the last query.
    return sorted({min(n, round(i * n / pieces / 128) * 128) for i in range(pieces)} | {n})


def _ops():
    from vllm import _custom_ops as ops
    return ops


def fill_fp8(t, gen, chunk=1 << 26):
    """t: a uint8 or fp8 tensor; values N(0, 1) rounded to FP8 (no NaN codes)."""
    flat = t.view(torch.uint8).view(-1)
    for i in range(0, flat.numel(), chunk):
        n = min(chunk, flat.numel() - i)
        flat[i:i + n].view(FP8).copy_(torch.randn(n, device=t.device, generator=gen, dtype=torch.bfloat16))


class Weights:
    def __init__(self, gen, scale=0.02):
        dev = "cuda"
        def w(n, k):                    # vLLM keeps the FP8 weight as W.t(): [K, N] column-major
            t = torch.empty(n, k, dtype=FP8, device=dev)
            fill_fp8(t, gen)
            return t.t()
        self.qkv, self.o, self.gu, self.down = w(QKV, H), w(H, NQ * D), w(2 * I, H), w(H, I)
        self.s = {k: torch.full((1, 1), scale, dtype=torch.float32, device=dev) for k in ("qkv", "o", "gu", "down")}
        self.in_norm = (1 + 0.1 * torch.randn(H, device=dev, generator=gen)).to(torch.bfloat16)
        self.post_norm = (1 + 0.1 * torch.randn(H, device=dev, generator=gen)).to(torch.bfloat16)
        self.q_norm = (1 + 0.1 * torch.randn(D, device=dev, generator=gen)).to(torch.bfloat16)
        self.k_norm = (1 + 0.1 * torch.randn(D, device=dev, generator=gen)).to(torch.bfloat16)


def rope_cache(max_pos, base=1e6, dtype=torch.bfloat16):
    inv = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float) / D))
    f = torch.einsum("i,j -> ij", torch.arange(max_pos, dtype=torch.float), inv)
    return torch.cat((f.cos(), f.sin()), dim=-1).to(dtype).cuda()


class Batch:
    """The token batch of one forward: prefill (one sequence, prefix P, n new tokens) or decode (one token for each
    of the given contexts). Blocks of every sequence are a random permutation of the pool's blocks."""
    def __init__(self, mode, gen, *, prefix=0, n=8192, contexts=None, pad_to=None):
        self.mode = mode
        if mode == "prefill":
            self.ctx = [prefix + n]
            self.qlen = [n]
        else:
            self.ctx = [c + 1 for c in contexts]       # the new token's KV is written before attention
            self.qlen = [1] * len(contexts)
        self.nreal = len(self.ctx)
        nb = [-(-c // BS) for c in self.ctx]
        self.nblocks = sum(nb) + 8
        perm = torch.randperm(self.nblocks, generator=gen, device="cuda").to(torch.int32)
        self.max_nb = max(nb)
        bt = torch.zeros(max(self.nreal, pad_to or 0), self.max_nb, dtype=torch.int32, device="cuda")
        off = 0
        for i, b in enumerate(nb):
            bt[i, :b] = perm[off:off + b]
            off += b
        pos, slots = [], []
        for i, (c, q) in enumerate(zip(self.ctx, self.qlen)):
            p = torch.arange(c - q, c, device="cuda")
            pos.append(p)
            slots.append(bt[i, p // BS].long() * BS + p % BS)
        # decode, padded as vLLM pads a batch to its CUDA-graph size: requests with no query and no keys (block table
        # rows of the null block 0), token rows with position 0 and slot -1 (the KV write skips them)
        pad = (pad_to or self.nreal) - self.nreal
        if pad < 0 or (pad and mode != "decode"):
            raise ValueError("invalid padding")
        if pad:
            pos.append(torch.zeros(pad, dtype=torch.long, device="cuda"))
            slots.append(torch.full((pad,), -1, dtype=torch.long, device="cuda"))
        self.block_table = bt
        self.M = sum(self.qlen) + pad
        self.nseq = self.nreal + pad
        self.positions = torch.cat(pos)
        self.slots = torch.cat(slots).long()
        cu = [0] + torch.tensor(self.qlen).cumsum(0).tolist()
        self.cu_list = cu + [cu[-1]] * pad
        self.cu_q = torch.tensor(self.cu_list, dtype=torch.int32, device="cuda")
        self.ctx_list = self.ctx + [0] * pad
        self.seqused = torch.tensor(self.ctx_list, dtype=torch.int32, device="cuda")


class Lab:
    """Weights for `nw` distinct layers (cycled), a KV pool per distinct layer, static activation buffers."""
    def __init__(self, batch, nw=8, seed=0):
        self.b = batch
        self.gen = torch.Generator(device="cuda").manual_seed(seed)
        self.W = [Weights(self.gen) for _ in range(nw)]
        self.kv = []
        for _ in range(nw):
            t = torch.empty(batch.nblocks, NKV, BS, 2 * D, dtype=torch.uint8, device="cuda")
            fill_fp8(t, self.gen)
            self.kv.append(t)
        M = batch.M
        self.x0 = torch.randn(M, H, device="cuda", generator=self.gen).to(torch.bfloat16)
        self.r0 = torch.randn(M, H, device="cuda", generator=self.gen).to(torch.bfloat16)
        self.x = torch.empty_like(self.x0)
        self.res = torch.empty_like(self.r0)
        self.qkv = torch.empty(M, QKV, dtype=torch.bfloat16, device="cuda")
        self.q8 = torch.empty(M, NQ * D, dtype=FP8, device="cuda")
        self.att = torch.zeros(M, NQ, D, dtype=torch.bfloat16, device="cuda")   # padding rows: never written
        self.att8 = torch.empty(M, NQ * D, dtype=FP8, device="cuda")
        self.o = torch.empty(M, H, dtype=torch.bfloat16, device="cuda")
        self.gu = torch.empty(M, 2 * I, dtype=torch.bfloat16, device="cuda")
        self.act = torch.empty(M, I, dtype=torch.bfloat16, device="cuda")
        self.act8 = torch.empty(M, I, dtype=FP8, device="cuda")
        self.h8 = torch.empty(M, H, dtype=FP8, device="cuda")
        self.sa = {k: torch.empty(M, 1, dtype=torch.float32, device="cuda") for k in ("in", "o", "post", "act")}
        self.one = torch.ones(1, dtype=torch.float32, device="cuda")
        self.desc = torch.ones(1, dtype=torch.float32, device="cuda")
        self.cos_sin = rope_cache(max(batch.ctx) + 16)
        self.ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        self.words = self.ctl.numpy()
        self.ext = b3k.ext()
        self.progress = torch.zeros(256, dtype=torch.int32, device="cuda")
        self.plan_cache = {}

    def reset(self):
        self.x.copy_(self.x0)
        self.res.copy_(self.r0)

    # ---- attention plans (metadata computed once, outside the forward, as vLLM's metadata builder does) ----
    def _fa_call(self, q0, q1, seq_rows, b0, nkeys_fn, causal, splits=0):
        """One FA3 launch: query rows [q0, q1) of the batch, sequences seq_rows, keys from block b0 on."""
        from vllm.vllm_flash_attn import get_scheduler_metadata
        b = self.b
        if b.mode == "prefill":
            qlen = q1 - q0
            cu = torch.tensor([0, qlen], dtype=torch.int32, device="cuda")
            nk = nkeys_fn()
            seqused = torch.tensor([nk], dtype=torch.int32, device="cuda")
            bt = b.block_table[:, b0:]
            maxq, maxk, bs = qlen, nk, 1
        else:
            s0, s1 = seq_rows
            cu = (b.cu_q[s0:s1 + 1] - b.cu_q[s0]).contiguous()
            seqused = b.seqused[s0:s1].contiguous()
            bt = b.block_table[s0:s1]
            maxq, maxk, bs = 1, int(max(b.ctx[s0:s1])), s1 - s0
        md = get_scheduler_metadata(batch_size=bs, max_seqlen_q=maxq, max_seqlen_k=maxk, num_heads_q=NQ,
                                    num_heads_kv=NKV, headdim=D, cache_seqlens=seqused, qkv_dtype=FP8,
                                    cu_seqlens_q=cu, page_size=BS, causal=causal, window_size=(-1, -1),
                                    num_splits=splits)
        return dict(q0=q0, q1=q1, cu=cu, seqused=seqused, bt=bt, maxq=maxq, maxk=maxk, causal=causal, md=md,
                    splits=splits, bs=bs)

    def _fa_group(self, s0, s1, capped, splits=32):
        """One FA3 call of a decode cut, as live/cut.py makes it: the whole (padded) batch, query, output and block
        table, with the batch's query offsets clamped to requests [s0, s1) (every other request has an empty query)
        and their contexts (zero for every other request), the batch's longest context as max_seqlen_k, the group's
        own scheduler metadata; capped: FA3's splits capped so that the call is one wave (cut.split_cap)."""
        import numpy as np
        from vllm.vllm_flash_attn import get_scheduler_metadata
        import cut
        b = self.b
        B = b.nseq
        if not 0 <= s0 <= s1 <= B:
            raise ValueError("invalid group")
        qsl = np.asarray(b.cu_list)
        cu = torch.tensor(np.clip(qsl, qsl[s0], qsl[s1]), dtype=torch.int32, device="cuda")
        ctx = [c if s0 <= i < s1 else 0 for i, c in enumerate(b.ctx_list)]
        seqused = torch.tensor(ctx, dtype=torch.int32, device="cuda")
        cap = cut.split_cap(ctx, torch.cuda.get_device_properties(0).multi_processor_count) if capped else splits
        maxk = int(max(b.ctx))
        md = get_scheduler_metadata(batch_size=B, max_seqlen_q=1, max_seqlen_k=maxk, num_heads_q=NQ,
                                    num_heads_kv=NKV, headdim=D, cache_seqlens=seqused, qkv_dtype=FP8,
                                    cu_seqlens_q=cu, page_size=BS, causal=True, window_size=(-1, -1),
                                    num_splits=cap)
        return dict(q0=0, q1=b.M, cu=cu, seqused=seqused, bt=b.block_table, maxq=1, maxk=maxk, causal=True, md=md,
                    splits=splits, bs=B, cap=cap)

    def attn_plan(self, attn):
        key = attn
        if key in self.plan_cache:
            return self.plan_cache[key]
        b = self.b
        kind = attn[0]
        calls = []                          # list of groups; a group's calls are merged into its query rows
        if b.mode == "decode" and kind in ("seqk", "seqg", "tok"):
            # the live demo's decode cut (live/cut.py): one FA3 call per group of consecutive requests (_fa_group);
            # "seqk": groups of k requests of the padded batch, "seqg": G groups of equal size of the padded batch,
            # "tok": min(G, padded size) groups balanced by context tokens; attn[2]: FA3's splits capped to one wave
            import cut
            capped = len(attn) > 2 and bool(attn[2])
            if kind == "seqk":
                bounds = cut.static_bounds(b.nseq, attn[1])
            elif kind == "seqg":
                bounds = cut.static_bounds(b.nseq, -(-b.nseq // attn[1]))
            else:
                bounds = cut.balanced_bounds(b.ctx, min(attn[1], b.nseq))
            for s0, s1 in zip(bounds, bounds[1:]):
                calls.append([self._fa_group(s0, s1, capped)])
            plan = dict(calls=calls, tmp=None)
            self.plan_cache[key] = plan
            return plan
        if b.mode == "decode":
            splits = 32                     # vLLM's flash_attn_max_num_splits_for_cuda_graph (full decode graphs)
            G = attn[1] if kind == "seq" else 1
            bounds = sorted({round(i * b.nseq / G) for i in range(G + 1)})
            for s0, s1 in zip(bounds, bounds[1:]):
                calls.append([self._fa_call(int(b.cu_q[s0]), int(b.cu_q[s1]), (s0, s1), 0, None, True, splits)])
        else:
            n, ctx = b.M, b.ctx[0]
            P = ctx - n
            Q = attn[1] if kind in ("q", "qh", "qkv") else 1
            S = attn[2] if kind == "qkv" else (attn[1] if kind == "kv" else 1)
            # FA3's split heuristic (num_splits=0, as vLLM for prefill) picks one split at 8,192 queries; for query
            # pieces ("q") one split is fixed, which keeps them bit-identical to the uncut call; "qh" keeps the
            # heuristic (faster for small pieces, different accumulation order).
            splits = attn[1] if kind == "splits" else (1 if kind == "q" and Q > 1 else 0)
            qb = row_edges(n, Q)
            for q0, q1 in zip(qb, qb[1:]):
                group = []
                if S == 1:
                    group.append(self._fa_call(q0, q1, None, 0, lambda q1=q1: P + q1, True, splits))
                else:
                    # S - 1 ranges over the prefix's whole blocks (no mask), then the rest of the keys (causal,
                    # bottom-right aligned: query i of the chunk sees the keys up to its own position)
                    pb = P // BS
                    edges = [round(i * pb / (S - 1)) for i in range(S)] if pb else [0]
                    for e0, e1 in zip(edges, edges[1:]):
                        if e1 > e0:
                            group.append(self._fa_call(q0, q1, None, e0, lambda e0=e0, e1=e1: (e1 - e0) * BS,
                                                       False))
                    last = edges[-1]
                    group.append(self._fa_call(q0, q1, None, last, lambda q1=q1, last=last: P + q1 - last * BS,
                                               True))
                calls.append(group)
        need_lse = any(len(g) > 1 for g in calls)
        tmp = None
        if need_lse:
            rows = max(g[0]["q1"] - g[0]["q0"] for g in calls)
            tmp = {k: torch.empty(rows, NQ, D, dtype=torch.bfloat16, device="cuda") for k in ("a", "b", "o")}
            tmp.update({k: torch.empty(NQ, rows, dtype=torch.float32, device="cuda") for k in ("la", "lb")})
        plan = dict(calls=calls, tmp=tmp)
        self.plan_cache[key] = plan
        return plan

    def _fa(self, c, kc, vc, out, lse=False):
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        d = self.desc.expand(c["bs"], NKV)
        return flash_attn_varlen_func(
            q=self.q8.view(-1, NQ, D)[c["q0"]:c["q1"]], k=kc, v=vc, out=out, cu_seqlens_q=c["cu"],
            max_seqlen_q=c["maxq"], seqused_k=c["seqused"], max_seqlen_k=c["maxk"], softmax_scale=SCALE,
            causal=c["causal"], block_table=c["bt"], scheduler_metadata=c["md"], fa_version=3, q_descale=d,
            k_descale=d, v_descale=d, num_splits=c["splits"], return_softmax_lse=lse)

    # ---- the forward ----
    def gemm(self, name, a, sa, out, li, P, gate, gid):
        W = self.W[li % len(self.W)]
        w, s = getattr(W, name), W.s[name]
        if P in ("i", "i0"):                             # interruptible GEMM (pause_lab/igemm.cu), then a gate, resume
            import igemm
            # vLLM uses pingpong for all four GEMMs on the short final step (8,184 rows).
            cfg = int(P == "i" and w.shape[1] == H and a.shape[0] % 256 == 0)
            ptr = self.ctl.data_ptr()
            igemm.gemm(out, a, w, sa, s, cfg, 1, ptr, self.progress)
            self.ext.gate(ptr, gid + 1)
            igemm.gemm(out, a, w, sa, s, cfg, 3, ptr, self.progress)
            return
        if P <= 1:
            torch.ops._C.cutlass_scaled_mm(out, a, w, sa, s, None)
            return
        M = a.shape[0]
        if self.b.mode == "prefill":                     # along tokens
            edges = row_edges(M, P)
            for p, (m0, m1) in enumerate(zip(edges, edges[1:])):     # whole 128-row blocks; no empty piece
                if p:
                    gate(gid + p)
                torch.ops._C.cutlass_scaled_mm(out[m0:m1], a[m0:m1], w, sa[m0:m1], s, None)
        else:                                            # along N, pieces written to their own buffers, then joined
            N = w.shape[1]
            key = (name, P)
            if key not in self.plan_cache:
                edges = [round(i * N / P / 64) * 64 if i < P else N for i in range(P + 1)]
                self.plan_cache[key] = [(n0, n1, torch.empty(M, n1 - n0, dtype=torch.bfloat16, device="cuda"))
                                        for n0, n1 in zip(edges, edges[1:])]
            parts = self.plan_cache[key]
            for p, (n0, n1, buf) in enumerate(parts):
                if p:
                    gate(gid + p)
                torch.ops._C.cutlass_scaled_mm(buf, a, w[:, n0:n1], sa, s, None)
            torch.cat([t for _, _, t in parts], dim=1, out=out)

    def attention(self, li, plan, gate, gid):
        ops = _ops()
        kv = self.kv[li % len(self.kv)]
        kc, vc = kv.transpose(1, 2).split(D, dim=-1)
        kc, vc = kc.view(FP8), vc.view(FP8)
        k = 0
        for g in plan["calls"]:
            q0, q1 = g[0]["q0"], g[0]["q1"]
            if len(g) == 1:
                if k:
                    gate(gid + k)
                k += 1
                self._fa(g[0], kc, vc, self.att[q0:q1])
                continue
            t = plan["tmp"]
            rows = q1 - q0
            acc_o = acc_l = None
            for j, c in enumerate(g):
                if k:
                    gate(gid + k)
                k += 1
                if j == 0:
                    acc_o = t["a"][:rows]
                    _, acc_l = self._fa(c, kc, vc, acc_o, lse=True)
                    continue
                o = t["o"][:rows]
                _, lj = self._fa(c, kc, vc, o, lse=True)
                if j == len(g) - 1:
                    ops.merge_attn_states(self.att[q0:q1], acc_o, acc_l, o, lj, None)
                else:                                  # ping-pong: never merge in place
                    nxt = "b" if acc_o.data_ptr() == t["a"].data_ptr() else "a"
                    # The last query chunk may be short. Keep the LSE dense [heads, actual rows].
                    dst = t[nxt][:rows]
                    dst_l = t["l" + nxt].view(-1)[:NQ * rows].view(NQ, rows)
                    ops.merge_attn_states(dst, acc_o, acc_l, o, lj, dst_l)
                    acc_o, acc_l = dst, dst_l

    def forward(self, layers, gemm=None, attn=("q", 1), gates="layer", start=0):
        """Enqueue `layers` layers on the current stream. Gate ids: 1000 * (layer + 1) + position, where the
        position is 1-99 before the KV write, 100-199 attention pieces, 200-899 GEMM pieces and kernels after it
        (the layer count of SPEC 6.3 increments at the KV write)."""
        ops = _ops()
        gemm = gemm or {}
        b = self.b
        plan = self.attn_plan(attn)
        e, ptr = self.ext, self.ctl.data_ptr()
        every = gates in ("kernel", "piece", "gemm", "all")
        pieces = gates in ("piece", "groups", "gemm", "all")
        gemm_only = gates == "gemm"

        for li in range(start, start + layers):
            W = self.W[li % len(self.W)]
            base_before, base_after = 1000 * li, 1000 * (li + 1)

            after_gemm = (base_before + 2, base_after + 202, base_after + 204, base_after + 206)

            def g_every(gid):
                if every and (not gemm_only or gid in after_gemm):
                    e.gate(ptr, gid)

            def g_piece(gid):
                if pieces:
                    e.gate(ptr, gid)
            E = gemm.get("ew", 1) if b.mode == "prefill" else 1
            edges = row_edges(b.M, E)

            def rows(fn, gid):                       # an elementwise step in E row pieces, gates between them
                for p, (m0, m1) in enumerate(zip(edges, edges[1:])):
                    if p:
                        g_piece(gid + 50 + p)
                    fn(m0, m1)
            # input norm (residual add) and per-token FP8 quantization
            rows(lambda m0, m1: torch.ops._C.rms_norm_dynamic_per_token_quant(
                self.h8[m0:m1], self.x[m0:m1], W.in_norm, self.sa["in"][m0:m1], EPS, None, self.res[m0:m1]),
                base_before)
            g_every(base_before + 1)
            self.gemm("qkv", self.h8, self.sa["in"], self.qkv, li, gemm.get("qkv", 1), g_piece, base_before + 10)
            g_every(base_before + 2)

            def rope(m0, m1):
                ops.fused_qk_norm_rope(self.qkv[m0:m1], NQ, NKV, NKV, D, EPS, W.q_norm, W.k_norm, self.cos_sin, True,
                                       b.positions[m0:m1])
                if gates == "all":
                    g_every(base_before + 4)
                torch.ops._C.static_scaled_fp8_quant(self.q8[m0:m1], self.qkv[m0:m1, :NQ * D], self.one, None)
            rows(rope, base_before + 20)
            g_every(base_before + 3)
            kv = self.kv[li % len(self.kv)]
            kc, vc = kv.transpose(1, 2).split(D, dim=-1)
            k = self.qkv[:, NQ * D:(NQ + NKV) * D].view(-1, NKV, D)
            v = self.qkv[:, (NQ + NKV) * D:].view(-1, NKV, D)
            ops.reshape_and_cache_flash(k, v, kc, vc, b.slots, "fp8", self.one, self.one)
            g_every(base_after + 100)
            self.attention(li, plan, g_piece, base_after + 100)
            e.gate(ptr, base_after)                       # the live demo's gate: after the layer's attention
            rows(lambda m0, m1: torch.ops._C.dynamic_per_token_scaled_fp8_quant(
                self.att8[m0:m1], self.att[m0:m1].view(-1, NQ * D), self.sa["o"][m0:m1], None), base_after + 200)
            g_every(base_after + 201)
            self.gemm("o", self.att8, self.sa["o"], self.o, li, gemm.get("o", 1), g_piece, base_after + 300)
            g_every(base_after + 202)
            rows(lambda m0, m1: torch.ops._C.rms_norm_dynamic_per_token_quant(
                self.h8[m0:m1], self.o[m0:m1], W.post_norm, self.sa["post"][m0:m1], EPS, None, self.res[m0:m1]),
                base_after + 210)
            g_every(base_after + 203)
            self.gemm("gu", self.h8, self.sa["post"], self.gu, li, gemm.get("gu", 1), g_piece, base_after + 400)
            g_every(base_after + 204)
            def silu(m0, m1):
                torch.ops._C.silu_and_mul(self.act[m0:m1], self.gu[m0:m1])
                if gates == "all":
                    g_every(base_after + 207)
                torch.ops._C.dynamic_per_token_scaled_fp8_quant(self.act8[m0:m1], self.act[m0:m1],
                                                                self.sa["act"][m0:m1], None)
            rows(silu, base_after + 220)
            g_every(base_after + 205)
            self.gemm("down", self.act8, self.sa["act"], self.x, li, gemm.get("down", 1), g_piece, base_after + 600)
            g_every(base_after + 206)
