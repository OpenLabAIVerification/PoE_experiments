"""Exact pause-lab graph kernels with device timestamps replacing the gate.
Only forward replays, no vLLM engine. Use stock decode, as the interruptible
lab kernel only implements the prefill tile configurations.
"""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "pause_lab"
sys.path.insert(0, str(LAB))
import bench
import igemm
import layer as L
from prefill_runs import identical
from probe import (AFTER_KV, BEFORE_KV, BEGIN, DRY, EARLY, GATE, LAST, WAIT,
                   capture, check)
import tile_ext


def shapes(small):
    if small:
        return {"tiny": ("prefill", dict(prefix=512, n=512)),
                "few": ("decode", dict(contexts=[511, 767, 300, 204, 500, 300], pad_to=8))}
    ctx, pad = bench.BATCHES["d28"]
    return {"32k": ("prefill", dict(prefix=24576, n=8192)),
            "40k": ("prefill", dict(prefix=32768, n=8192)),
            "last": ("prefill", dict(prefix=32768, n=8184)),
            "d28": ("decode", dict(contexts=ctx, pad_to=pad))}


def plans(decode):
    whole = bench.ALL if decode else ("q", 1)
    return dict(uncut=({}, whole, "layer"), kernel=({}, whole, "all"),
                stock=bench.DECODE_CUT["k4c+gemm"] if decode else bench.GRID["g4+e8+q32"])


class Gate:
    """Open one full cycle at the first attention gate, close it at the next.
    No extra stopping points. Mark KV completion even if there's no gate there.
    """
    def __init__(self, lab, probe, gates):
        self.p, self.gates, self.original = probe, gates, lab.attention
        self.active = False
        self.before = {"piece": 1003, "all": 1003, "gemm": 1002, "layer": None}[gates]

    def gate(self, ptr, gid):
        if gid == 1000:
            self.active = True
            self.p.emit(BEGIN, gid)
        elif self.active:
            if gid == 2100:
                self.p.emit(AFTER_KV, gid)
            self.p.emit(LAST if gid == 2000 else BEFORE_KV if gid == self.before else GATE, gid)
            if gid == 2000:
                self.active = False

    def attention(self, li, plan, gate, gid):
        if li == 1 and self.gates in ("layer", "gemm"):
            self.p.emit(AFTER_KV, gid)
        self.original(li, plan, gate, gid)


def forward(lab, p, name, plan):
    # Compare against this plan without the hook. Different cuts can have
    # intrinsically different reductions, particularly in split-KV decode.
    def launch():
        lab.reset()
        lab.forward(2, *plan)

    b = lab.b
    blocks, offset = b.slots[:sum(b.qlen)] // L.BS, b.slots[:sum(b.qlen)] % L.BS

    def snapshot():
        return (lab.x.clone(), lab.res.clone(), *[kv[blocks, :, offset, :] for kv in lab.kv])

    p.reset(DRY, unsafe=name == "uncut")
    lab.attn_plan(plan[1])
    launch()
    expected = snapshot()
    torch.cuda.synchronize()
    gate = Gate(lab, p, plan[2])
    with patch.object(lab, "ext", gate), patch.object(lab, "attention", gate.attention):
        graph = capture(p.lo, launch)
    span = SimpleNamespace(unsafe=name == "uncut", kv=True, graph=graph,
                           info=dict(kind="layer", plan=plan, bit_checks=[]))
    for mode in (EARLY, WAIT):
        # Poison just the new slots, never an old key read by this batch.
        for kv in lab.kv:
            kv[blocks, :, offset, :] = 255
        lab.x.fill_(float("nan"))
        lab.res.fill_(float("nan"))
        r = p.run(mode, p.cfg["lanes"], span=span, delay=10000)
        same = [identical(a, b) for a, b in zip(snapshot(), expected, strict=True)]
        check(all(same), f"{name} resumed forward mismatch {same}")
        span.info["bit_checks"].append(dict(mode=r["mode"], gate=r["gate"], exact=same))
    return span


def operation(p, kind, launch, *, before=None, resume=None, **info):
    def run():
        if before is not None:
            before()
        p.emit(BEGIN, 1000)
        launch()
        p.emit(LAST, 2000)
        if resume is not None:
            resume()

    p.reset(DRY)
    return SimpleNamespace(unsafe=False, kv=False, graph=capture(p.lo, run), info=dict(kind=kind, **info))


def flash_shape(lab, selected):
    """CUPTI kernel names outside measurement. Do not retain traces or process IDs."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for plan in selected:
            lab.attention(0, plan, lambda gid: None, 100)
        torch.cuda.synchronize()
    directory = Path(os.environ["POE_SCRATCH"]) / "lab-fast-start"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = str(Path(tmp) / "trace.json")
        prof.export_chrome_trace(path)
        events = json.loads(Path(path).read_text())["traceEvents"]
        out = []
        for e in events:
            if e.get("cat") == "kernel" and "FlashAttnFwdSm90" in e["name"]:
                t = [int(x) for x in re.findall(r"C<(\d+)>", e["name"])]
                out.append(dict(grid=e["args"].get("grid"), constants=t[:6], tile=t[3:5]))
        return out


def attention_spans(lab, p, decode):
    configs = plans(decode)
    whole = lab.attn_plan(configs["uncut"][1])
    stock = lab.attn_plan(configs["stock"][1])
    # Last prefill piece has the longest causal context. For decode take the
    # group containing the longest real sequence (the last group can be empty).
    group = lab.b.ctx.index(max(lab.b.ctx)) // 4 if decode else len(stock["calls"]) - 1
    piece = dict(calls=stock["calls"][group:group+1], tmp=None)
    call = piece["calls"][0][0]
    selected = {"fa": whole, "fa_piece": piece}
    if not decode and not p.small:
        # Same queries, split setting, causal mask alignment and page table.
        # Remove a multiple of both 128 and 192 keys for the length slope.
        shorter = call["maxk"] - 6144
        c = lab._fa_call(call["q0"], call["q1"], None, 0, lambda: shorter, True, 1)
        selected["fa_short"] = dict(calls=[[c]], tmp=None)
    result = {}
    torch.cuda.synchronize()
    for name, plan in selected.items():
        c = plan["calls"][0][0]
        g = operation(p, "fa", lambda: lab.attention(0, plan, lambda gid: None, 100),
                      queries=c["maxq"], max_keys=c["maxk"], splits=c["splits"],
                      chosen_group=None if name == "fa" else group, split_cap=c.get("cap"))
        # Retain short-call metadata referenced by captured kernels.
        g.plan = plan
        result[name] = g
    tiles = [] if p.small else flash_shape(lab, selected.values())
    return result, tiles


def gemm_spans(lab, p, decode):
    result = {}
    args = {"qkv": (lab.h8, "in", lab.qkv), "o": (lab.att8, "o", lab.o),
            "gu": (lab.h8, "post", lab.gu), "down": (lab.act8, "act", lab.x)}
    weight = lab.W[0]
    progress = torch.zeros(512, dtype=torch.int32, device="cuda")
    for name, (a, sc, out) in args.items():
        w, sa, sb = getattr(weight, name), lab.sa[sc], weight.s[name]
        inputs = out, a, w, sa, sb
        dims = dict(m=a.shape[0], k=a.shape[1], n=w.shape[1])
        result[name] = operation(p, "gemm", lambda: torch.ops._C.cutlass_scaled_mm(*inputs, None), **dims)
        if decode:
            continue
        ref = out.clone()
        cfg = int(w.shape[1] == L.H and a.shape[0] % 256 == 0)
        ptr = p.flag.data_ptr()
        # One actual stock piece, sized with the same edge rounding as Lab.
        edges = L.row_edges(a.shape[0], bench.G_T["g4"][name])
        end = edges[1]
        result[name + "_piece"] = operation(p, "piece",
            lambda: torch.ops._C.cutlass_scaled_mm(out[:end], a[:end], w, sa[:end], sb, None),
            m=end, n=w.shape[1], k=a.shape[1])
        for method in ("tile", "step"):
            def start():
                if method == "tile":
                    igemm.gemm(*inputs, cfg, 1, ptr, progress)
                else:
                    tile_ext.ext().igemm(*inputs, cfg, ptr, progress, -1)

            g = operation(p, method, start, resume=lambda: igemm.gemm(*inputs, cfg, 3, ptr, progress),
                          cfg=cfg, **dims)
            g.progress = progress
            out.fill_(float("nan"))
            r = p.run(EARLY, p.cfg["lanes"], span=g, delay=10000)
            # Tiny vLLM shapes can use a different FP8 schedule. Compare the
            # reduced pass against the same CUTLASS tile without interruption.
            if p.small:
                got = out.clone()
                igemm.gemm(*inputs, cfg, 0, ptr, progress)
                same = identical(got, out)
            else:
                same = identical(out, ref)
            check(same, f"{name} {method} resumed GEMM mismatch")
            g.info.update(checked_gate=r["gate"], exact=same)
            result[name + "_" + method] = g
    return result


def ew_spans(lab, p, decode):
    w = lab.W[0]
    qkv = lab.qkv.clone()
    result = {}
    for cut in ([False] if decode else [False, True]):
        m = L.row_edges(lab.b.M, 8)[1] if cut else lab.b.M
        ops = {
            "norm": (lab.reset, lambda: torch.ops._C.rms_norm_dynamic_per_token_quant(
                lab.h8[:m], lab.x[:m], w.in_norm, lab.sa["in"][:m], L.EPS, None, lab.res[:m])),
            "rope": (lambda: lab.qkv.copy_(qkv), lambda: L._ops().fused_qk_norm_rope(
                lab.qkv[:m], L.NQ, L.NKV, L.NKV, L.D, L.EPS, w.q_norm, w.k_norm,
                lab.cos_sin, True, lab.b.positions[:m])),
            "q8": (None, lambda: torch.ops._C.static_scaled_fp8_quant(
                lab.q8[:m], lab.qkv[:m, :L.NQ * L.D], lab.one, None)),
            "silu": (None, lambda: torch.ops._C.silu_and_mul(lab.act[:m], lab.gu[:m])),
            "quant": (None, lambda: torch.ops._C.dynamic_per_token_scaled_fp8_quant(
                lab.act8[:m], lab.act[:m], lab.sa["act"][:m], None)),
        }
        for name, (before, op) in ops.items():
            g = operation(p, "ew", op, before=before, m=m)
            g.saved = qkv
            result[name + ("_piece" if cut else "")] = g
    return result


def make(p, shape):
    mode, kwargs = shape
    gen = torch.Generator(device="cuda").manual_seed(p.cfg["seed"])
    lab = L.Lab(L.Batch(mode, gen, **kwargs), nw=2, seed=p.cfg["seed"])
    decode = mode == "decode"
    result = {name: forward(lab, p, name, cfg) for name, cfg in plans(decode).items()}
    attn, tiles = attention_spans(lab, p, decode)
    result.update(attn)
    result.update(gemm_spans(lab, p, decode))
    result.update(ew_spans(lab, p, decode))
    info = dict(mode=mode, inputs=kwargs, tokens=lab.b.M, contexts=lab.b.ctx, fa_profile=tiles)
    return lab, result, info
