"""Anomaly 3: the cost of a pause gate between uncut GEMMs at prefill sizes (baseline/gates.py: resolved at decode
sizes, 1.5-2.8 us, but from 256 tokens up the difference between graphs with and without 321 gates was inside the
run-to-run noise).

Same stand-in forward as baseline/gates.py (baseline/common.Proxy: vLLM's layer structure without attention, random
BF16 weights of Qwen3-32B's shapes, 8 weight sets cycled over 64 layers, KV write, lm_head; the study's gate kernel,
never triggered), captured as one CUDA graph per variant:
  base     no gates
  g1       one gate before every GEMM, KV write and lm_head (321 gates)
  gK       K gates at each of those places (321*K): amplifies the effect, gives the marginal cost of a gate
Two changes against gates.py, both to beat the noise: many more rounds, and interleaving at the level of single
replays (each cycle replays the variants once each in a new random order; cost per gate = paired difference of
neighbouring replays). NVML SM clock and power per replay.

    python anomalies/a3_gates.py [--rounds 30] [--cycles 4] [--tokens 1,32,256,512,1024,2048,4096,8192] [--K 8]
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acommon as A  # noqa: E402

C = A.C
import model as M  # noqa: E402,F401  (baseline/model.py, registered as baseline/gates.py does)

C.register(M.__file__)


class ProxyK(C.Proxy):
    """common.Proxy whose 'gated<K>' mode puts K gates at each gate position (otherwise the same forward)."""

    def forward(self, n, lm_rows, mode="base", pieces=None):
        if not (mode.startswith("gated") and mode != "gated"):
            return super().forward(n, lm_rows, mode, pieces)
        K = int(mode[5:])
        if self.ext is None:
            self.ext = C.b3k()[1]
        ctl = self.ctl.data_ptr()
        ext = self.ext
        cnt = [0]
        orig = super().forward

        # run the parent's forward with mode "gated", but with a point() that launches K gates: the parent builds point()
        # inside forward, so wrap ext.gate instead
        class Rep:
            def gate(self_, c, i):
                for j in range(K):
                    ext.gate(c, i * K + j)
                cnt[0] += 1
        self.ext = Rep()
        try:
            orig(n, lm_rows, "gated", pieces)
        finally:
            self.ext = ext
        return cnt[0] * K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--cycles", type=int, default=4, help="cycles per token count per round (each: every variant once)")
    ap.add_argument("--tokens", default="1,32,256,512,1024,2048,4096,8192")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--decode-max", type=int, default=256)
    ap.add_argument("--sets", type=int, default=8)
    ap.add_argument("--nvtx", action="store_true")
    ap.add_argument("--out", default="a3_gates.json")
    a = ap.parse_args()
    C.assert_gpu_free()
    random.seed(23)
    ns = [int(x) for x in a.tokens.split(",")]
    import b3k as mod                                       # the study's kernels, built in anomalies/build (POE_SCRATCH)
    ext = mod.ext()
    assert C.b3k()[1] is ext                                # common.b3k() then reuses it (no build in baseline/)
    tag = __import__("hashlib").sha256(mod.SRC.replace("@ROUNDS@", mod._rounds_src()).encode()).hexdigest()[:10]
    px = ProxyK(max(ns), sets=a.sets)
    s = torch.cuda.Stream()
    variants = {"base": "base", "g1": "gated", f"g{a.K}": f"gated{a.K}"}
    cfg = {}
    for n in ns:
        lm = n if n <= a.decode_max else 1
        cfg[n] = {}
        for v, mode in variants.items():
            g, k = px.capture(n, lm, mode, None, s)
            cfg[n][v] = dict(graph=g, gates=k if mode != "base" else 0)
        print(f"captured n={n}: gates {[cfg[n][v]['gates'] for v in variants]}", flush=True)
    assert cfg[ns[0]]["g1"]["gates"] == 321
    smp = A.Sampler(period=0.005)

    def replay(g, tag):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        h0 = time.perf_counter()
        if a.nvtx:
            torch.cuda.nvtx.range_push(tag)
        with torch.cuda.stream(s):
            e0.record()
            g.replay()
            e1.record()
        torch.cuda.synchronize()
        if a.nvtx:
            torch.cuda.nvtx.range_pop()
        w = smp.window(h0, time.perf_counter())
        return dict(ms=e0.elapsed_time(e1), sm=w.get("sm_mhz_median"), power=w.get("power_w_median"))

    for n in ns:
        for v in variants:
            replay(cfg[n][v]["graph"], f"warm:{n}:{v}")
    data = {n: [] for n in ns}                               # rows: round, cycle, pos, variant, ms, sm, power
    t_start = time.time()
    for r in range(a.rounds):
        order = list(ns)
        random.shuffle(order)
        for n in order:
            replay(cfg[n]["base"]["graph"], f"settle:{n}")   # settle after the previous token count (untimed)
            for cyc in range(a.cycles):
                vs = list(variants)
                random.shuffle(vs)
                for pos, v in enumerate(vs):
                    x = replay(cfg[n][v]["graph"], f"r{r}c{cyc}:{n}:{v}")
                    x.update(round=r, cycle=cyc, pos=pos, v=v)
                    data[n].append(x)
        print(f"round {r} done ({time.time() - t_start:.0f} s)", flush=True)
    smp.stop()
    out = {}
    for n in ns:
        rows = data[n]
        G = {v: cfg[n][v]["gates"] for v in variants}
        by = {}
        for (r, cyc) in sorted({(x["round"], x["cycle"]) for x in rows}):
            by[(r, cyc)] = {x["v"]: x for x in rows if x["round"] == r and x["cycle"] == cyc}
        res = dict(gates=G, ms={v: A.summ([x["ms"] for x in rows if x["v"] == v]) for v in variants},
                   sm_mhz={v: A.summ([x["sm"] for x in rows if x["v"] == v and x["sm"]]) for v in variants},
                   power_w={v: A.summ([x["power"] for x in rows if x["v"] == v and x["power"]]) for v in variants})
        for v in variants:
            if v == "base":
                continue
            d = [(c[v]["ms"] - c["base"]["ms"]) * 1e3 / G[v] for c in by.values()]
            res[f"us_per_gate_{v}"] = A.summ(d)
            # per round: median over the round's cycles (as gates.py's per-round medians)
            pr = []
            for r in sorted({k[0] for k in by}):
                cs = [c for k, c in by.items() if k[0] == r]
                pr.append((np.median([c[v]["ms"] for c in cs]) - np.median([c["base"]["ms"] for c in cs])) * 1e3 / G[v])
            res[f"us_per_gate_{v}_per_round"] = A.summ(pr)
            res[f"pct_{v}"] = A.summ([100 * (c[v]["ms"] / c["base"]["ms"] - 1) for c in by.values()])
        # least squares over all replays of a cycle-blocked design: ms = cycle effect + b * gates
        X, y = [], []
        keys = list(by)
        for i, k in enumerate(keys):
            for v, x in by[k].items():
                row = np.zeros(len(keys) + 1)
                row[i] = 1
                row[-1] = G[v]
                X.append(row)
                y.append(x["ms"])
        X, y = np.array(X), np.array(y)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = max(1, len(y) - X.shape[1])
        cov = np.linalg.pinv(X.T @ X) * (resid @ resid) / dof
        res["lsq_us_per_gate_all_variants"] = dict(estimate=float(beta[-1] * 1e3), se=float(np.sqrt(cov[-1, -1]) * 1e3))
        out[str(n)] = res
        k1, kK = res["us_per_gate_g1"], res[f"us_per_gate_g{a.K}"]
        print(f"n {n:5d}: base {res['ms']['base']['median']:.3f} ms; g1 {k1['median']:+.2f} us/gate (CI {k1['ci95_median']}, "
              f"mean {k1['mean']:+.2f} +- {k1['sem']:.2f}); g{a.K} {kK['median']:+.2f} us/gate (CI {kK['ci95_median']}); "
              f"lsq {res['lsq_us_per_gate_all_variants']['estimate']:+.2f} +- {res['lsq_us_per_gate_all_variants']['se']:.2f}; "
              f"SM {res['sm_mhz']['base']['median']:.0f} MHz", flush=True)
    row = dict(kind="anomaly3_gates", **A.meta(__file__, extra=[mod.__file__, os.path.join(A.HERE, "acommon.py")],
                                               notes=f"b3k source tag {tag} (gate_kernel)"),
               method=dict(rounds=a.rounds, cycles=a.cycles, tokens=ns, K=a.K, decode_max=a.decode_max, weight_sets=a.sets,
                           variants=variants,
                           timing="CUDA events around one CUDA-graph replay; per cycle every variant once in random "
                                  "order; per-gate cost = (variant - base of the same cycle) / gates"),
               by_tokens=out, replays={str(n): v for n, v in data.items()})
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
