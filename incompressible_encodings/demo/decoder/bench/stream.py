"""Measurement 2 (streaming) and 4 (encode rate) of README.md, GPU 07 only.

Buffer: 840,294 rows x 5,120 BF16 (8.01 GiB), random bits, encoded once with encode_ (timed: measurement 4).
Split into 3 chunks of 280,098 rows (2.87 GB); a unit works on one chunk, units rotate over the chunks, so no unit
finds its input in L2 (50 MiB).
  *_L2      171 launches of 1,638 rows (16,773,120 B <= 16 MiB) into one 16 MiB scratch, captured as one CUDA graph
            (the integration pattern: panel decode into an L2-resident scratch); read_L2 = the read-only kernel with the
            same launches (plain read reference with the same geometry).
  *_full    one launch over the chunk, into the same rows of a full-size (8 GiB) output.
  read_full one read-only launch over the chunk (same geometry as decode_full, no stores).
  torch_copy_full  torch copy_ of the chunk into the full-size output (cudaMemcpy-class reference).
single: one unit after >= 120 ms idle, all variants in random order per round, ROUNDS rounds. Time of a unit: the unit is
        captured in one CUDA graph between two one-block stamp kernels; time = first stamp's end -> second stamp's
        start (globaltimer), i.e. without the ~50-100 us the idle GPU takes to start the first kernel (CUDA-event time
        reported too). The *_clk twins run the instrumented kernels instead (SM clock from clock64 / globaltimer of
        every block; their per-block atomics slow the short L2-panel launches, so only their clock is used there).
cap:    each plain variant back to back for 3.5 s, first 1 s dropped, CAP_ROUNDS rounds, NVML 10 ms.
Rate = encoded bytes read per second (= decoded bytes written for decode/copy).
Usage: python bench/stream.py [rounds] [cap_rounds]"""
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "bench"))
import common  # noqa: E402

torch = common.start(__file__)
import harness as H  # noqa: E402
import s2w  # noqa: E402

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CAP_ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
K, PR, PPC, NCH = 5120, 1638, 171, 3
RB = 2 * K
CR = PR * PPC
N = CR * NCH
MID, SK = 7, common.SESSION_KEY
B0 = s2w._base0(MID, SK)
W = K // 4

sampler = common.Sampler()
t_start = time.time()
torch.manual_seed(1)
enc = torch.empty((N, K), dtype=torch.int16, device="cuda")
for i in range(0, N, 65536):                                     # random bits, in pieces (no 8 GiB temporary)
    enc[i:i + 65536].random_(-2 ** 15, 2 ** 15)
out = torch.empty_like(enc)
scratch = torch.empty(PR * K, dtype=torch.int16, device="cuda")
sink = torch.zeros(64, dtype=torch.int64, device="cuda")
rec = torch.zeros(4, dtype=torch.int64, device="cuda")
torch.cuda.synchronize()

# ---------------------------------------------------------------- measurement 4: encode rate (in place, read + write)
enc_rows = []
for rep in range(3):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    time.sleep(0.2)
    t0 = time.perf_counter()
    e0.record()
    s2w.encode_(enc, MID + rep, SK)            # rep 0 encodes the random bits; reps 1, 2 encode again (same work)
    e1.record()
    e1.synchronize()
    ms = e0.elapsed_time(e1)
    w = sampler.window(t0, time.perf_counter())
    enc_rows.append(dict(rep=rep, ms=ms, gbs=N * RB / ms / 1e6, sm_mhz_nvml=w.get("sm_mhz_median"),
                         power_w_nvml=w.get("power_w_median"), nvml_samples=w.get("samples")))
    print(f"encode_ 8.01 GiB in place: {ms:.2f} ms = {N * RB / ms / 1e6:.1f} GB/s (NVML {w.get('sm_mhz_median')} MHz, "
          f"{w.get('power_w_median')} W)", flush=True)
s2w.encode_(enc, MID, SK)                                        # content: encoded words of matrix MID (random data)
torch.cuda.synchronize()


def chunk(c):
    return c * CR


rec_st = torch.zeros(8, dtype=torch.int64, device="cuda")


def stamp(i):
    """A one-block instrumented read kernel (32 B) writing its start/end into rec_st[4i:4i+4]."""
    s2w._launch("read", sink.data_ptr(), sink.data_ptr() + 256, 0, 1, 4, B0, 0, rec=rec_st.data_ptr() + 32 * i,
                clk=True)


def graphs_of(bodies):
    """Capture each body (enqueues work on the current stream) as a CUDA graph; returns the replay callables."""
    out_ = []
    for body in bodies:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()                                               # warm-up outside capture (plans cached)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            body()
        out_.append(g.replay)
    return out_


def l2_graph(kind, clk, stamped=False):
    def mk(c):
        def body():
            if stamped:
                stamp(0)
            for i in range(PPC):
                r0 = chunk(c) + i * PR
                dst = sink.data_ptr() if kind == "read" else scratch.data_ptr()
                s2w._launch(kind, enc.data_ptr() + r0 * RB, dst, r0, PR, W, B0, 0,
                            rec=rec.data_ptr() if clk else 0, clk=clk)
            if stamped:
                stamp(1)
        return body
    return graphs_of([mk(c) for c in range(NCH)])


def full_units(kind, clk, stamped=False):
    """Plain: direct launches. Stamped: stamp, launch, stamp captured as a graph (no host gaps inside the span)."""
    def mk(c):
        r0 = chunk(c)
        dst = sink.data_ptr() if kind == "read" else out.data_ptr() + r0 * RB

        def f():
            if stamped:
                stamp(0)
            s2w._launch(kind, enc.data_ptr() + r0 * RB, dst, r0, CR, W, B0, 0, rec=rec.data_ptr() if clk else 0,
                        clk=clk)
            if stamped:
                stamp(1)
        return f
    fs = [mk(c) for c in range(NCH)]
    return graphs_of(fs) if stamped else fs


def torch_units(stamped=False):
    def mk(c):
        a, b = enc[chunk(c):chunk(c) + CR], out[chunk(c):chunk(c) + CR]

        def f():
            if stamped:
                stamp(0)
            b.copy_(a)
            if stamped:
                stamp(1)
        return f
    fs = [mk(c) for c in range(NCH)]
    return graphs_of(fs) if stamped else fs


def stamps_body():
    stamp(0)
    stamp(1)


nb = CR * RB
vs = []
for kind in ("decode", "copy", "read"):
    vs.append(H.Variant(f"{kind}_L2", l2_graph(kind, False, True), nb,
                        dict(kind=kind, target="L2 scratch 16 MiB", launches_per_unit=PPC, rows_per_launch=PR,
                             stamped=True), rec=rec_st, cap_units=l2_graph(kind, False)))
    vs.append(H.Variant(f"{kind}_full", full_units(kind, False, True), nb,
                        dict(kind=kind, target="full-size output", launches_per_unit=1, rows_per_launch=CR,
                             stamped=True), rec=rec_st, cap_units=full_units(kind, False)))
vs.append(H.Variant("torch_copy_full", torch_units(True), nb, dict(kind="torch copy_", target="full-size output",
                                                                    stamped=True), rec=rec_st,
                    cap_units=torch_units()))
st_only = H.Variant("stamps_only", graphs_of([stamps_body]), 0, dict(stamped=True), rec=rec_st)
clk = []
for kind in ("decode", "copy", "read"):
    clk.append(H.Variant(f"{kind}_L2_clk", l2_graph(kind, True), nb, dict(kind=kind, target="L2 scratch 16 MiB",
                                                                          instrumented=True), rec=rec))
    clk.append(H.Variant(f"{kind}_full_clk", full_units(kind, True), nb, dict(kind=kind, target="full-size output",
                                                                              instrumented=True), rec=rec))
# check: the last panel of chunk 0 left in the scratch by decode_L2 == the same rows from decode_full, and encoding
# them again gives the encoded rows back
vs[0].units[0]()
vs[1].units[0]()
torch.cuda.synchronize()
lo = (PPC - 1) * PR
chk = out[lo:lo + PR].clone()
ok_l2 = torch.equal(scratch.view(PR, K), chk)
w2 = out[:64].clone()                # rows 0..63 (encode_ keys rows from 0 of the tensor it is given)
s2w.encode_(w2, MID, SK)
ok_rt = torch.equal(w2, enc[:64])
print(f"check: decode_L2 last panel == decode_full rows {ok_l2}; encode(decoded rows 0..63) == encoded {ok_rt}",
      flush=True)
assert ok_l2 and ok_rt
for v in vs + clk:
    for u in v.units + v.cap_units:                              # warm-up: every unit once
        u()
torch.cuda.synchronize()
print(f"setup done {time.time() - t_start:.0f} s", flush=True)

H.single_rounds(torch, vs + clk + [st_only], ROUNDS, gap=0.12, sampler=sampler)
print(f"single done {time.time() - t_start:.0f} s", flush=True)
H.cap_rounds(torch, vs, CAP_ROUNDS, sampler, seconds=3.5, warm=1.0, idle_s=0.5)
print(f"cap done {time.time() - t_start:.0f} s", flush=True)
sampler.stop()

rows = {v.key: H.summarize(v) for v in vs + clk + [st_only]}
st_ms = rows["stamps_only"]["single"]["span_ms"]["median"]
adv = common.ADV_HBM / 1e9


def med(k, cond, f):
    r = rows[k].get(cond)
    return r[f]["median"] if r and r.get(f) else None


table = []
for v in vs:
    k = v.key
    sg = rows[k]["single"]
    span = [x["span_ms"] for x in v.single]                      # first stamp's end -> second stamp's start
    s_rate = common.stats([nb / (m / 1e3) / 1e9 for m in span])
    s = s_rate["median"]
    c = med(k, "cap", "rate_gbs")
    tw = rows.get(k + "_clk", {}).get("single", {})
    table.append(dict(variant=k, single_gbs=s, single_gbs_stats=s_rate, single_pct=s / adv * 100,
                      single_event_gbs=sg["rate_event_gbs"]["median"],
                      single_event_minus_span_us=sg["outside_span_us"]["median"],
                      single_sm_mhz_kernel_twin=tw.get("sm_mhz_kernel", {}).get("median") if tw else None,
                      single_twin_span_gbs=tw.get("rate_span_gbs", {}).get("median") if tw else None,
                      cap_gbs=c, cap_gbs_stats=rows[k]["cap"]["rate_gbs"], cap_pct=c / adv * 100,
                      cap_round_medians=rows[k]["cap"]["round_rate_medians"],
                      cap_sm_mhz_nvml=rows[k]["cap"]["sm_mhz_nvml"], cap_power_w=rows[k]["cap"]["power_from_energy_w"],
                      cap_flag=rows[k]["cap"]["cap_flag"]))
tab = {r["variant"]: r for r in table}
ratios = {}
for tgt in ("L2", "full"):
    for cond in ("single", "cap"):
        d, cp, rd = (tab[f"{k}_{tgt}"][f"{cond}_gbs"] for k in ("decode", "copy", "read"))
        ratios[f"{tgt}_{cond}"] = dict(decode_over_copy=d / cp, decode_over_read=d / rd, copy_over_read=cp / rd)
print(f"stamps only (graph): first stamp end -> second stamp start {st_ms * 1e3:.2f} us (not subtracted)")
for r in table:
    tw = (f" twin {r['single_twin_span_gbs']:7.1f} at {r['single_sm_mhz_kernel_twin']:5.0f} MHz"
          if r["single_twin_span_gbs"] else "")
    print(f"{r['variant']:16s} single {r['single_gbs']:7.1f} GB/s ({r['single_pct']:5.1f}%) event {r['single_event_gbs']:7.1f}"
          f" (+{r['single_event_minus_span_us']:.0f} us){tw} | cap {r['cap_gbs']:7.1f} GB/s ({r['cap_pct']:5.1f}%) rounds "
          f"{[round(x) for x in r['cap_round_medians']]} NVML MHz {r['cap_sm_mhz_nvml']} W "
          f"{[round(x) for x in r['cap_power_w'] if x]} flag {[round(x, 2) for x in r['cap_flag']]}", flush=True)
for k, v in ratios.items():
    print(f"ratio {k:12s} " + "  ".join(f"{a} {b:.3f}" for a, b in v.items()))
common.write("stream.json", dict(meta=common.meta(__file__, notes=__doc__), encode=enc_rows, table=table, ratios=ratios,
                                 variants=rows, rounds=ROUNDS, cap_rounds=CAP_ROUNDS,
                                 geometry=dict(rows=N, K=K, chunk_rows=CR, panel_rows=PR, panels_per_chunk=PPC,
                                               plan_panel=s2w._plan(W, PR, 2, 132), plan_chunk=s2w._plan(W, CR, 2, 132))))
