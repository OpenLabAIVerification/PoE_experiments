"""Anomaly 1, the original sequence: scripts/pause_graph.py's run order replayed with instruments. Same image, same
configs in the same order, same capture and timing code (reference, cut and gated graphs each captured then timed as
the median of 5 back-to-back replays; then 30 challenges during the gated graph), but every replay's time is kept,
with the NVML SM clock, power and power-cap state over it, and the idle time before each timed block (capture and
warm-up). The whole sequence runs --seqs times. Shows how much a pause_graph-style reference moves between configs and
why.

    python anomalies/a1_seq.py [--seqs 3] [--out a1_seq.json]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acommon as A  # noqa: E402
import prover  # noqa: E402

C = A.C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=3)
    ap.add_argument("--challenges", type=int, default=30)
    ap.add_argument("--out", default="a1_seq.json")
    a = ap.parse_args()
    C.assert_gpu_free()
    img = prover.Image(5527, prover.Keys(b"p" * 32, b"v" * 32), workspace_bytes=1558183936)   # as pause_graph.py
    rng = np.random.default_rng(11)
    ctl = img.pause_ctl(); c = ctl.numpy(); c[:] = 0
    sA, _ = img.streams()
    smp = A.Sampler(period=0.005)
    for i in range(5):
        img.idle_response_ms(b"w%d" % i)
    [img.idle_response_ms(b"warm%d" % i) for i in range(30)]
    for i in range(10):
        time.sleep(1.0)
        img.idle_response_ms(b"rest%d" % i)
    last_busy = [time.perf_counter()]

    def capture(n, pieces, gates, fine):
        slots = torch.from_numpy(rng.choice(img.nslots, n, replace=False).astype(np.int64)).cuda()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(sA):
            img.forward_proxy(slots, n, ctl=ctl if gates else None, pieces=pieces, fine=fine, layers=8)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=sA):
            img.forward_proxy(slots, n, ctl=ctl if gates else None, pieces=pieces, fine=fine)
        torch.cuda.synchronize()
        return g, slots

    def timed(g, reps=5):
        idle_before = time.perf_counter() - last_busy[0]
        ts = []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            h0 = time.perf_counter()
            with torch.cuda.stream(sA):
                e0.record(); g.replay(); e1.record()
            torch.cuda.synchronize()
            w = smp.window(h0, time.perf_counter())
            ts.append(dict(ms=e0.elapsed_time(e1), sm=w.get("sm_mhz_median"), power_inst=w.get("power_inst_w_median"),
                           pcap=w.get("sw_power_cap_frac"), temp=w.get("temp_c")))
        last_busy[0] = time.perf_counter()
        return dict(median=float(np.median([x["ms"] for x in ts])), reps=ts, host_s_since_last_timed=idle_before)

    configs = [(25, 1, False), (25, 1, True), (1024, 1, True), (1024, 4, True), (2048, 1, True), (2048, 8, True),
               (2048, 16, True), (8192, 32, True)]
    seqs = []
    for s in range(a.seqs):
        out = []
        for n, pieces, fine in configs:
            h0 = time.perf_counter()
            g0, _ = capture(n, 1, False, True); base = timed(g0); del g0
            gc, _ = capture(n, pieces, False, True); cut = timed(gc); del gc
            gg, _ = capture(n, pieces, True, fine); gated = timed(gg)
            hc = time.perf_counter()
            for k in range(a.challenges):                    # the challenge loop of pause_graph.py (timing not kept)
                c[:] = 0
                torch.cuda.synchronize()
                ef = torch.cuda.Event()
                t_launch = time.perf_counter()
                with torch.cuda.stream(sA):
                    gg.replay(); ef.record()
                t_trig = t_launch + float(rng.uniform(0.05, 0.9)) * gated["median"] / 1e3
                while time.perf_counter() < t_trig:
                    pass
                c[0] = 1
                while c[1] == 0 and not ef.query():
                    pass
                if int(c[1]) - 1 >= 0:
                    img.respond(b"g%d-%d-%d-%d" % (n, pieces, fine, k))
                c[0] = 0
                torch.cuda.synchronize()
            last_busy[0] = time.perf_counter()
            wch = smp.window(hc, last_busy[0])
            del gg
            row = dict(tokens=n, pieces=pieces, fine=fine, base=base, cut=cut, gated=gated,
                       cut_pct=100 * (cut["median"] / base["median"] - 1), gated_pct=100 * (gated["median"] / base["median"] - 1),
                       challenge_loop=dict(s=last_busy[0] - hc, sm=wch.get("sm_mhz_median"), temp=wch.get("temp_c")),
                       config_s=time.perf_counter() - h0)
            out.append(row)
            f = lambda d: f"{d['median']:.2f} ms (reps {', '.join(f'{x['ms']:.1f}@{x['sm']:.0f}' for x in d['reps'] if x['sm'])} MHz; idle before {d['host_s_since_last_timed']:.2f} s)"
            print(f"seq {s} {n:5d} tok {pieces:2d} pc: base {f(base)}\n      cut {f(cut)}\n      gated {f(gated)}\n"
                  f"      cut {row['cut_pct']:+.1f}%, gated {row['gated_pct']:+.1f}%", flush=True)
        seqs.append(out)
    smp.stop()
    summary = {}
    for i, (n, pieces, fine) in enumerate(configs):
        k = f"{n}x{pieces}{'' if fine else ' per layer'}"
        summary[k] = dict(base_ms=[q[i]["base"]["median"] for q in seqs], cut_ms=[q[i]["cut"]["median"] for q in seqs],
                          gated_ms=[q[i]["gated"]["median"] for q in seqs], cut_pct=[q[i]["cut_pct"] for q in seqs],
                          gated_pct=[q[i]["gated_pct"] for q in seqs],
                          base_sm=[float(np.median([x["sm"] for x in q[i]["base"]["reps"] if x["sm"]])) for q in seqs])
    row = dict(kind="anomaly1_pause_graph_sequence", **A.meta(__file__, extra=[prover.__file__, os.path.join(A.HERE, "acommon.py")]),
               method=dict(seqs=a.seqs, challenges=a.challenges, configs=configs,
                           note="pause_graph.py's order and timing (median of 5 replays per graph, right after its "
                                "capture), with per-replay NVML windows; challenge-loop timings not kept"),
               summary=summary, seqs=seqs)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
