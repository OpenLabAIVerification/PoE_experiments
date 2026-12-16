"""Anomaly 2, consequence for the workload totals: the five vLLM workloads replayed on the harness's image (as
a2_commit.py: weights, ws_chain, meta_chain, prealloc, staging buffer, witness attached, every commit checked; no
challenges), each twice per batching mode, in alternation:
  exact    prover.Image._commit_and_chain as shipped: the step's inputs go to the GPU by pageable copies (each waits
           for the stream), so the first event fires on an idle GPU and the window also holds the host's launch delay
  inline   the same function with the two host-to-device copies made from pinned buffers, non-blocking: the events
           and kernels queue behind the step's forward, as in-line kernels would (the README's assumption); the
           window then holds GPU time only. A batched flush runs after a sync (nothing queued ahead): there a short
           spin kernel (torch.cuda._sleep) is queued first so the launches still land before the GPU gets there.
           Everything else (values, host bookkeeping) is unchanged.
Per workload: summed commit time (the harness's 'commit_ms'), commits, per-commit medians.

    python anomalies/a2_replay.py [--batches 0,8] [--reps 1] [--out a2_replay.json]
"""
import argparse
import os
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import acommon as A  # noqa: E402
import a2_commit as A2  # noqa: E402  (build_image)
import b3k  # noqa: E402
import devmem  # noqa: E402
import paths  # noqa: E402
import prover  # noqa: E402
import witness  # noqa: E402
import run_harness as RH  # noqa: E402

C = A.C
SPIN = 500000                                         # cycles (~0.3-0.5 ms)


def commit_and_chain_inline(self, writes, hid, nsteps=None):
    """prover.Image._commit_and_chain (prealloc branch), copies from pinned buffers with non_blocking=True."""
    import blake3
    vf, act_layout, act_pieces = prover.vf, prover.act_layout, prover.act_pieces
    n = writes.shape[0]
    self.t += 1
    self.wstep[self.t] = np.full(n, self.nstep, dtype=np.int64) if nsteps is None else nsteps
    assert self.prealloc and not prover.TOKEN_OVERRIDE
    if torch.cuda.current_stream().query():           # nothing queued ahead (a batched flush runs after a sync):
        torch.cuda._sleep(SPIN)                       # a short spin keeps the GPU busy while the launches queue
        self._spun = getattr(self, "_spun", 0) + 1
    wa = np.ascontiguousarray(writes, dtype=np.int64)
    w = self.pw[:n]
    self._pin_w[:n].numpy()[:] = wa                         # (the previous commit's copies are done: it synced)
    w.copy_(self._pin_w[:n], non_blocking=True)
    req_t, pos_t, slots_t, ids_t = self.preq[:n], self.ppos[:n], self.pslot[:n], self.pids[:n]
    req_t.copy_(w[:, 0])
    pos_t.copy_(w[:, 1])
    slots_t.copy_(w[:, 2])
    self._pin_ids[:n].numpy()[:] = ((wa[:, 0] * 1000003 + wa[:, 1]) % 151936).astype(np.int32)
    ids_t.copy_(self._pin_ids[:n], non_blocking=True)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    self.commit(req_t, pos_t, ids_t, slots_t, n, hid)
    b3k.ext().root(self.ledger.data_ptr(), self.nled * 32, self.kt["led"], self.root_scr, self.root_out)   # Λ_t
    e1.record()
    h0 = time.perf_counter()
    recs = self.rec[:n].cpu().numpy().tobytes()
    Lt = self.root_out.cpu().numpy().tobytes()
    self.kvdlog[self.t] = self.kvd[:n].cpu().numpy().tobytes()
    idx = torch.clamp(slots_t, min=0, out=self.pidx[:n])
    self.hidlog[self.t] = torch.index_select(self.hiddig, 0, idx, out=self.phid[:n]).cpu().numpy().tobytes()
    D = blake3.blake3(recs, key=self.keys.dstep).digest()
    if self.ws_chain:
        for f, nf in self.cur_fwds:
            assert vf.fid_split(f)[0] == self.t and vf.act_end(nf) == act_layout(nf, act_pieces(nf))["end"]
            self.stair = vf.stair_update(self.stair, vf.act_end(nf), f)
    self.cur_fwds = []
    Wt = vf.stair_hash(self._kp, self.stair)
    self.ledlog[self.t], self.Wlog[self.t], self.stairlog[self.t] = Lt, Wt, list(self.stair)
    self.ledger_root = Lt
    self.chainlog.append(vf.chain_value(self._kp, self.chainlog[-1], self.t, n, D, Lt, Wt))
    if self.link is not None:
        self.link.commit(self.t, self.chainlog[-1])
    self.dmsg[self.t] = recs
    self.wlog[self.t] = writes
    ok = writes[:, 2] >= 0
    self.last_t[writes[ok, 2]] = self.t
    self.last_i[writes[ok, 2]] = np.nonzero(ok)[0]
    self.last_req[writes[ok, 2]] = writes[ok, 0]
    so = writes[ok, 2]
    self.slot_kvd[so] = np.frombuffer(self.kvdlog[self.t], dtype=np.uint8).reshape(-1, 32)[ok]
    self.slot_hid[so] = np.frombuffer(self.hidlog[self.t], dtype=np.uint8).reshape(-1, 32)[ok]
    self.slot_rp[so] = writes[ok, :2]
    self.slot_step[so] = self.wstep[self.t][ok]
    self.host_s += time.perf_counter() - h0
    return e0.elapsed_time(e1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="real", choices=["real", "synthetic"])
    ap.add_argument("--margin-mib", type=int, default=512)
    ap.add_argument("--batches", default="0,8")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workloads", default=",".join(RH.WORKLOADS))
    ap.add_argument("--out", default="a2_replay.json")
    a = ap.parse_args()
    C.assert_gpu_free()
    img = A2.build_image(a)
    T = img.pw.shape[0]
    img._pin_w = torch.empty(T, 3, dtype=torch.int64, pin_memory=True)
    img._pin_ids = torch.empty(T, dtype=torch.int32, pin_memory=True)
    W = devmem.Watch(history=True)
    W.start("setup end")
    smp = A.Sampler(period=0.01)
    exact = img._commit_and_chain
    inline = types.MethodType(commit_and_chain_inline, img)
    traces = {w: RH.load_trace(paths.trace_dir(), w) for w in a.workloads.split(",")}
    runs = []
    for rep in range(a.reps):
        for batch in [int(x) for x in a.batches.split(",")]:
            for w, tr in traces.items():
                for mode in (("exact", "inline") if (rep + batch // 8) % 2 == 0 else ("inline", "exact")):
                    img._commit_and_chain = exact if mode == "exact" else inline
                    img.reset_online()
                    img.set_batching(batch)
                    img.link = witness.Witness(b"witness secret (harness)", img.chainlog[0], m=128, kind="lane128", mt=0)
                    img.every_commit = True
                    cm, ncommit0 = [], img.t
                    img._spun = 0
                    h0 = time.perf_counter()
                    for writes, exec_ms, step_ms, d in tr:
                        cm.append(img.step(writes, d))
                    h1 = time.perf_counter()
                    img.link = None
                    cma = np.array(cm)
                    ex = float(sum(x[1] for x in tr))
                    r = dict(rep=rep, batch=batch, workload=w, mode=mode, steps=len(tr), commits=img.t - ncommit0,
                             commit_ms=float(cma.sum()), vllm_exec_ms=ex, pct_of_exec=100 * float(cma.sum()) / ex,
                             step_median_ms=float(np.median(cma[cma > 0])) if (cma > 0).any() else 0.0,
                             replay_s=h1 - h0, nvml=smp.window(h0, h1), spun=int(img._spun))
                    runs.append(r)
                    print(f"rep {rep} batch {batch} {w:>14} {mode:>6}: {r['commit_ms']:.2f} ms over {r['commits']} commits "
                          f"= {r['pct_of_exec']:.3f}% of vLLM exec ({r['spun']} behind a spin); median step {r['step_median_ms']:.4f} ms; SM "
                          f"{r['nvml'].get('sm_mhz_median')} MHz, capped {r['nvml'].get('sw_power_cap_frac', 0):.2f}",
                          flush=True)
                    del img._commit_and_chain
    smp.stop()
    summ = {}
    for batch in sorted({r["batch"] for r in runs}):
        for w in traces:
            e = [r for r in runs if (r["batch"], r["workload"], r["mode"]) == (batch, w, "exact")]
            i = [r for r in runs if (r["batch"], r["workload"], r["mode"]) == (batch, w, "inline")]
            summ[f"{batch}|{w}"] = dict(exact_ms=[r["commit_ms"] for r in e], inline_ms=[r["commit_ms"] for r in i],
                                        exact_pct=[r["pct_of_exec"] for r in e], inline_pct=[r["pct_of_exec"] for r in i],
                                        inline_over_exact=[x["commit_ms"] / y["commit_ms"] for x, y in zip(i, e)],
                                        commits=e[0]["commits"])
    row = dict(kind="anomaly2_replay_inline", **A.meta(__file__, extra=[prover.__file__, b3k.__file__, RH.__file__,
                                                                        os.path.join(A.HERE, "a2_commit.py"),
                                                                        os.path.join(A.HERE, "acommon.py")]),
               method=dict(weights=a.weights, batches=a.batches, reps=a.reps, workloads=list(traces),
                           note="no challenges during the replay (the harness ran challenges after each workload and "
                                "during some steps); exact and inline alternate per workload"),
               summary=summ, runs=runs)
    A.write_row(a.out, row)


if __name__ == "__main__":
    main()
