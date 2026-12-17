"""Tests of the native responder (responder.py) on one GPU, without vLLM. Use live/job.sh.

  python live/responder_test.py kernels [--out FILE]    reduced size, for compute-sanitizer: the host BLAKE2b against
        chal.nonce_words, the queued challenge against chal.Challenge and b3k.root (no gate, layer gates, -1), the
        commit gate passing and parking, the protocol test's first-launch kernels. Each challenge is started before its
        launch (compute-sanitizer returns from a launch only after the kernel ran, so a launch waiting for a later go
        would never return).
  python live/responder_test.py protocol [--out FILE]   full-size challenge on a static image, a real witness process
        with a fixed schedule of nonces, a stand-in engine (announce, resets, layer gates, commit gate, commit kernels,
        commit), device-wide synchronisations and kernels launched for the first time during a forward (lazy module
        loading); every reply must fit the witness's log (SPEC 8.1) and equal the Python challenge on that image.
        --wait-ms 1 makes launched challenges give up often (the retry path).
"""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import random
import secrets
import sys
import tempfile
import threading
import time

import numpy as np
import torch

import b3k
import chal
import chal_kb
import paths
import responder
import rowmeta
import witness
import witness_log
from witness_proc import Link

PAGE = chal.PAGE


class Static:
    """A static image of npages pages of random bytes, its page table and the lane128 challenge over it."""

    def __init__(self, npages, nlanes, S, G=16, seed=1):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.buf = torch.randint(0, 256, (npages * PAGE,), dtype=torch.uint8, device="cuda", generator=g)
        order = torch.randperm(npages, generator=torch.Generator().manual_seed(seed))
        pt = [self.buf.data_ptr() + int(i) * PAGE for i in order]
        self.ch = chal.Challenge(torch.tensor(pt, dtype=torch.int64, device="cuda"), G=G, nlanes=nlanes, S=S, C=1,
                                 contig=1)
        self.key = secrets.token_bytes(32)
        self.kt = b3k.key_tensor(self.key)
        self.scratch = b3k.root_scratch(self.ch.ck.nbytes)
        self.response = torch.empty(8, dtype=torch.int32, device="cuda")
        self.stream = torch.cuda.Stream()

    def answer(self, nonce, gate):
        """The Python path (Image.answer)."""
        with torch.cuda.stream(self.stream):
            self.ch.run(nonce if gate is None else chal_kb.gate_nonce(nonce, gate))
            b3k.ext().root(self.ch.ck.data_ptr(), self.ch.ck.nbytes, self.kt, self.scratch, self.response)
            out = self.response.cpu().numpy().tobytes()
        self.stream.synchronize()
        return out

    def responder(self, ctl, wait_ms=responder.WAIT_MS):
        return responder.Responder(ctl.data_ptr(), self.ch, self.kt, self.scratch, self.response, wait_ms)


FRESH = 32
_fresh = None


def fresh(i):
    """Launch kernel i of FRESH distinct trivial kernels on the current stream. With lazy module loading (PyTorch's
    default) the first launch of each loads it, which orders later work behind the work already submitted."""
    global _fresh
    if _fresh is None:
        from torch.utils.cpp_extension import load_inline
        cases = "".join(f"    case {k}: fresh_k<{k}><<<1, 32, 0, s>>>((unsigned*)p); break;\n" for k in range(FRESH))
        src = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n"
               "template <int K> __global__ void fresh_k(unsigned* p) { if (threadIdx.x == 0) atomicAdd(p, K + 1u); }\n"
               "void fresh(int64_t i, int64_t p) {\n  cudaStream_t s = at::cuda::getCurrentCUDAStream();\n"
               "  switch (i) {\n" + cases + "  }\n}\n")
        _fresh = (load_inline(name="rsp_fresh", cpp_sources="void fresh(int64_t i, int64_t p);", cuda_sources=src,
                              functions=["fresh"], extra_cuda_cflags=["-O3", "-arch=sm_90"],
                              build_directory=paths.build_dir("rsp_fresh"), verbose=False),
                  torch.zeros(1, dtype=torch.int32, device="cuda"))
    _fresh[0].fresh(i, _fresh[1].data_ptr())


def pause_words():
    """The pause gates' words, as gates.GateBank allocates them."""
    return torch.zeros(4, dtype=torch.int32, pin_memory=True)


def kernels():
    out = {}
    rng = random.Random(5)
    for n in [0, 1, 32, 55, 56, 57, 127, 128, 129, 200, 256, 300]:
        for _ in range(3):
            msg = bytes(rng.getrandbits(8) for _ in range(n))
            assert responder.nonce_words(msg) == chal.nonce_words(msg), n
    for gate in (1000, 64000, -1, 0, 123456789):
        nonce = secrets.token_bytes(32)
        m = chal_kb.gate_nonce(nonce, gate)
        assert len(m) == 56 and responder.nonce_words(m) == chal.nonce_words(m), gate
    out["nonce_words"] = "match"
    img = Static(npages=32, nlanes=64, S=8)
    ctl = pause_words()
    rsp = img.responder(ctl)
    gpu = []
    for gate in (None, 1000, 64000, -1, None, 2000):
        nonce = secrets.token_bytes(32)
        got, ns = rsp.run(nonce, gate)
        want = img.answer(nonce, gate)
        assert got == want, gate
        gpu.append(ns)
    out["queued_challenges"] = len(gpu)
    # The commit gate: passes without a pause request; parks with one and records the step after its release.
    words = ctl.numpy()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        rsp.commit_gate(7)
    s.synchronize()
    assert words[2] == 7 and words[1] == 0
    words[0] = 1
    seen = []

    def release():      # another thread: under compute-sanitizer the launch returns only after the kernel ran
        t0 = time.monotonic()
        while words[1] != 0x80000000 - (1 << 32):
            if time.monotonic() - t0 > 600:
                seen.append("timeout")
                break
        seen.append(int(words[2]))
        words[0] = 0

    th = threading.Thread(target=release)
    th.start()
    with torch.cuda.stream(s):
        rsp.commit_gate(8)
    th.join()
    s.synchronize()
    assert seen == [7] and words[2] == 8 and words[1] == 0, seen
    out["commit_gate"] = "passes, parks, releases"
    rsp.stop()
    for i in range(FRESH):                      # the protocol test's first-launch kernels
        fresh(i)
    torch.cuda.synchronize()
    assert int(_fresh[1].item()) == FRESH * (FRESH + 1) // 2
    out["fresh_kernels"] = FRESH
    ctl[:] = 0                                  # the stand-in engine's other kernels: a layer gate (passes), a sleep
    b3k.ext().gate(ctl.data_ptr(), 1000)
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    assert ctl.tolist() == [0, 0, 0, 0]
    out["stand_in_kernels"] = "gate, sleep"
    return out


def protocol(work, wait_ms, steps=600, layers=8, nonces=400, seed=3):
    rng = random.Random(seed)
    img = Static(npages=256, nlanes=4224, S=600)
    ctl = pause_words()
    rsp = img.responder(ctl, wait_ms)
    idle = [rsp.run(secrets.token_bytes(32), None)[1] for _ in range(20)][5:]
    out = dict(wait_ms=wait_ms, idle_gpu_ms=float(np.median(idle) / 1e6))
    us = lambda x: int(x * 1750)                            # torch.cuda._sleep takes cycles (about 1.75 GHz)
    gaps = [int(rng.uniform(0.2, 8.0) * 1e6) for _ in range(nonces)]
    syncs = []
    fresh(0)                                                    # builds the module; kernels 1.. load during forwards
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        log = Path(work or tmp) / "witness.log"
        genesis, layout = secrets.token_bytes(32), secrets.token_bytes(32)
        link = Link(log, genesis, layout=layout, m=0, kind="lane128", gaps=gaps, reader=False)
        rsp.start(link.socket.fileno())
        es = torch.cuda.Stream()
        gate = b3k.ext().gate
        loads = []
        t_end = time.monotonic() + sum(gaps) / 1e9 + 0.5 + nonces * 0.004
        t = 0
        with torch.cuda.stream(es):
            while time.monotonic() < t_end or t < steps:
                t += 1
                if t % 200 == 0:
                    print("step", t, rsp.stats(), file=sys.stderr, flush=True)
                rsp.check()
                rsp.announce(t, secrets.token_bytes(32))
                torch.cuda._sleep(us(rng.choice([0, 20, 100])))          # resets and ingress
                for k in range(1, layers + 1):
                    torch.cuda._sleep(us(rng.uniform(20, 300)))
                    gate(ctl.data_ptr(), 1000 * k)
                    if len(loads) < FRESH - 1 and t > 20 and rng.random() < 0.01:
                        fresh(len(loads) + 1)                         # first launch: a lazy module load mid-forward
                        loads.append(t)
                torch.cuda._sleep(us(rng.uniform(5, 50)))                 # logits
                rsp.commit_gate(t)
                torch.cuda._sleep(us(rng.uniform(5, 200)))                # records, ledger root
                es.synchronize()
                rsp.commit(t, secrets.token_bytes(32))
                if rng.random() < 0.3:
                    time.sleep(rng.uniform(0, 0.003))                     # sampling, scheduling: between steps
                if rng.random() < 0.02:
                    s0 = time.perf_counter()
                    torch.cuda.synchronize()                              # device-wide, while a challenge is queued
                    syncs.append(time.perf_counter() - s0)
        rsp.stop()
        link.close()
        rsp.check()
        entries = witness_log.read(log)
        st = witness_log.state(entries)
        assert st["T"] == t and not st["pending"] and st["open"] is None, "incomplete exchange"
        gates, ms = [], []
        for c in st["challenges"]:
            assert c["reply"] is not None, c["cid"]
            tt, g = __import__("struct").unpack_from("<Qq", c["reply"])
            c.update(t=tt, gate=None if g == witness.NO_GATE else g, kind="lane128", m=0,
                     reply_kind=c["reply"][16:32], response=c["reply"][32:])
            witness_log.check_reply(c)
            assert c["gate"] in (None, -1) or c["gate"] in range(1000, (layers + 1) * 1000, 1000), c["gate"]
            assert c["response"] == img.answer(c["nonce"], c["gate"]), c["cid"]
            gates.append(c["gate"])
            ms.append((c["time_reply"] - c["time_issue"]) / 1e6)
        stages = rsp.stages()
        if work:
            np.save(Path(work) / "reply_stages.npy", stages)    # live/reply_stages.py reads it with witness.log
    assert len(st["challenges"]) == nonces == len(stages)
    q = lambda x: dict(zip(("median", "p90", "p99", "max"), np.round([*np.percentile(x, [50, 90, 99]), np.max(x)], 3).tolist()))
    kinds = np.array([-2 if g is None else (-1 if g == -1 else 1) for g in gates])
    out.update(steps=t, replies=len(ms), between_steps=int((kinds == -2).sum()), at_layer_gates=int((kinds == 1).sum()),
               at_commit_gate=int((kinds == -1).sum()), all_fit_the_log_and_match=True,
               reply_ms=q(np.array(ms)), reply_ms_layer_gates=q(np.array(ms)[kinds == 1]),
               reply_ms_between=q(np.array(ms)[kinds == -2]) if (kinds == -2).any() else None,
               gpu_ms=q(stages[:, 9] / 1e6), device_syncs=len(syncs), first_launches_mid_forward=len(loads),
               device_sync_ms=q(np.array(syncs) * 1e3) if syncs else None, stats=rsp.stats())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("kernels", "protocol"))
    p.add_argument("--out", type=Path)
    p.add_argument("--work", type=Path, help="keep the protocol test's witness log here (a new folder)")
    p.add_argument("--wait-ms", type=float, default=responder.WAIT_MS,
                   help="how long a launched challenge waits for its start (small: exercise the retries)")
    a = p.parse_args()
    faulthandler.dump_traceback_later(120, repeat=True)
    if a.work:
        a.work.mkdir(parents=True)
    files = rowmeta.src_files()
    meta = rowmeta.meta(__file__, argv=sys.argv[1:], extra_files=files)
    meta["job_id"] = os.environ.get("POE_JOB_ID")
    row = dict(mode=a.mode, **(kernels() if a.mode == "kernels" else protocol(a.work, a.wait_ms)))
    row["meta"] = rowmeta.recheck(meta, __file__, files)
    print(json.dumps({k: v for k, v in row.items() if k != "meta"}, indent=1))
    if a.out:
        with a.out.open("x") as f:
            json.dump(row, f, indent=2)
            f.write("\n")
