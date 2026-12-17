"""One fixed synthetic image, one pre-armed high-priority graph per prefix.
Host work and all allocations are outside the device timestamps.
"""
import hashlib

import blake3
import numpy as np
import torch

from probe_ext import build, chal

DRY, EARLY, WAIT, IDLE, SHADOW = range(5)
BEGIN, BEFORE_KV, AFTER_KV, GATE, LAST = range(5)
FIELDS = ("mode delay block_count unsafe_at_start armed blocked owner start request go root park gate closed "
          "kv_before kv_after error previous previous_time last_before_park").split()
PERCENT = [50, 80, 90, 100]
SEED = 5029


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def geometry(small):
    n = 256 if small else 4224
    return dict(lanes=n, rounds=24 if small else 600, slices=16, checkpoint_every=1, contiguous=True,
                page_bytes=chal.PAGE, image_mib=64 if small else 80 * 1024, seed=SEED,
                prefix={p: (p * n + 99) // 100 for p in PERCENT})


def stream_ptr():
    return torch.cuda.current_stream().cuda_stream


def capture(stream, launch):
    # First launch every kernel outside capture, including all opaque vLLM
    # paths. Also instantiate and replay every executable before concurrency.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        launch()
        stream.synchronize()
        graph.capture_begin()
        launch()
        graph.capture_end()
        graph.replay()
        stream.synchronize()
    return graph


def resources(ext):
    a = ext.attributes()
    sm, registers, threads = a[:3]
    kernels = {name: dict(zip(("threads", "blocks_per_sm", "registers", "shared_bytes", "local_bytes"),
                              a[i:i+5], strict=True))
               for name, i in zip(("plain", "logged", "blocker", "gate", "trigger"), range(3, len(a), 5), strict=True)}
    b = kernels["blocker"]
    check(b["blocks_per_sm"] == 1, "blocker not exclusive")
    for name in ("plain", "logged"):
        k = kernels[name]
        r = k["threads"] * k["registers"]
        check(k["blocks_per_sm"] == 2 and r * 3 > registers, "chain occupancy changed")
        check(r + b["threads"] * b["registers"] > registers, "blocker permits chain co-residence")
        check(2*r + 32*32 <= registers and kernels["gate"]["registers"] <= 32, "gate may displace a block")
    check(sm == 132, "unexpected board")
    return dict(sms=sm, registers_per_sm=registers, threads_per_sm=threads, kernels=kernels)


class Probe:
    def __init__(self, small):
        self.ext = build()
        self.attrs = resources(self.ext)
        self.cfg = g = geometry(small)
        self.lo = torch.cuda.Stream(priority=0)
        self.hi = torch.cuda.Stream(priority=-1)
        self.attrs["priorities"] = [self.lo.priority, self.hi.priority]
        check(self.hi.priority < self.lo.priority, "no high-priority stream")
        self.traces = []
        self.small = small
        self.nsm = self.attrs["sms"]
        self.flag = torch.zeros(4, dtype=torch.int32, pin_memory=True)
        self.state = torch.empty(len(FIELDS), dtype=torch.int64, device="cuda")
        self.control = torch.zeros_like(self.state, device="cpu", pin_memory=True)
        self.npctl = self.control.numpy()
        self.host = torch.zeros(32, dtype=torch.uint8, pin_memory=True)
        self.mapped = self.host.numpy()
        gen = torch.Generator(device="cuda").manual_seed(g["seed"])
        self.image = torch.empty(g["image_mib"] << 20, device="cuda", dtype=torch.uint8)
        for part in self.image.split(1 << 28):
            part.random_(0, 256, generator=gen)
        pages = self.image.numel() // chal.PAGE
        check(not pages % g["slices"], "unequal slices")
        self.pt = torch.randperm(pages, device="cuda", generator=gen) * chal.PAGE + self.image.data_ptr()
        # A fixed public test vector, never a live nonce. Re-use enables an
        # exact comparison with chal.py and CPU BLAKE3 after every replay.
        nonce = hashlib.sha256(b"fast-start trial").digest()
        key = hashlib.sha256(b"fast-start synthetic root").digest()
        n = g["lanes"]
        terms = n * g["rounds"]
        self.ctr = torch.empty(16, dtype=torch.int32, device="cuda")
        self.ck = torch.empty(terms, dtype=torch.int64, device="cuda")
        self.key = torch.tensor(list(key), dtype=torch.uint8, device="cuda")
        self.scratch = torch.empty(16 * ((terms + 127) // 128), dtype=torch.int32, device="cuda")
        self.digest = torch.empty(32, dtype=torch.uint8, device="cuda")
        self.stamps = torch.zeros((n, 3), dtype=torch.int64, device="cuda")
        self.ids = torch.empty(self.nsm, dtype=torch.int32, device="cuda")
        self.sink = torch.zeros((self.nsm, 1024), dtype=torch.int32, device="cuda")
        self.ptrs = [x.data_ptr() for x in (self.state, self.ctr, self.ck, self.key, self.scratch, self.digest,
                                           self.host, self.stamps, self.flag, self.pt)] + [pages, *chal.nonce_words(nonce)]
        ref = chal.Challenge(self.pt, G=16, nlanes=n, S=g["rounds"], C=1, contig=1)
        ref.run(nonce)
        canonical = ref.ck.cpu().numpy().tobytes()
        self.expected = {k: blake3.blake3(canonical[:k * g["rounds"] * 8], key=key).digest()
                         for k in g["prefix"].values()}
        self.graph = {}
        # No cross-stream dependency on the first invocation of any kernel.
        self.reset(IDLE, root=1)
        with torch.cuda.stream(self.lo):
            self.occupy(1)
            self.lo.synchronize()
        for k in g["prefix"].values():
            for logged in (False, True) if k == n else (False,):
                self.reset(IDLE)
                self.ck.fill_(-1)
                torch.cuda.synchronize()
                self.graph[k, logged] = capture(self.hi, lambda: self.respond(k, logged))
                state = self.collect()
                check(state["root"] >= state["go"] > 0, "missing response time")
                self.verify(k)
                check(self.ck[:k * g["rounds"]].cpu().numpy().tobytes() == canonical[:k * g["rounds"] * 8],
                      "checkpoints differ from chal")
                check(bool((self.ck[k * g["rounds"]:] == -1).all()), "wrote outside logical prefix")
        self.reset(IDLE)
        self.shadow = capture(self.hi, lambda: self.respond(n, False, shadow=True))

    def reset(self, mode, delay=0, blocked=0, unsafe=False, root=0):
        self.flag.numpy().fill(0)
        self.mapped.fill(0)
        self.npctl.fill(0)
        self.npctl[:4] = [mode, delay, blocked, int(unsafe)]
        self.npctl[FIELDS.index("root")] = root
        self.state.copy_(self.control, non_blocking=True)
        torch.cuda.current_stream().synchronize()

    def collect(self):
        self.control.copy_(self.state, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        s = dict(zip(FIELDS, self.npctl.tolist(), strict=True))
        check(s["error"] == 0, f"bounded GPU rendezvous failed: {s['error']}")
        return s

    def verify(self, k):
        check(self.mapped.tobytes() == self.expected[k], "GPU digest differs from CPU")

    def emit(self, event, gid):
        self.ext.emit(stream_ptr(), self.state.data_ptr(), self.flag.data_ptr(), event, gid)

    def occupy(self, n):
        self.ext.occupy(stream_ptr(), self.state.data_ptr(), n, self.ids.data_ptr(), self.sink.data_ptr())

    def respond(self, k, logged, shadow=False):
        self.ext.respond(stream_ptr(), self.ptrs, k, self.cfg["rounds"], logged, shadow)

    def record_trace(self, r, s, blocked):
        a = self.stamps.cpu().numpy().copy()
        a[:, :2] -= s["request"]
        check(a[:, 0].min() >= r["go_ns"] and (a[:, 1] > a[:, 0]).all() and
              a[:, 1].max() <= r["root_ns"] < 2**31, "inconsistent lane timestamps")
        sms = set(a[:, 2])
        check(min(sms) >= 0 and max(sms) < 256 and not sms.intersection(blocked), "blocker leaked")
        if not self.small and s["mode"] == IDLE:
            check(len(sms) == self.nsm - len(blocked), "capacity trial omitted an available SM")
        r["trace"] = len(self.traces)
        self.traces.append(a.astype(np.int32))

    def run(self, mode, k=None, *, logged=False, available=None, span=None, delay=0):
        blocked = self.nsm - available if available is not None else 0
        check((mode == IDLE) == (span is None), "invalid span")
        check(not logged or k == self.cfg["lanes"], "traces use full grid")
        check(not blocked or mode == IDLE, "blockers need idle control")
        self.reset(mode, delay, blocked, span.unsafe if span else False)
        # Both graphs have already been replayed in isolation. No allocation,
        # event creation or host callback needed to release either stream.
        if blocked:
            with torch.cuda.stream(self.lo):
                self.occupy(blocked)
        if mode != DRY:
            with torch.cuda.stream(self.hi):
                (self.shadow if mode == SHADOW else self.graph[k, logged]).replay()
        if span:
            with torch.cuda.stream(self.lo):
                span.graph.replay()
        self.lo.synchronize()
        self.hi.synchronize()
        s = self.collect()
        if span:
            check(0 < s["start"] < s["closed"], "incomplete forward")
        if mode in (DRY, SHADOW):
            check(not s["park"], "unexpected park")
            return s["closed"] - s["start"]
        self.verify(k)
        req = s["request"]
        check(0 < req <= s["go"] < s["root"], "invalid response timing")
        r = dict(k=k, go_ns=s["go"] - req, root_ns=s["root"] - req)
        ids = []
        if blocked:
            check(s["blocked"] == blocked, "missing blocker")
            ids = self.ids[:blocked].cpu().tolist()
            check(len(set(ids)) == blocked, "repeated blocker SM")
            r["blocked"] = ids
        if span:
            check(req >= s["start"] + delay, "early trigger")
            check(s["park"] or s["closed"] >= s["start"], "missing final gate")
            if s["park"]:
                check(s["park"] >= req, "parked before request")
                if mode == WAIT:
                    check(s["go"] >= s["park"], "wait path crossed gate early")
            if span.kv:
                first = s["start"] if span.unsafe else s["kv_before"]
                last = s["kv_after"]
                check(first and first < last, "missing KV window")
                check(s["go"] >= last or s["root"] <= first, "challenge overlapped protected write")
                r.update(kv_from_ns=first-req, kv_until_ns=last-req)
            r.update(mode="early" if mode == EARLY else "wait", request_ns=req-s["start"],
                     gate=s["gate"], park_ns=s["park"]-req if s["park"] else None,
                     previous=s["previous"], previous_ns=s["previous_time"]-req, closed_ns=s["closed"]-req)
        if logged:
            self.record_trace(r, s, ids)
        return r
