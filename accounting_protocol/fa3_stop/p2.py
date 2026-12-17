"""Full p2 replies on fast_start's prearmed, high-priority graph.

The chain, its three-word SM bitmap, and its clocks are side_by_side's p2.
The image, reference checkpoints, CPU keyed BLAKE3, GPU tree and host
publication come from fast_start. No live nonce, KV writes or partial reply.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
FAST = HERE.parent / "fast_start"
CHAIN = HERE.parent / "side_by_side" / "chain.cu"
THREADS = (512, 256, 128, 64, 32)


def _private_probe():
    # Probe.__init__ looks up build, resources and geometry in its own module.
    # Load a private copy for those bindings. Ordinary fast_start imports keep
    # their original kernel, occupancy checks and prefix geometry.
    spec = importlib.util.spec_from_file_location("_p2_base", FAST / "probe.py")
    base = importlib.util.module_from_spec(spec)
    original_path = sys.path[:]
    try:
        sys.path.insert(0, str(FAST))
        import probe_ext
        spec.loader.exec_module(base)
    finally:
        sys.path[:] = original_path
    return base, probe_ext


_base, _ext = _private_probe()
capture, check = _base.capture, _base.check
DRY, EARLY, WAIT, IDLE, SHADOW = _base.DRY, _base.EARLY, _base.WAIT, _base.IDLE, _base.SHADOW
BEGIN, GATE, LAST = _base.BEGIN, _base.GATE, _base.LAST
_base_geometry = _base.geometry


def files():
    return ([Path(__file__), CHAIN] + [FAST / f for f in ("probe.py", "probe.cu", "probe_ext.py")]
            + [HERE.parent / "src" / f for f in ("b3k.py", "chal.py", "paths.py")])


def geometry(small):
    g = _base_geometry(small)
    g.update(prefix={100: g["lanes"]}, variant="p2", lanes_per_warp=2,
             threads_per_block=512, blocks=g["lanes"] // 32)
    return g


def section(text, start, end):
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError(f"source changed between {start!r} and {end!r}")
    return text[text.index(start):text.index(end)]


def source():
    code = _ext.source()
    side = section(CHAIN.read_text(), "// stamp: [0]", "__global__ void mark(")
    original = section(code, "struct Stamp {", "enum Mode :")
    # Keep side_chain's LAST and the forward LAST event in separate scopes.
    code = _ext.once(code, original, "namespace p2 {\n" + side + "}\n")
    code = _ext.once(code, "auto stamps = (Stamp*)p[7];", "auto stamps = (u64*)p[7];")
    code = _ext.once(code, "bool trace, bool shadow", "int threads, bool shadow")
    launch = section(code, "  if (trace)\n", "  u64 bytes = u64(lanes)")
    code = _ext.once(code, launch, """  if (threads < 32 || threads > 512 || (threads & (threads-1)) ||
      lanes % (threads/16) || p[10] % 16)
    throw std::invalid_argument("p2 requires full blocks and equal slices");
  p2::side_chain<2, 2, true><<<lanes/(threads/16),threads,0,st>>>(
      pt, p[10], 16, lanes, rounds, p[11], p[12], qcnt, ck, stamps);
  check(cudaGetLastError());
""")
    code = _ext.once(code, "  add(chain_kernel<1>, 512);\n  add(traced_chain<1>, 512);",
                     "  add(p2::side_chain<2, 2, true>, 512);")
    code = _ext.once(code, '  m.def("attributes", attributes);', """  m.def("attributes", attributes);
  m.def("resident", [](int threads) {
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, p2::side_chain<2, 2, true>, threads, 0));
    return blocks;
  });""")
    # In the empty control only, prevent LAST from slipping past an as-yet
    # unissued request. DRY setup and capture never wait for the other stream.
    return _ext.once(code, "  bool reserved = false;", """  if (event == LAST + 1) {
    if (s->mode == WAIT) {
      while (!read_flag(flag)) {
        if (expired(s, t, 512)) return;
        __nanosleep(128);
      }
    }
    event = LAST;
  }
  bool reserved = false;""")


def digest():
    return hashlib.sha256(source().encode()).hexdigest()


def scratch():
    return Path(os.environ["POE_SCRATCH"]) / "lab-fa3-stop"


def build():
    from torch.utils.cpp_extension import load
    name = "fa3_p2_" + digest()[:12]
    root = scratch() / "build" / name
    root.mkdir(exist_ok=True, parents=True)
    file = root / "p2.cu"
    code = source()
    if not file.exists() or file.read_text() != code:
        file.write_text(code)
    return load(name=name, sources=[str(file)], build_directory=str(root),
                extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "-lineinfo", "-Xptxas=-v"])


def resources(ext):
    a = ext.attributes()
    sm, registers, threads = a[:3]
    fields = ("threads", "blocks_per_sm", "registers", "shared_bytes", "local_bytes")
    kernels = {name: dict(zip(fields, a[i:i+5], strict=True))
               for name, i in zip(("p2", "blocker", "gate", "trigger"), range(3, len(a), 5), strict=True)}
    chain, gate = kernels["p2"], kernels["gate"]
    check(sm == 132 and chain["threads"] == 512 and chain["blocks_per_sm"] == 2, "unexpected p2 occupancy")
    # One p2 block per SM suffices. A resident gate may preclude a second.
    # Record actual SM coverage as well as this simple register check.
    check(chain["registers"] * 512 + gate["registers"] * 32 <= registers, "p2 plus gate exceeds register file")
    return dict(sms=sm, registers_per_sm=registers, threads_per_sm=threads, kernels=kernels)


_base.build, _base.geometry, _base.resources = build, geometry, resources


def timing(words, request, row, max_sms):
    """side_chain stamp words are unsigned, including the SM bit masks."""
    first, last = words[0] - request, words[1] - request
    mask = [x & (2**64 - 1) for x in words[2:5]]
    active = sum(x.bit_count() for x in mask)
    check(row["go_ns"] <= first < last <= row["root_ns"], "invalid p2 times")
    check(0 < active <= max_sms, "invalid p2 SM bitmap")
    c0, t0, c1, t1 = words[5:9]
    check(t1 > t0 and c1 > c0, "missing lead-warp clocks")
    return dict(first_ns=first, last_ns=last, chain_sms=active, sm_mask=mask,
                lead_mhz=1000 * (c1 - c0) / (t1 - t0))


class Probe(_base.Probe):
    def __init__(self, small):
        # The reference extension uses the repo's default build subdirectory.
        # Redirect only its initial build, before any streams are armed.
        with patch.dict(os.environ, POE_SCRATCH=str(scratch())):
            _base.chal.ext()
        self.init_stamp = torch.zeros(16, dtype=torch.int64, pin_memory=True)
        self.init_stamp[0] = -1  # unsigned atomicMin
        self.host_stamp = torch.empty_like(self.init_stamp, pin_memory=True)
        super().__init__(small)
        # Base preflights cover 512 and 256 threads per block. Validate
        # every other launch against the same full checkpoint vector.
        self.attrs["max_p2_blocks_per_sm"] = {t: self.ext.resident(t) for t in THREADS}
        lanes = self.cfg["lanes"]
        self.reset(IDLE)
        with torch.cuda.stream(self.hi):
            self.graph[lanes, False].replay()
        self.hi.synchronize()
        self.collect()
        self.verify(lanes)
        canonical = self.ck.clone()
        self.layouts = {512: self.graph[lanes, False], 256: self.graph[lanes, True]}
        for t in THREADS[2:]:
            self.reset(IDLE)
            def launch(t=t):
                self.ext.respond(self.hi.cuda_stream, self.ptrs, lanes, self.cfg["rounds"], t, False)
            self.layouts[t] = capture(self.hi, launch)
            state = self.collect()
            check(state["root"] >= state["go"] > 0, "missing response time")
            self.verify(lanes)
            check(torch.equal(self.ck, canonical), "p2 checkpoint mismatch")
        # Both base preflights now check the same full, natively stamped p2
        # against chal.py. There is no separate per-lane tracing variant.
        def empty():
            self.emit(BEGIN, 0)
            self.emit(LAST + 1, 1)

        self.reset(DRY)
        self.empty = SimpleNamespace(unsafe=False, kv=False, graph=capture(self.lo, empty))
        self.run(IDLE, self.cfg["lanes"])
        self.idle_park()

    def respond(self, k, logged, shadow=False):
        self.ext.respond(self.hi.cuda_stream, self.ptrs, k, self.cfg["rounds"], 256 if logged else 512, shadow)

    def reset(self, mode, delay=0, blocked=0, unsafe=False, root=0):
        self.stamps.view(-1)[:16].copy_(self.init_stamp, non_blocking=True)
        if mode in (IDLE, WAIT, EARLY):
            # A stale full checkpoint vector could hide missed stores when
            # repeating this fixed nonce. Poison it before the device timer.
            self.ck.fill_(-1)
        super().reset(mode, delay, blocked, unsafe, root)

    def collect(self):
        self.host_stamp.copy_(self.stamps.view(-1)[:16], non_blocking=True)
        return super().collect()  # synchronizes the two copies

    def run(self, mode, k=None, *, span=None, delay=0, threads=512):
        check(mode in (IDLE, WAIT, EARLY, DRY, SHADOW), "unknown mode")
        check(mode in (DRY, SHADOW) or k == self.cfg["lanes"], "p2 uses the full grid")
        check(span is None or not (span.unsafe or span.kv), "attention-only span required")
        check(threads in THREADS, "unsupported block size")
        if mode not in (DRY, SHADOW):
            self.graph[k, False] = self.layouts[threads]
        row = super().run(mode, k, span=span, delay=delay)
        if mode in (DRY, SHADOW):
            return row
        req = int(self.npctl[_base.FIELDS.index("request")])
        row.update(threads=threads, blocks=k // (threads // 16))
        row.update(timing(self.host_stamp.tolist(), req, row, min(self.nsm, row["blocks"])))
        return row

    def idle_park(self, threads=512):
        row = self.run(WAIT, self.cfg["lanes"], span=self.empty, threads=threads)
        check(row["park_ns"] is not None and row["closed_ns"] >= row["root_ns"], "idle gate did not park")
        row["mode"] = "idle_park"
        return row
