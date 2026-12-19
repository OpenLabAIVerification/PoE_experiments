"""Commit on the forward stream with a single publication boundary (SPEC §§5–6)."""
import ctypes as ct
from functools import cache
import importlib.util
from pathlib import Path

import blake3
import numpy as np
import torch

import b3k
import engine
from native_build import build
import seedfill
import verify

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "interrupt_lab" / "records"
SOURCES = [HERE / "native_build.py", HERE / "publication.py", HERE / "publication.cu",
           LAB / "staged.py", LAB / "staged.cu"]
CHUNK = 528
PARK = 0x7fffffff  # gate_kernel writes id+1. RSP_COMMIT_PARK, without advancing word 2.


@cache
def library():
    spec = importlib.util.spec_from_file_location("private_records", LAB / "staged.py")
    staged = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staged)
    s = b3k.SRC
    reduce = s[s.index("__global__ void __launch_bounds__(1024) reduce_kernel"):s.index("// PRF filler:")]
    lib = build("publish_records", staged.source() + "\n" + reduce + (HERE / "publication.cu").read_text())
    i, u, p = ct.c_int, ct.c_uint64, ct.c_void_p
    lib.prepare_headers.argtypes = [p, i, i, p, ct.c_uint] + [p]*4
    lib.prepare_headers.restype = i
    lib.prepare_rows.argtypes = [p, u, p, u] + [p]*9 + [i, i, p]
    lib.export_rows.argtypes = [p, i] + [p]*7
    lib.staged_publish.argtypes = [i, i] + [p]*6
    lib.prepare_rows.restype = lib.export_rows.restype = lib.staged_publish.restype = i
    return lib


def _check(rc):
    if rc:
        raise RuntimeError(f"publication launch failed ({rc})")


def reset_units(rs):
    """Same sorted (block,lo,hi) triples as seedfill.units, in bulk."""
    width = seedfill.PER_BLOCK
    cut = np.flatnonzero((np.diff(rs) != 1) | ((rs[1:] % width) == 0)) + 1
    lo = np.concatenate((rs[:1], rs[cut]))
    hi = np.concatenate((rs[cut-1], rs[-1:])) + 1
    return np.column_stack((lo//width, lo, hi))


class Publication:
    """Buffers belong to one Image. No additional device-sized array per slot.

    The private hidden digests occupy Image.kvd, whose previous values never
    leave the prover. Each group's transient KV digests reuse ld_scratch before
    the two reductions. The challenge stream owns entirely separate scratch.
    """
    def __init__(self, x):
        self.x, self.lib = x, library()
        self.slots = len(x.led)
        if x.seeds is None or x.kv.shape != (engine.LAYERS, self.slots, engine.SLOT):
            raise ValueError("publication requires the bf512 FP8 pool")
        for a in (x.led, x.hid, x.rec, x.kvd):
            if not (a.is_cuda and a.is_contiguous() and a.dtype == torch.int32 and a.shape == (len(a), 8)
                    and a.data_ptr() % 16 == 0):
                raise ValueError("invalid digest buffers")
        if (len(x.hid) != self.slots or len(x.kvd) != len(x.rec) or len(x.rec_host) < len(x.rec)+1
                or not x.rec_host.is_pinned() or not x.rec_host.is_contiguous() or not x.kv.is_contiguous()
                or x.kv.dtype != torch.uint8 or x.kv.data_ptr() % 16 or len(x.rec) > self.slots
                or x.kv.stride(0) != self.slots*engine.SLOT or self.slots % 32):
            raise ValueError("invalid publication capacity")
        self.chunk = min(CHUNK, x.ld_scratch.nbytes // 32)
        self.dk = b3k.key_tensor(x.keys["dstep"])
        self.digest = torch.empty(8, dtype=torch.int32, pin_memory=True)
        self.stair = verify.stair_hash(x.kp, [])
        self.epoch = 0
        self.seen = np.zeros(self.slots, np.uint32)
        self.prepared = None
        for header in (x.hdr, x.hdr_host):
            if (len(header) != 4 or any(a.dtype != d or a.ndim != 1 or len(a) < len(x.rec)
                    or not a.is_contiguous() or a.is_cuda != (header is x.hdr)
                    for a, d in zip(header, (torch.int32, torch.int64, torch.int32, torch.int64)))):
                raise ValueError("invalid header buffers")
        self.header_ptrs = tuple(h.data_ptr() for h in x.hdr_host)

    def warm(self, ctl):
        """Load the CUDA module before the witness starts. Leave all challenged bytes unchanged."""
        x = self.x
        n = min(len(x.rec), 33)
        for h in x.hdr:
            h[:n].zero_()
        self._rows(0, n, x.zero.expand(n, -1), ctl)
        self._export(n, ctl)
        # A negative slot is skipped. Exercise the publish entry point once.
        x.hdr[3][0:1].fill_(-1)
        self._publish(1)
        # Preload indexed ledger clear on an unchallenged buffer.
        x.hdr[1][:1].zero_()
        x.kvd.index_fill_(0, x.hdr[1][:1], 0)
        torch.cuda.current_stream().synchronize()

    def _rows(self, a, b, hidden, ctl):
        x = self.x
        q, pos, tok, sl = [v.data_ptr()+a*v.element_size() for v in x.hdr]
        _check(self.lib.prepare_rows(x.kv.data_ptr(), x.kv.stride(0), hidden.data_ptr(), 2*hidden.stride(0),
                                     tok, pos, sl, q, x.kt["rec"].data_ptr(), x.rec.data_ptr()+32*a,
                                     x.kvd.data_ptr()+32*a, x.ld_scratch.data_ptr(), ctl,
                                     b-a, self.chunk, torch.cuda.current_stream().cuda_stream))

    def _export(self, n, ctl):
        x = self.x
        _check(self.lib.export_rows(x.rec.data_ptr(), n, self.dk.data_ptr(), x.ld_scratch.data_ptr(),
                                    x.ld_root.data_ptr(), x.rec_host.data_ptr(), self.digest.data_ptr(),
                                    ctl, torch.cuda.current_stream().cuda_stream))

    def _publish(self, n):
        x = self.x
        _check(self.lib.staged_publish(n, self.slots, x.hdr[3].data_ptr(), x.rec.data_ptr(), x.kvd.data_ptr(),
                                       x.led.data_ptr(), x.hid.data_ptr(), torch.cuda.current_stream().cuda_stream))

    def prepare(self, step):
        """Only private CPU work. This can run before the scheduler announcement."""
        x = self.x
        rows, n = step.rows, len(step.rows)
        if (self.prepared is not None or not 0 < n <= len(x.rec) or rows.shape != (n, 4)
                or rows.dtype != np.int32 or not rows.flags.c_contiguous or not rows.flags.aligned):
            raise ValueError("invalid or overlapping publication")
        self.epoch += 1
        if self.epoch == 1 << 32:
            self.seen.fill(0)
            self.epoch = 1
        if self.lib.prepare_headers(rows.ctypes.data, n, self.slots, self.seen.ctypes.data, self.epoch,
                                    *self.header_ptrs):
            raise ValueError("invalid publication slots")
        units = None
        if len(step.rs):
            x.seeds._valid(step.rs, self.slots)
            if len(step.rs) > len(x.hdr[1]) or np.any(self.seen[step.rs] == self.epoch):
                raise ValueError("invalid reset or overlapping writes")
            units = reset_units(step.rs)
        events = verify.events_hash(x.kp, dict(release=step.release, bind=step.bind, inject=step.inject))
        self.prepared = (step, events, units)

    def _prepare_reset(self, rs, u):
        # No writes to KV, ledger or hidden digests. The position column is
        # free after the record kernels and wide enough for a 64-bit index.
        x = self.x
        f = x.seeds
        f._upload(0, f.ids_host, f.ids, rs)
        x.hdr[1][:len(rs)].copy_(f.ids[:len(rs)])
        f._upload(1, f.units_host, f.units, u)
        return len(u)

    def commit(self, step, hidden, prev, responder, ctl):
        """Return the ledger root and chain. Consume step.records before reusing the pinned buffer."""
        x = self.x
        n, ni = len(step.rows), step.ni
        if not (ctl and 0 <= ni < n <= len(x.rec) and step.rows.shape == (n, 4)
                and step.rows.dtype == np.int32 and hidden.shape == (n-ni, engine.HIDDEN)
                and hidden.is_contiguous() and hidden.dtype == torch.bfloat16
                and hidden.device == x.kv.device and hidden.data_ptr() % 16 == 0):
            raise ValueError("invalid forward output or control")
        x.ext.gate(ctl, PARK)
        if self.prepared is None:
            self.prepare(step)
        prepared, events, u = self.prepared
        if prepared is not step:
            raise ValueError("publishing a different step")
        self.prepared = None
        for gpu, cpu in zip(x.hdr, x.hdr_host):
            gpu[:n].copy_(cpu[:n], non_blocking=True)
        if ni:
            self._rows(0, ni, x.zero.expand(ni, -1), ctl)
        self._rows(ni, n, hidden, ctl)
        self._export(n, ctl)
        units = self._prepare_reset(step.rs, u) if u is not None else 0

        # Only this gate may signal to the responder that the step is closing.
        # From here the challenge must wait for the new commitment frame.
        responder.commit_gate(step.t)
        x._mev[0].record()
        if units:
            f = x.seeds
            x.led.index_fill_(0, x.hdr[1][:len(step.rs)], 0)
            _check(f.lib.live_fill(2, x.hid.data_ptr(), f.units.data_ptr(), units, 0,
                                   ct.byref(f.keys["hid"]), torch.cuda.current_stream().cuda_stream))
        x._mev[1].record()
        self._publish(n)
        x.ext.root(x.led.data_ptr(), x.led.nbytes, x.kt["led"], x.ld_scratch, x.ld_root)
        x.rec_host[n].copy_(x.ld_root, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        out = x.rec_host.numpy()
        root = out[n].tobytes()
        step.records = memoryview(out[:n]).cast("B")
        digest = self.digest.numpy().tobytes() if n > 32 else blake3.blake3(step.records, key=x.keys["dstep"]).digest()
        return root, verify.chain_value(x.kp, prev, step.t, n, digest, root, self.stair, events)
