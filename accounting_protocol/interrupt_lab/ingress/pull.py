"""Direct reads from the demo's pinned host layout into the GPU cache, lab only."""
import argparse
import ctypes as C
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
import torch

import bench
from bench import BASE, GateBank, HOLD_US, SEED, STOCK, LIMIT, EXTRA, SOURCES, e, require, rowmeta

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "pull.cu"
FLAGS = ["-O3", "-arch=sm_90", "-lineinfo", "-std=c++17", "--shared", "-Xcompiler=-fPIC"]


def build():
    with tempfile.TemporaryDirectory(dir=os.environ["POE_SCRATCH"]) as folder:
        path = Path(folder) / "pull.so"
        subprocess.run(["nvcc", *FLAGS, str(SOURCE), "-o", str(path)], check=True)
        lib = C.CDLL(str(path))
    ptr, i = C.c_void_p, C.c_int
    lib.mapped.argtypes = [ptr, C.POINTER(ptr)]
    lib.bus_id.argtypes = [C.c_char_p, i]
    lib.launch.argtypes = [ptr, C.c_size_t, ptr, i, ptr, i, ptr, i, i, i, ptr]
    lib.mapped.restype = lib.bus_id.restype = lib.launch.restype = i
    return lib


def nodes(lib):
    # Only local / remote counts leave this process.
    pci = C.create_string_buffer(64)
    require(not lib.bus_id(pci, len(pci)), "device locality unavailable")
    path = Path("/sys/bus/pci/devices") / pci.value.decode().lower() / "numa_node"
    local = int(path.read_text())
    require(local >= 0, "device NUMA node unknown")
    return local


def locality(slab, local):
    # Read the NUMA location of one page per 2 MiB. No page migrations.
    numa = C.CDLL("libnuma.so.1", use_errno=True)
    offsets = range(0, slab.numel(), 2**21)
    n = len(offsets)
    pages = (C.c_void_p * n)(*((slab.data_ptr()+k) // 4096 * 4096 for k in offsets))
    status = (C.c_int * n)()
    rc = numa.numa_move_pages(0, n, pages, None, status, 0)
    require(rc == 0 and min(status) >= 0, f"page query failed with errno {C.get_errno()}")
    return dict(local=status[:].count(local), remote=n-status[:].count(local))


class Pull(bench.Case):
    def __init__(self, case, kv, slab, gates):
        super().__init__(case, kv, slab, gates)
        require(len(self.lengths) in (1, 2) and self.slots.dtype == np.int64
                and self.slots.flags.c_contiguous and kv.is_contiguous(), "unexpected KV layout")
        self.inputs = []
        for p, n in enumerate(self.lengths):
            x = self.host[p]
            require(x.is_pinned() and x.is_contiguous(), "expected contiguous pinned input")
            mapped = C.c_void_p()
            rc = self.lib.mapped(x.data_ptr(), C.byref(mapped))
            require(not rc and mapped.value and mapped.value % 16 == 0, f"unmapped host input ({rc})")
            self.inputs.extend((mapped.value, n))
        if len(self.lengths) == 1:
            self.inputs.extend((None, 0))

    def launch(self, width, probe=None):
        if width in (0, STOCK):
            return super().launch(width, probe)
        launch = self.lib.launch
        args = (self.kv.data_ptr(), self.kv.stride(0), *self.inputs, self.slots.ctypes.data)
        stream = self.stream.cuda_stream
        for k, start in enumerate(range(0, self.n, width), 1):
            rc = launch(*args, start, min(self.n-start, width), self.stripes, stream)
            if rc:
                raise RuntimeError(f"pull failed ({rc})")
            self.gates._gate(self.gates._ptr, bench.id_at(k))
            if probe is not None:
                probe(k)
            if k % 64 == 0:
                self.gates.checkpoint()


def reduced(cases, unit):
    # A non-contiguous source boundary in prefill and noncontiguous
    # destinations in decode. Cover full and tail groups under memcheck.
    step, lengths, slots = cases[0]
    if unit == "prefill":
        return [(step, [48, 96], np.r_[slots[:48], slots[lengths[0]:lengths[0]+96]])]
    return [(step, [144], slots[:144])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    sizes = p.add_mutually_exclusive_group()
    sizes.add_argument("--check", action="store_true")
    sizes.add_argument("--pilot", action="store_true")
    p.add_argument("--stripes", nargs="+", type=int, choices=[1, 2, 4, 8])
    p.add_argument("--widths", nargs="+", type=int, default=[48, 32, 16])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--warm-s", type=float, default=1.)
    args = p.parse_args()
    require(os.getenv("POE_JOB_ID") and not args.out.exists(), "need live/job.sh and fresh output")
    require(min(args.rounds, args.trials) > 0 and args.warm_s >= 0, "invalid trial count")
    require(len(set(args.widths)) == len(args.widths) and
            all(0 < w <= 128 and w % e.BS == 0 for w in args.widths), "invalid widths")
    import transfer
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0), "SM90 required")
    files = [HERE / "bench.py", SOURCE] + [BASE / name for name in (
             "live/job.sh", "live/gates.py", "live/combined.py", "live/transfer.py",
             "live/engine.py", "live/state.py", "live/online.py", "live/remainder.py", "src/b3k.py",
             "src/rowmeta.py", "src/paths.py", "src/verify.py", "pause_lab/pause_host.py", "pause_lab/park.cpp")]
    meta = rowmeta.meta(__file__, argv=["<OUT>", *sys.argv[2:]], extra_files=files)
    prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
    meta.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
                command=prefix + "python -u " + meta["command"], vllm=version("vllm"),
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])
    root = Path(os.environ["CT"])
    roles = {u: bench.load(root / src, u, args.pilot or args.check) for u, src in SOURCES.items()}
    if args.check:
        roles = {u: (reduced(cases, u), window, receipt)
                 for u, (cases, window, receipt) in roles.items()}
    widths = [0, STOCK, *args.widths]
    stripes = args.stripes or ([1, 2, 4, 8] if args.pilot or args.check else [2])
    require(len(set(stripes)) == len(stripes), "duplicate stripes")
    Pull.lib = build()
    node = nodes(Pull.lib)
    capacity = e.BLOCKS * e.BS
    maxrows = max(len(s) for cases, _, _ in roles.values() for _, _, s in cases)
    slab = torch.empty((maxrows, e.LAYERS, e.SLOT), dtype=torch.uint8, pin_memory=True)
    gen = np.random.default_rng(SEED)
    for piece in slab.split(128):
        piece.numpy()[:] = gen.integers(0, 256, size=tuple(piece.shape), dtype=np.uint8)
    location = locality(slab, node)
    print("sampled pages", location, flush=True)
    kv = torch.empty((e.LAYERS, capacity, e.SLOT), dtype=torch.uint8, device="cuda")
    gates = GateBank()
    result = dict(seed=SEED, rounds=args.rounds, trials=args.trials, warm_s=args.warm_s,
                  pilot=args.pilot, check=args.check, widths=widths, stock=STOCK, limit=LIMIT,
                  extra=EXTRA, hold_us=HOLD_US, pinned_bytes=slab.numel(), capacity=capacity,
                  numa=location, flags=FLAGS, geometries={})
    # The original harness is intentionally immutable. Inject only the fixture
    # for its existing measurement function in this separate lab process.
    bench.Case = Pull
    for stripes_per_block in stripes:
        Pull.stripes = stripes_per_block
        data = result["geometries"][stripes_per_block] = {}
        for i, (unit, (cases, window, receipt)) in enumerate(roles.items()):
            gates.limit_submissions(window)
            print("stripes", stripes_per_block, unit, len(cases), "placements", flush=True)
            if args.check:
                c = Pull(cases[0], kv, slab, gates)
                rows = [dict(step=c.step, lengths=c.lengths, rows=c.n, checks=c.validate(widths))]
            else:
                rows = bench.measure(cases, kv, slab, gates, args, widths, random.Random(SEED+i))
                for w in widths[1:]:
                    waits = [t["wait_ns"]/1e3 for row in rows for t in row["trials"][w] if t["wait_ns"] is not None]
                    intervals = [ns/1e3 for row in rows for ns in row["intervals_ns"][w]]
                    print(unit, w, "hits", len(waits), "wait p99/max us", np.percentile(waits, [99, 100])
                          if waits else [], "interval p99/max us", np.percentile(intervals, [99, 100]), flush=True)
            data[unit] = dict(source_receipt=receipt, window=window, cases=rows)
    result["numa_end"] = locality(slab, node)
    result["meta"] = rowmeta.recheck(meta, __file__, files)
    with args.out.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
