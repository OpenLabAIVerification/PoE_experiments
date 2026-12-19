"""Record concurrent kernels and copies for the live serving interval, including graph nodes."""
from contextlib import contextmanager
import ctypes
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CPP = HERE / "trace.cpp"
FIELDS = "start end bytes name stream graph x y z bx by bz kind".split()
DTYPE = np.dtype(list(zip(FIELDS, ["<u8"] * 3 + ["<u4"] * 10)))


def build():
    lib = Path(os.environ["POE_SCRATCH"]) / ("activity-" + os.environ["POE_JOB_ID"] + ".so")
    nvidia = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    cupti = nvidia / "cuda_cupti"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread", "-o", str(lib),
                    "-I"+str(cupti / "include"), "-I"+str(nvidia / "cuda_runtime/include"),
                    "-I"+os.environ["CUDA_HOME"]+"/include", str(CPP),
                    str(cupti / "lib/libcupti.so.12")], check=True)
    lib = ctypes.CDLL(str(lib))
    lib.start_collection.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.stop_collection.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    return lib


@contextmanager
def observe(lib, out):
    torch.cuda.synchronize()
    data = out / "activity.bin"
    rc = lib.start_collection(os.fsencode(data), os.fsencode(out/"names.tsv"))
    if rc:
        raise RuntimeError(f"CUPTI start {rc}")
    try:
        yield
    finally:
        torch.cuda.synchronize()
        stats = (ctypes.c_uint64 * 3)()
        rc = lib.stop_collection(stats)
        result = dict(entries=stats[0], dropped=stats[1], invalid=stats[2], status=rc)
        with (out / "activity.json").open("x") as f:
            json.dump(result, f)
        print("CUPTI", result, flush=True)
        if rc or not stats[0] or data.stat().st_size != stats[0]*DTYPE.itemsize:
            raise RuntimeError("CUPTI capture failed")


def pilot(out, dest):
    """Trace a replay of a graph instantiated *before* tracing, as in the workers."""
    import b3k
    import rowmeta
    out.mkdir(mode=0o700, exist_ok=False)
    files = rowmeta.src_files() + [CPP, HERE.parent / "live/job.sh"]
    meta = rowmeta.meta(__file__, argv=["--pilot", "<RUN>", "<OUT>"], extra_files=files)
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                cupti=version("nvidia-cuda-cupti-cu12"), command="python -u " + meta["command"])
    lib = build()
    ext = b3k.ext()
    data = torch.zeros(12 << 20, dtype=torch.uint8, device="cuda")
    key = b3k.key_tensor(bytes(32))
    buf, result = b3k.root_scratch(data.nbytes), torch.empty(32, dtype=torch.uint8, device="cuda")
    def ledger():
        ext.root(data.data_ptr(), data.nbytes, key, buf, result)
    ledger()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ledger()
    g.replay()
    with observe(lib, out):
        ledger()
        eager = result.cpu()
        for _ in range(3):
            g.replay()
        replay = result.cpu()
    assert torch.equal(eager, replay)
    stats = json.loads((out/"activity.json").read_bytes())
    rows = np.fromfile(out / "activity.bin", dtype=DTYPE)
    table = dict(line.split("\t") for line in (out/"names.tsv").read_text().splitlines())
    launches = [(table[str(r["name"])],int(r["x"]),bool(r["graph"])) for r in
                np.sort(rows[rows["kind"] == 0], order="start")]
    print("pilot", launches)
    assert not stats["dropped"] and not stats["invalid"]
    assert len(launches) == 12
    for j,(symbol,x,graph) in enumerate(launches):
        assert ("chunks_kernel" if j%3 == 0 else "reduce_kernel") in symbol
        assert x == [96,12,1][j%3] and graph == (j>=3)
    with dest.open("x") as f:
        print(json.dumps(dict(meta=rowmeta.recheck(meta,__file__,files), stats=stats,
                              matching_roots=True, eager_kernels=3, graph_kernels=9), indent=2), file=f)


def main():
    import run
    import rowmeta
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    quiet = "--quiet" in sys.argv
    if quiet:
        sys.argv.remove("--quiet")
        online.Link = partial(online.Link, gaps=[])
    lib = build()

    class Traced(online.Online):
        @contextmanager
        def installed(self):
            with observe(lib, self.out):
                with super().installed() as live:
                    yield live

    online.Online = Traced
    files, meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: files() + [__file__, CPP]

    def metadata(*a, **kw):
        m = meta(*a, **kw)
        prefix = "commit_time/collect.py " + ("--quiet " if quiet else "")
        m["command"] = m["command"].replace("tails/warm.py ", prefix, 1)
        m.update(cupti=version("nvidia-cuda-cupti-cu12"), quiet=quiet)
        return m
    rowmeta.meta = metadata
    run.main()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "--pilot":
        pilot(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
