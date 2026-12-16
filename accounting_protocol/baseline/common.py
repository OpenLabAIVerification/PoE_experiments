"""Shared helpers of the baseline measurements (baseline/*.py).

- what every result row records about how it was made: GPU model, power cap, driver, library versions (torch, CUDA
  runtime, the cuBLAS that is actually loaded), the SHA-256 of the producing script and of the modules it relies on,
  the command line (paths relative to the study folder), the date. No host name, user name, GPU UUID, serial number or
  absolute path.
- an NVML sampler (SM clock, power) for the timed windows;
- robust statistics (median, spread);
- the study's BLAKE3 kernels (src/b3k.py) compiled into this folder's own build directory (same source, so the same
  kernels that passed compute-sanitizer; nothing is written into src/ or build/ of the study);
- Qwen3-32B's shapes and a stand-in forward made of real-shaped cuBLAS GEMMs (random weights), used by gates.py and
  commit_cost.py.
"""
import ctypes
import datetime
import hashlib
import os
import platform
import sys
import threading
import time

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))          # this folder
ROOT = os.path.dirname(BASE)                                # the study folder (src/, scripts/, results/)
SRC = os.path.join(ROOT, "src")

# Qwen3-32B (config.json of revision 9216db57): hidden 5,120, intermediate 25,600, 64 layers, 64 query heads, 8 KV heads,
# head dim 128, vocabulary 151,936, untied embeddings
HIDDEN, INTER, LAYERS, QH, KVH, HD, VOCAB = 5120, 25600, 64, 64, 8, 128, 151936
# the four GEMMs of a decoder layer in vLLM 0.28.1 (fused projections): name -> (K, N), y[m, N] = x[m, K] @ W[N, K]^T
GEMMS = {"qkv": (HIDDEN, (QH + 2 * KVH) * HD), "o_proj": (QH * HD, HIDDEN), "gate_up": (HIDDEN, 2 * INTER),
         "down": (INTER, HIDDEN)}
LM_HEAD = (HIDDEN, VOCAB)
LAYER_LINEAR = sum(k * n for k, n in GEMMS.values())                       # 487,587,840 parameters per layer
NORM_PARAMS = LAYERS * (2 * HIDDEN + 2 * HD) + HIDDEN                      # RMSNorm weights (layers + final)
EMBED = VOCAB * HIDDEN                                                      # 777,912,320 (embedding = lm_head size)
PARAMS = LAYERS * LAYER_LINEAR + NORM_PARAMS + 2 * EMBED                    # 32,762,123,264
KV_BYTES_PER_TOKEN = LAYERS * KVH * HD * 2 * 2                              # K and V, BF16, all layers: 262,144
ATTN_FLOP_PER_PAIR = 4 * QH * HD * LAYERS                                   # QK^T and PV per (query, key) pair


def _boot_hashes():
    """SHA-256 of this module and of the running script, taken at import (before any later edit of the files)."""
    out = {}
    for f in (__file__, sys.argv[0] if sys.argv and sys.argv[0].endswith(".py") else None):
        if f and os.path.exists(f):
            with open(f, "rb") as fh:
                out[os.path.abspath(f)] = hashlib.sha256(fh.read()).hexdigest()
    return out


_HASHES = _boot_hashes()     # path -> sha256 at the time the code was loaded (extended by b3k())


def register(*paths):
    """Hash modules the script relies on now (at import), for script_sha256."""
    for f in paths:
        p = os.path.abspath(f)
        if p not in _HASHES:
            with open(p, "rb") as fh:
                _HASHES[p] = hashlib.sha256(fh.read()).hexdigest()


def rel(p):
    """A path relative to the study folder (placeholder <ABS> if outside it)."""
    p = os.path.abspath(p)
    r = os.path.relpath(p, ROOT)
    return r if not r.startswith("..") else "<ABS>/" + os.path.basename(p)


def sha256(path):
    """The file's SHA-256 as loaded (if this process loaded it), else as it is now."""
    p = os.path.abspath(path)
    if p in _HASHES:
        return _HASHES[p]
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def stats(xs):
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return None
    med = float(np.median(a))
    return dict(median=med, min=float(a.min()), max=float(a.max()), p25=float(np.percentile(a, 25)),
                p75=float(np.percentile(a, 75)), n=int(a.size),
                spread_pct=float(100 * (a.max() - a.min()) / med) if med else None)


# ---------------------------------------------------------------- NVML
_nv = None


def nvml():
    """(pynvml, handle) of the one visible GPU (CUDA_VISIBLE_DEVICES holds its UUID)."""
    global _nv
    if _nv is None:
        import pynvml
        pynvml.nvmlInit()
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        h = pynvml.nvmlDeviceGetHandleByUUID(dev) if dev.startswith("GPU-") else pynvml.nvmlDeviceGetHandleByIndex(0)
        _nv = (pynvml, h)
    return _nv


def assert_gpu_free():
    """Second guard after the launcher's: the visible GPU must hold < 1 GiB and no compute process."""
    pv, h = nvml()
    used = pv.nvmlDeviceGetMemoryInfo(h).used
    procs = pv.nvmlDeviceGetComputeRunningProcesses(h)
    if used >= 1 << 30 or len(procs):
        sys.exit(f"STOP: GPU busy ({used / 2**20:.0f} MiB used, {len(procs)} processes)")


class Sampler:
    """Background NVML sampling (SM clock, memory clock, power) every `period` seconds; window(t0, t1) summarises the
    samples taken between two time.perf_counter() values."""

    def __init__(self, period=0.01):
        self.pv, self.h = nvml()
        self.period, self.rows, self._stop = period, [], False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        pv, h = self.pv, self.h
        while not self._stop:
            t = time.perf_counter()
            try:
                self.rows.append((t, pv.nvmlDeviceGetClockInfo(h, pv.NVML_CLOCK_SM),
                                  pv.nvmlDeviceGetClockInfo(h, pv.NVML_CLOCK_MEM), pv.nvmlDeviceGetPowerUsage(h) / 1e3))
            except Exception:
                pass
            time.sleep(self.period)

    def window(self, t0, t1):
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        if not r:
            return dict(samples=0)
        a = np.array(r)
        return dict(samples=len(r), sm_mhz_median=float(np.median(a[:, 1])), sm_mhz_min=float(a[:, 1].min()),
                    sm_mhz_max=float(a[:, 1].max()), mem_mhz_median=float(np.median(a[:, 2])),
                    power_w_median=float(np.median(a[:, 3])), power_w_max=float(a[:, 3].max()))

    def stop(self):
        self._stop = True
        self.th.join()


# ---------------------------------------------------------------- what a row records
def cublas_loaded_version():
    """Version of the libcublas the process has loaded (after a GEMM), from cublasGetProperty."""
    try:
        path = None
        with open("/proc/self/maps") as f:
            for line in f:
                if "libcublas.so" in line and "Lt" not in line:
                    path = line.split()[-1]
                    break
        if path is None:
            return None
        lib = ctypes.CDLL(path)
        v = []
        for prop in (0, 1, 2):                    # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
            x = ctypes.c_int()
            lib.cublasGetProperty(ctypes.c_int(prop), ctypes.byref(x))
            v.append(x.value)
        return dict(version=".".join(map(str, v)), library=os.path.basename(path))
    except Exception as e:
        return dict(error=type(e).__name__)


def meta(script, extra_files=(), notes=None, gpu=True):
    """The provenance block of a row. script: the producing script (__file__); extra_files: modules it relies on;
    gpu=False: a computation without a GPU (no device fields)."""
    files = list(dict.fromkeys([os.path.abspath(script), os.path.abspath(__file__)] +
                               [os.path.abspath(f) for f in extra_files] + list(_HASHES)))
    argv = [a if not os.path.isabs(a) else rel(a) for a in sys.argv[1:]]
    if not gpu:
        row = dict(date_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   command="python " + " ".join([rel(script)] + argv),
                   script_sha256={rel(f): sha256(f) for f in files}, gpu=None, python=platform.python_version(),
                   numpy=np.__version__)
        if notes:
            row["notes"] = notes
        return row
    import torch
    pv, h = nvml()
    dec = lambda s: s.decode() if isinstance(s, bytes) else s
    from importlib import metadata
    pip_cublas = None
    for pkg in ("nvidia-cublas", "nvidia-cublas-cu13", "nvidia-cublas-cu12"):
        try:
            pip_cublas = f"{pkg} {metadata.version(pkg)}"
            break
        except metadata.PackageNotFoundError:
            pass
    p = torch.cuda.get_device_properties(0)
    row = dict(date_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               command="python " + " ".join([rel(script)] + argv),
               script_sha256={rel(f): sha256(f) for f in files},
               gpu=dec(pv.nvmlDeviceGetName(h)), sm_count=p.multi_processor_count,
               memory_total_mib=pv.nvmlDeviceGetMemoryInfo(h).total / 2 ** 20,
               power_cap_w=pv.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3,
               power_cap_default_w=pv.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1e3,
               sm_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_SM),
               mem_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_MEM),
               driver=dec(pv.nvmlSystemGetDriverVersion()), python=platform.python_version(), torch=torch.__version__,
               cuda_runtime=torch.version.cuda, cublas_loaded=cublas_loaded_version(), cublas_pip=pip_cublas,
               numpy=np.__version__)
    if notes:
        row["notes"] = notes
    return row


# ---------------------------------------------------------------- the study's kernels (src/b3k.py)
B3K_FUNCS = ["records", "root", "fill", "chunk_cvs", "level", "slot_chunks", "fill_rows", "gate"]
B3K_TAG = None


def b3k():
    """src/b3k.py with its extension built here (baseline/build/b3k_<source tag>); returns (module, ext)."""
    global B3K_TAG
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    import b3k as m
    with open(m.__file__, "rb") as fh:
        _HASHES.setdefault(os.path.abspath(m.__file__), hashlib.sha256(fh.read()).hexdigest())
    if m._ext is None:
        from torch.utils.cpp_extension import load_inline
        src = m.SRC.replace("@ROUNDS@", m._rounds_src())
        tag = hashlib.sha256(src.encode()).hexdigest()[:10]
        bdir = os.path.join(BASE, "build", f"b3k_{tag}")
        os.makedirs(bdir, exist_ok=True)
        m._ext = load_inline(name=f"b3k_{tag}", cpp_sources=m.CPP, cuda_sources=src, functions=B3K_FUNCS,
                             extra_cuda_cflags=["-O3", "-arch=sm_90", "-lineinfo"], build_directory=bdir, verbose=False)
        B3K_TAG = tag
    return m, m._ext


# ---------------------------------------------------------------- stand-in forward of real-shaped GEMMs
def col_blocks(N, need):
    """Column ranges of a GEMM with N output columns cut into about `need` pieces: blocks of a whole multiple of 64
    columns (the last one may be shorter)."""
    c = -(-N // max(1, int(need)))
    c = -(-c // 64) * 64
    return [(a, min(N, a + c)) for a in range(0, N, c)]


class Proxy:
    """A Qwen3-32B-shaped forward without attention: per layer the four GEMMs of vLLM's decoder layer (qkv, o_proj,
    gate_up, down; random BF16 weights of the real shapes, `sets` distinct layers cycled over 64, so the weights do
    not stay in L2), the KV write (index_copy_ of K|V rows into a cache), SiLU-and-multiply and residual adds; then
    lm_head on `lm_rows` rows. Only torch/cuBLAS kernels plus, optionally, the study's gate kernel (b3k gate)."""

    def __init__(self, max_tokens, sets=8, kv_slots=8192, lm_rows_max=256, seed=0):
        import torch
        self.torch = torch
        g = torch.Generator(device="cuda").manual_seed(seed)
        dev, bf = "cuda", torch.bfloat16

        def w(N, K, scale):
            t = torch.empty(N, K, dtype=bf, device=dev)
            t.normal_(0, scale / K ** 0.5, generator=g)
            return t
        # o_proj and down scaled down so that the residual stream stays bounded over 64 layers
        self.sets = [dict(qkv=w(*GEMMS["qkv"][::-1], 1.0), o_proj=w(*GEMMS["o_proj"][::-1], 0.1),
                          gate_up=w(*GEMMS["gate_up"][::-1], 1.0), down=w(*GEMMS["down"][::-1], 0.1))
                     for _ in range(sets)]
        self.lm = w(VOCAB, HIDDEN, 1.0)
        T = max_tokens
        self.T = T
        self.x = torch.empty(T, HIDDEN, dtype=bf, device=dev)
        self.flat = {k: torch.empty(T * n, dtype=bf, device=dev) for k, (_, n) in GEMMS.items()}
        self.act = torch.empty(T, INTER, dtype=bf, device=dev)
        self.logits = torch.empty(lm_rows_max * VOCAB, dtype=bf, device=dev)
        self.kv_slots = max(kv_slots, T)
        self.kv = torch.empty(LAYERS, self.kv_slots, 2 * KVH * HD, dtype=bf, device=dev)
        self.slots = torch.randperm(self.kv_slots, device=dev)[:T].contiguous()
        self.ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)     # gate control words (host-mapped); never set
        self.noop_t = torch.zeros(1, dtype=torch.int32, device=dev)
        self.ext = None

    def reset(self, n):
        self.x[:n].normal_(0, 1.0)

    def _gemm(self, name, a, W, n, p, point, out=None):
        """y = a @ W^T into the flat buffer of `name`, in column pieces (col_blocks(N, p); each piece's output
        contiguous, piece after piece)."""
        N = W.shape[0]
        out = self.flat[name] if out is None else out
        if p == 1:
            point()
            self.torch.mm(a, W.t(), out=out[:n * N].view(n, N))
            return out[:n * N].view(n, N)
        for c0, c1 in col_blocks(N, p):
            point()
            self.torch.mm(a, W[c0:c1].t(), out=out[n * c0:n * c1].view(n, c1 - c0))
        return out[:n * N].view(n, N)       # same bytes, piece-major (a consumer reads the same amount)

    def forward(self, n, lm_rows, mode="base", pieces=None):
        """mode: base (no gates), gated (the study's gate kernel before every GEMM piece, the KV write and lm_head),
        noop (a tiny device-only torch kernel at the same places), noop4 (four of them at each place). pieces: dict
        GEMM name -> pieces (default 1)."""
        torch = self.torch
        pieces = pieces or {}
        cnt = [0]
        if mode == "gated":
            if self.ext is None:
                self.ext = b3k()[1]
            ctl = self.ctl.data_ptr()

            def point():
                self.ext.gate(ctl, cnt[0])
                cnt[0] += 1
        elif mode in ("noop", "noop4"):
            k = 4 if mode == "noop4" else 1

            def point():
                for _ in range(k):
                    self.noop_t.add_(1)
                cnt[0] += 1
        else:
            def point():
                cnt[0] += 1
        x = self.x[:n]
        for l in range(LAYERS):
            W = self.sets[l % len(self.sets)]
            qkv = self._gemm("qkv", x, W["qkv"], n, pieces.get("qkv", 1), point)
            point()                                                       # before the KV write
            self.kv[l].index_copy_(0, self.slots[:n], qkv[:, QH * HD:])
            h = self._gemm("o_proj", qkv[:, :QH * HD], W["o_proj"], n, pieces.get("o_proj", 1), point)
            x.add_(h)
            gu = self._gemm("gate_up", x, W["gate_up"], n, pieces.get("gate_up", 1), point)
            torch.nn.functional.silu(gu[:, :INTER], inplace=True)
            torch.mul(gu[:, :INTER], gu[:, INTER:], out=self.act[:n])
            d = self._gemm("down", self.act[:n], W["down"], n, pieces.get("down", 1), point)
            x.add_(d)
        r = min(lm_rows, n)                                               # lm_head (a gate before each piece)
        self._gemm("lm_head", x[n - r:], self.lm, r, pieces.get("lm_head", 1), point, out=self.logits)
        return cnt[0]

    def capture(self, n, lm_rows, mode="base", pieces=None, stream=None):
        """CUDA graph of forward(); returns (graph, number of gate positions)."""
        torch = self.torch
        s = stream or torch.cuda.Stream()
        self.reset(n)
        torch.cuda.synchronize()
        with torch.cuda.stream(s):                    # warm-up outside the capture (cuBLAS handles, workspaces)
            self.forward(n, lm_rows, mode, pieces)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            k = self.forward(n, lm_rows, mode, pieces)
        torch.cuda.synchronize()
        return g, k
