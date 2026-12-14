"""What every result row records about how it was made (the repository's rule: GPU model, power cap, driver, library
versions, the producing script's SHA-256 and the command). No host name, user name, GPU UUID or serial number."""
import datetime
import hashlib
import os
import platform
import sys


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def gpu():
    out = {}
    try:
        import pynvml
        pynvml.nvmlInit()
        dev = os.environ.get("CUDA_VISIBLE_DEVICES")
        if dev is not None and dev.strip() in ("", "-1"):
            return dict(gpu=None)                  # CPU-only run
        dev = dev or ""
        h = pynvml.nvmlDeviceGetHandleByUUID(dev) if dev.startswith("GPU-") else pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        drv = pynvml.nvmlSystemGetDriverVersion()
        out = dict(gpu=name.decode() if isinstance(name, bytes) else name,
                   driver=drv.decode() if isinstance(drv, bytes) else drv,
                   power_cap_w=pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000,
                   memory_total_mib=pynvml.nvmlDeviceGetMemoryInfo(h).total / 2 ** 20,
                   sm_clock_max_mhz=pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM))
    except Exception as e:                     # no NVML (CPU-only runs)
        out = dict(gpu=None, nvml_error=type(e).__name__)
    return out


def versions():
    v = dict(python=platform.python_version())
    try:
        import torch
        v.update(torch=torch.__version__, cuda_runtime=torch.version.cuda)
        from importlib import metadata
        for pkg in ("nvidia-cublas", "nvidia-cublas-cu13", "nvidia-cublas-cu12"):
            try:
                v["cublas"] = metadata.version(pkg)
                break
            except metadata.PackageNotFoundError:
                pass
    except Exception:
        pass
    for mod in ("numpy", "blake3", "vllm"):
        if mod in sys.modules:
            v[mod] = getattr(sys.modules[mod], "__version__", None)
    return v


def meta(script, argv=None, extra_files=()):
    """script: the producing script's path (__file__); extra_files: the modules it relies on (their hashes too)."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.abspath(script)] + [os.path.abspath(f) for f in extra_files]
    rel = lambda p: os.path.relpath(p, os.path.dirname(here))
    return dict(date_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                command=" ".join([rel(os.path.abspath(script))] + list(sys.argv[1:] if argv is None else argv)),
                script_sha256={rel(f): sha256(f) for f in files},
                job_id=os.environ.get("SLURM_JOB_ID"),        # none on this node: no scheduler
                **gpu(), **versions())


def src_files():
    """The study's own modules (src/*.py), for script_sha256."""
    here = os.path.dirname(os.path.abspath(__file__))
    return sorted(os.path.join(here, f) for f in os.listdir(here) if f.endswith(".py"))
