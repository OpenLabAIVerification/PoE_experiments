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


def hashes(script, extra_files=()):
    """{path relative to the study: SHA-256} of the script and the modules it relies on."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.abspath(script)] + [os.path.abspath(f) for f in extra_files]
    return {os.path.relpath(f, os.path.dirname(here)): sha256(f) for f in files}


def meta(script, argv=None, extra_files=()):
    """script: the producing script's path (__file__); extra_files: the modules it relies on (their hashes too)."""
    here = os.path.dirname(os.path.abspath(__file__))
    rel = lambda p: os.path.relpath(p, os.path.dirname(here))
    return dict(date_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                command=" ".join([rel(os.path.abspath(script))] + list(sys.argv[1:] if argv is None else argv)),
                script_sha256=hashes(script, extra_files),
                job_id=os.environ.get("SLURM_JOB_ID") or "none (no scheduler)",
                **gpu(), **versions())


def recheck(m0, script, extra_files=()):
    """m0: meta() taken when the run started, so its script_sha256 are the hashes of the code the run loaded. The
    hashes are taken again at the end: files_changed_during_run lists every file whose hash differs (or that appeared
    or went away), script_sha256_end holds their hashes at the end; script_sha256 stays the start's."""
    end, h0 = hashes(script, extra_files), m0["script_sha256"]
    changed = sorted(f for f in set(h0) | set(end) if h0.get(f) != end.get(f))
    out = dict(m0, date_end_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               files_changed_during_run=changed)
    if changed:
        out["script_sha256_end"] = {f: end.get(f) for f in changed}
        print(f"WARNING: files changed during the run (hashes at start and end recorded): {changed}", flush=True)
    return out


def src_files():
    """The study's own modules, for script_sha256: src/*.py, and every other module of the study (scripts/*.py,
    src/vllm_obs/*.py) this process has imported so far: run_harness.py imports verify_offline.py, the attribution
    test imports run_harness.py. The producing script itself is meta's script. Call it when the run starts, after its
    imports, and give recheck the same list (a module imported later would otherwise show as changed)."""
    here = os.path.dirname(os.path.abspath(__file__))
    study = os.path.dirname(here)
    files = {os.path.join(here, f) for f in os.listdir(here) if f.endswith(".py")}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if getattr(m, "__name__", None) != "__main__" and isinstance(f, str) and os.path.isabs(f) and \
                f.endswith(".py") and os.path.abspath(f).startswith(study + os.sep) and os.path.isfile(f):
            files.add(os.path.abspath(f))
    return sorted(files)
