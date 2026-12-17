"""One board-c job per randomized block, a fresh process per trial."""
from contextlib import contextmanager
import ctypes as C
from importlib.metadata import distribution
import json
import os
import subprocess
import sys
import time

from protocol import GIB, directory, finish, guard, job, save, stamp


def record(event):
    with (directory() / "aggressor.jsonl").open("a") as log:
        print(json.dumps(dict(event, job_id=os.environ["POE_JOB_ID"])), file=log)
    print(f'{event["round"]}.{event["index"]} {event["kind"]} {event["gib"]} '
          f'{event["mode"]} {event["phase"]} {(event["end_ns"]-event["start_ns"])/1e6:.2f} ms',
          flush=True)


@contextmanager
def phase(trial, name):
    guard()
    start = stamp()
    yield start
    record(dict(trial, phase=name, **finish(start)))
    time.sleep(trial["gap"])


def cuda_runtime():
    """Use the same CUDA runtime wheel as torch, without its caching allocators."""
    path = distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime/lib/libcudart.so.12")
    lib = C.CDLL(str(path))
    ptr, size, flags = C.c_void_p, C.c_size_t, C.c_uint
    signatures = dict(cudaSetDevice=[C.c_int], cudaDeviceReset=[],
                      cudaHostAlloc=[C.POINTER(ptr), size, flags], cudaFreeHost=[ptr],
                      cudaHostRegister=[ptr, size, flags], cudaHostUnregister=[ptr],
                      cudaMalloc=[C.POINTER(ptr), size], cudaFree=[ptr])
    for name, signature in signatures.items():
        getattr(lib, name).argtypes = signature

    def call(name, *args):
        rc = getattr(lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} returned CUDA error {rc}")

    return call


def cuda_trial(trial):
    kind, size = trial["kind"], trial["gib"] * GIB
    call = cuda_runtime()
    with phase(trial, "create"):
        call("cudaSetDevice", 0)
        call("cudaFree", None)
    if kind == "context":
        with phase(trial, "reset"):
            call("cudaDeviceReset")
        return
    if not 0 <= size <= 48 * GIB:
        raise ValueError("outside the test budget")
    ptr = C.c_void_p()
    if kind == "register":
        # Separate CPU faults and unmapping from registration/unregistration.
        # Python does not own this mapping and cannot release it on frame exit.
        libc = C.CDLL(None)
        libc.posix_memalign.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_size_t]
        libc.free.argtypes, libc.free.restype = [C.c_void_p], None
        with phase(trial, "touch"):
            if size:
                if libc.posix_memalign(C.byref(ptr), os.sysconf("SC_PAGE_SIZE"), size):
                    raise MemoryError("page allocation failed")
                C.memset(ptr, 0, size)
    acquire, release = {"alloc": ("cudaHostAlloc", "cudaFreeHost"),
                        "register": ("cudaHostRegister", "cudaHostUnregister"),
                        "device": ("cudaMalloc", "cudaFree")}[kind]
    # The zero-size controls have the same sequencing but skip the memory calls.
    with phase(trial, acquire):
        if size:
            if kind == "alloc":
                call(acquire, C.byref(ptr), size, 0)
            elif kind == "register":
                call(acquire, ptr, size, 0)
            else:
                call(acquire, C.byref(ptr), size)
    if trial["mode"] == "explicit":
        with phase(trial, release):
            if size:
                call(release, ptr)
        if kind == "register":
            with phase(trial, "unmap"):
                if size:
                    libc.free(ptr)
    # Keep the runtime and raw pointer until ordinary process exit.
    return call, ptr


def smi_trial(trial):
    dev = os.environ["CUDA_VISIBLE_DEVICES"]
    for name, args in (
        ("uuid", ["-i", os.environ["GPU_C"], "--query-gpu=uuid", "--format=csv,noheader"]),
        ("usage", ["-i", dev, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]),
        ("processes", ["-i", dev, "--query-compute-apps=pid", "--format=csv,noheader"]),
        ("summary", []),
    ):
        with phase(trial, name):
            subprocess.run(["nvidia-smi", *args], stdout=subprocess.DEVNULL, check=True)


def worker(trial):
    if trial["kind"] == "smi":
        return smi_trial(trial)
    if trial["kind"] == "engine":
        with phase(trial, "start") as event:
            import engine

            event["profile"] = dict(engine.PROFILE, connector=False, async_scheduling=False)
            llm = engine.open_engine(connector=False)
            engine.torch.cuda.synchronize()
        return llm
    return cuda_trial(trial)


def block(r, trials, gap):
    os.sched_setaffinity(0, os.sched_getaffinity(0) - {int(os.environ["VICTIM_CPU"])})
    start = stamp()
    cmd = f'live/job.sh "$GPU_C" python interference_lab/aggressor.py {r}'
    meta = job("board c", cmd)
    record(dict(round=r, index=0, kind="job", mode="", gib=0, phase="metadata", **finish(start)))
    save(directory() / f"board-c-{r}.json", meta)
    time.sleep(gap)
    for index, config in enumerate(trials, 1):
        guard()
        trial = dict(config, round=r, index=index, gap=gap)
        subprocess.run([sys.executable, "interference_lab/aggressor.py", str(r), str(index)], check=True)
        end = time.monotonic_ns()
        start = json.loads((directory() / f"exit-{r}-{index}.json").read_text())
        record(dict(trial, phase="exit", **start, end_ns=end))
        time.sleep(gap)


if __name__ == "__main__":
    row = json.loads((directory() / "plan.json").read_text())
    r = int(sys.argv[1])
    trials, gap = row["blocks"][r - 1], row["gap_s"]
    if len(sys.argv) == 2:
        block(r, trials, gap)
    else:
        index = int(sys.argv[2])
        keepalive = worker(dict(trials[index - 1], round=r, index=index, gap=gap))
        # Measure normal shutdown including CUDA/runtime destructors and kernel teardown.
        save(directory() / f"exit-{r}-{index}.json", stamp())
