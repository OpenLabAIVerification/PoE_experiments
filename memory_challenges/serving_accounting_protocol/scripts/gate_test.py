"""Pause gate: correctness (parks between kernels, resumes, nothing runs while parked) and cost per gate.
Small buffers only (sanitizer-friendly)."""
import os
import sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import b3k  # noqa: E402

e = b3k.ext()
ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)        # cudaHostAlloc: mapped under UVA
c = ctl.numpy()
x = torch.zeros(1 << 20, dtype=torch.int32, device="cuda")
st = torch.cuda.Stream()
if len(sys.argv) > 1 and sys.argv[1] == "sanitize":
    # launches may be serialized under the sanitizer: park at the first gate, a helper thread releases it
    import threading
    c[0] = 1
    seen = []
    def release():
        t_end = time.time() + 5
        while c[1] == 0 and time.time() < t_end:
            time.sleep(0.001)
        seen.append(int(c[1]))
        c[0] = 0
    th = threading.Thread(target=release)
    th.start()
    with torch.cuda.stream(st):
        for i in range(4):
            e.gate(ctl.data_ptr(), i)
            x.add_(1)
    st.synchronize()
    th.join()
    assert int(x[0]) == 4 and seen == [1], (int(x[0]), seen)
    print("sanitizer run: parked at gate 0, released, 4 steps done")
    sys.exit(0)
# 1. pause in the middle of 50 (gate, add) pairs, check the state while parked, resume
with torch.cuda.stream(st):
    for i in range(50):
        e.gate(ctl.data_ptr(), i)
        torch.cuda._sleep(200_000)                                # ~0.1 ms of work between gates
        x.add_(1)
time.sleep(0.002)
c[0] = 1
t0 = time.perf_counter()
while c[1] == 0:
    assert time.perf_counter() - t0 < 5, "never parked"
lat = time.perf_counter() - t0
gid = int(c[1]) - 1
# read x through a different stream while parked
with torch.cuda.stream(torch.cuda.Stream()):
    xv = x[:4].clone()
    torch.cuda.current_stream().synchronize()
assert int(xv[0]) == gid, (int(xv[0]), gid)                       # exactly the kernels before the gate ran
time.sleep(0.01)
with torch.cuda.stream(torch.cuda.Stream()):
    xv2 = x[:4].clone()
    torch.cuda.current_stream().synchronize()
assert int(xv2[0]) == gid, "work ran while parked"
c[0] = 0
st.synchronize()
assert int(x[0]) == 50 and c[1] == 0
print(f"parked at gate {gid} after {lat * 1e6:.0f} µs; state frozen while parked; resumed; all 50 steps done")
# 2. cost: 256 small kernels with and without a gate before each
def run(gated):
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(st):
        e0.record()
        for i in range(256):
            if gated:
                e.gate(ctl.data_ptr(), i)
            x.add_(1)
        e1.record()
    st.synchronize()
    return e0.elapsed_time(e1)
for _ in range(3):
    run(0), run(1)
a = sorted(run(0) for _ in range(20))[10]
b = sorted(run(1) for _ in range(20))[10]
print(f"256 small kernels: {a:.3f} ms, with a gate before each {b:.3f} ms: {1e3 * (b - a) / 256:.2f} µs per gate (eager launches)")
