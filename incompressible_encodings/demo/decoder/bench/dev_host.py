"""Development check: host-side cost of one decode_rows call (Python), and big-launch rates (CUDA events)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
torch = common.start(__file__)
import s2w
K = 5120; rb = 2 * K
src = torch.randint(-2**15, 2**15, ((4 * 2**30) // rb, K), dtype=torch.int16, device="cuda")
s2w.encode_(src, 1, common.SESSION_KEY)
out = torch.empty_like(src)
pr = (16 * 2**20) // rb
scratch = torch.empty(pr * K, dtype=torch.int16, device="cuda")
torch.cuda.synchronize()
# host overhead: launches of a tiny decode (1 row), no sync in between
for f, name in [(s2w.decode_rows, "decode_rows"), (s2w.copy_rows, "copy_rows")]:
    for _ in range(100): f(src, scratch, 0, 1, 1, common.SESSION_KEY)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(2000): f(src, scratch, 0, 1, 1, common.SESSION_KEY)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    print(f"host time per {name} call: {(t1 - t0) / 2000 * 1e6:.2f} us", flush=True)
t0 = time.perf_counter()
for _ in range(2000): torch.cuda.current_stream().cuda_stream
print(f"current_stream().cuda_stream: {(time.perf_counter() - t0) / 2000 * 1e6:.2f} us")
# big launches
for rows, label in [(src.shape[0], "4 GiB -> 4 GiB"), (pr * 16, "256 MiB -> 256 MiB")]:
    for kind in ["decode", "copy", "read"]:
        def go():
            s2w._launch(kind, src.data_ptr(), out.data_ptr(), 0, rows, K // 4, s2w._base0(1, common.SESSION_KEY), 0)
        go(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        reps = 5 if rows == src.shape[0] else 40
        e0.record()
        for _ in range(reps): go()
        e1.record(); e1.synchronize()
        ms = e0.elapsed_time(e1) / reps
        print(f"{kind:6s} {label}: {rows * rb / (ms / 1e3) / 1e9:7.1f} GB/s ({ms * 1e3:.1f} us per launch)", flush=True)
