"""Development check of kernel rates (not a reported measurement): back-to-back launches, CUDA events.
  l2:   one 8 MiB panel decoded repeatedly (source and output L2-resident): the compute-bound rate
  hbm:  a 4 GiB source decoded in 16 MiB panels into one 16 MiB scratch
Usage: python bench/dev_rate.py [seconds]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

torch = common.start(__file__)
import s2w  # noqa: E402

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
K = 5120
rb = 2 * K
panel_rows = (16 * 2 ** 20) // rb
src = torch.randint(-2 ** 15, 2 ** 15, ((4 * 2 ** 30) // rb, K), dtype=torch.int16, device="cuda")
s2w.encode_(src, 1, common.SESSION_KEY)
scratch = torch.empty(panel_rows * K, dtype=torch.int16, device="cuda")
torch.cuda.synchronize()
s = common.Sampler()


def run(fn, label, nbytes_per_call, calls):
    for _ in range(3):
        fn(0)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = 0
    t0 = time.perf_counter()
    e0.record()
    while time.perf_counter() - t0 < secs:
        for _ in range(calls):
            fn(n)
            n += 1
        torch.cuda.synchronize()
    e1.record()
    e1.synchronize()
    t1 = time.perf_counter()
    ms = e0.elapsed_time(e1)
    w = s.window(t0 + 0.3 * (t1 - t0), t1)
    gbs = nbytes_per_call * n / (ms / 1e3) / 1e9
    print(f"{label:28s} {gbs:8.1f} GB/s  {100 * gbs * 1e9 / common.ADV_HBM:5.1f}%  per call {ms / n * 1e3:8.2f} us  "
          f"SM {w.get('sm_mhz_median', 0):.0f} MHz  {w.get('power_w_median', 0):.0f} W", flush=True)


npan = src.shape[0] // panel_rows
half = panel_rows // 2
for kind in ["decode", "copy", "read"]:
    f = {"decode": s2w.decode_rows, "copy": s2w.copy_rows}.get(kind)
    if kind == "read":
        def L2(n):
            s2w._launch("read", src.data_ptr(), scratch.data_ptr(), 0, half, K // 4, 0, 0)

        def HB(n):
            r0 = (n % npan) * panel_rows
            s2w._launch("read", src.data_ptr() + r0 * rb, scratch.data_ptr(), r0, panel_rows, K // 4, 0, 0)
    else:
        def L2(n, f=f):
            f(src, scratch, 0, half, 1, common.SESSION_KEY)

        def HB(n, f=f):
            f(src, scratch, (n % npan) * panel_rows, panel_rows, 1, common.SESSION_KEY)
    run(L2, f"{kind} L2 8 MiB", half * rb, 200)
    run(HB, f"{kind} HBM 16 MiB panels", panel_rows * rb, 100)
s.stop()
