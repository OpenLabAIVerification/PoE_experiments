"""Diagnostic relay choice and block timestamps for the first ping-pong pass.

The live worker uses the last CTA. Moving the relay changes neither the
tiles nor the stop interval. Only the synthetic diagnostic uses the larger
progress vector for instrumentation.
"""
import numpy as np
import repeat_gemm


def once(text, key, new):
    if text.count(key) != 1:
        raise ValueError(f"expected one {key!r}")
    return text.replace(key, new)


def install(relay, trace=False):
    if relay == "last" and not trace:
        return
    original = repeat_gemm._generated

    def generated():
        modules, include, digest = original()
        first = modules["pp_first"]
        latch = first["pause_latch.cuh"]
        if relay == "first":
            for op in ("==", "!="):
                latch = once(latch, f"cta {op} int(gridDim.x)-1", f"cta {op} 0")
        elif relay != "last":
            raise ValueError(relay)
        if trace:
            # One CTA init per block, one TMA issuer at exit and one warp
            # publishing the relay. The first-pass data survives resume.
            init = "  s[2] = 0;"
            latch = once(latch, init, r"""
  unsigned long long admission;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(admission) :: "memory");
  p.progress[512 + cta] = int(admission);
""" + init)
            publish = "      *reinterpret_cast<int volatile*>(p.relay) = v;"
            latch = once(latch, publish, publish + r"""
      unsigned long long seen;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(seen) :: "memory");
      p.progress[1280] = int(seen);
      p.progress[1281] = cta;
""")
            finish = "  p.progress[cta] = resume;"
            first["tile_step.cuh"] = once(first["tile_step.cuh"], finish, finish + r"""
  unsigned long long end;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end) :: "memory");
  p.progress[768 + cta] = int(end);
  p.progress[1024 + cta] = resume;
""")
            first["ahead.cu"] = once(first["ahead.cu"], "progress.numel() >= 512", "progress.numel() >= 1536")
        first["pause_latch.cuh"] = latch
        return modules, include, digest

    repeat_gemm._generated = generated


def observe(raw, relay, elapsed):
    # Handle a single low-word wrap. The trials last much less than 2 s.
    assert 0 < elapsed < 2**31
    n = 132
    index = n-1 if relay == "last" else 0
    start, end, stop = [raw[i:i+n].astype(np.int64) for i in [512, 768, 1024]]
    assert (stop > 0).all() and (raw[512+n:768] == 0).all()
    assert np.array_equal(stop[::2], stop[1::2])
    ref = start[0]

    def unwrap(x):
        return (x-ref+2**31) % 2**32-2**31

    origin = unwrap(start).min()
    start, end = unwrap(start)-origin, unwrap(end)-origin
    assert (start <= end).all() and end.max() < elapsed + 10_000
    reported = bool(raw[1280] or raw[1281])
    seen = int(unwrap(int(raw[1280]))-origin) if reported else None
    if reported:
        assert int(raw[1281]) == index and start[index] <= seen <= elapsed + 10_000
    complete = stop == 2**31-1
    return dict(init=start.tolist(), finish=end.tolist(), stop=np.where(complete, -1, stop).tolist(),
                relay=index, publish=seen)
