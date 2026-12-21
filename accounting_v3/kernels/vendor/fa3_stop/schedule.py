"""Private FA3 scheduling controls, matched standalone and with the stop hook."""
import argparse

import build
from build import once

MODES = ("pv_first", "no_turns", "both")


def dispatch(src):
    # Compile just the normal and the interruptible per-K-block passes.
    a = src.index("    } else if (kind == 1) {")
    b = src.index("    if (kind != 0)", a)
    return src[:a] + """    } else if (kind == 1 && interval == 1) {
        CHECK_CUDA(cudaMemsetAsync(stop.work + fa3stop::DONE, 0,
                                  (fa3stop::WORDS - fa3stop::DONE) * sizeof(int), st));
        run(std::integral_constant<int, 1>{});
    } else {
        throw std::invalid_argument("unsupported timing pass");
    }
""" + src[b:]


def order(src):
    # FA3 overlaps QK(t) with PV(t-1). Finish the latter first so its
    # FP32 backup dies before QK creates the next score fragment.
    a = src.index("            auto fwd_step = ")
    b = src.index("                if constexpr (HasQv)", src.index("  // release K", a))
    body = src[a:b]
    qk = next(line for line in body.splitlines() if "(tiled_mma_qk," in line and "flash::gemm" in line)
    body = once(body, qk + "\n", "")
    body = once(body, "                warp_scheduler_barrier_arrive();",
                qk + "\n                warp_scheduler_barrier_arrive();")
    # K is now the last group to finish. Both groups must be done
    # before K is released. Neither early-release nor drain order changes.
    body = once(body, "warpgroup_wait<1>();", "warpgroup_wait<0>();")
    src = src[:a] + body + src[b:]
    pv = "flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_pv,"
    if src.count(pv) != 2:
        raise ValueError("unexpected PV dispatch")
    return src.replace(pv, pv.replace("=*/-1", "=*/0"))


def sources(path, mode):
    if mode not in MODES:
        raise ValueError(mode)
    files = build.sources(path)
    files["launch.cu"] = dispatch(files["launch.cu"])
    s = files[build.MAIN]
    if mode in ("pv_first", "both"):
        s = order(s)
    if mode in ("no_turns", "both"):
        # Use FA3's own non-staggered path. Every consumer WG now
        # waits independently for both K and V in the existing pipelines.
        s = once(s, "bool UseSchedulerBarrier = (", "bool UseSchedulerBarrier = false && (")
    files[build.MAIN] = s
    return files


def compile_one(mode):
    path = build.tree()
    return build.module(path, sources(path, mode), verbose=__name__ == "__main__")


class Variant:
    def __init__(self, base, custom):
        self.base, self.custom, self.words = base, custom, base.words

    def launch(self, ptr, stream, q, k, pages, kind, interval, force):
        ext = self.base if kind == 2 else self.custom
        ext.launch(ptr, stream, q, k, pages, kind, interval, force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    print(compile_one(parser.parse_args().mode)[1])
