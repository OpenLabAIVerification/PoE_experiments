"""Use the existing V pipeline to announce a single final K/V cutoff."""
import argparse

import build
from build import once
import one_wave

MODES = ("limit", "limit_turns", "ahead", "limit_ahead", "late_k")


def limit(files):
    # A decision to skip step t (t >= 2, counting from zero) is published
    # in the iteration loading t-1, BEFORE V[t-2] is transposed and committed.
    # This is visible to the producers at the existing transpose barrier,
    # and consumers completing fwd_step(t-1) must wait for that V, directly
    # or through the other consumer's named barrier. Earlier consumers may
    # observe the cutoff too, hence the comparison against the key index.
    # A forced cutoff at 1 is initialized before the CTA-wide barrier.
    k = once(files[build.KERNEL], "Policy == 1 ? INT_MAX : params.stop.mask + 1",
             "params.stop.force == 1 ? INT_MIN : 0")
    src = files[build.MAIN]
    i = src.index("            static_assert(SharedStorage::fixed_mask == 0 && Transpose_V")
    a = src.index("            if (!threadIdx.x && n_block >= n_block_min) {", i)
    b = src.index("        }\n        #pragma unroll 1", a)
    src = src[:a] + src[b:]
    check = "!fa3stop::key_granted(shared_storage.token, n_block)"
    if src.count(check) != 3:
        raise ValueError("unexpected grant sites")
    src = src.replace(check, "n_block < ~fa3stop::read_token(shared_storage.token)")
    src = once(src, "fa3stop::publish(shared_storage.token, deny ? ~n_block : n_block - 1);",
               "if (deny) fa3stop::publish(shared_storage.token, ~n_block);")
    files[build.MAIN], files[build.KERNEL] = src, k


def adjust(src, before):
    # Both groups still obtain their K and V dependencies, either via
    # an explicit wait (WG0) or WG0's named barrier (WG1).
    a = src.index("            auto fwd_step = ")
    b = src.index("  // release K", a)
    body = src[a:b]
    line = ("                warp_scheduler_barrier_arrive();" if before else
            "                if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }")
    body = once(body, line + "\n", "")
    target = ("                flash::gemm</*zero_init=*/false, /*wg_wait=*/0>(tiled_mma_pv," if before else
              "                flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk,")
    body = once(body, target, line + "\n" + target)
    return src[:a] + body + src[b:]


def sources(path, mode):
    if mode not in MODES:
        raise ValueError(mode)
    files = one_wave.sources(path, "combined" if mode == "limit" else "stagger")
    if mode.startswith("limit"):
        limit(files)
    if mode.endswith("ahead") or mode == "late_k":
        files[build.MAIN] = adjust(files[build.MAIN], mode.endswith("ahead"))
    return files


def compile_one(mode):
    path = build.tree()
    return build.module(path, sources(path, mode), verbose=__name__ == "__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    print(compile_one(parser.parse_args().mode)[1])
