"""Account check (verifier side, public inputs only).

The verifier knows the GPU's total memory (public per GPU model; here the NVML total), the challenged bytes (the
published layout: pages x 2 MiB, Image.public()["npages"]) and the expected remainder for the prover's software stack
and configuration. It cannot see how the remainder is split, so it bounds it:

    remainder = total - challenged  <=  expected + tolerance

expected = NVML reserve (NVML total - CUDA-visible total, fixed per GPU model and driver)
         + CUDA context floor (context + libraries of this software stack, measured: scripts/ctx_floor.py)
         + declared buffers (PyTorch memory outside the layout: the prover's persistent buffers, weight tails,
           allocator rounding; measured on an honest reference run of the same configuration)
         + margin (the free memory the pad leaves on purpose)
         + pad rounding (the pad is cut to make the page count a multiple of G: 0..G-1 pages left free, plus free
           memory below one page; the worst case, G pages, unless the verifier knows the exact value)
tolerance: what the honest remainder can vary by between process starts (measured), stated with the result.

Whatever the check lets through is the room a cheater has outside the challenge: expected + tolerance - the honest
remainder. These numbers hold for one harness and software stack; another stack (e.g. a vLLM deployment) needs its
own measurement.
"""
PAGE = 2 << 20
MiB = 1 << 20

# Measured on this node (H100 NVL 94 GB, driver 595.112.07, torch 2.13.0+cu130, cuBLAS 13.1, b3k / chal / chal_kb
# built from src/), Qwen3-32B image of the quick harness (5,527 KV blocks, 1.45 GiB workspace, ws_chain, lane128,
# max_tokens 8,192), allocation-free setup (prover.Image(prealloc=True), harness --prealloc --limits), lazy loading.
#   nvml_reserve:  NVML total - CUDA-visible total (identical in every process).
#   context_floor: scripts/ctx_floor.py --style prealloc --limits --load-shard, 5 process starts, no variance
#                  (runs/ctx/floor_shard_limits1k, floor_shard_stack16); equal to the full image's value at setup end.
#   declared:      PyTorch memory outside the layout at setup end (runs/watch_prealloc_m160: step output rows 80 MiB,
#                  arena of small buffers 28, eager cuBLAS workspace 32, graph pool's cuBLAS workspace 32, weight
#                  tails and norms 6); fixed by the configuration.
#   margin:        the protocol's margin (the prover must leave no more free).
#   rounding:      'worst' = G pages (the G-slice rule leaves 0..G-1 pages, free memory is cut to whole pages).
#   tolerance:     one 2 MiB granule (no variance seen over 5 starts per setting; cudaMemGetInfo moves in 2 MiB steps).
PROFILES = {
    "h100nvl_prealloc_lazy_stack1k": dict(nvml_reserve=533331968, context_floor=825032704, declared=186646528,
                                           margin=4 << 20, rounding="worst", tolerance=2 << 20),
    # with decode steps committed 8 at a time (harness --batch 8): the staging buffer for their output rows is declared
    # too (prover.Image stage_rows 2,048 x 5,120 x BF16 = 20 MiB, outside the challenged layout)
    "h100nvl_prealloc_lazy_stack1k_batch": dict(nvml_reserve=533331968, context_floor=825032704,
                                                 declared=186646528 + 2048 * 5120 * 2, margin=4 << 20, rounding="worst",
                                                 tolerance=2 << 20),
    # the same with a per-thread stack limit of 16 bytes (harness --limits --stack-bytes 16) instead of CUDA's 1 KiB
    # default: the driver reserves the stack for all 132 x 2,048 resident threads, so 260 MiB less context
    "h100nvl_prealloc_lazy_stack16": dict(nvml_reserve=533331968, context_floor=552402944, declared=186646528,
                                           margin=4 << 20, rounding="worst", tolerance=2 << 20),
}


def challenged_bytes(public):
    """Bytes the challenge reads, from the public layout: every region's whole 2 MiB pages."""
    return int(public["npages"]) * PAGE


def expected_remainder(nvml_reserve, context_floor, declared, margin, G=16, rounding="worst"):
    """The honest remainder's bound before tolerance. rounding: 'worst' = G pages (the slice rule's G-1 pages plus
    the sub-page rest of free memory), or a byte count."""
    rnd = G * PAGE if rounding == "worst" else int(rounding)
    return dict(nvml_reserve=int(nvml_reserve), context_floor=int(context_floor), declared=int(declared),
                margin=int(margin), pad_rounding=int(rnd),
                total=int(nvml_reserve) + int(context_floor) + int(declared) + int(margin) + int(rnd))


def check_account(total_bytes, challenged, expected, tolerance):
    """Reject if the uncovered remainder exceeds the expected remainder plus the tolerance."""
    exp = expected["total"] if isinstance(expected, dict) else int(expected)
    rem = int(total_bytes) - int(challenged)
    limit = exp + int(tolerance)
    return dict(ok=bool(rem <= limit), total=int(total_bytes), challenged=int(challenged), remainder=rem, expected=exp,
                tolerance=int(tolerance), limit=limit, slack=limit - rem,
                breakdown=expected if isinstance(expected, dict) else None)


def describe(res):
    f = lambda b: f"{b / MiB:,.1f} MiB"  # noqa: E731
    return (f"account check {'PASS' if res['ok'] else 'FAIL'}: total {f(res['total'])} - challenged {f(res['challenged'])} "
            f"= remainder {f(res['remainder'])}; expected {f(res['expected'])} + tolerance {f(res['tolerance'])} = limit "
            f"{f(res['limit'])} ({'room left' if res['ok'] else 'over by'} {f(abs(res['slack']))})")
