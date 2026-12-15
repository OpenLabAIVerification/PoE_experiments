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
#   config:        the harness configuration the profile holds for (config_of): what changes the bytes outside the
#                  layout. A profile applies to that configuration only (select, mismatch).
# The configuration of the reference runs (results/setup/honest_1, honest_2: --prealloc --limits --margin-mib 4
# --ws-chain, no --batch, no --meta-chain, the trace's 5,527 KV blocks, 1.45 GiB workspace, the model's weights).
CONFIG = dict(gpu="NVIDIA H100 NVL", nblocks=5527, workspace=int(1.45 * 2 ** 30), weights=True, C=1, prealloc=True,
              stack=1024, margin=4 << 20, ws_chain=True, staging=False, meta_chain=False)
STAGING = 2048 * 5120 * 2          # prover.Image stage_rows 2,048 x 5,120 x BF16 = 20 MiB, outside the challenged layout
TOLERANCE = 2 << 20                # one 2 MiB granule: every profile's tolerance, and the harness's without a profile
PROFILES = {
    "h100nvl_prealloc_lazy_stack1k": dict(nvml_reserve=533331968, context_floor=825032704, declared=186646528,
                                           margin=4 << 20, rounding="worst", tolerance=TOLERANCE, config=dict(CONFIG)),
    # with decode steps committed 8 at a time (harness --batch 8): the staging buffer for their output rows is declared
    # too. Derived from the profile above (not measured as such); without --meta-chain.
    "h100nvl_prealloc_lazy_stack1k_batch": dict(nvml_reserve=533331968, context_floor=825032704,
                                                 declared=186646528 + STAGING, margin=4 << 20, rounding="worst",
                                                 tolerance=TOLERANCE, config=dict(CONFIG, staging=True)),
    # --batch 8 with --meta-chain, the final run's configuration: measured, PyTorch memory outside the layout at setup
    # end in results/setup/batch_honest_1 and batch_honest_2 (equal) and results/harness/final (the same). Against the
    # profile without meta chain: + 20 MiB staging buffer + 20 MiB checkpoint buffer the next challenge writes (meta
    # allocation, not challenged) - 8 MiB the arena no longer reserves (ledger, digest array and checkpoints moved
    # from it into the meta allocation) = + 32 MiB.
    "h100nvl_prealloc_lazy_stack1k_batch_meta": dict(nvml_reserve=533331968, context_floor=825032704, declared=220200960,
                                                      margin=4 << 20, rounding="worst", tolerance=TOLERANCE,
                                                      config=dict(CONFIG, staging=True, meta_chain=True)),
    # --meta-chain with one commit per step (no --batch, so no staging buffer; decided 2026-12-15): the profile above
    # without its 20 MiB staging buffer. Derived (the checkpoint buffer stays declared: one buffer, not challenged);
    # the runs made with it record the measured PyTorch memory outside the layout beside it.
    "h100nvl_prealloc_lazy_stack1k_meta": dict(nvml_reserve=533331968, context_floor=825032704,
                                                declared=220200960 - STAGING, margin=4 << 20, rounding="worst",
                                                tolerance=TOLERANCE, config=dict(CONFIG, meta_chain=True)),
    # the same with a per-thread stack limit of 16 bytes (harness --limits --stack-bytes 16) instead of CUDA's 1 KiB
    # default: the driver reserves the stack for all 132 x 2,048 resident threads, so 260 MiB less context
    "h100nvl_prealloc_lazy_stack16": dict(nvml_reserve=533331968, context_floor=552402944, declared=186646528,
                                           margin=4 << 20, rounding="worst", tolerance=TOLERANCE,
                                           config=dict(CONFIG, stack=16)),
}


def config_of(gpu, nblocks, workspace, weights, C, prealloc, stack, margin, ws_chain, staging, meta_chain):
    """A run's configuration as the profiles state it (keys of CONFIG). stack: the per-thread stack limit the run
    sets (CUDA's default 1 KiB unless set); staging: the batching staging buffer exists (prover.Image stage_rows > 0).
    The cheat options and the kernel loading mode are not part of it: they are what the check is there to catch."""
    return dict(gpu=gpu, nblocks=int(nblocks), workspace=int(workspace), weights=bool(weights), C=int(C),
                prealloc=bool(prealloc), stack=int(stack), margin=int(margin), ws_chain=bool(ws_chain),
                staging=bool(staging), meta_chain=bool(meta_chain))


def mismatch(name, config):
    """The keys on which profile name's configuration differs from config: {key: (profile's, run's)}."""
    pc = PROFILES[name]["config"]
    return {k: (pc.get(k), config.get(k)) for k in sorted(set(pc) | set(config)) if pc.get(k) != config.get(k)}


def select(config):
    """The profile measured for this configuration, or None if there is none."""
    names = [n for n in PROFILES if not mismatch(n, config)]
    assert len(names) <= 1, f"several profiles for one configuration: {names}"
    return names[0] if names else None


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


# Total memory per GPU model, public (NVML total; the same in every row of this node: results/harness/v1trace_setup_board_a
# and _b, results/challenge_stall/v1trace_setup_r6_1hz_board_a and _b, memory.nvml_total).
GPU_MEMORY = {"NVIDIA H100 NVL": 100485038080}


def check_public(public, tolerance=None):
    """The account check offline, from the committed public record alone (SPEC 4): the declared profile
    (public["account_profile"]) must be one of PROFILES, and what the layout shows must be its configuration (KV
    blocks, weights, C, the workspace region and its size, the meta regions); the remainder, the GPU model's total
    memory minus the challenged pages, must be within the profile's expected remainder plus tolerance. What the layout
    cannot show (staging buffer, allocation-free setup, stack limit, margin) is what the profile declares. Raises
    verify.Reject; returns check_account's result with the profile's name."""
    from verify import Reject
    name = public.get("account_profile")
    if name not in PROFILES:
        raise Reject(f"account check: no declared profile, or an unknown one ({name!r})")
    pr = PROFILES[name]
    cfg = pr["config"]
    kinds = [r["kind"] for r in public["regions"]]
    act = [r for r in public["regions"] if r["kind"] == "act"]
    shown = dict(nblocks=public["nslots"] // 16, weights=bool(public["wnames"]), C=public["C"],
                 ws_chain=bool(public["ws_chain"]), meta_chain="led" in kinds)
    want = {k: cfg[k] for k in shown}
    if shown != want:
        raise Reject(f"account check: the layout is not the configuration of profile {name} (layout's, profile's): "
                     + str({k: (shown[k], want[k]) for k in shown if shown[k] != want[k]}))
    if act and act[0]["pages"] != -(-cfg["workspace"] // PAGE):
        raise Reject(f"account check: the workspace region is not the size of profile {name}")
    if cfg["gpu"] not in GPU_MEMORY:
        raise Reject(f"account check: no public total memory for {cfg['gpu']}")
    exp = expected_remainder(pr["nvml_reserve"], pr["context_floor"], pr["declared"], pr["margin"], G=public["G"],
                             rounding=pr.get("rounding", "worst"))
    res = check_account(GPU_MEMORY[cfg["gpu"]], challenged_bytes(public), exp,
                        pr["tolerance"] if tolerance is None else tolerance)
    res["profile"] = name
    if not res["ok"]:
        raise Reject("account check: " + describe(res))
    return res


def describe(res):
    f = lambda b: f"{b / MiB:,.1f} MiB"  # noqa: E731
    return (f"account check {'PASS' if res['ok'] else 'FAIL'}: total {f(res['total'])} - challenged {f(res['challenged'])} "
            f"= remainder {f(res['remainder'])}; expected {f(res['expected'])} + tolerance {f(res['tolerance'])} = limit "
            f"{f(res['limit'])} ({'room left' if res['ok'] else 'over by'} {f(abs(res['slack']))})")
