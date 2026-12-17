"""The live demo's account check (SPEC §9, example): the remainder's parts, measured per run, and the profiles.

The remainder is the board's memory outside the challenged pages: total - challenged. Each live row records device
memory at setup stages (setup_stages), the lowest free memory between steps and PyTorch's peaks while serving
(protocol.serving_memory), and PyTorch's pools and cuBLAS workspaces after serving (end_detail). From them, at the
peak of serving, the remainder splits exactly into

    nvml_reserve        NVML total - CUDA-visible total (the driver's)
    context             CUDA memory outside PyTorch at the lowest free point: context, loaded modules, CUDA graph
                        executables, library handles, pinned-memory registrations, any cudaMalloc outside PyTorch
    graph_pool          PyTorch's private pools (vLLM's CUDA graphs: their activations)
    weight_tails        weight bytes outside whole 2 MiB pages
    vllm_buffers        PyTorch allocations before the protocol's setup that are neither weights nor the KV pool:
                        vLLM's persistent buffers, cuBLAS workspaces (of_which)
    protocol_buffers    the protocol's allocations outside the layout: the challenge's checkpoint buffer
                        (of_which), page table, records, headers, root scratch, slot lists
    peak_activations    PyTorch's peak allocation while serving over its allocation at setup end (eager steps)
    allocator_reserve   PyTorch's default pool reserved but not allocated at that peak
    free                free memory at the lowest point while serving

and a residual (0 when PyTorch's reserve did not grow while serving).
"""
PAGE = 2 << 20
MiB = 1 << 20
PARTS = ("nvml_reserve", "context", "graph_pool", "weight_tails", "vllm_buffers", "protocol_buffers",
         "peak_activations", "allocator_reserve")


def measured(row):
    """The remainder's parts of one live run, from its row, in bytes."""
    st = {s["tag"]: s for s in row["setup_stages"]}
    before, end = st["before setup"], st["setup end"]
    p = row["protocol"]
    sm, mem, det = p["serving_memory"], p["setup_memory"], row["end_detail"]
    graph = sum(x["reserved"] for k, x in det["pools"].items() if k != "(0, 0)")
    weight_pages = mem["challenged"] - mem["kv"] - mem["ledger"] - mem["hidden_digests"] - mem["pad"]
    parts = dict(
        nvml_reserve=end["nvml_reserve"],
        context=end["cuda_total"] - sm["min_free"] - sm["reserved_at_min"],
        graph_pool=graph,
        weight_tails=mem["weights"] - weight_pages,
        vllm_buffers=before["torch_allocated"] - mem["weights"] - mem["kv"],
        protocol_buffers=(end["torch_allocated"] - before["torch_allocated"]
                          - mem["ledger"] - mem["hidden_digests"] - mem["pad"]),
        peak_activations=sm["peak_allocated"] - end["torch_allocated"],
        allocator_reserve=sm["peak_reserved"] - graph - sm["peak_allocated"])
    remainder = mem["total"] - mem["challenged"]
    return dict(parts=parts, free=sm["min_free"], remainder=remainder,
                residual=remainder - sum(parts.values()) - sm["min_free"],
                of_which=dict(cublas_workspaces=det["cublas_workspaces"], checkpoints=mem["checkpoints"]),
                setup=dict(free=end["cuda_free"], context=end["nontorch"], reserved=end["torch_reserved"],
                           allocated=end["torch_allocated"]),
                growth=dict(reserved=sm["peak_reserved"] - end["torch_reserved"],
                            context=parts["context"] - end["nontorch"], free=end["cuda_free"] - sm["min_free"]))


def name(unit, filler):
    return f"h100nvl_fp8_{filler}_{unit}_v1"


def derive(rows):
    """A unit's profile from its reference rows: the parts of the run with the largest sum of parts; the largest drop
    of free memory from setup end to the lowest point while serving (PyTorch's reserve and the context growing), which
    the pad leaves free; and as tolerance the spread of the sums over the runs in whole pages, at least one page."""
    ms = [measured(r) for r in rows]
    sums = [sum(m["parts"].values()) for m in ms]
    ref = ms[sums.index(max(sums))]
    spread = max(sums) - min(sums)
    return dict(parts=ref["parts"], growth=max(m["growth"]["free"] for m in ms),
                tolerance=max(PAGE, -(-spread // PAGE) * PAGE), spread=spread,
                jobs=sorted(r["meta"]["job_id"] for r in rows))


def expected(profile, G):
    """The expected remainder: the profile's parts, its allowance for small buffers not yet measured, its margin, and
    the pad's rounding at worst (G pages)."""
    out = dict(profile["parts"], allowance=profile.get("allowance", 0), margin=profile["margin"], pad_rounding=G * PAGE)
    out["total"] = sum(out.values())
    return out


# The profiles of --account profile, per unit: derive() over the bf512 rows of the filler comparison
# (results/live/integrate/fillers/<unit>/*-bf512.json, board c; filler_tables.py recomputes them from the rows and checks
# them), a stated margin of 64 MiB that the pad leaves free on top of the measured growth, and a stated allowance of
# 8 MiB in the expected remainder (not in the pad's rule) for small buffers outside PyTorch that the profile has not
# measured. The native responder (another branch) adds such buffers (a 64-byte cudaMalloc, a mapped host buffer, a
# stream, an instantiated CUDA graph and its module; estimated at most 4 MiB, not measured). Allocated before the pad
# is sized they raise the remainder and the allowance covers them; allocated after, they come out of the margin. On
# that build the profile is to be measured again, and they become part of the context.
MARGIN = 64 * MiB
ALLOWANCE = 8 * MiB
_COMMON = dict(nvml_reserve=533331968, context=1418526720, graph_pool=383778816, weight_tails=72133632,
               vllm_buffers=315490816, protocol_buffers=62611456)
PROFILES = {
    "h100nvl_fp8_bf512_prefill_v1": dict(
        unit="prefill", filler="bf512", margin=MARGIN, allowance=ALLOWANCE, tolerance=2097152, growth=197132288,
        parts=dict(_COMMON, peak_activations=1350599168, allocator_reserve=606695424)),
    "h100nvl_fp8_bf512_decode_v1": dict(
        unit="decode", filler="bf512", margin=MARGIN, allowance=ALLOWANCE, tolerance=2097152, growth=0,
        parts=dict(_COMMON, peak_activations=24900096, allocator_reserve=518914048)),
}
