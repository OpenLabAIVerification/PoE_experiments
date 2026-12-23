"""Accounting Protocol v3 — Setup account check & remainder breakdown (SPEC §7)."""
from __future__ import annotations

import ctypes
from typing import Dict

import torch

PAGE = 2 << 20
MiB = 1 << 20
# NVIDIA H100 NVL total VRAM (95,830 MiB = 100,485,038,080 B)
H100_NVL_TOTAL = 95830 * MiB
# Legacy shared budget retained for auditing earlier archived runs
MAX_REMAINDER_LEGACY = 5760 * MiB
FIXED_PROFILE_LEGACY = "h100nvl_fp8_v3_48g"
MAX_REMAINDER = MAX_REMAINDER_LEGACY
FIXED_PROFILE = FIXED_PROFILE_LEGACY

# Per-unit deterministic remainder caps (lazy CUDA module loading + trimmed/disabled CUDA graphs + 2048-tok step)
# Leaves comfortable peak-activation safety margin while lifting HBM coverage to ~97.5% (prefill) / ~97.7% (decode)
# of physical HBM (~98.0% / ~98.3% of CUDA-visible HBM excluding the 508.6 MiB NVML hardware reserve).
MAX_REMAINDER_BY_UNIT = {
    "prefill": 2432 * MiB,
    "decode": 2176 * MiB,
}
FIXED_PROFILE_BY_UNIT = {
    "prefill": "h100nvl_fp8_v3_prefill_48g",
    "decode": "h100nvl_fp8_v3_decode_48g",
}
ALL_FIXED_PROFILES = frozenset({FIXED_PROFILE_LEGACY, *FIXED_PROFILE_BY_UNIT.values()})
MARGIN = 64 * MiB
ALLOWANCE = 16 * MiB

# Measured H100 NVL (CUDA 12.9 / vLLM 0.28) component budgets for dynamic profile mode
_COMMON = dict(
    nvml_reserve=533331968,
    context=765460480,      # ~730 MiB lazy CUDA driver context (no unused CUDA graphs)
    weight_tails=72133632,  # 68.8 MiB unaligned sub-2 MiB weight tails
    vllm_buffers=251658240, # ~240 MiB vLLM resident buffers & scales
    protocol_buffers=48 * MiB,  # unchallenged led (12 MiB) + temp ck (9.7 MiB) + publication staging (~20 MiB)
)
PROFILES = {
    "h100nvl_fp8_v3_prefill": dict(
        unit="prefill", filler="bf512", margin=MARGIN, allowance=ALLOWANCE,
        tolerance=4 * MiB, growth=192 * MiB,
        parts=dict(_COMMON, graph_pool=0, peak_activations=367001600, allocator_reserve=268435456),
    ),
    "h100nvl_fp8_v3_decode": dict(
        unit="decode", filler="bf512", margin=MARGIN, allowance=ALLOWANCE,
        tolerance=4 * MiB, growth=64 * MiB,
        parts=dict(_COMMON, graph_pool=287309824, peak_activations=33554432, allocator_reserve=134217728),
    ),
}


def fixed_budget(unit: str, profile_name: str | None = None) -> tuple[str, int]:
    """Return (profile_name, max_remainder_bytes) for deterministic fixed-cap sizing."""
    if profile_name == FIXED_PROFILE_LEGACY:
        return FIXED_PROFILE_LEGACY, MAX_REMAINDER_LEGACY
    if unit not in MAX_REMAINDER_BY_UNIT:
        raise ValueError(f"unsupported worker unit {unit!r}")
    return FIXED_PROFILE_BY_UNIT[unit], MAX_REMAINDER_BY_UNIT[unit]


def profile_name(unit: str) -> str:
    return f"h100nvl_fp8_v3_{unit}"


def expected_remainder(profile: dict, G: int = 16) -> Dict[str, int]:
    out = dict(
        profile["parts"],
        allowance=profile.get("allowance", 0),
        margin=profile["margin"],
        pad_rounding=G * PAGE,
    )
    out["total"] = sum(out.values())
    return out


def gpu_total_bytes() -> int:
    """Query physical NVML total memory (fallback to CUDA visible total if NVML unavailable)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            # Map current CUDA device UUID if CUDA_VISIBLE_DEVICES is set
            props = torch.cuda.get_device_properties(0)
            uuid = "GPU-" + str(props.uuid)
            try:
                h = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            except Exception:
                h = pynvml.nvmlDeviceGetHandleByIndex(0)
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).total)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return int(torch.cuda.mem_get_info()[1])


def host_memory() -> Dict[str, int]:
    out: Dict[str, int] = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                out[key.lower()] = int(value.split()[0]) * 1024
    return out


def device_snapshot(tag: str) -> dict:
    free, cuda_total = torch.cuda.mem_get_info()
    total = gpu_total_bytes()
    alloc = torch.cuda.memory_allocated()
    res = torch.cuda.memory_reserved()
    return dict(
        tag=tag,
        nvml_total=total,
        nvml_reserve=max(0, total - cuda_total),
        cuda_total=cuda_total,
        cuda_free=free,
        torch_allocated=alloc,
        torch_reserved=res,
        nontorch=max(0, cuda_total - free - res),
        host=host_memory(),
    )
