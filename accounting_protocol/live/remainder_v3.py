"""Accounting Protocol v3 — Setup account check & remainder breakdown (SPEC §7)."""
from __future__ import annotations

import ctypes
from typing import Dict

import torch

PAGE = 2 << 20
MiB = 1 << 20
# NVIDIA H100 NVL total VRAM (95,830 MiB = 100,485,038,080 B)
H100_NVL_TOTAL = 95830 * MiB
# V3 fixed budget (includes unchallenged led [12 MiB] + temp ck [10.14 MiB] + runtime overhead)
MAX_REMAINDER = 5760 * MiB
FIXED_PROFILE = "h100nvl_fp8_v3_48g"
MARGIN = 64 * MiB
ALLOWANCE = 16 * MiB

# Conservative profile budgets for V3 (note V3 retires challenged hid [12 MiB] and moves led [12 MiB] to remainder)
_COMMON = dict(
    nvml_reserve=533331968,
    context=1418526720,
    graph_pool=383778816,
    weight_tails=72133632,
    vllm_buffers=315490816,
    protocol_buffers=88 * MiB,  # unchallenged led (12 MiB) + temp ck (10.14 MiB) + staging/headers/scratch
)
PROFILES = {
    "h100nvl_fp8_v3_prefill": dict(
        unit="prefill", filler="bf512", margin=MARGIN, allowance=ALLOWANCE,
        tolerance=4 * MiB, growth=256 * MiB,
        parts=dict(_COMMON, peak_activations=1350599168, allocator_reserve=606695424),
    ),
    "h100nvl_fp8_v3_decode": dict(
        unit="decode", filler="bf512", margin=MARGIN, allowance=ALLOWANCE,
        tolerance=4 * MiB, growth=64 * MiB,
        parts=dict(_COMMON, peak_activations=24900096, allocator_reserve=518914048),
    ),
}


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
