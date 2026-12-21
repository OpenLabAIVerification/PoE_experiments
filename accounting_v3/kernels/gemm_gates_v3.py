"""Standalone V3 GEMM pause gates (zero V2 imports)."""
from __future__ import annotations

import functools
import os
import re

import torch

from . import schedule_v3 as s3

POSITIONS = {
    "self_attn.qkv_proj": (0, 804),
    "self_attn.o_proj": (1, 801),
    "mlp.gate_up_proj": (1, 802),
    "mlp.down_proj": (1, 803),
}
_PREFIX = re.compile(r"^model\.layers\.(\d+)\.(self_attn\.qkv_proj|self_attn\.o_proj|mlp\.gate_up_proj|mlp\.down_proj)$")
_IDS: dict[str, int] = {}
_state: dict = {"gate": None, "ptr": 0, "seen": set(), "stop": None}
_patched = None


def gate_id(prefix: str):
    m = _PREFIX.match(prefix)
    if m is None:
        return None
    layer, (after, pos) = int(m.group(1)), POSITIONS[m.group(2)]
    return 1000 * (layer + after) + pos


def gate_ids(depth: int):
    return frozenset(1000 * (i + after) + pos for i in range(depth) for after, pos in POSITIONS.values())


@torch.library.custom_op("poe_live::gemm_gate", mutates_args=("x",))
def gemm_gate(x: torch.Tensor, gid: int) -> None:
    _state["seen"].add(gid)
    if _state["stop"] is not None:
        _state["stop"].after_stock(gid, "padding_bias_or_dtype")
    elif _state["ptr"]:
        _state["gate"](_state["ptr"], gid)


@gemm_gate.register_fake
def _(x, gid):
    return None


@torch.library.custom_op("poe_live::cooperative_mm", mutates_args=("out",))
def cooperative_mm(
    out: torch.Tensor, a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, gid: int
) -> None:
    _state["stop"].project(out, a, b, sa, sb, gid)
    _state["seen"].add(gid)


@cooperative_mm.register_fake
def _(out, a, b, sa, sb, gid):
    return None


def install(gate=None, ptr: int = 0, *, interrupt: bool = False, repeat: bool = False) -> None:
    global _patched
    if _patched is not None:
        raise RuntimeError("V3 GEMM gates already installed")
    if repeat and not interrupt:
        raise ValueError("repeat requires interruptible GEMMs")
    from vllm import envs
    _IDS.clear()
    _IDS.update({
        f"model.layers.{i}.{name}": gate_id(f"model.layers.{i}.{name}")
        for i in range(s3.LAYERS) for name in POSITIONS
    })
    if interrupt:
        from . import gemm_stop_v3
        from vllm.model_executor.kernels.linear.scaled_mm.cutlass import CutlassFP8ScaledMMLinearKernel
        _state["stop"] = gemm_stop_v3.Projections(gate, ptr, repeat=repeat)
        _patched = gemm_stop_v3.patch(CutlassFP8ScaledMMLinearKernel, _IDS)
    else:
        _patched = _patch_forwards()
    _state["cache_root"] = os.environ.get("VLLM_CACHE_ROOT")
    cache = "poe_v3_gemm_repeat" if repeat else "poe_v3_gemm_stop" if interrupt else "poe_v3_gemm_gates"
    os.environ["VLLM_CACHE_ROOT"] = os.path.join(envs.VLLM_CACHE_ROOT, cache)
    _state.update(gate=gate, ptr=ptr or 0)
    _state["seen"].clear()


def _patch_forwards():
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
    column, row = ColumnParallelLinear.forward, RowParallelLinear.forward

    def wrap(orig):
        @functools.wraps(orig)
        def forward(self, input_):
            out = orig(self, input_)
            gid = _IDS.get(self.prefix)
            if gid is not None:
                torch.ops.poe_live.gemm_gate(out[0] if isinstance(out, tuple) else out, gid)
            return out
        return forward

    def restore():
        ColumnParallelLinear.forward, RowParallelLinear.forward = column, row

    ColumnParallelLinear.forward, RowParallelLinear.forward = wrap(column), wrap(row)
    return restore


def validate(depth: int) -> None:
    if _state["seen"] != gate_ids(depth):
        raise RuntimeError(f"unvisited V3 GEMM gates: {sorted(gate_ids(depth) - _state['seen'])[:8]}")
    stop = _state["stop"]
    if stop is not None and (not stop.cooperative or not stop.stock_reasons):
        raise RuntimeError("startup must exercise both cooperative and stock GEMMs")


def report():
    out = dict(gate_sites=len(_state["seen"]), interrupt=_state["stop"] is not None)
    if _state["stop"] is not None:
        out.update(_state["stop"].report())
    return out


def uninstall() -> None:
    global _patched
    if _patched is not None:
        _patched()
        _patched = None
        _state.update(stop=None, gate=None, ptr=0)
        root = _state.pop("cache_root", None)
        if root is None:
            os.environ.pop("VLLM_CACHE_ROOT", None)
        else:
            os.environ["VLLM_CACHE_ROOT"] = root
