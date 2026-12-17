"""Pause gates after the linear layers' GEMMs of every decoder layer (an option of cut.py's plans).

vLLM compiles the decoder (torch.compile, Inductor) and captures it in CUDA graphs. A gate must sit between a GEMM and
the kernel that reads its output, so it is a custom op that declares the GEMM's output as mutated: functionalization
orders it after the GEMM and every reader after it (Inductor reinplaces it; no copy). The op launches the demo's gate
kernel (src/b3k.py, gate_kernel) on the current stream with the control word set by install(); with none (the
offline replay, which installs the same op so that its compiled graphs are the same) it launches nothing.

vLLM keys its compile cache (VLLM_CACHE_ROOT/torch_compile_cache/torch_aot_compile) by configuration, not by the
sources it traced, and loads a cached graph if those sources are unchanged: a graph with these gates and one without
would share a key. install() therefore moves the cache to a subfolder of its own before the engine is built.

Ids (SPEC 6.3: 1000 * layers whose KV the step has written + position), after the cut's gates of the same layer
count (cut.py: groups 1 .. 799, after attention 800): after layer i's o projection, gate/up projection and down
projection 1000 * (i + 1) + 801, 802, 803; after layer i + 1's qkv projection (its KV not yet written)
1000 * (i + 1) + 804 (804 for layer 0). The ids of a step increase in the order of the forward.
"""
import functools
import os
import re

import torch

POSITIONS = {"self_attn.qkv_proj": (0, 804), "self_attn.o_proj": (1, 801), "mlp.gate_up_proj": (1, 802),
             "mlp.down_proj": (1, 803)}
_PREFIX = re.compile(r"^model\.layers\.(\d+)\.(self_attn\.qkv_proj|self_attn\.o_proj|mlp\.gate_up_proj|mlp\.down_proj)$")
_IDS = {}                        # prefix -> gate id, filled by install (a plain dict lookup in the traced forward)
_state = {"gate": None, "ptr": 0, "seen": set()}
_patched = None


def gate_id(prefix):
    m = _PREFIX.match(prefix)
    if m is None:
        return None
    layer, (after, pos) = int(m.group(1)), POSITIONS[m.group(2)]
    return 1000 * (layer + after) + pos


def gate_ids(depth):
    return frozenset(1000 * (i + after) + pos for i in range(depth) for after, pos in POSITIONS.values())


@torch.library.custom_op("poe_live::gemm_gate", mutates_args=("x",))
def gemm_gate(x: torch.Tensor, gid: int) -> None:
    _state["seen"].add(gid)
    if _state["ptr"]:
        _state["gate"](_state["ptr"], gid)


@gemm_gate.register_fake
def _(x, gid):
    return None


def install(gate=None, ptr=0):
    """Before the engine is built (its compilation traces the patched forwards)."""
    global _patched
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
    if _patched is not None:
        raise RuntimeError("GEMM gates already installed")
    from vllm import envs
    _state["cache_root"] = os.environ.get("VLLM_CACHE_ROOT")
    os.environ["VLLM_CACHE_ROOT"] = os.path.join(envs.VLLM_CACHE_ROOT, "poe_gemm_gates")
    _state.update(gate=gate, ptr=ptr or 0)
    _state["seen"].clear()
    import engine
    _IDS.clear()
    _IDS.update({f"model.layers.{i}.{name}": gate_id(f"model.layers.{i}.{name}")
                 for i in range(engine.LAYERS) for name in POSITIONS})
    _patched = (ColumnParallelLinear.forward, RowParallelLinear.forward)

    def wrap(orig):
        @functools.wraps(orig)
        def forward(self, input_):
            out = orig(self, input_)
            gid = _IDS.get(self.prefix)
            if gid is not None:
                torch.ops.poe_live.gemm_gate(out[0] if isinstance(out, tuple) else out, gid)
            return out
        return forward

    ColumnParallelLinear.forward = wrap(_patched[0])
    RowParallelLinear.forward = wrap(_patched[1])


def validate(depth):
    """After startup: every GEMM gate ran in profiling or capture."""
    if _state["seen"] != gate_ids(depth):
        raise RuntimeError(f"unvisited GEMM gates: {sorted(gate_ids(depth) - _state['seen'])[:8]}")


def uninstall():
    global _patched
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
    if _patched is not None:
        ColumnParallelLinear.forward, RowParallelLinear.forward = _patched
        _patched = None
        root = _state.pop("cache_root", None)
        if root is None:
            os.environ.pop("VLLM_CACHE_ROOT", None)
        else:
            os.environ["VLLM_CACHE_ROOT"] = root
