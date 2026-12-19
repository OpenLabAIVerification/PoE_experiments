"""Use the measured FP8 row kernels at matching Inductor sites on the pinned Qwen3 worker.

The original KV insertion remains a single vLLM operation. A Q/K checkpoint
still has the previous layer count. Gates on other reductions repeat the last
projection or attention gate, since only private activation buffers change.
"""
import ast
from collections import Counter
from functools import cache, partial, wraps
import hashlib
import importlib.util
from pathlib import Path
import sys
import textwrap

import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "interrupt_lab"
SOURCES = [HERE / "prefill_fused.py", LAB.parent / "pause_lab/pause_host.py",
           *[LAB / "activation" / f for f in ("bench.py", "stock.py", "optimized.py")],
           *[LAB / "fused" / f for f in ("qk.py", "packing.py")]]

# Hash the Python AST of each Triton function, with launch decorators removed.
# The two Q/K sites have different generated names. Neither symbol alone
# nor dimensions alone identify a safe substitution.
PREFIX = "triton_red_fused__to_copy_abs_clamp_cooperative_mm_div_"
NORM = "fused_add_rms_norm_max_mul_reciprocal_unsqueeze_"
SITES = {
    PREFIX+"max_mul_reciprocal_unsqueeze_view_0":
        ("pack", "e6f901ed3ddfdcf1fd55f807b581a3fb0ec729d13c3638a65bc160a9c33b6d02"),
    PREFIX+NORM+"1":
        ("norm", "9e539fa08f1d5399d9b90615633d42b2a048d5564c1ba1fe8d9f3d576e08da84"),
    PREFIX+"max_mul_reciprocal_silu_slice_unsqueeze_2":
        ("activation", "5d406e9a1d62107226dcd205a3620bf37d56fb380c36c424407d3f50ab174681"),
    PREFIX+NORM+"3":
        ("residual", "28705a3def7bc454182e2d41d529cfb375157079bf2d701818d6869f2c7ba1d3"),
    "triton_red_fused_4": ("qk", "232a9aba74d5dc6fc2b9c7ce26243018b0f36958cf0275822ed6a822a14eec98"),
    "triton_red_fused_1": ("qk", "d019b7f20041c5bba68acca3353143c03a051d2bb564bd6209c94ac371724eea"),
}
BINARIES = {
    "pack": "36fc0595e61d819668cc2c5ec5a60bc7632474b9bbc7c93dfa445c49d7c2cf6e",
    "norm": "8426c5eb87e1a9dadc5aaaedc35636c5a2f90706da0e77129c08e64f3967675b",
    "residual": "162fccc3a1794239b94a67fa2a15bb8ba305169de5cc96ffcf050f8f7932a825",
    "qk": "f771b268c0a99ab5b41c722a026bb3aa14fb4a5385741f436b1ae10d937a7ae3",
    "activation": "34654d376d1d4318aa6c711e45905501b7a83d4966459ac30be10c150558e9fb",
}


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@cache
def kernels():
    """Build for SM90 offline. Restrict the lab's sibling imports to the builder."""
    names = ("stock", "bench", "qk", "pause_host")
    old = {key: sys.modules.get(key) for key in names}
    path = sys.path[:]
    try:
        _module("pause_host", LAB.parent / "pause_lab/pause_host.py")
        _module("stock", LAB / "activation/stock.py")
        _module("bench", LAB / "activation/bench.py")
        qk = _module("qk", LAB / "fused/qk.py")
        packing = _module("_poe_packing", LAB / "fused/packing.py")
        activation = _module("_poe_silu", LAB / "activation/optimized.py")
        code = {k: packing.compile_pack(k) for k in ("pack", "norm", "residual")}
        code.update(qk=qk.compile_prefix(False), activation=activation.compile_row(True))
        if {k: v[1]["cubin_sha256"] for k, v in code.items()} != BINARIES:
            raise RuntimeError("unrecognized fused SM90 binary")
        return qk, packing, activation, code
    finally:
        sys.path[:] = path
        for key, value in old.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def digest(src):
    fns = [fn for fn in ast.parse(textwrap.dedent(src)).body
           if isinstance(fn, ast.FunctionDef) and fn.name in SITES]
    if len(fns) != 1:
        return None
    fns[0].decorator_list = []
    return hashlib.sha256(ast.dump(fns[0]).encode()).hexdigest()


@cache
def embedded(path):
    """Read the generated wrapper as data if the cache discarded JITFunction.src."""
    found = {}
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "triton"
                and len(node.args) >= 2 and all(isinstance(a, ast.Constant) for a in node.args[:2])):
            name, code = (a.value for a in node.args[:2])
            if name in SITES:
                value = digest(code)
                found[name] = value if name not in found or found[name] == value else None
    return found


def site(code, name):
    """Recover the segment's constant gate IDs from the actual compiled caller."""
    if (name not in SITES or code.co_qualname != "Runner.call" or name not in code.co_names
            or "poe_live" not in code.co_names or "cooperative_mm" not in code.co_names):
        return None
    gids = [i for i in code.co_consts if type(i) is int and 0 <= i < 65000 and i%1000 in (801,802,803,804)]
    if not gids or len({i//1000 for i in gids}) != 1:
        return None
    layer = gids[0]//1000
    positions = [804] if layer == 0 else [801,802,803] if layer == 64 else [801,802,803,804]
    if [v%1000 for v in gids] != positions:
        return None
    op = SITES[name][0]
    if (op == "qk" and (layer == 64 or (name.endswith("_1") != (layer == 0)))
            or op != "qk" and not layer or op == "residual" and layer == 64):
        return None
    return 1000*layer + {"pack":800, "norm":801, "activation":802, "residual":803, "qk":804}[op]


def shapes(op, n):
    b, f, u = torch.bfloat16, torch.float32, torch.float8_e4m3fn
    h, s = ((n, 5120), b), ((n, 1), f)
    if op == "qk":
        return [((n, 10240), b), ((128,), b), ((n,), torch.int64), ((40960, 128), b), ((), f),
                ((128,), b), ((n, 8192), u), ((n, 8, 128), b)], (64*n, 8*n)
    if op == "pack":
        return [((n, 64, 128), b), ((n, 8192), u), s], (n, 8192)
    if op == "activation":
        return [((n, 51200), b), ((n, 25600), u), s], (n, 25600)
    operands = [h, h, ((5120,), b)] if op == "norm" else [h, h, h, ((5120,), b), h, h]
    return operands + [((n, 5120), u), s], (n, 5120)


def operands(op, args):
    """Check all tensor extents, strides, alignment, storage overlap and dynamic grid sizes."""
    if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim < 2:
        return None
    n = args[0].shape[0]
    if not 257 <= n <= 8192:
        return None
    layout, dims = shapes(op, n)
    if len(args) != len(layout)+2 or args[-2:] != dims:
        return None
    spans = []
    for t, (shape, dtype) in zip(args[:-2], layout, strict=True):
        if (not isinstance(t, torch.Tensor) or tuple(t.shape) != shape or t.dtype != dtype
                or not t.is_cuda or t.device != args[0].device or not t.is_contiguous()
                or not t.data_ptr() or t.data_ptr()%16):
            return None
        spans.append((t.data_ptr(), t.data_ptr()+t.nbytes))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return None
    ts = args[:-2]
    if op == "qk":
        # DIRECT is constexpr False. The two unused ABI arguments are never read.
        return (*ts, ts[2], ts[6])
    if op == "pack":
        return (ts[0], None, None, None, None, None, *ts[1:])
    if op == "norm":
        return (*ts[:2], None, ts[2], None, None, *ts[3:])
    return ts


def cuts(op, n):
    width = 16 if op == "qk" else 132
    groups = min((n+width-1)//width, 4 if op == "activation" else 2)
    waves, left = divmod((n+width-1)//width, groups)
    out = [0]
    for i in range(groups):
        out.append(min(out[-1] + (waves + (i < left))*width, n))
    return list(zip(out, out[1:]))


class Fused:
    def __init__(self, gate, ptr):
        self.gate, self.ptr = gate, ptr
        self.calls, self.skips = Counter(), Counter()
        self.bind, self.modules, self.known = {}, [], {}
        self.original = None

    def install(self):
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
        if self.original is not None or hasattr(CachingAutotuner.run, "_poe_fused"):
            raise RuntimeError("fused hook already installed")
        qk, packing, activation, code = kernels()
        for op, (binary, info) in code.items():
            if op == "activation":
                kernel = qk.Kernel(binary, dict(info, symbol=info["name"]))
                self.bind[op] = partial(activation.Specialized.bind, kernel)
            else:
                cls = qk.Kernel if op == "qk" else packing.Kernel
                kernel = cls(binary, info)
                self.bind[op] = kernel.bind
            self.modules.append(kernel)
        self.hook(CachingAutotuner)

    def hook(self, cls):
        original = cls.run

        @wraps(original)
        def run(tuner, *args, stream, **kwargs):
            name = tuner.inductor_meta.get("kernel_name")
            if (not kwargs and name in SITES and args and isinstance(args[0], torch.Tensor)
                    and args[0].ndim and args[0].size(0) > 256):
                frame = sys._getframe(1)
                if self.issue(tuner, name, frame.f_code, args, stream):
                    return None
            return original(tuner, *args, stream=stream, **kwargs)

        run._poe_fused = self
        self.original = cls, original
        cls.run = run

    def issue(self, tuner, name, code, args, stream):
        op, expected = SITES[name]
        key = (code, name)
        if key not in self.known or self.known[key][0] is not tuner:
            gid = site(code, name)
            if gid is not None:
                try:
                    src = getattr(getattr(tuner, "fn", None), "src", None)
                    got = digest(src) if src else embedded(code.co_filename).get(name)
                    if got != expected:
                        gid = None
                except (OSError, SyntaxError, TypeError, ValueError):
                    gid = None
            self.known[key] = (tuner, gid)
        _, gid = self.known[key]
        ts = operands(op, args) if gid is not None else None
        if ts is None or stream != torch.cuda.current_stream().cuda_stream:
            self.skips[(op, "site" if gid is None else "layout")] += 1
            return False
        # Bind every launch before touching the first output. Never rerun a
        # partially issued operation on a different path after an error.
        launches = [self.bind[op](ts, a, b, stream) for a, b in cuts(op, len(ts[0]))]
        for launch in launches:
            launch()
            if self.ptr:
                self.gate(self.ptr, gid)
        self.calls[op] += 1
        return True

    def uninstall(self):
        cls, original = self.original
        if getattr(cls.run, "_poe_fused", None) is not self:
            raise RuntimeError("unexpected fused hook")
        cls.run = original
        self.original = None

    def report(self):
        return dict(calls=dict(self.calls), fallback={f"{op}/{why}": n for (op, why), n in self.skips.items()},
                    cubins=BINARIES, matched_sites=sum(gid is not None for _, gid in self.known.values()))
