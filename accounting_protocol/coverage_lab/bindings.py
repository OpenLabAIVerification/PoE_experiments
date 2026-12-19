"""CPU simulation of the actual fused dispatch using metadata from the worker archive.

No imported worker modules and no driver calls. Only the local, measured
binding code handles pointers, all of which are synthetic device addresses.
"""
from argparse import ArgumentParser
import ast
from collections import Counter
import ctypes as ct
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import offline
import prefill_fused as ff
import rowmeta
import sites

DTYPES = {"*bf16": torch.bfloat16, "*fp8e4nv": torch.float8_e4m3fn,
          "*fp32": torch.float32, "*i64": torch.int64}
STREAM = 17


class Tensor(torch.Tensor):
    is_cuda = True

    def data_ptr(self):
        return self.address


def field(node, key):
    value, = [v for k, v in zip(node.keys, node.values, strict=True)
              if isinstance(k, ast.Constant) and k.value == key]
    return ast.literal_eval(value)


def metadata(tree):
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "triton"):
            continue
        name, src = [ast.literal_eval(a) for a in node.args[:2]]
        if name not in ff.SITES:
            continue
        meta = {k.arg: k.value for k in ast.walk(ast.parse(src)) if isinstance(k, ast.keyword)}
        assert field(meta["inductor_meta"], "kernel_name") == name
        values = list(field(meta["triton_meta"], "signature").values())
        assert values[-4:] == ["i32", "i32", "constexpr", "constexpr"]
        yield name, (src, [DTYPES[v] for v in values[:-4]])


def inputs(tree, meta, n):
    """Derive shapes, strides, allocation identities and dtypes from the original wrapper."""
    runner, = [f for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) and cls.name == "Runner"
               for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "call"]
    scalars, arrays = {"s72": n}, {}

    def shape(expr):
        return tuple(sites.sizes(v, scalars) for v in expr.elts)

    nodes = (o for o in ast.walk(runner) if isinstance(o, (ast.Assign, ast.Call)))
    for node in sorted(nodes, key=lambda a: (a.lineno, a.col_offset)):
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
            v = node.value
            if name and "_xnumel_" in name:
                scalars[name] = sites.sizes(v, scalars)
            if name and isinstance(v, ast.Name) and v.id in arrays:
                arrays[name] = arrays[v.id]
            if isinstance(v, ast.Call) and getattr(v.func, "id", "") == "empty_strided_cuda":
                size, stride, dtype = v.args
                arrays[name] = (name, shape(size), shape(stride), ast.unparse(dtype))
            continue
        if getattr(node.func, "id", "") == "assert_size_stride":
            a, size, stride = node.args[:3]
            arrays[a.id] = (a.id, shape(size), shape(stride), None)
        if getattr(node.func, "attr", "") != "run":
            continue
        key = node.func.value.id
        if key not in meta:
            yield key, None
            continue
        _, types = meta[key]
        tensors = []
        for arg, dtype in zip(node.args[:-2], types, strict=True):
            obj, size, stride, declared = arrays[arg.id]
            assert declared in (None, str(dtype))
            t = torch.empty_strided(size, stride, device="meta", dtype=dtype).as_subclass(Tensor)
            t.address = (1 + list(arrays).index(obj)) << 34
            tensors.append(t)
        yield key, (*tensors, *(sites.sizes(z, scalars) for z in node.args[-2:]))


class Probe:
    def __init__(self):
        qk, pack, act, code = ff.kernels()
        self.fused = ff.Fused(self.gate, 16)
        self.total = Counter()
        for op, (_, info) in code.items():
            cls = {"qk": qk.Kernel, "activation": act.Specialized}.get(op, pack.Kernel)
            # Skip all CUDA constructors. Keep the actual argument packer
            # and record the parameters in place of cuLaunchKernel.
            self.fused.bind[op] = partial(cls.bind, NS(fun=op, info=info, launch=self.launch))

    def launch(self, fun, x, y, z, threads, by, bz, shared, stream, ptrs, extra):
        assert self.pending is None and (fun, stream) == (self.op, STREAM)
        assert (y, z, by, bz, extra) == (1, 1, 1, 1, None)
        assert threads == {"activation": 1024, "qk": 64, "pack": 512}.get(fun, 256)
        lo, hi = next(self.cuts)
        assert x == (hi-lo)*(9 if fun == "qk" else 1)
        # Expected pointer positions come from the stock call's arguments.
        # Constant weights and the rotary table never advance with the cut.
        indices = {"pack": [0, None, None, None, None, None, 1, 2],
                   "norm": [0, 1, None, 2, None, None, 3, 4],
                   "qk": [0, 1, 2, 3, 4, 5, 6, 7, 2, 6]}.get(fun, range(len(self.args)))
        assert len(ptrs) == len(indices)+2+(fun == "qk")
        for i, index in enumerate(indices):
            got = ct.c_uint64.from_address(ptrs[i]).value
            if index is None:
                assert got == 0
                continue
            t = self.args[index]
            moves = {"qk": (0, 2, 6, 7, 8), "residual": (0, 1, 2, 4, 5, 6, 7),
                     "norm": (0, 1, 6, 7), "pack": (0, 6, 7), "activation": (0, 1, 2)}[fun]
            delta = lo*t.nbytes//len(t) if i in moves else 0
            assert got == t.data_ptr()+delta and got%16 == 0
        if fun == "qk":
            assert ct.c_uint32.from_address(ptrs[-3]).value == hi-lo
        assert all(ct.c_uint64.from_address(p).value == 0 for p in ptrs[-2:])
        self.pending = self.gid
        self.total["launches"] += 1
        return 0

    def gate(self, ptr, gid):
        assert ptr == 16 and gid == self.pending
        self.pending = None
        self.total["gates"] += 1

    def check(self, code, name, args, tuner):
        self.op, self.gid = ff.SITES[name][0], ff.site(code, name)
        self.cuts = iter(ff.cuts(self.op, len(args[0])))
        self.pending, self.args = None, args[:-2]
        assert self.fused.issue(tuner, name, code, args, STREAM)
        assert self.pending is None and next(self.cuts, None) is None
        self.total["calls"] += 1


def simulate(cache):
    archive = sites.wrappers(cache)
    probe, stock = Probe(), Counter()
    for path in sorted(cache.glob("*/*.py")):
        data = path.read_bytes()
        if b"poe_live.cooperative_mm" not in data:
            continue
        tree = ast.parse(data)
        code, = sites.functions(compile(tree, str(path), "exec"))
        meta = dict(metadata(tree))
        tuners = {k: NS(fn=NS(src=src)) for k, (src, _) in meta.items()}
        for n in (257, 4831, 8192):
            for name, args in inputs(tree, meta, n):
                if args is None:
                    stock[name] += 1
                    continue
                # Both the live JIT source and the archived-file fallback.
                for tuner in (tuners[name], NS()):
                    probe.check(code, name, args, tuner)
    assert not probe.fused.skips
    return dict(archive=archive, lengths=[257, 4831, 8192], source_modes=["jit", "file"],
                totals=probe.total, matched=probe.fused.calls, stock=stock)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    files = [offline.__file__, rowmeta.__file__, sites.__file__, *ff.SOURCES]
    meta = offline.start(__file__, "<INDUCTOR_CACHE> <OUT>", files)
    with patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=STREAM)):
        row = simulate(args.cache)
    print(row["totals"], row["matched"], row["stock"])
    offline.save(args.out, meta, __file__, files, simulation="synthetic addresses, no device execution", **row)
