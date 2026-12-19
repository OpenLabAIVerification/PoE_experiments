"""CPU-only inspection of archived Inductor callers and SM90 compilation. Never execute a worker file."""
from argparse import ArgumentParser
import ast
from collections import Counter
import hashlib
import importlib.metadata
from pathlib import Path
import types

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.runtime.jit import create_function_from_signature

import offline
import prefill_fused as fused
import rowmeta
import vocabulary as vocab


def functions(code):
    if code.co_qualname == "Runner.call":
        yield code
    for inner in code.co_consts:
        if isinstance(inner, types.CodeType):
            yield from functions(inner)


def sizes(expr, values):
    """Only integer constants, symbol references and products in dynamic extents."""
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.Name):
        return values[expr.id]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        return sizes(expr.left, values)*sizes(expr.right, values)
    raise ValueError("unrecognized extent")


def calls(tree, code, approved):
    runner, = [f for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) and cls.name == "Runner"
               for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "call"]
    # Recover the symbolic extent for a ragged and a full step. Check that the
    # launch dimensions used by the wrapper match the replacement contract.
    out = []
    for n in (257, 8192):
        values = {"s72": n}
        order = []
        nodes = [o for o in ast.walk(runner) if isinstance(o, (ast.Assign, ast.Call))]
        for o in sorted(nodes, key=lambda a: (a.lineno, a.col_offset)):
            if isinstance(o, ast.Assign):
                for v in o.targets:
                    if isinstance(v, ast.Name) and "_xnumel_" in v.id:
                        values[v.id] = sizes(o.value, values)
                continue
            if (isinstance(o.func, ast.Attribute) and o.func.attr == "run"
                    and getattr(o.func.value, "id", None) in fused.SITES):
                name = o.func.value.id
                op, expected = fused.SITES[name]
                gid = fused.site(code, name)
                assert gid is not None and approved[name] == expected
                layout, dims = fused.shapes(op, n)
                assert len(o.args) == len(layout)+2 and [v.arg for v in o.keywords] == ["stream"]
                assert all(isinstance(a, ast.Name) for a in o.args[:-2])
                assert len({a.id for a in o.args[:-2]}) == len(layout)
                assert tuple(sizes(a, values) for a in o.args[-2:]) == dims
                order.append((gid, op))
            if ast.unparse(o.func) == "torch.ops.poe_live.cooperative_mm.default":
                order.append((sizes(o.args[-1], values), "gemm"))
        assert order and order == sorted(order, key=lambda x: x[0])
        if out:
            assert out == order
        out = order
    return out


def wrappers(cache):
    hashes, layers, totals = [], set(), Counter()
    for path in sorted(cache.glob("*/*.py")):
        data = path.read_bytes()
        if b"poe_live.cooperative_mm" not in data:
            continue
        tree = ast.parse(data)
        code, = functions(compile(tree, str(path), "exec"))
        observed = calls(tree, code, fused.embedded(path))
        layer = observed[0][0]//1000
        assert layer not in layers
        expected = []
        if layer:
            expected += [(800, "pack"), (801, "gemm"), (801, "norm"),
                         (802, "gemm"), (802, "activation"), (803, "gemm")]
        if layer < 64:
            if layer:
                expected += [(803, "residual")]
            expected += [(804, "gemm"), (804, "qk")]
        assert observed == [(layer*1000+offset, op) for offset, op in expected]
        layers.add(layer)
        totals.update(op for _, op in observed)
        hashes.append(hashlib.sha256(data).digest())
    assert layers == set(range(65))
    return dict(segments=len(hashes), source_set_sha256=hashlib.sha256(b"".join(sorted(hashes))).hexdigest(),
                operations=totals, matched=sum(totals.values())-totals["gemm"])


def projection():
    fn = vocab.kernel()
    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    binder = create_function_from_signature(fn.signature, fn.params, backend)
    x = torch.empty((32, vocab.HIDDEN), dtype=torch.bfloat16)
    w = x.new_empty((vocab.TILE, vocab.HIDDEN))
    y = x.new_empty((32, vocab.WIDTH))
    state = torch.zeros(256+vocab.WIDTH//128, dtype=torch.int32)
    programs = {}
    kw = dict(num_warps=4, num_stages=5)
    for n in range(1, 33):
        for more in (False, True):
            # A scalar of pointer width. The compiler does not access the allocation.
            a = vocab.program(x[:n], w, y[:n], 1 << 42, state, more)
            ba, sp, op = binder(*a, **kw)
            _, sg, co, at = fn._pack_args(backend, kw, ba, sp, op)
            assert sg["ctl"] == "i64" and sg["Y"] == "*bf16"
            key = repr((sg, co, at))
            if key not in programs:
                src = ASTSource(fn=fn, signature=sg, constexprs=co, attrs=at)
                binary = triton.compile(src, target=target, options=kw)
                md = binary.metadata
                assert not md.global_scratch_size and not md.profile_scratch_size
                assert md.num_warps == 4 and md.shared <= 227*1024
                programs[key] = dict(more=more, rows=[], shared_bytes=md.shared,
                                     cubin_sha256=hashlib.sha256(binary.asm["cubin"]).hexdigest())
            programs[key]["rows"].append(n)
    return list(programs.values())


def main():
    parser = ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    files = [offline.__file__, rowmeta.__file__, *fused.SOURCES, *vocab.SOURCES]
    m = offline.start(__file__, "<INDUCTOR_CACHE> <OUT>", files)
    m.update(vllm=importlib.metadata.version("vllm"), triton=triton.__version__, target="sm90")
    sites = wrappers(a.cache)
    print(sites, flush=True)
    codes = {op: hashlib.sha256(binary).hexdigest() for op, (binary, _) in fused.kernels()[3].items()}
    assert codes == fused.BINARIES
    vocabularies = projection()
    print("verified row kernels", len(codes), "compiled vocabulary variants", len(vocabularies))
    offline.save(a.out, m, __file__, files, simulation="static analysis and offline compilation",
                 sites=sites, cubins=codes, vocabulary=vocabularies)


if __name__ == "__main__":
    main()
