"""Combined GEMM hook tests. From accounting_protocol:

    PYTHONPATH=live:src python live/gemm_stop_test.py
    live/job.sh GPU compute-sanitizer --tool memcheck --error-exitcode 77 python live/gemm_stop_test.py --gpu --out ROW

The GPU test exercises one QKV projection at reduced M, including a forced
in-tile cut captured in a graph. No server, listener or real model is needed.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import engine
import gemm_gates as gates
import gemm_stop as stop


class Kernel:
    """CPU stand-in for the installed CUTLASS class. Only stock fallback calls its apply."""
    def process_weights_after_loading(self, layer):
        self.logical_output_size = layer.weight.shape[1]

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        return torch.full(output_shape, 3, dtype=out_dtype)


def project(kernel, a, b, sa, sb, bias=None):
    return kernel.apply_scaled_mm(A=a, B=b, out_dtype=torch.bfloat16, As=sa, Bs=sb, bias=bias,
                                  output_shape=[a.shape[0], kernel.logical_output_size])


class Hooks(unittest.TestCase):
    def setUp(self):
        self.ops = []
        self.original = Kernel.apply_scaled_mm
        self.cache = os.environ.get("VLLM_CACHE_ROOT")
        self.addCleanup(self.restore)
        shapes = patch.dict(stop.SHAPES, {p: (16, 32) for p in stop.SHAPES})
        shapes.start()
        self.addCleanup(shapes.stop)

    def restore(self):
        gates.uninstall()
        self.assertIs(Kernel.apply_scaled_mm, self.original)
        self.assertEqual(os.environ.get("VLLM_CACHE_ROOT"), self.cache)

    def install(self, offline=False):
        def gate(ptr, gid):
            self.ops.append(("gate", ptr, gid))

        def step(out, *args):
            self.ops.append(("step", *args))
            out.fill_(1)

        def resume(out, *args):
            self.ops.append(("resume", *args))
            out.add_(1)

        def stock(out, *args):
            self.ops.append(("stock", *args))
            out.fill_(4)

        # No import of vLLM, CUDA context, native build or pinned memory on CPU.
        modules = {"vllm": SimpleNamespace(envs=SimpleNamespace(VLLM_CACHE_ROOT="cache")),
                   "vllm.model_executor.kernels.linear.scaled_mm.cutlass":
                       SimpleNamespace(CutlassFP8ScaledMMLinearKernel=Kernel),
                   "b3k": SimpleNamespace(ext=lambda: SimpleNamespace(gate=gate))}
        zeros = torch.zeros
        with (patch.dict(sys.modules, modules),
              patch.object(stop, "_extensions", return_value=(step, resume, {})),
              patch.object(torch.ops._C, "cutlass_scaled_mm", stock, create=True),
              patch.object(torch, "zeros", lambda n, dtype, **kw: zeros(n, dtype=dtype))):
            gates.install(None if offline else gate, None if offline else 123, interrupt=True)
        self.assertEqual(os.environ["VLLM_CACHE_ROOT"], "cache/poe_gemm_stop")

    @staticmethod
    def inputs(name, m):
        kernel = Kernel()
        a = torch.empty(m, 16, dtype=torch.float8_e4m3fn)
        b = torch.empty(32, 16, dtype=a.dtype).t()
        kernel.process_weights_after_loading(SimpleNamespace(prefix="model.layers.0." + name, weight=b))
        return kernel, a, b, torch.ones(m, 1), torch.ones(1)

    def test_schedule(self):
        self.install()
        for name, gid in zip(gates.POSITIONS, (804, 1801, 1802, 1803), strict=True):
            self.ops.clear()
            kernel, *args = self.inputs(name, engine.BATCH + 1)
            self.assertTrue((project(kernel, *args) == 2).all())
            step, gate, resume = self.ops
            self.assertEqual(gate, ("gate", 123, gid))
            self.assertEqual((step[0], *step[5:7], step[-1]), ("step", 1, 123, -1))
            self.assertEqual((resume[0], *resume[5:8]), ("resume", 1, 3, 123))
            self.assertIs(step[-2], resume[-1])
            for i, t in enumerate(args, 1):
                self.assertIs(step[i], t)
                self.assertIs(resume[i], t)
        with self.assertRaises(RuntimeError):
            gates.validate(1)  # the stock path has not run yet
        self.assertTrue((project(*self.inputs("self_attn.qkv_proj", engine.BATCH)) == 4).all())
        self.assertEqual([x[0] for x in self.ops[-2:]], ["stock", "gate"])
        gates.validate(1)
        report = json.loads(json.dumps(gates.report()))
        self.assertEqual(report["stock_reasons"], {"small_or_decode": 1})
        self.assertEqual(report["cooperative_sites"], 4)
        self.assertEqual(report["cooperative_calls"], 4)

    def test_fallback(self):
        self.install()
        kernel, a, b, sa, sb = self.inputs("mlp.down_proj", 512)
        project(kernel, a, b, sa, sb, bias=sb)
        project(kernel, a, b, sa, sb.expand(32))
        project(kernel, a, b.contiguous(), sa, sb)
        kernel.logical_output_size -= 1
        project(kernel, a, b, sa, sb)
        kernel.logical_output_size = 16
        project(kernel, a, b[:, :16], sa, sb)
        self.assertEqual(gates.report()["stock_reasons"],
                         {"padding_bias_or_dtype": 2, "scales": 1, "layout": 1, "weight_shape": 1})
        self.assertEqual(self.ops.count(("gate", 123, 1803)), 5)
        self.ops.clear()
        self.assertTrue((project(*self.inputs("unrelated", 512)) == 3).all())
        self.assertFalse(self.ops)

    def test_compiled_offline(self):
        self.install(offline=True)
        ctl = gates._state["stop"].control
        self.assertFalse(ctl.any())
        # Functionalization must retain the mutating op. Reuse one compiled
        # forward across the threshold, with the schedule chosen at dispatch.
        compiled = torch.compile(project, dynamic=True, backend="aot_eager", fullgraph=True)
        for m, value in ((257, 2), (256, 4), (511, 2)):
            self.assertTrue((compiled(*self.inputs("mlp.gate_up_proj", m)) == value).all())
        self.assertEqual(self.ops.count(("gate", ctl.data_ptr(), 1802)), 3)
        self.assertEqual(gates.report()["cooperative_calls"], 2)
        self.assertEqual(gates.report()["stock_calls"], 1)


@torch.inference_mode()
def gpu_check(path):
    import rowmeta
    from vllm import _custom_ops as ops
    from vllm.model_executor.kernels.linear.scaled_mm.cutlass import CutlassFP8ScaledMMLinearKernel

    gates.install(None, None, interrupt=True)
    runtime = gates._state["stop"]
    root = Path(__file__).resolve().parents[1]
    files = rowmeta.src_files() + [root / f for f in ("fast_start/tile_step.cuh", "pause_lab/igemm.cu",
                                                      "pause_lab/pause_latch.cuh", "live/job.sh")]
    meta = rowmeta.meta(__file__, argv=["--gpu"] + (["--out", "<OUT>"] if path else []), extra_files=files)
    meta.update(board=os.getenv("POE_BOARD_LABEL"), job_id=os.environ["POE_JOB_ID"])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        k, n = stop.SHAPES[804]
        gen = torch.Generator(device="cuda").manual_seed(7)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        sb = torch.full((1,), 1 / 64, device="cuda")
        b = ops.scaled_fp8_quant(w, scale=sb)[0].t()
        # Enter at the real post-load hook, after vLLM transposes its FP8 weights.
        kernel = object.__new__(CutlassFP8ScaledMMLinearKernel)
        kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")
        kernel.process_weights_after_loading(SimpleNamespace(prefix="model.layers.0.self_attn.qkv_proj", weight=b))
        for m in (8, 257):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
            a, sa = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            ref = ops.cutlass_scaled_mm(a, b, sa, sb, torch.bfloat16)
            out = project(kernel, a, b, sa, sb)
            if not torch.equal(ref.view(torch.uint8), out.view(torch.uint8)):
                raise AssertionError(f"uninterrupted mismatch at M={m}")

        step = runtime.step

        def force(*args):
            step(*args[:-1], 1)  # one 128-wide grant, then discard the partial tile

        graph = torch.cuda.CUDAGraph()
        with patch.object(runtime, "step", force), torch.cuda.graph(graph, stream=stream):
            out = project(kernel, a, b, sa, sb)
        out.fill_(float("nan"))
        graph.replay()
        if runtime.progress[256].item() != ~1 or not torch.equal(ref.view(torch.uint8), out.view(torch.uint8)):
            raise AssertionError("forced stop or resumed bytes differ")
        report = gates.report()
        if report["cooperative_calls"] != 2 or report["stock_reasons"] != {"small_or_decode": 1}:
            raise AssertionError(report)
        del graph
    stream.synchronize()
    gates.uninstall()
    row = dict(complete=True, meta=rowmeta.recheck(meta, __file__, files), dispatch=report,
               projection="qkv", k=k, n=n, exact_m=[8, 257], forced_graph_exact=True, forced_k_steps=1)
    if path:
        with path.open("x") as f:
            json.dump(row, f, indent=2)
    print(json.dumps(row))


if __name__ == "__main__":
    if "--gpu" in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--gpu", action="store_true")
        parser.add_argument("--out", type=Path)
        gpu_check(parser.parse_args().out)
    else:
        unittest.main()
