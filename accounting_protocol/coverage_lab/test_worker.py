"""CPU simulations of synchronous runner order, replacement gates and fallback paths."""
from collections import Counter
import gc
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import combined
import cut
import engine
import gemm_stop
import ingress
import prefill_fused as ff
import prefill_stop
import state
import verify
import vocabulary as vocab

# Load the actual connector with just its vLLM base class stubbed.
with patch.dict(sys.modules, {"vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector":
                              NS(DecodeBenchConnector=object)}):
    import online
    import transfer


class GPUModelRunner:
    __module__ = "vllm.v1.worker.gpu_model_runner"
    use_async_scheduling = False
    speculative_config = None
    cache_config = NS(mamba_cache_mode="none")
    input_ids = NS(np=np.arange(128, dtype=np.int32))
    input_batch = object()
    execute_model_state = NS(hidden_states=torch.zeros((128, 1)))

    def __init__(self, trace):
        self.trace = trace

    def _prepare_inputs(self, so):
        self.trace.append("inputs")

    def _model_forward(self):
        self.trace.append("model")

    def execute_model(self, so):
        self._prepare_inputs(so)
        self.trace.append("prepared")
        conn = NS(_connector_metadata=so.kv_connector_metadata, kv=None)
        if so.has_sync_kv_loads:
            transfer.HostKVConnector.start_load_kv(conn, None)
        self._model_forward()
        if not so.has_sync_kv_loads:
            transfer.HostKVConnector.start_load_kv(conn, None)
        self.trace.append("logits")


class Worker(unittest.TestCase):
    def exercise(self, unit, kind, fail=False):
        pull = kind == "pull"
        clean = unit == "decode" and kind == "clean"
        meta = NS(reqs_to_fill={"a": (((1, 2),), 32)} if pull else {}, sources={"a": 3} if pull else {})
        so = NS(has_sync_kv_loads=pull, new_block_ids_to_zero=None, kv_cache_block_copies=None,
                scheduled_encoder_inputs={}, scheduled_spec_decode_tokens={}, kv_connector_metadata=meta,
                total_num_scheduled_tokens=8, num_scheduled_tokens=dict.fromkeys(range(8), 1))
        n = 40 if pull else 8
        step = state.Step(1, np.empty(0, np.int32), np.empty((0, 4), np.int32),
                          np.asarray([[0, 0, 32]] if pull else [], np.int32).reshape(-1, 3),
                          np.asarray([100] if kind in ("pull", "reset") else [], np.int32),
                          np.zeros((n, 4), np.int32))
        step.rows[:, 3] = np.arange(16, 16+n)
        trace = []
        runner = GPUModelRunner(trace)
        plan = combined.COVERAGE[unit]
        image = NS(public=dict(replay={"unit": unit}, engine={"decode_attention_cut": plan}),
                   kp={"keys": {k: verify.derive(bytes(32), k) for k in verify.KEY_NAMES}},
                   genesis=bytes(32), ingress_chunk=32, kv=None, layout=bytes(32), meta_reset_ns=lambda: 0,
                   seeds=NS(gated_reset=lambda rs, *a: trace.append(("reset", len(rs)))))
        rsp = Mock()
        rsp.announce.side_effect = lambda *a, decode_entry=False: trace.append(("announce", decode_entry))
        rsp.close_entry.side_effect = lambda t: trace.append("close") or True
        rsp.commit.side_effect = lambda t, root: trace.append("sent")
        rsp.stages.return_value = np.zeros((0, 12), np.int64)

        def publish(s, hidden, prev, responder, ctl):
            self.assertFalse(gc.isenabled())
            if fail:
                raise RuntimeError("interrupted publication")
            self.assertEqual(len(hidden), n-s.ni)
            self.assertIs(s, step)
            self.assertIs(responder, rsp)
            self.assertEqual(ctl, 16)
            trace.append("publish")
            s.records = memoryview(np.zeros((len(s.rows), 32), np.uint8)).cast("B")
            return bytes(32), s.commit(image.kp, prev, bytes(32))

        image.publication = NS(warm=lambda p: None, prepare=lambda s: trace.append("headers"), commit=publish)
        x = ingress.Pull.__new__(ingress.Pull)
        x.inputs, x.lengths, x.kv = {3: (256, 32)}, {3: 32}, NS(shape=(64, 128))
        x.warm = lambda: None
        x.receive = lambda *args: trace.append("copy")
        ev = Mock()
        ev.elapsed_time.return_value = 0.
        with (tempfile.TemporaryDirectory() as d, patch.object(online, "Link"),
              patch.object(online, "runner_of", return_value=runner),
              patch.object(online.Responder, "for_image", return_value=rsp), patch.object(online.b3k, "ext"),
              patch.object(ingress, "Pull", return_value=x), patch.object(transfer, "transfers", []),
              patch.object(transfer, "step", None), patch.object(torch.cuda, "reset_peak_memory_stats"),
              patch.object(torch.cuda, "Event", return_value=ev), patch.object(torch.cuda, "mem_get_info", return_value=(32, 64)),
              patch.object(torch.cuda, "current_stream", return_value=object())):
            o = online.Online(None, image, NS(cut=NS(plan=plan), _ptr=16), [NS(source=3)], Path(d))
            o.placement = Mock()
            o.placement.end.return_value = {"write": []}
            o.schedule.make = Mock(return_value=step)
            enabled = gc.isenabled()
            if fail:
                with self.assertRaisesRegex(RuntimeError, "interrupted publication"), o.installed():
                    runner.execute_model(so)
                self.assertEqual(gc.isenabled(), enabled)
                rsp.abort.assert_called_once()
                return
            with o.installed():
                runner.execute_model(so)
            self.assertEqual(gc.isenabled(), enabled)
            self.assertIsNone(transfer.step)
            self.assertEqual(transfer.transfers, [(3, 32)] if pull else [])
            saved = state.Step.decode(1, (Path(d)/"steps.bin").read_bytes())
            self.assertEqual(saved.commit(image.kp, image.genesis, bytes(32)), o.prev)
            self.assertEqual((o.dispatch.models, o.dispatch.imports), (int(not clean and not pull), int(pull)))
            if o.entry:
                self.assertEqual(o.entry.steps, int(clean))
        expected = ["inputs", "headers"]
        if not clean:
            expected.append("prepared")
        expected.extend([("announce", clean), ("reset", len(step.rs))])
        if clean:
            expected.extend(["prepared", "close"])
        if pull:
            expected.append("copy")
        self.assertEqual(trace, expected + ["model", "logits", "publish", "sent"])
        self.assertNotIn("_model_forward", vars(runner))
        rsp.abort.assert_not_called()

    def test_orders(self):
        for unit in combined.COVERAGE:
            for kind in ("clean", "reset", "pull"):
                with self.subTest(unit=unit, kind=kind):
                    self.exercise(unit, kind)
        self.exercise("decode", "pull", fail=True)

    def test_bad_connector_metadata(self):
        for bad in ("length", "changed", "offset", "source", "duplicated"):
            parts = [(0, np.arange(16, 32)), (1, np.arange(32, 48))]
            p = ingress.Pull.__new__(ingress.Pull)
            p.inputs, p.lengths, p.kv = {0: (16, 16), 1: (32, 16)}, {0: 16, 1: 16}, NS(shape=(64, 128))
            plan = dict(pull=p, parts=parts, prepared=p.prepare(parts), dispatch=Mock())
            m = NS(sources={"a": 0, "b": 1}, reqs_to_fill={"a": (([1],), 16), "b": (([2],), 16)})
            if bad == "length":
                m.reqs_to_fill["b"] = (([2],), 32)
            if bad == "changed":
                parts[1][1][-1] += 1
            if bad == "offset":
                plan["prepared"][0][3] += 1
            if bad == "source":
                m.sources["b"] = 0
            if bad == "duplicated":
                m.reqs_to_fill["b"] = (([1],), 16)
            with patch.object(transfer, "step", plan), self.assertRaises(ValueError):
                transfer.HostKVConnector.start_load_kv(NS(_connector_metadata=m), None)
            plan["dispatch"].load.assert_not_called()

    def test_install_and_rollback(self):
        fa = NS(FlashAttentionMetadataBuilder=type("Metadata", (), {"build": lambda: None}),
                FlashAttentionImpl=type("Attention", (), {"forward": lambda: None}),
                FlashAttentionBackend=NS(forward_includes_kv_cache_update=False))
        modules = {"vllm": NS(envs=NS(VLLM_CACHE_ROOT="cache")),
                   "vllm.v1.attention.backends": NS(flash_attn=fa),
                   "vllm.model_executor.kernels.linear.scaled_mm.cutlass": NS(CutlassFP8ScaledMMLinearKernel=object)}
        before = os.getenv("VLLM_CACHE_ROOT")
        orig = fa.FlashAttentionImpl.forward
        for role, p in combined.COVERAGE.items():
            for control in ((None, None), (Mock(), 16)):
                with (patch.dict(sys.modules, modules), patch.object(prefill_stop, "PrefillStop") as pf,
                      patch.object(gemm_stop, "patch"), patch.object(gemm_stop, "Projections") as projections,
                      patch.object(ff, "Fused") as fused, patch.object(vocab, "Vocabulary") as vocab_hook):
                    ctrl = projections.return_value
                    c = cut.Cut(p).install(*control)
                    try:
                        projections.assert_called_once_with(*control, repeat=role == "prefill")
                        pf.assert_called_once_with(*control, repeat=True)
                        fused.assert_called_once_with(ctrl.gate, ctrl.ptr)
                        vocab_hook.assert_called_once_with(ctrl.gate, ctrl.ptr)
                        self.assertTrue(os.environ["VLLM_CACHE_ROOT"].endswith("/coverage_v3"))
                    finally:
                        c.uninstall()
                    self.assertIs(fa.FlashAttentionImpl.forward, orig)
                    self.assertEqual(os.getenv("VLLM_CACHE_ROOT"), before)
                    vocab_hook.return_value.install.side_effect = RuntimeError("installation failed")
                    with self.assertRaisesRegex(RuntimeError, "installation failed"):
                        cut.Cut(p).install(*control)
                    self.assertIs(fa.FlashAttentionImpl.forward, orig)
                    self.assertEqual(os.getenv("VLLM_CACHE_ROOT"), before)
                    self.assertEqual(fused.return_value.uninstall.call_count, 2)


class Tensor(torch.Tensor):
    """Metadata only. Use synthetic, disjoint locations for the pointer guards."""
    @staticmethod
    def make(i, shape, dtype):
        t = torch.empty(shape, dtype=dtype, device="meta").as_subclass(Tensor)
        t.address = (i+1) << 34
        return t

    is_cuda = True

    def data_ptr(self):
        return self.address


def operands(op, n):
    layout, dims = ff.shapes(op, n)
    return tuple(Tensor.make(i, *spec) for i, spec in enumerate(layout)) + dims


class Kernels(unittest.TestCase):
    def test_layout_and_cuts(self):
        for op in ff.BINARIES:
            for n in (257, 513, 4001, 8192):
                args = operands(op, n)
                self.assertIsNotNone(ff.operands(op, args))
                self.assertIsNone(ff.operands(op, args[:-1]+(0,)))
                args[1].address = args[0].address
                self.assertIsNone(ff.operands(op, args))
                args[1].address += 1
                self.assertIsNone(ff.operands(op, args))
                spans = ff.cuts(op, n)
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], n)
                for i, (a, b) in enumerate(spans):
                    self.assertLess(a, b)
                    self.assertEqual(a, spans[i-1][1] if i else 0)
                    self.assertEqual(a % (16 if op == "qk" else 132), 0)
            for n in (0, 1, 256, 8193):
                self.assertIsNone(ff.operands(op, operands(op, n)))

    def test_fused_issues(self):
        for name, (op, sha) in ff.SITES.items():
            trace = []
            gid = {"pack": 1800, "norm": 1801, "activation": 1802, "residual": 1803, "qk": 1804}[op]
            code, tuner = object(), NS()
            a = operands(op, 8192)
            f = ff.Fused(lambda ptr, k: trace.append(k), 16)
            f.bind[op] = lambda ts, lo, hi, stream: lambda: trace.append((lo, hi))
            with (patch.object(ff, "site", return_value=gid), patch.object(ff, "digest", return_value=sha),
                  patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=1))):
                tuner.fn = NS(src="known")
                self.assertTrue(f.issue(tuner, name, code, a, 1))
                self.assertFalse(f.issue(tuner, name, code, a, 2))
                self.assertFalse(f.issue(tuner, name, code, a[:-1]+(-1,), 1))
                with patch.object(ff, "digest", return_value="other"):
                    self.assertFalse(f.issue(NS(fn=NS(src="changed")), name, code, a, 1))
            self.assertEqual(trace, [i for span in ff.cuts(op, 8192) for i in (span, gid)])
            self.assertEqual(f.calls, {op: 1})

    def test_vocab_dispatch(self):
        class Linear:
            pass

        class Processor:
            def _apply_head(self, lm_head, hidden_states, embedding_bias):
                return "stock"

        original = Processor._apply_head
        proc = Processor()
        w = Tensor.make(0, (vocab.WIDTH, vocab.HIDDEN), torch.bfloat16)
        x = Tensor.make(1, (8, vocab.HIDDEN), torch.bfloat16)
        head = NS(weight=w, tp_size=1, quant_method=Linear())
        v = vocab.Vocabulary(Mock(), 1 << 42)
        self.assertTrue(v.tma)
        self.assertFalse(vocab.Vocabulary(Mock(), 256).tma)
        v.run = Mock(return_value="tma")
        v.hook(Processor, (Linear,))
        try:
            self.assertEqual(proc._apply_head(head, x, None), "tma")
            self.assertEqual(proc._apply_head(head, x, x), "stock")
            head.tp_size = 2
            self.assertEqual(proc._apply_head(head, x, None), "stock")
            head.tp_size, head.quant_method = 1, object()
            self.assertEqual(proc._apply_head(head, x, None), "stock")
            v.run.assert_called_once_with(x, w)
        finally:
            v.uninstall()
        self.assertIs(Processor._apply_head, original)

    def test_fa3_binding(self):
        ctrl = prefill_stop.PrefillStop.__new__(prefill_stop.PrefillStop)
        trace = []
        ctrl._repeat, ctrl._ptr, ctrl._unsupported = True, 128, lambda *args: None
        ctrl._work = torch.zeros((2, 132), dtype=torch.int32)
        ctrl._status = torch.zeros_like(ctrl._work)
        ctrl._counts, ctrl._fallback = Counter(), Counter()
        ctrl._lse = torch.empty(1)
        ctrl._gate = lambda p, g: trace.append(g)
        md = NS(_prefill_parts=[(0, 256, 1000, 160, 192), (256*8192, 7, 1007, 160, 240)],
                _prefill_tiles=np.array([128, 8], np.int32))

        def launch(args, stream, q, k, pages, stage, interval, force):
            idx = (args[11]-ctrl._work.data_ptr())//(4*132)
            self.assertEqual(args[11] % 16, 0)
            self.assertEqual((q, k), md._prefill_parts[idx][1:3])
            self.assertEqual((stream, stage, interval, force), (1, 1, 1, 0))
            ctrl._work[idx, 128] = int(md._prefill_tiles[idx])
            ctrl._work[idx, 0] = -1 if idx and len(trace) < 3 else 1

        ctrl._ext = NS(launch=launch)
        x = torch.empty(32)
        layer = NS(layer_name="model.layers.2.self_attn.attn", _q_scale=x, _k_scale=x, _v_scale=x)
        with (patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=1, synchronize=lambda: None)),
              patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)):
            self.assertIs(ctrl.forward(None, layer, x, x, x, x, md, x), x)
        self.assertEqual(trace, [3001, 3002, 3002, 3002])
        self.assertEqual(ctrl._counts["additional_passes"], 2)

        # A captured forward cannot inspect host status. It retains the
        # existing uninterrupted second pass with one shared work area.
        trace.clear()
        ctrl._ext = NS(launch=lambda *a: trace.append((a[2], a[5], a[0][11]-ctrl._work.data_ptr())))
        with (patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=1)),
              patch.object(torch.cuda, "is_current_stream_capturing", return_value=True)):
            self.assertIs(ctrl.forward(None, layer, x, x, x, x, md, x), x)
        self.assertEqual(trace, [(256, 1, 0), 3001, (256, 2, 0), (7, 1, 0), 3002, (7, 2, 0)])
        self.assertEqual(ctrl._fallback["captured_single_resume"], 1)

    def test_vocabulary_mask(self):
        # One synthetic value per output tile. Exercise Vocabulary.run itself
        # across repeated stops and the transition to a fresh projection.
        gates = []
        v = vocab.Vocabulary(lambda p, g: gates.append((p, g)), 1 << 42)
        tiles = vocab.WIDTH//vocab.TILE
        v.state = torch.full((256+tiles,), 99, dtype=torch.int32)
        v.count = torch.empty(1, dtype=torch.int32)
        x = torch.empty((2, vocab.HIDDEN), dtype=torch.bfloat16)
        pending = []
        sequence = iter(([0, 3, tiles-1], [0, 3, tiles-1], [3], [], []))

        def submit(a, w, out, ptr, state, more, **kw):
            self.assertEqual(ptr, v.ptr)
            self.assertEqual(kw, dict(num_warps=4, num_stages=5))
            self.assertFalse(state[:256].any())
            mask = state[256:]
            self.assertEqual(mask.nonzero().flatten().tolist(), pending)
            self.assertEqual(more, bool(pending))
            if not more:
                out.fill_(-1)
            old = pending[:] if more else list(range(tiles))
            pending[:] = next(sequence)
            mask.zero_()
            mask[pending] = 1
            state[0], state[255] = len(pending), int(bool(pending))
            finished = sorted(set(old)-set(pending))
            y = out.view(2, tiles, -1)
            self.assertTrue((y[:, finished] == -1).all())
            y[:, finished] = 1

        v.project = {(tiles,): submit}
        with (patch.object(torch.cuda, "current_stream", return_value=NS(synchronize=lambda: None)),
              patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
              patch.object(vocab, "program", side_effect=lambda *a: a)):
            for _ in range(2):
                self.assertTrue((v.run(x, None) == 1).all())
        self.assertEqual(gates, [(v.ptr, combined.VOCAB_GATE)]*5)
        self.assertEqual(v.calls, {"tma": 2, "additional_passes": 3})
