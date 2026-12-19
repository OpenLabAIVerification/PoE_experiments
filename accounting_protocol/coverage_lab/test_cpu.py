"""CPU tests for the opt-in v3 schedule. No model or driver required."""
import contextlib
import gc
from io import BytesIO, StringIO
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import combined as cfg
import cut
import dispatch
import engine as e
import fa3_replay as fa
import ingress
import publication
from schedule_test import parse
import seedfill
import state
import test_protocol
import verify
import vocabulary as vocab

N = e.BLOCKS*e.BS


class Schedule(unittest.TestCase):
    def test_select(self):
        for role, p in cfg.COVERAGE.items():
            a = parse(role, "--combined", "--coverage")
            self.assertEqual(a.plan, p)
            self.assertIsNot(a.plan, p)
            self.assertEqual(a.ingress_chunk, cfg.PULL_ROWS)
            self.assertEqual(p["record_chunk"], publication.CHUNK)
            self.assertTrue(all(x.is_file() for x in cfg.sources(p)))
            self.assertEqual(parse(role, "--combined").plan, cfg.PLAN)
            for args in (("--coverage",), ("--combined", "--coverage", "--ingress-chunk", "256"),
                         ("--combined", "--coverage", "--repeat-gemm"), ("--combined", "--coverage", "--decode-entry")):
                with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse(role, *args)
            with self.assertRaises(ValueError):
                cfg.validate(p, "decode" if role == "prefill" else "prefill")
            for bad in (dict(p, version=3.), dict(p, ingress_chunk=32.), dict(p, vocabulary_gate=805),
                        dict(p, record_chunk=0), dict(p, late_dispatch=1), dict(p, gemm="absent")):
                with self.assertRaises(ValueError):
                    cut.check_plan(bad)
            for width in (256, 32., True, None):
                with self.assertRaises(ValueError):
                    cfg.check_ingress(p, width)

    def test_every_prefix(self):
        width = cfg.PULL_ROWS
        old = cut.legal_gates(cfg.PLAN, e.LAYERS, e.BATCH)
        new = cut.legal_gates(cfg.COVERAGE["decode"], e.LAYERS, e.BATCH)
        self.assertEqual(new-old, set(cfg.PULL_IDS) | {cfg.VOCAB_GATE})
        self.assertLessEqual(max(cfg.RESET_IDS), min(cfg.PULL_IDS)-1)
        for k, gid in enumerate(cfg.RESET_IDS, 1):
            self.assertEqual(cfg.before_layer(gid, N, N, width), (64*k, 0))
            self.assertEqual((cfg.label(gid), cfg.layers_written(gid)), ("reset", 0))
        for k in range(1, N//width+1):
            gid = cfg.pull_gate(k)
            self.assertEqual(cfg.before_layer(gid, 1, N, width), (1, width*k))
            self.assertEqual((cfg.label(gid), cfg.layers_written(gid)), ("incoming KV", 0))
        for k in (0, N//width+1):
            with self.assertRaises(ValueError):
                cfg.pull_gate(k)
        for gid in (0, 805, 999, 1000, 1805, 64804, cfg.RESET_BASE, cfg.PULL_BASE, cfg.PULL_BASE+803,
                    cfg.PULL_IDS.stop):
            with self.assertRaises(ValueError):
                cfg.before_layer(gid, N, N, width)
        for gid in (cfg.VOCAB_GATE, cfg.pull_gate(804)):
            with self.assertRaises(ValueError):
                cfg.before_layer(gid, N, N, e.INGRESS_CHUNK)
        self.assertEqual(cfg.before_layer(cfg.pull_gate(804), 65, 803*width+16, width), (65, 803*width+16))
        self.assertEqual(cfg.before_layer(804, 65, N, width), (65, N))
        self.assertEqual(cfg.before_layer(-1, 65, N, width), (65, N))
        self.assertEqual(cfg.layers_written(cfg.VOCAB_GATE), e.LAYERS)

    def test_transcript(self):
        f = test_protocol.EvidenceTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        p = cfg.COVERAGE["prefill"]
        for gid, done in ((cfg.RESET_BASE+1, 0), (1, 16), (804, 16), (1001, 16), (cfg.VOCAB_GATE, 16), (-1, 16)):
            f.build(gate=gid, inject=True)
            window = f.audit(cfg.PULL_ROWS, p)
            self.assertEqual((window.resets_done, window.incoming_done), (4, done))
        for gid, plan, chunk in ((2, p, 32), (cfg.pull_gate(804), p, 32), (cfg.RESET_BASE+2, p, 32),
                                 (cfg.VOCAB_GATE, cfg.PLAN, 256), (1, p, 256), (1, cfg.PLAN, 32)):
            f.build(gate=gid, inject=True)
            with self.assertRaises(verify.Reject):
                f.audit(chunk, plan)

    def test_publication_helpers(self):
        rng = np.random.default_rng(815)
        for rs in (np.arange(10000), np.arange(1024, 2048), np.array([3]), np.array([], np.int32),
                   np.unique(rng.integers(16, 30000, size=8192))):
            rs = rs.astype(np.int32)
            units = publication.reset_units(rs)
            np.testing.assert_array_equal(units, seedfill.units(rs))
            self.assertEqual(units.dtype, np.int32)
        # A step consumes the pinned buffer before its reuse on the next step.
        key = dict(keys={k: verify.derive(bytes(32), k) for k in verify.KEY_NAMES})
        for n in (1, 32, 33, 528, 529):
            backing = rng.integers(0, 256, size=(n+1, 32), dtype=np.uint8)
            s = state.Step(1, np.zeros(0), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0),
                           np.arange(4*n, dtype=np.int32).reshape(n, 4), memoryview(backing[:n]).cast("B"))
            expected = s.commit(key, bytes(32), bytes(32))
            f = BytesIO()
            self.assertEqual(s.write(f), len(f.getvalue()))
            backing.fill(0)
            reloaded = state.Step.decode(1, f.getvalue())
            self.assertEqual(reloaded.commit(key, bytes(32), bytes(32)), expected)


class Dispatch(unittest.TestCase):
    def test_detect_dispatch_bypass(self):
        warm = dict(fused=dict(calls=dict(qk=3)), vocabulary=dict(calls=dict(tma=7)),
                    prefill=dict(counts=dict(layer_calls=83), fallback=dict(batch_shape=2)))
        final = dict(fused=dict(calls=dict(qk=67, pack=64, norm=64, activation=64, residual=63)),
                     vocabulary=dict(calls=dict(tma=10)),
                     prefill=dict(counts=dict(layer_calls=147), fallback=dict(batch_shape=2)))
        stats = dict(announced_at_model=1, announced_at_import=1, entry_steps=1)
        lengths = [8192, 1, 24]
        self.assertEqual(dispatch.observations(lengths, stats, warm, final)["mismatches"], [])
        final["fused"]["calls"]["pack"] = 10
        final["vocabulary"]["calls"].update(tma=9, stock=1)
        final["prefill"]["fallback"].update(captured_single_resume=64)
        got = dispatch.observations(lengths, stats, warm, final)
        self.assertEqual(got["mismatches"], ["head", "pack"])
        self.assertEqual(got["attention_fallback"], dict(captured_single_resume=64))

    def test_collection_only_between_steps(self):
        d = dispatch.Dispatch()
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        self.addCleanup(gc.set_threshold, *gc.get_threshold())
        gc.set_threshold(40, 100000, 100000)
        gc.enable()
        traces = []

        def watch(phase, _):
            if phase == "start":
                traces.append(d.restore_gc)

        gc.callbacks.append(watch)
        self.addCleanup(gc.callbacks.remove, watch)
        for _ in range(3):
            d.entering()
            self.assertFalse(gc.isenabled())
            held = [[] for _ in range(256)]
            d.published()
            self.assertTrue(gc.isenabled())
            held.extend([] for _ in range(128))
        self.assertTrue(traces)
        self.assertFalse(any(traces))
        gc.disable()
        d.entering()
        d.published()
        self.assertFalse(gc.isenabled())
        self.assertEqual(d.deferred, 3)

    def test_preflight(self):
        ok = dict(total_num_scheduled_tokens=8, new_block_ids_to_zero=[], kv_cache_block_copies=[],
                  scheduled_encoder_inputs={}, scheduled_spec_decode_tokens={})
        dispatch.preflight(NS(**ok))
        for k in ok:
            with self.assertRaises(ValueError):
                dispatch.preflight(NS(**{**ok, k: 0 if k == "total_num_scheduled_tokens" else [1]}))
            with self.assertRaises(ValueError):
                dispatch.preflight(NS(**{a: b for a, b in ok.items() if a != k}))

    def test_order_and_stream(self):
        d = dispatch.Dispatch()
        calls = []
        with patch.object(torch.cuda, "current_stream", return_value=object()) as stream:
            with self.assertRaises(ValueError):
                d.arm(True, None)
            for extra in (False, True):
                d.arm(extra, lambda: calls.append("start"))
                with self.assertRaises(RuntimeError):
                    d.arm(False, None)
                with self.assertRaises(RuntimeError):
                    d.finish()
                with self.assertRaises(RuntimeError):
                    (d.model if extra else d.load)()
                if extra:
                    d.load()
                    calls.append("loaded")
                d.model()
                with self.assertRaises(RuntimeError):
                    d.model()
                d.finish()
            d.arm(False, None)
            d.model()
            d.finish()
            self.assertEqual(calls, ["start", "start", "loaded"])
            self.assertEqual((d.imports, d.models), (1, 1))
            d.arm(True, lambda: calls.append("error"))
            stream.return_value = object()
            with self.assertRaises(RuntimeError):
                d.load()
            self.assertNotIn("error", calls)

    def test_copy_groups(self):
        for lengths in ([16], [16, 16], [16, 32, 16], [32, 16, 16, 48, 16], [16]*257, [e.CONTEXT]*2):
            for width in (16, 32, 64, 256):
                got = []
                copied = 0
                for pair, base, start, n, k in ingress.groups(lengths, width):
                    self.assertEqual(base, sum(lengths[:pair]))
                    self.assertEqual(base+start, copied)
                    self.assertLessEqual(start+n, sum(lengths[pair:pair+2]))
                    copied += n
                    if k is not None:
                        got.append((k, copied))
                self.assertEqual(got, [(k, b) for k, (_, b) in enumerate(e.chunks(sum(lengths), width), 1)])

    def test_copy_validation(self):
        lengths = {1: 32, 2: 16}
        parts = [(1, np.r_[48:64, 16:32]), (2, np.arange(32, 48))]
        np.testing.assert_array_equal(ingress.validate(parts, lengths, 64), np.r_[48:64, 16:48])
        for bad in ([], [(1, np.arange(32))], [parts[0], (2, np.arange(16, 32))],
                    [parts[0], (2, np.arange(33, 49))], [parts[0], (2, np.arange(64, 80))],
                    [(1, np.arange(32, 64, dtype=np.int32))], [(1, np.r_[32:48, 17:33])],
                    [(2, np.arange(32, 48)[::-1])], [(3, np.arange(16, 32))]):
            with self.assertRaises(ValueError):
                ingress.validate(bad, lengths, 64)


class Resume(unittest.TestCase):
    def test_fa3_multiple_pauses(self):
        counts = fa.active([(0, q) for q in (1, 16, 17, 256)])
        self.assertEqual(counts.tolist(), [8, 8, 16, 128])
        status = np.zeros((4, fa.STRIDE), np.int32)
        status[:, fa.TILES] = counts
        status[1, 12] = -1  # stale, outside the short query's tiles
        calls = []
        pending = iter(((0, 3), (0, 3), (3,), ()))

        def read():
            status[:, 0] = 4
            for i in next(pending):
                status[i, 0] = ~4
            return status

        self.assertEqual(fa.run(counts, lambda i, p: calls.append((i, p)), read), (4, 9))
        self.assertEqual(calls, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (3, 4), (0, 4), (3, 4), (3, 4)])
        for word in (fa.TILES, fa.TILES+2):
            status[1, word] += 1
            with self.assertRaises(RuntimeError):
                fa.unfinished(status, counts, range(4))
            status[1, word] -= 1
        for parts in ([], [(0, 0)], [(0, 257)], [(0, 1)]*(fa.MAX_GROUPS+1)):
            with self.assertRaises(ValueError):
                fa.active(parts)

    def test_vocabulary(self):
        trace = []
        pending = iter([8, 8, 5, 1, 0])
        self.assertEqual(vocab.remaining(trace.append, lambda: next(pending), lambda: trace.append("gate"), 8), 5)
        self.assertEqual(trace, [False, "gate"] + [True, "gate"]*4)
        for seq in ([9], [-1], [3, 4]):
            it = iter(seq)
            with self.assertRaises(RuntimeError):
                vocab.remaining(trace.append, lambda: next(it), lambda: None, 8)
        x = torch.arange(64*16).view(64, 16).remainder(3).bfloat16()
        w = torch.arange(128*17*16).view(-1, 16).remainder(5).bfloat16()
        out = x.new_empty((len(x), len(w)))
        gates = []
        vocab.bands(x, w, out, lambda: gates.append(1))
        self.assertEqual(sum(gates), 8)
        self.assertTrue(torch.equal(out, x @ w.t()))
        with self.assertRaises(ValueError):
            vocab.bands(x, w[1:], out, lambda: None)


if __name__ == "__main__":
    unittest.main()
