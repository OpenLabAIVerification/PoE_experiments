"""CPU checks for the long-prefill measurement and analysis, including a simulated park."""
import ctypes
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import bench
import layer
from layer import row_edges
from pause_host import Park
from prefill_graph_tables import groups, stats
from prefill_runs import attention_reference, identical
from prefill_trace import split
from prefill_tables import REUSE, after_release, gap_blocks, ordered_trace, q32_residuals, verify, waves
from queue_probe import summarize


class Prefill(unittest.TestCase):
    def test_tail(self):
        for size in (1016, 1024, 8184, 8192):
            for parts in (1, 2, 4, 8, 16, 32, 64):
                edges = row_edges(size, parts)
                self.assertEqual((edges[0], edges[-1]), (0, size))
                self.assertTrue(all(i < j for i, j in zip(edges, edges[1:])))
                self.assertTrue(all(i % 128 == 0 for i in edges[:-1]))
                if size >= 8184:
                    self.assertEqual(len(edges), parts + 1)
        self.assertEqual(row_edges(8184, 32)[-2:], [7936, 8184])

    def test_plans(self):
        def plans(mode, prefix, tokens, configs=""):
            return bench.long_plans(SimpleNamespace(launch=mode, prefix=prefix, tokens=tokens, configs=configs))

        main = plans("graph", 32768, 8184)
        self.assertEqual(main, plans("eager", 24576, 8192))
        self.assertEqual(main, plans("both", 32768, 8192))
        self.assertEqual(len(bench.GRID), 10)
        for k in set(bench.GRID) & set(bench.PREFILL):
            self.assertEqual(main[k], bench.PREFILL[k])
        old = {"layer", "g8+e8+q32", "g8+e8+q32kv4", "i+e8+q32", "i+e8+q32kv2", "i+e8+q32kv4"}
        self.assertEqual(set(plans("graph", 24576, 8192)), set(main) - old)
        extra = plans("both", 32768, 8184, "controls")
        self.assertEqual(set(extra) & set(main), {"none"})
        self.assertEqual(set(bench.PREFILL) - set(extra) - set(main), {"i0", "i0+e8+q32", "qh64"})

    def test_reuse(self):
        for name, keys in REUSE.items():
            raw = (Path(__file__).resolve().parents[1] / "results" / "pause_lab" / name).read_text()
            row = json.loads(raw)
            verify(row)
            for k in keys:
                gm, attn, gates = bench.LONG_PREFILL[k]
                old = row["configs"][k]
                self.assertEqual((gm, list(attn), gates), (old["gemm"], old["attn"], old["gates"]))
            row["configs"][keys[0]]["ratios"][0] += 1
            with self.assertRaises(AssertionError):
                verify(row)

    def test_bytes(self):
        x = torch.tensor([0.0], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(x, -x))
        self.assertFalse(identical(x, -x))

    def test_rounding_at_shared_prefix(self):
        root = Path(__file__).resolve().parents[1] / "results" / "pause_lab"
        old = json.loads((root / "check_kv.json").read_text())["units"]["prefill-24576"]["options"]
        row = json.loads((root / "long_check_32768.json").read_text())
        shared = (set(row["options"]) & set(old)) - {"none"}
        self.assertEqual(shared, set(REUSE["sweep_prefill_24576_kv.json"]))
        for k in shared:
            got = row["options"][k]
            self.assertEqual(got["att_max_abs_diff"], old[k]["att_max_abs_diff"])
            self.assertEqual(got["hidden_max_abs_diff"], old[k]["x_max_abs_diff"])

    def test_reference(self):
        # Equal logits give the mean of visible values. Two heads, a reversed table, a partial block.
        q = torch.zeros(3, layer.NQ, layer.D, dtype=torch.uint8)
        kv = torch.zeros(2, layer.NKV, layer.BS, 2 * layer.D)
        kv[1, 0, :, layer.D:] = 1
        kv[0, 0, :, layer.D:] = 2
        kv[:, -1, :, layer.D:] = -1
        kv[0, :, 3:, :] = float("nan")
        y = attention_reference(q, kv.to(layer.FP8).view(torch.uint8), torch.tensor([1, 0]), [0, layer.NQ - 1],
                                [1, layer.BS, layer.BS + 3])
        expected = [[1, -1], [1, -1], [(layer.BS + 6) / (layer.BS + 3), -1]]
        np.testing.assert_allclose(y.numpy(), np.broadcast_to(np.array(expected)[:, :, None], y.shape))

    def test_compare_blocks(self):
        i = dict(ratios=[1.00, 1.02, 1.04, 1.06])
        g = dict(ratios=[1.03, 1.05, 1.07, 1.09])
        np.testing.assert_allclose(gap_blocks(i, g, True), [-3] * 5)
        larger_run = dict(ratios=[1.06] * 6 + [1.01] * 6)
        pre, post, d, lo, hi = gap_blocks(i, larger_run, False)
        np.testing.assert_allclose([pre, post, d], [-5, 4, -.5])
        self.assertLess(lo, d)
        self.assertGreater(hi, d)

    def test_attention_parks(self):
        trial = dict(attn=["q", 32], gates="piece", gate_ids=[0, 1100, 2101, 3131, 4000, 4201],
                     pause_us=list(range(6)))
        fa, other = q32_residuals(trial)
        self.assertEqual(list(fa), [0, 2, 3, 4])
        self.assertEqual(list(other), [1, 5])
        with patch.dict(trial, attn=["qkv", 32, 4]), self.assertRaises(AssertionError):
            q32_residuals(trial)

    def test_submit_time(self):
        trial = dict(parked_enqueue_us=[5, 23, 26], trigger_us=[10] * 3, pause_us=[5] * 3, held_us=[10] * 3)
        self.assertEqual(after_release(trial), "1 / 3")
        with patch.dict(trial, trigger_us=[10, 10]), self.assertRaises(ValueError):
            after_release(trial)

    def test_native(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", POE_SCRATCH=tmp):
            libc = ctypes.PyDLL(None)  # Keep the GIL during usleep, like a blocking Python extension.
            words = np.zeros(4, dtype=np.int32)
            p = Park(words)
            p.start(1_000_000)
            self.assertEqual(p.finish()["gate_id"], -1)
            t = p.start(200, 2000)
            while words[0] == 0 and time.monotonic_ns() - t < 1_000_000_000:
                pass
            words[1] = 4
            libc.usleep(20000)
            released = words[0] == 0
            r = p.finish()
            self.assertTrue(released)
            self.assertEqual(r["gate_id"], 3)
            self.assertGreaterEqual(r["request_ns"] - t, 200_000)
            self.assertGreaterEqual(r["release_ns"] - r["parked_ns"], 2_000_000)
            self.assertGreater(r["cpu_ns"], 0)
            self.assertEqual(words[0], 0)
            self.assertFalse(list(Path(tmp).glob("**/*.so")))

    def test_cpu_late(self):
        def op(t, duration, name, category="kernel", cid=0):
            return dict(name=name, cat=category, ts=t, dur=duration, args=dict(stream=3, correlation=cid, grid=[1]))

        trace = [op(i, 1, "Memcpy DtoD", "gpu_memcpy") for i in range(2)]
        trace += [op(3, 10, "FlashAttnFwdSm90"), op(20, 1, "gate_kernel()", cid=2),
                  op(22, 1, "work", cid=3), op(24, 1, "other", cid=4)]
        trace += [op(17, 1, "cudaLaunchKernel", "cuda_runtime", 2),
                  op(20, 2, "cudaLaunchKernel", "cuda_runtime", 3)]
        result, = split(dict(traceEvents=trace))
        self.assertEqual(result["gates"], 1)
        self.assertEqual(result["fa_us"], [10])
        self.assertEqual(result["late_us"], [4])
        self.assertEqual(result["overlap_gaps_us"], [1])
        self.assertEqual(result["unpaired"], 1)
        with patch.dict(trace[2], dur=0), self.assertRaisesRegex(ValueError, "trace duration"):
            split(dict(traceEvents=trace))
        invalid = [dict(x, ts=0, dur=0) for x in trace]
        with self.assertRaisesRegex(ValueError, "trace duration"):
            split(dict(traceEvents=invalid))

    def test_trace_rows(self):
        root = Path(__file__).resolve().parents[1] / "results" / "pause_lab"
        row = json.loads((root / "long_trace_40960.json").read_text())
        events = ordered_trace(row)
        self.assertEqual(len(events), row["rounds"] * len(row["configs"]))
        self.assertEqual(sum(r["unpaired"] for _, _, r in events), 0)
        for field in ({"span_us": 0}, {"wall_ms": 0}, {"fa_us": [0] * row["layers"]}):
            with patch.dict(row["configs"]["none"][0], field), self.assertRaises(AssertionError):
                ordered_trace(row)
        with self.assertRaises(AssertionError):
            ordered_trace(json.loads((root / "long_trace_blocks.json").read_text()))

    def test_wave_maxima(self):
        samples = {"none": [dict(fa_us=[1000, 1000])], "i+e8+q32": [dict(fa_us=[1, 4, 3, 5])],
                   "kernel+q32": [dict(fa_us=[7, 2, 9, 3])], "g4+e8+q32kv2": [dict(fa_us=[0, 0])]}
        self.assertEqual(waves(dict(layers=2, configs=samples)), [4, 5, 7, 9])

    def test_queue_overlap(self):
        # A long return after release is not all park time. Skip the warm-up probe, count a late return.
        log = [("init", 0, 1000, 900), ("gate", 1200, 1500, 200), ("tail", 1700, 15500, 12700)]
        result = dict(gate_id=2, request_ns=500, parked_ns=2000, release_ns=11000)
        probes = {"copy": np.array([[1, 99999, 99999], [2500, 2700, 3000], [3500, 3600, 13000],
                                    [14000, 18000, 19000], [0, 0, 0]])}
        r = summarize(log, probes, 0, 16000, 20000, result)
        self.assertEqual(r["returned_by_release"], 2)
        self.assertEqual(r["during"]["op"], "tail")
        self.assertEqual(r["during"]["overlap_us"], 9)
        self.assertEqual(r["copy"]["samples"], 2)
        self.assertEqual(r["copy"]["completed"], 1)
        self.assertEqual(r["copy"]["max_sync_us"], 9.4)
        self.assertEqual(r["sync_overlap_us"], 0)

    def test_graph_dispatch(self):
        ms = [10, 11, 13, 10]
        pair = [dict(mode="FULL" if r else "NONE", replays=r, refreshes=1, prefix=32768, step_ms=t)
                for r, t in zip((0, 1, 1, 0), ms)]
        row = dict(pairs=[pair], checks=[dict(graph=dict(prefix=32768))], rounds=1)
        (_, pairs), = groups(row)
        np.testing.assert_allclose(stats(pairs, "step_ms")[-1], [20])
        for field in ("replays", "refreshes"):
            with patch.dict(pair[1], {field: 0}), self.assertRaises(AssertionError):
                groups(row)


if __name__ == "__main__":
    unittest.main()
