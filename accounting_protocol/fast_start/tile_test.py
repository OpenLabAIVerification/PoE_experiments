"""CPU checks for the step latch, work accounting, generated sources and tables."""
import contextlib
import io
import unittest

import torch

import tile
import tile_ext
from tile_tables import counts, show, work


class StepTest(unittest.TestCase):
    def test_partial(self):
        ref = torch.zeros((17, 256), dtype=torch.bfloat16)
        ref[16, 200] = -0.0
        out = ref.clone()
        out[:16, 128:] = float("nan")
        self.assertTrue(tile.check_partial(out, ref, 16, 3))
        self.assertFalse(tile.check_partial(out, ref, 16, 2))
        out[16, 200] = 0.0
        self.assertFalse(tile.check_partial(out, ref, 16, 3))
        out[16, 200] = -0.0
        out[9, 200] = 1.0
        self.assertFalse(tile.check_partial(out, ref, 16, 3))

    def test_counts(self):
        self.assertEqual(counts([~11, ~11, ~8, ~8, 24, 24], 8, 16),
                         dict(committed_tiles=10, stopped_ctas=4, partial_tiles=2, redone_steps=6,
                              redo_pct=100 * 6 / 128))
        self.assertEqual(counts([~0, ~0], 8, 2)["redone_steps"], 0)
        self.assertEqual(counts([8, 8], 8, 2)["committed_tiles"], 2)
        for malformed in ([], [1], [1, 1], [8, 16], [0, 0], [~8, ~8]):
            with self.assertRaises(ValueError):
                counts(malformed, 8, 2)
        with self.assertRaises(ValueError):
            work(dict(steps=8, ctas=6, tiles=16), dict(cluster_counts=[1]))

    def test_late_observers(self):
        # Exhaust every cut and observer lag over several pingpong handoffs.
        # A negative final token freezes the count. Older positive grants
        # can delay a decision, but cannot contradict it.
        width = 8
        for stop in range(4 * width + 1):
            for groups in (1, 2):
                consumed = []
                for group in range(groups):
                    for step in range(4 * width):
                        if (step // width) % groups != group:
                            continue
                        earlier_grants = range(step + 1, stop + 1)
                        token = ~stop
                        terminal = (~token > step)
                        self.assertEqual(bool(earlier_grants), terminal)
                        if not terminal:
                            break
                        consumed.append(step)
                self.assertEqual(sorted(consumed), list(range(stop)))
                full = stop // width
                self.assertEqual([i for i in range(4) if (i + 1) * width <= stop], list(range(full)))

    def test_shapes(self):
        inputs = list(tile.shapes(False))
        self.assertEqual(len(inputs), 8)
        self.assertEqual([s[-1] for s in inputs], [0, 1, 0, 1, 0, 0, 0, 0])
        for _, _, m, n, k, cfg in inputs + list(tile.shapes(True)):
            tm = (128, 256)[cfg]
            mt = (m + tm - 1) // tm
            self.assertEqual((mt % 2, n % 128, k % 128), (0, 0, 0))
            self.assertGreaterEqual(mt * (n // 128), 132 * 2)
        for path in tile.files():
            self.assertTrue(path.is_file(), path)

    def test_sources(self):
        sources = tile_ext.sources()
        with self.assertRaises(RuntimeError):
            tile_ext.change("aa", "a", "b")
        collective = sources[tile_ext.COLLECTIVE]
        self.assertLess(collective.index("tile_step::decide"), collective.index("pipeline.producer_acquire"))
        self.assertIn("static_assert(K_PIPE_MMAS == 1)", collective)
        loop = collective[collective.index("// Mainloop GMMAs"):]
        self.assertLess(loop.index("tile_step::allowed"), loop.index("pipeline.consumer_try_wait"))
        for sched in ("pingpong", "cooperative"):
            kernel = sources[f"pause_{sched}.hpp"]
            self.assertNotIn("latch_decide(", kernel)
            self.assertNotIn("latch_wait(", kernel)
            self.assertIn("mainloop_pipe_producer_state.advance(issued)", kernel)
            self.assertLess(kernel.index("load_order_barrier.arrive()"), kernel.index("if (issued <"))
            self.assertLess(kernel.index("collective_mainloop.mma_tail"), kernel.index("if (used <"))
            self.assertLess(kernel.index("if (used <"), kernel.index("collective_epilogue.store("))
            self.assertLess(kernel.index("collective_epilogue.store_tail("), kernel.index("cute::cluster_sync();"))
        self.assertIn("s[3] = 0;", sources["pause_latch.cuh"])

    def test_tables(self):
        trial = dict(trigger_us=50, enqueued_us=10, pause_us=3.0, variant="step", identical=True,
                     cluster_counts=[~3])
        case = dict(name="test", m=8, n=128, k=1024, tile_m=128, tile_n=128, tile_k=128, ctas=2, steps=8,
                    tiles=4, ms=dict(vllm=[1.0], tile=[2.0], step=[3.0]), no_stop={"step": True},
                    forced=[dict(after=3, partial_exact=True, identical=True)], stalls=[],
                    step_over=dict(tile=[1.5], vllm=[3.0]), trials=[trial, dict(trial, variant="tile", pause_us=None)])
        row = dict(cases=[case], clocks=None, plan=dict(small=False, reps=1, rounds=1, hold_us=2, pauses=1),
                   meta=dict(board="board", gpu="model", power_cap_w=1, job_id="sample"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            show(row)
        self.assertIn("18.750", out.getvalue())
        self.assertIn("200.00", out.getvalue())
        row["plan"]["small"] = True
        with contextlib.redirect_stdout(io.StringIO()) as out:
            show(row)
        self.assertIn("Forced", out.getvalue())


if __name__ == "__main__":
    unittest.main()
