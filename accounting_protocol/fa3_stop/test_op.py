"""CPU checks for paging geometry, the single-wave contract and recorded parks."""
import itertools
import json
import os
import unittest

import build
from op import EMPTY, MAX_TILES, progress, tile_ids, tile_steps
from memcheck import summary


class OpTest(unittest.TestCase):
    def test_geometry(self):
        for k, q, counts in ((32768, 256, {170: 64, 171: 64}), (40960, 256, {213: 96, 214: 32}),
                             (40952, 248, {213: 96, 214: 32}), (1024, 248, {5: 88, 6: 40})):
            steps = tile_steps(k, q)
            self.assertEqual(len(steps), 128)
            self.assertEqual({n: steps.count(n) for n in set(steps)}, counts)

    def test_persistent_assignment(self):
        # LPT sections visit the heads in a section before the next earlier
        # token strip. For a single sequence the first wave covers all work.
        for q, group in itertools.product(range(9, 257), (1, 2, 4, 8)):
            ids = tile_ids(q, group)
            self.assertEqual(len(ids), (q + 15) // 16 * 8)
            self.assertEqual(ids[:group], [((q + 15) // 16) * i - 1 for i in range(1, group + 1)])
            self.assertEqual(sorted(ids), list(range(len(ids))))
            self.assertLess(len(ids), 132)

    def test_replay_work(self):
        totals = [4, 6] * 8
        words = [4, ~4] * 8 + [EMPTY] * (MAX_TILES - 16) + [16, 1, 0]
        r = progress(words, totals, 4)
        self.assertEqual((r["aborted"], r["duplicated"], r["resume_steps"]), (8, 32, 48))
        for idx, bad in ((0, 3), (0, ~4), (0, ~0), (1, ~3), (1, 0),
                         (16, 1), (-3, 15), (-2, 2), (-1, 1)):
            changed = words.copy()
            changed[idx] = bad
            with self.assertRaises(RuntimeError):
                progress(changed, totals, 4)

    def test_frozen_prefix(self):
        # A late observer of a frozen prefix must still get every prior
        # grant even when it did not see the original positive token.
        for k in (1, 2, 4, 8, 16, 32, 64, 128):
            for cut in range(k, 214, k):
                token = ~cut
                for i in range(1, cut + 1):
                    allow = i & (k - 1) or token > i or (token < 0 and ~token > i)
                    self.assertEqual(bool(allow), i < cut)

    def test_descending_grant(self):
        for n in range(2, 215):
            for cut in range(1, n):
                token = ~(n - cut)
                for t in range(n):
                    self.assertEqual(n - t - 1 >= ~token, t < cut)

    def test_anchors(self):
        for text in ("", "twice twice"):
            with self.assertRaises(ValueError):
                build.once(text, "twice", "new")

    @unittest.skipUnless(os.getenv("FA3_SOURCE"), "no upstream source")
    def test_source(self):
        src = build.sources(build.tree())
        self.assertEqual(src[build.MAIN].count("fa3stop::consumer("), 2)
        self.assertEqual(src[build.MAIN].count("fa3stop::producer("), 1)
        self.assertIn("barrier_O.arrive();", src[build.KERNEL])
        self.assertNotIn("prepare_varlen_num_blocks(", src[build.LAUNCH])
        self.assertEqual(json.loads(json.dumps(build.info(src))), build.info(src))

    def test_memcheck(self):
        row = dict(meta=dict(job_id="a", command="bench.py --small"), complete=True)
        log = "job a\n========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n"
        self.assertEqual(summary(row, log)["errors"], 0)
        for bad in (log + log, log.replace("job a", "job b"), log[:16]):
            with self.assertRaises(ValueError):
                summary(row, bad)


if __name__ == "__main__":
    unittest.main()
