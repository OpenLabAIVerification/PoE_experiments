"""CPU checks for the trial plan, event boundaries and time join."""
from contextlib import contextmanager, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import aggressor
from protocol import plan
from tables import DEFAULT, MS, clean_grid, duration, join, load, slow


class TrialTest(unittest.TestCase):
    def test_blocks(self):
        blocks = plan(19507, 5)
        expected = {(kind, size, mode)
                    for kind in ("alloc", "register", "device")
                    for size in ([48] if kind == "device" else [0, 1, 8, 48])
                    for mode in ("explicit", "held")}
        expected.update((name, 0, "") for name in ("engine", "smi", "context"))
        for block in blocks:
            self.assertCountEqual([tuple(row.values()) for row in block], expected)
        self.assertNotEqual(blocks[0], blocks[1])
        self.assertEqual(blocks[-1][-1]["kind"], "engine")

    def test_disjoint_subsets(self):
        for expected, main, other in zip(plan(19507, 5), plan(20321, 5, True),
                                         plan(982, 5, True, remaining=True), strict=True):
            self.assertCountEqual(expected, main + other)

    def test_allocation_controls(self):
        for block in plan(8821, 5, allocations=True):
            self.assertCountEqual([tuple(row.values()) for row in block],
                                  [("alloc", g, m) for g in (0, 48) for m in ("held", "explicit")])

    def test_tail(self):
        self.assertCountEqual(plan(19507, 5)[-1][-4:], plan(998, 1, repeat_tail=True)[0])

    def test_commit_subset(self):
        full = plan(19507, 5)
        for block, focused in zip(full, plan(20321, 5, True), strict=True):
            self.assertTrue(all(test in block for test in focused))
            self.assertEqual(len(focused), 9)
            for kind in ("alloc", "register"):
                matched = [t["mode"] for t in focused if t["kind"] == kind and t["gib"] == 48]
                self.assertCountEqual(matched, ["held", "explicit"])
            self.assertTrue(any(t["kind"] == "smi" for t in focused))

    def calls(self, kind, gib, mode):
        phases = []
        calls = []

        @contextmanager
        def phase(trial, name):
            phases.append(name)
            yield

        with patch.object(aggressor, "phase", phase), \
                patch.object(aggressor, "cuda_runtime", return_value=lambda name, *args: calls.append(name)), \
                patch.object(aggressor, "GIB", 4096):
            held = aggressor.cuda_trial(dict(kind=kind, gib=gib, mode=mode))
        if kind == "register" and mode == "held" and gib:
            aggressor.C.CDLL(None).free(held[1])
        self.assertEqual(calls[:2], ["cudaSetDevice", "cudaFree"])
        return phases, calls[2:]

    def test_release(self):
        for kind, add, remove in (("alloc", "cudaHostAlloc", "cudaFreeHost"),
                                  ("register", "cudaHostRegister", "cudaHostUnregister"),
                                  ("device", "cudaMalloc", "cudaFree")):
            for mode in ("held", "explicit"):
                phases, calls = self.calls(kind, 48, mode)
                self.assertEqual(calls, [add, remove] if mode == "explicit" else [add])
                if kind != "device":
                    sham, calls = self.calls(kind, 0, mode)
                    self.assertEqual(sham, phases)
                    self.assertEqual(calls, [])
        self.assertEqual(self.calls("context", 0, ""), (["create", "reset"], ["cudaDeviceReset"]))
        with self.assertRaises(ValueError):
            self.calls("register", 49, "held")


class JoinTest(unittest.TestCase):
    def setUp(self):
        self.events = [dict(start_ns=100, end_ns=200, phase="first"),
                       dict(start_ns=300, end_ns=400, phase="second")]
        self.victim = dict(start_ns=0, end_ns=1000, iterations=10, threshold_ns=10, slow=[])

    def sample(self, start, duration):
        self.victim["slow"].append(dict(i=len(self.victim["slow"]) + 1, start_ns=start,
                                        wall_ns=10_000 + start, host=5, pinned=1, pageable=2,
                                        launch=2, sync=duration, cpu_ns=5))

    def test_onset(self):
        self.sample(90, 12)
        self.sample(190, 15)
        self.sample(290, 100)
        self.sample(430, 42)
        windows = join(self.victim, self.events)
        self.assertEqual([[s["i"] for s in w["slow"]] for w in windows], [[], [1], [2], [3], [4]])
        self.assertFalse(any(s["crosses"] for w in windows for s in w["slow"]))
        self.assertEqual(windows[1]["slow"][0]["wall_ns"], 10100)

    def test_spans_two_events(self):
        self.sample(170, 260)
        windows = join(self.victim, self.events)
        self.assertEqual([len(w["slow"]) for w in windows], [0, 1, 0, 0, 0])
        self.assertTrue(windows[1]["slow"][0]["crosses"])

    def test_multiple_slow_calls_one_iteration(self):
        self.victim.update(end_ns=10 * MS, threshold_ns=MS)
        self.sample(101, 2 * MS)
        self.victim["slow"][0].update(pinned=3 * MS)
        windows = join(self.victim, self.events)
        self.assertEqual(len(slow(windows)), 1)
        self.assertEqual(windows[1]["slow"][0]["call"], "pinned")
        self.assertEqual(windows[1]["slow"][0]["parts"], {"sync": 2 * MS, "pinned": 3 * MS})

    def test_commit_query(self):
        self.victim["query_every"] = 64
        self.sample(82, 5)
        self.victim["slow"][0].update(d2h=3, info=30)
        windows = join(self.victim, self.events)
        self.assertEqual(windows[1]["slow"][0]["call"], "info")
        self.victim["slow"][0]["i"] = 2
        with self.assertRaises(ValueError):
            join(self.victim, self.events)

    def test_probe_rotation(self):
        self.victim.update(probe_every=1, iterations=10)
        for t, key in zip((110, 150, 320), ("is_pinned", "allocate", "delete"), strict=True):
            self.sample(t, 3)
            self.victim["slow"][-1][key] = 15
        windows = join(self.victim, self.events)
        self.assertEqual([x["call"] for x in slow(windows)], ["is_pinned", "allocate", "delete"])
        self.victim["slow"][0]["allocate"] = 1
        with self.assertRaises(ValueError):
            join(self.victim, self.events)

    def test_bad_windows(self):
        self.events[1]["start_ns"] = 190
        with self.assertRaises(ValueError):
            join(self.victim, self.events)


class RecordTest(unittest.TestCase):
    def test_partition(self):
        for run in DEFAULT.glob("*/run.json"):
            with self.subTest(run=run.parent.name):
                _, victim, events = load(run.parent)
                windows = join(victim, events)
                self.assertEqual(len(slow(windows)), len(victim["slow"]))
                self.assertEqual(sum(map(duration, windows)), duration(victim))

    def test_replacement(self):
        with redirect_stdout(StringIO()):
            windows = clean_grid(DEFAULT)
        self.assertEqual(sum(w["phase"] == "exit" for w in windows), 5 * 21)

    def test_query_sweep(self):
        from collections import Counter

        def cases(run):
            _, _, events = load(DEFAULT / run)
            return Counter((e["kind"], e["gib"], e["mode"]) for e in events if e["phase"] == "exit")

        self.assertEqual(cases("grid"), cases("commit-calls") + cases("remaining"))


if __name__ == "__main__":
    unittest.main()
