"""Small checks that invalid rows cannot silently enter the tables."""
from copy import deepcopy
import unittest

import audit
from tables import delta, fixed, ratios


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit.audit()

    def test_paired_sum(self):
        c = dict(rounds=[[dict(base="vllm", test="co_step", ms=[1, 4, 2, 3]),
                          dict(base="co_plain", test="co_step", ms=[4, 1, 1, 4])]])
        self.assertEqual(ratios(c, "co_step"), [50])
        self.assertEqual(ratios(c, "co_step", "co_plain"), [-75])

    def test_bad_round_order(self):
        row = deepcopy(self.data["check01"])
        row["cases"][0]["rounds"][0].reverse()
        with self.assertRaisesRegex(ValueError, "randomized"):
            audit.timing(row)

    def test_incomplete_timing(self):
        row = deepcopy(self.data["check01"])
        row["cases"][0]["rounds"][0][0]["ms"].pop()
        with self.assertRaisesRegex(ValueError, "times"):
            audit.timing(row)

    def test_missing_native_request(self):
        row = deepcopy(self.data["check01"])
        row["cases"][0]["trials"].pop()
        with self.assertRaises(ValueError):
            audit.timing(row)

    def test_bad_force(self):
        row = deepcopy(self.data["check01"])
        row["cases"][0]["forced"][0]["cluster_counts"][0] = ~1
        with self.assertRaises(ValueError):
            audit.timing(row)

    def test_replay_peak(self):
        rec = deepcopy(self.data["stop01"]["records"][0])
        rec["replay"]["peak_allocated"] += 1
        with self.assertRaisesRegex(ValueError, "raised|increased"):
            audit.graph(rec, 32)

    def test_wrong_payload(self):
        rec = deepcopy(self.data["reuse01"]["records"][0])
        rec["payload"]["progress"] *= 32
        with self.assertRaisesRegex(ValueError, "progress size"):
            audit.graph(rec, 32)

    def test_truncated_trace(self):
        row = deepcopy(self.data["co401"])
        row["profile"]["kernels"].pop(1)
        with self.assertRaisesRegex(ValueError, "coverage"):
            audit.isolated(row)

    def test_repeat_disagreement(self):
        with self.assertRaisesRegex(ValueError, "disagreement"):
            fixed([10, 11])

    def test_recapture_uses_new_baseline(self):
        first, again = self.data["stop01"]["records"]
        self.assertEqual(first["released"]["used"], again["base"]["used"])
        self.assertEqual(delta(first, "used"), delta(first, "used", "released") + delta(again, "used"))


if __name__ == "__main__":
    unittest.main()
