"""Run with python -m unittest discover -s validation."""
from math import comb
import unittest
from unittest.mock import patch

import budget
import report


class BudgetTest(unittest.TestCase):
    def test_deadline_boundary(self):
        sample = dict(ns=dict(witness=[3_000_000, 3_000_001, 4_000_000], ready=[10, 20, 30],
                              gpu=[1, 1, 1], gate=[1, 1, 1]), gate_sites={"1": "test"}, unit="example")
        with patch.object(report.tables, "memory", return_value=(1000000, {"layout": 20000, "reuse": 5000})):
            panel = report.panel({"p1": sample, "p2": sample}, "p")
        grid = {us: k for us, k, _ in panel["grid"]}
        self.assertEqual(grid[3000], 4)
        self.assertEqual(grid[4000], 0)
        self.assertEqual(len(panel["risks"]), 16)

    def test_examples(self):
        for n in (1, 5, 10, 73):
            for k in range(n+1):
                p = (k+1)/(n+2)
                exact = sum(comb(n, i)*p**i*(1-p)**(n-i) for i in range(k+1))
                self.assertAlmostEqual(budget.tail(n, k, p), exact)
                upper = budget.upper_rate(n, k)
                if k == n:
                    self.assertEqual(upper, 1)
                else:
                    self.assertAlmostEqual(budget.tail(n, k, upper), 0.05)
        for k in (0, 4, 17):
            self.assertEqual(budget.tail(18, k, 0), 1)
            self.assertEqual(budget.tail(18, k, 1), 0)

    def test_counts(self):
        for target in (0.0006, 0.001, 0.04):
            n = budget.zero_miss_size(target)
            self.assertIsNone(budget.count_limit(n-1, target))
            self.assertEqual(budget.count_limit(n, target), 0)
            cap = budget.count_limit(14400, target)
            self.assertLessEqual(budget.upper_rate(14400, cap), target)
            self.assertGreater(budget.upper_rate(14400, cap+1), target)
        self.assertAlmostEqual(budget.exposure_rate(1000, 8, .2, .5), .0008)
        with self.assertRaises(ValueError):
            budget.exposure_rate(1000, 8, sensitivity=0)
        with self.assertRaises(ValueError):
            budget.upper_rate(0, 0)

    def test_queue(self):
        records = [dict(cid=i, scheduled_ns=t, time_issue=u, time_reply=v, missed=False)
                   for i, (t, u, v) in enumerate(((1, 2, 20), (10, 21, 22), (25, 30, 40)))]
        self.assertEqual(budget.schedule(records),
                         dict(issue_lag=[1, 11, 5], backlog=[0, 10, 0], witness=[18, 1, 10]))
        for changes in (dict(missed=True), dict(time_reply=None), dict(cid=0),
                        dict(time_issue=19), dict(scheduled_ns=24), dict(scheduled_ns=0)):
            with self.assertRaises(ValueError):
                budget.schedule([records[0], dict(records[1], **changes)])
        with self.assertRaises(ValueError):
            budget.schedule([])

    def test_strict_design(self):
        # Check both sides of the limit at a much smaller tail probability.
        n, p, alpha = 30000, 0.0007, 1e-6
        cap = budget.count_limit(n, p, alpha)
        self.assertIsNotNone(cap)
        self.assertLessEqual(budget.upper_rate(n, cap, alpha), p)
        self.assertGreater(budget.upper_rate(n, cap+1, alpha), p)
