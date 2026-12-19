"""CPU checks for the study's final builds, reporting and row validation."""
from copy import deepcopy
from hashlib import sha256
import os
import unittest
from xml.etree import ElementTree

import audit
import build
import chart
import cutoff
import one_wave
import schedule
import stage
import tables


class ResultsTest(unittest.TestCase):
    def test_ledger(self):
        self.assertEqual(tuple(n for n, *_ in tables.RECORDS), audit.RUNS)
        self.assertEqual([n for _, n, *_ in tables.RECORDS],
                         [f"check{i:02}" for i in range(2, 2 + len(audit.RUNS))])
        for record in tables.RECORDS:
            self.assertRegex(record[2], "^[0-9a-f]{7,40}$")

    def test_validation_script_digests(self):
        study = tables.load("q32d")
        for path, digest in study["meta"]["script_sha256"].items():
            self.assertEqual(sha256((tables.HERE.parent / path).read_bytes()).hexdigest(), digest, path)

    @unittest.skipUnless(os.getenv("FA3_SOURCE"), "no upstream source")
    def test_generated_sources(self):
        path = build.tree()
        for row in ("tune02", "tune03", "tune04", "tune05", "q32d"):
            result = tables.load(row)
            m = result["meta"]
            impls = [(build.sources(path), m["build"])]
            if "widths" in result["plan"]:
                impls.extend([(stage.sources(path, stage.WIDTHS), m["stage"]),
                              (stage.sources(path, (-1,)), m["compiler_control"])])
            for mode, entry in m.get("schedules", {}).items():
                module, = [g for g in (schedule, one_wave, cutoff) if mode in g.MODES]
                files = module.sources(path, mode)
                impls.append((files, entry))
                if mode == "combined":
                    self.assertNotIn("get_next_work", files[build.KERNEL])
                    self.assertNotIn("cudaMemsetAsync(p.tile_count_semaphore", files["launch.cu"])
                    self.assertIn("std::integral_constant<int, -2>", files["launch.cu"])
                    self.assertIn("deny ? ~n_block : n_block - 1", files[build.MAIN])
                    block = files[build.MAIN].split("auto fwd_step = ", 1)[1].split("// release K", 1)[0]
                    self.assertLess(block.index(">(tiled_mma_pv,"), block.index(">(tiled_mma_qk,"))
                    self.assertLess(block.index(">(tiled_mma_qk,"), block.index("warpgroup_wait<0>();"))
            for sources, expected in impls:
                digests = {name: sha256(value.encode()).hexdigest() for name, value in sources.items()}
                self.assertEqual(digests, expected["generated_sha256"], row)

    def test_failed_ratio(self):
        d = tables.load("check18")
        control = deepcopy(d["cases"][0]["direct"])
        p = d["plan"]
        audit.dry(control, p, p["direct"][1:], p["direct"][0])
        control["ratios"]["combined"][0] += .005
        with self.assertRaisesRegex(ValueError, "dry ratio"):
            audit.dry(control, p, p["direct"][1:], p["direct"][0])

    def test_pairing_and_terminal_marker(self):
        trials = [dict(park_ns=1, gate=2000, pair=0), dict(park_ns=None, gate=0, pair=1),
                  dict(park_ns=8, gate=11, pair=2), dict(park_ns=9, gate=0, pair=3)]
        second = [dict(park_ns=15, gate=3, pair=8), dict(park_ns=4, gate=0, pair=3)]
        at = tables.at_gate(trials, 32)
        self.assertEqual(at, trials[2:])
        self.assertEqual(tables.paired(at, second, lambda v: v["park_ns"]), [5])
        with self.assertRaises(KeyError):
            tables.rel(tables.load("q32d")["cases"][0], "not_a_variant")

    def test_charts(self):
        data = tables.load("q32d")
        views = chart.render(data)
        for i, c in enumerate(data["cases"]):
            ElementTree.fromstring(chart.svg(data, c))
            self.assertIn(f'id="panel{i}"', views["attention.html"])
            self.assertIn(f'for="pick{i}"', views["attention.html"])
        self.assertIn(f'{max(x["keys"] for x in data["cases"]):,} keys', views["attention.svg"])

    def test_sanitized_geometry(self):
        # The single-cutoff diagnostic initializes an immediate forced
        # cutoff before the first consumer step. It assumes there is one.
        for n in ("tune05", "check17"):
            for c in tables.load(n)["cases"]:
                self.assertGreater(min(c["tile_steps"]), 1)


if __name__ == "__main__":
    unittest.main()
