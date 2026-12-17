"""CPU checks for the experiment, analysis and archived trials."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

import curves
from metrics import ROOT, SHAPES, Row, Trace, load_json, paired, quantile, reach, share, sm_starts
import tables as report
import tile_tables
import probe
import probe_ext
import stimuli
import study


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Analysis(unittest.TestCase):
    def test_prefix_is_logical(self):
        starts = np.array([[14, 21, 12, 8]])
        ends = np.array([[100, 160, 80, 90]])
        t = Trace([{"park_ns": 14}], starts, ends, np.array([[1, 3, 5, 1]]), 4)
        self.assertEqual(t.prefix(2).item(), 160)
        self.assertEqual(t.prefix(4).item(), 160)
        self.assertNotEqual(t.prefix(2).item(), np.sort(ends)[0, 1])
        self.assertEqual(t.before_park().item(), 50)
        self.assertEqual(t.missing().item(), 1)
        for k in (0, 5):
            with self.assertRaises(ValueError):
                t.prefix(k)

    def test_sm_ids_and_thresholds(self):
        a = sm_starts(np.array([[30, 25, 70, 5, 8]]), np.array([[9, 9, 120, 139, 0]], dtype=np.uint8), 5)
        np.testing.assert_array_equal(a, [[5, 8, 25, 70, np.inf]])
        self.assertEqual(share(a, 25).item(), 60)
        self.assertEqual(reach(a, 50).item(), 25)
        self.assertTrue(np.isinf(reach(a, 90).item()))
        self.assertTrue(np.isinf(quantile(a[0], 95)))
        self.assertTrue(np.isnan(quantile([], 25)))
        self.assertEqual(quantile([8, 4], 25), 5)
        with self.assertRaises(ValueError):
            sm_starts(np.array([[2, 4]]), np.array([[1, 2]]), 1)

    def test_tied_claims(self):
        x = np.array([[100, 500, 500, 2000], [100, 500, 1000, 1000]])
        y = curves.bands(x, [0.1, 0.5, 1, 2])
        self.assertEqual(y[1], [25, 62.5, 87.5, 100])
        self.assertIsNone(curves.bands(np.zeros((0, 3))))

    def test_pairs_keep_parks_and_roots_separate(self):
        def case(mode, gate, park, root, **other):
            return dict(mode=mode, k=5, gate=gate, park_ns=park, root_ns=root, go_ns=0, **other)
        x = case("early", 77, 80, 71)
        y = case("wait", 78, 70, 125)
        z = case("wait", 0, None, 45)
        trace = case("early", 78, 63, 88, trace=0)
        q = paired([dict(cases=[trace, y, x]), dict(cases=[x, z])], 5)
        self.assertEqual(q.hits, [2, 1])
        self.assertEqual(len(q), 1)
        self.assertEqual(q.saved.item(), 54)
        self.assertEqual(q.joint_saved.item(), 45)
        self.assertFalse(q.same.item())
        with self.assertRaises(ValueError):
            paired([dict(cases=[trace, x, x])], 5)

    def test_schedule(self):
        import random
        plan = study.config(False)
        for n in (plan["op_rounds"], plan["layer_rounds"]):
            phases = study.phases(random.Random(0), plan, n)
            slots = [int(n*(v-plan["phase_min"])/(plan["phase_max"]-plan["phase_min"])) for v in phases]
            self.assertEqual(sorted(slots), list(range(n)))
        self.assertEqual(plan["layer_rounds"] % plan["op_rounds"], 0)

    def test_k_alignment(self):
        for small in (True, False):
            g = probe.geometry(small)
            for pct, k in g["prefix"].items():
                self.assertLess((k-1)*100, g["lanes"]*pct)
                self.assertGreaterEqual(k*100, g["lanes"]*pct)
                self.assertEqual(k*g["rounds"]*8 % 64, 0)
                self.assertGreaterEqual(k*g["rounds"]*8, 2048)
                for groups in (1, 3, g["slices"]):
                    claimed = [i*groups+s for s in range(groups) for i in range((k+groups-1)//groups)
                               if i*groups+s < k]
                    self.assertEqual(sorted(claimed), list(range(k)))
        self.assertEqual(probe.geometry(False)["prefix"], {50: 2112, 80: 3380, 90: 3802, 100: 4224})

    def test_gate_scope(self):
        for gates, before in [("layer", None), ("all", 1003), ("piece", 1003), ("gemm", 1002)]:
            markers = []
            lab = SimpleNamespace(attention=lambda *a: markers.append("attention"))
            gate = stimuli.Gate(lab, SimpleNamespace(emit=lambda ev, gid: markers.append(ev)), gates)
            gate.gate(0, 2)
            gate.attention(0, None, None, 100)
            gate.gate(0, 1000)
            if before is not None:
                gate.gate(0, before)
            if gates in ("all", "piece"):
                gate.gate(0, 2100)
            gate.attention(1, None, None, 2100)
            gate.gate(0, 2000)
            gate.gate(0, 2201)
            want = ["attention", probe.BEGIN]
            if before is not None:
                want.append(probe.BEFORE_KV)
            want.append(probe.AFTER_KV)
            if gates in ("all", "piece"):
                want.append(probe.GATE)
            self.assertEqual(markers, want + ["attention", probe.LAST])


class Archive(unittest.TestCase):
    def test_unlogged_kernel(self):
        c = probe_ext.chal.SRC
        kernel = c[c.index("template <int MODE>"):c.index("void chain(")]
        built = probe_ext.source()
        self.assertEqual(built.count(kernel), 1)
        self.assertNotIn("@CHAIN@", built)
        self.assertNotIn("@ROUNDS@", built)
        self.assertIn("stamps[L].last = now_ns()", built)
        with self.assertRaises(ValueError):
            probe_ext.once("aba", "a", "m")

    def test_all_rows(self):
        probe_hash = digest(probe_ext.source().encode())
        metadata = []
        for path in sorted(ROOT.glob("*/*.json")):
            a = Row(path)
            a.check()
            self.assertEqual(a.meta["probe_sha256"], probe_hash)
            metadata.append((path, a.meta))
        for name in ("tile_small", "tile"):
            t = load_json(ROOT / (name + ".json"))
            metadata.append((ROOT / (name + ".json"), t["meta"]))
            self.assertFalse(t["meta"]["files_changed_during_run"])
            for c in t["cases"]:
                self.assertTrue(all(c["no_stop"].values()))
                self.assertTrue(all(r["identical"] and r["partial_exact"] for r in c["forced"]))
                self.assertEqual(len(c["trials"]), 2*t["plan"]["pauses"])
                for r in c["trials"]:
                    self.assertTrue(r["identical"])
                    if r["variant"] == "step":
                        w = tile_tables.work(c, r)
                        self.assertTrue(0 <= w["redo_pct"] <= 100)
                        self.assertTrue(r["gate_id"] == t["plan"]["gate_id"] or w["stopped_ctas"] == 0)
        for path, meta in metadata:
            for file, sha in meta["script_sha256"].items():
                source = ROOT.parents[1] / file
                if file == "live/cut.py":
                    # The live worker has evolved since these trials.
                    source = Path(__file__).parent / "fixtures" / "cut.py.txt"
                code = source.read_bytes()
                if path.parent.name == "small" and file == "fast_start/stimuli.py":
                    # Retained application failure, before the metadata-only fix.
                    code = code.replace(b"info = dict(mode=mode, inputs=kwargs, tokens=",
                                        b"info = dict(mode=mode, **kwargs, tokens=")
                self.assertEqual(sha, digest(code), f"{path.name} {file}")
            self.assertNotIn("/", meta["job_id"])
            self.assertNotIn("GPU-", json.dumps(meta))
            self.assertNotIn(str(Path.home()) + "/", json.dumps(meta))

    def test_sanitized_records(self):
        checks = load_json(ROOT/"memcheck.json")
        self.assertEqual(checks["script_sha256"], digest(Path(__file__).with_name("memcheck.py").read_bytes()))
        for r in checks["runs"]:
            src = load_json(ROOT.parents[1] / r["row"])
            self.assertEqual(r["job_id"], src["meta"]["job_id"])
            self.assertEqual(r["errors"], 0)
            self.assertEqual(r["duplicate_contexts"], r["host_error"])
            self.assertTrue(src["plan"]["small"])
        self.assertEqual(sum(r["host_error"] for r in checks["runs"]), 1)

    def test_shapes_and_matched_lengths(self):
        groups = [Row(ROOT/"run"/(s+".json")) for s in SHAPES]
        tile = groups[0].data["shape"]["fa_profile"][1]["tile"]
        for a in groups:
            expected = study.stimuli.shapes(False)[a.name]
            self.assertEqual(a.data["shape"]["mode"], expected[0])
            self.assertEqual(a.data["shape"]["inputs"], expected[1])
            if a.name != "d28":
                m, n, blocks, durations, slope = report.attention_steps(a, tile)
                keys = [a.spans[span]["max_keys"] for span in ("fa_piece", "fa_short")]
                self.assertEqual((blocks[0]-blocks[1])*n, keys[0]-keys[1])
                np.testing.assert_allclose(slope*(blocks[0]-blocks[1]), durations[0]-durations[1])

    def test_archive_rejects_bad_times(self):
        a = Row(ROOT/"checked/tiny.json")
        a.t1[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "stale or reordered"):
            a.check()


if __name__ == "__main__":
    unittest.main()
