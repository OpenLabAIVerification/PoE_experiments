"""Ensure the public reducer rejects inconsistent or incomplete measurements."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import check_workers
import decode_cost
import demo_cost
import demo_tables as t
import replay_prefill


class Controls(TestCase):
    def test_graph_disposal_guard(self):
        desc = SimpleNamespace(num_tokens=8192)
        mode = SimpleNamespace(name="NONE")
        counters = dict(eager_forwards=0)
        dispatch = replay_prefill.only_eager(lambda **_: (mode, desc, False, None, None), counters)
        for n in (8192, 4831):
            desc.num_tokens = n
            self.assertEqual(dispatch(num_tokens=n)[1].num_tokens, n)
        for n, padded, choice in ((16, 16, "FULL"), (8192, 8192, "PIECEWISE"),
                                  (512, 520, "NONE"), (256, 256, "NONE")):
            mode.name = choice
            desc.num_tokens = padded
            with self.assertRaises(ValueError):
                dispatch(num_tokens=n)
        self.assertEqual(counters["eager_forwards"], 2)

    def test_model_gate_switch(self):
        calls = []
        bank = SimpleNamespace(_ptr=9, _gate=lambda p, g: calls.append((p, g)))
        for enabled in (False, True):
            cb = decode_cost.Launch(bank, enabled)
            for g in (804, 1001, 1800, 1801, 1802, 1803, 64805):
                cb(9, g)
            self.assertEqual(dict(cb.calls), dict(attention=2, projection=4, vocabulary=1))
            self.assertEqual(len(calls), 7 if enabled else 0)
            with self.assertRaises(RuntimeError):
                cb(10, 804)

    def test_graph_gate_count_uses_padded_batch(self):
        # Batches 1, 4, 5 and 9 pad to 1, 4, 8 and 16 for graph replay.
        plan = dict(grouping="requests", size=4, gemm_gates=True)
        row = dict(decode_attention_cut=plan, work=dict(active_clients=dict.fromkeys(["1", "4", "5", "9"], 1)))
        data = {n: (row, None, dict(steps=dict(tokens=[1, 4, 5, 9])), None) for n in ("dl2", "dl3")}
        with patch.object(t, "BUNDLED", None):
            self.assertEqual(t.model_gates(data), dict(attention=8*t.engine.LAYERS,
                                                       projection=16*t.engine.LAYERS, vocabulary=4))
            data["dl3"][2]["steps"]["tokens"][0] += 1
            with self.assertRaises(AssertionError):
                t.model_gates(data)

    def test_commit_projection(self):
        step = dict(step=[1, 2, 3, 4], forward=[1, 1, 1, 2], incoming=[0, 0, 16, 0], reset_slots=[0, 0, 0, 16])
        cases = []
        for i in (0, 2, 3):
            on = dict(total_ns=100*i+1, prepare_ns=1)
            off = dict(total_ns=1000)
            cases.append(dict(new=step["forward"][i], imports=step["incoming"][i], resets=step["reset_slots"][i],
                              source_step=i+1, quiet=[dict(first="staged", calls=[on, off, off, on])]))
        np.testing.assert_allclose(demo_cost.weighted(step, cases), [508e-9])
        with self.assertRaises(AssertionError):
            demo_cost.weighted(step, cases[1:])
        with self.assertRaises(AssertionError):
            demo_cost.weighted(step, cases[:-1])


class CrossChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.name = "pc01" if t.ROOT.resolve() == t.BUNDLED else t.REF["p"]
        cls.row, cls.stages, cls.details, cls.verified = t.booked(cls.name)

    def test_receipt_output_for_window_worker(self):
        # The launcher reads the first line as the trusted receipt.
        with redirect_stdout(StringIO()) as out:
            row, _, _, rep = t.booked("pl2")
            print(row["protocol"]["receipt"])
            for label in t.audit_targets("pl2"):
                print(label)
        first, *labels = out.getvalue().splitlines()
        self.assertEqual(first, rep["receipt"])
        self.assertEqual(labels[0], "slowest")
        for field in ("eager_forwards", "entries"):
            altered = deepcopy(rep)
            altered["meta"]["prefill_cache"][field] = 0
            with self.assertRaises(AssertionError):
                t.check_dispatch(row, altered)

    def test_timing_schedule(self):
        v = self.details
        transfers = dict(zip(v["ingress"]["t"], v["ingress"]["rows"], strict=True))
        steps = list(range(1, len(v["steps"]["tokens"])+1))
        s = dict(step=steps, incoming=[transfers.get(i, 0) for i in steps],
                 forward=v["steps"]["tokens"], reset_slots=v["resets"]["slots"])
        demo_cost.check_schedule(s, v)
        for key in s:
            altered = deepcopy(s)
            altered[key][0] += 1
            with self.subTest(field=key), self.assertRaises(AssertionError):
                demo_cost.check_schedule(altered, v)

    def test_receipt_and_timing(self):
        for k in ("receipt", "cid", "reply_min_ns", "width_ns", "job_id"):
            ep = t.read(t.ROOT/"endpoints"/(self.name+".json"))
            if isinstance(ep[k], list):
                ep[k][0] += 1
            elif isinstance(ep[k], str):
                ep[k] = ""
            else:
                ep[k] += 1
            with self.subTest(field=k), patch.object(t, "read", side_effect=[self.details, ep]), self.assertRaises(AssertionError):
                t.timing(self.name, self.row)

    def test_step_clocks(self):
        for key in ("to_synced_ns", "interval_ns", "to_commit_ns"):
            d = deepcopy(self.details)
            d["steps"][key][0] = -1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                t.step_clocks(self.row, d)

    def test_reply_boundaries(self):
        for key in ("T", "cid", "gate", "resets_done", "incoming_done", "layers_written", "response_match"):
            rep = deepcopy(self.verified)
            item = next(v for v in rep["verified"] if v["gate"] is not None)
            item[key] = False if key == "response_match" else item[key]+1
            with self.subTest(key=key), patch.object(t, "read", return_value=rep), self.assertRaises(AssertionError):
                t.replay(self.name, self.row, self.stages, self.details)

    def test_missing_reply_or_output(self):
        for kind in ("reply", "output", "feedback", "ledger", "receipt", "steps"):
            rep = deepcopy(self.verified)
            if kind == "reply":
                rep["verified"].pop()
            elif kind == "output":
                rep["counts"]["outputs_digest"] = ""
            elif kind == "feedback":
                rep["counts"]["feedback"] += 1
            elif kind == "ledger":
                rep["cpu_and_gpu_ledgers_match"] = False
            elif kind == "steps":
                rep["steps"] -= 1
            else:
                rep["receipt"] = ""
            with self.subTest(kind=kind), patch.object(t, "read", return_value=rep), self.assertRaises(AssertionError):
                t.replay(self.name, self.row, self.stages, self.details)

    def test_aggregate_identity(self):
        x = self.stages
        np.testing.assert_array_equal(x["witness"], x["pickup"]+x["ready"]+x["answer"]+x["return"]+x["uncertainty"])

    def test_reader_requires_success(self):
        key = self.verified["meta"]["job_id"]
        with self.assertRaises(AssertionError):
            check_workers.inspect("job "+key+"\nSetup accepted\n", self.verified, "replay")

    def test_profile_sizing_at_rounding_boundary(self):
        # Changing the free space by one byte around a page group must change
        # the target by the whole group. The verifier's limit stays fixed.
        row = deepcopy(self.row)
        name = self.name
        buffers = next(z for z in row["setup_stages"] if z["tag"] == "protocol buffers")
        observed = t.profile_prediction(name, row)
        m = row["protocol"]["setup_memory"]
        buffers["cuda_free"] = int((observed["target"]+observed["growth"]+observed["margin"])*t.MIB
                                   - (m["challenged"]-m["pad"]))
        exact = t.profile_prediction(name, row)
        buffers["cuda_free"] -= 1
        below = t.profile_prediction(name, row)
        self.assertEqual(exact["target"], observed["target"])
        self.assertEqual(exact["target"]-below["target"], 32)
        self.assertEqual(below["remainder"]-exact["remainder"], 32)
        self.assertEqual(below["limit"], exact["limit"])

    def test_dispatch_change(self):
        for key in ("prefill", "projections", "fused"):
            result = deepcopy(self.verified)
            field = dict(prefill="build", projections="generated_sha256", fused="cubins")[key]
            result["dispatch"][key][field] = {}
            with self.subTest(key=key), self.assertRaises(AssertionError):
                t.check_dispatch(self.row, result)
