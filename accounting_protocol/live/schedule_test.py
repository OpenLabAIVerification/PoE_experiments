"""CPU checks for schedule selection and replay. Run with PYTHONPATH=live:src."""
import contextlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import combined
import cut
import engine
from evidence import read_witness
import gemm_gates
import gemm_stop
import prefill_stop
import repeat_gemm
import remainder
import serve
import witness
import witness_log


VARIANTS = [("prefill", "--repeat-gemm", combined.REPEAT_PLAN, "pc02"),
            ("decode", "--decode-entry", combined.ENTRY_PLAN, "dc01")]


def parse(unit, *options):
    with patch.object(sys, "argv", ["serve.py", "bank", "out", "--unit", unit, "--mode", "live", *options]):
        return serve.args()


class Schedules(unittest.TestCase):
    def test_select(self):
        for unit, flag, plan, _ in VARIANTS:
            self.assertIsNone(parse(unit).plan)
            self.assertEqual(parse(unit, "--combined").plan, combined.PLAN)
            record = parse(unit, "--combined", flag).plan
            self.assertEqual(record, plan)
            self.assertIsNot(record, plan)
            self.assertEqual(cut.check_plan(json.loads(json.dumps(record))), plan)
            other = "decode" if unit == "prefill" else "prefill"
            for role, options in [(unit, (flag,)), (other, ("--combined", flag)),
                                  (unit, ("--combined", flag, "--cut", "requests:4"))]:
                with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse(role, *options)
            with self.assertRaises(ValueError):
                combined.validate(plan, other)
            for invalid in [dict(plan, version=1), dict(plan, size=4.0), dict(plan, unknown=True),
                            dict(plan, gemm_gates=1), dict(combined.ENTRY_PLAN, gemm="repeat")]:
                with self.assertRaises(ValueError):
                    cut.Cut(invalid)

    def test_install(self):
        # Both server and offline replay use Cut.install, with and without a control word.
        fa = SimpleNamespace(FlashAttentionMetadataBuilder=type("Metadata", (), {"build": lambda: None}),
                             FlashAttentionImpl=type("Attention", (), {"forward": lambda: None}))
        modules = {"vllm": SimpleNamespace(envs=SimpleNamespace(VLLM_CACHE_ROOT="cache")),
                   "vllm.v1.attention.backends": SimpleNamespace(flash_attn=fa),
                   "vllm.model_executor.kernels.linear.scaled_mm.cutlass":
                       SimpleNamespace(CutlassFP8ScaledMMLinearKernel=object)}
        cache = os.getenv("VLLM_CACHE_ROOT")
        for plan in [combined.PLAN, combined.ENTRY_PLAN, combined.REPEAT_PLAN]:
            repeat = plan == combined.REPEAT_PLAN
            for gate, ptr in ((None, None), (object(), 123)):
                with (patch.dict(sys.modules, modules), patch.object(prefill_stop, "PrefillStop"),
                      patch.object(gemm_stop, "patch"), patch.object(gemm_stop, "Projections") as projections):
                    installed = cut.Cut(plan).install(gate, ptr)
                    try:
                        projections.assert_called_once_with(gate, ptr, repeat=repeat)
                        self.assertEqual(os.environ["VLLM_CACHE_ROOT"],
                                         "cache/poe_gemm_repeat" if repeat else "cache/poe_gemm_stop")
                    finally:
                        installed.uninstall()
                    self.assertEqual(os.getenv("VLLM_CACHE_ROOT"), cache)
        with self.assertRaises(ValueError):
            gemm_gates.install(repeat=True)

    def test_calibration(self):
        ref = Path(__file__).resolve().parents[1] / "results/combined/reference"
        for unit, _, plan, stem in VARIANTS:
            path = ref / (stem + ".json")
            with patch.dict(remainder.PROFILES):
                old = combined.calibration(unit, path)
                with self.assertRaises(ValueError):
                    combined.calibration(unit, path, plan)
                # Synthetic fixture with identical memory figures tests the schedule binding only.
                data = json.loads(path.read_text())
                data["decode_attention_cut"] = plan
                with patch.object(Path, "read_text", return_value=json.dumps(data)):
                    new = combined.calibration(unit, path, plan)
                    self.assertNotEqual(new, old)
                    self.assertEqual(remainder.PROFILES[new], remainder.PROFILES[old])
                    with self.assertRaises(ValueError):
                        combined.calibration(unit, path)

    def test_repeat_routing(self):
        # Check the real shape and layout logic using metadata only, without loading any weights.
        gate, stock = Mock(), Mock()
        zeros = torch.zeros
        with (patch.object(repeat_gemm.Repeat, "__init__", return_value=None),
              patch.object(repeat_gemm.Repeat, "project") as project,
              patch.object(torch.ops._C, "cutlass_scaled_mm", stock, create=True),
              patch.object(torch, "zeros", lambda n, dtype, **kw: zeros(n, dtype=dtype))):
            op = gemm_stop.Projections(gate, 123, repeat=True)
            for name in gemm_gates.POSITIONS:
                gid = gemm_gates.gate_id("model.layers.0." + name)
                k, n = gemm_stop.SHAPES[gid % 1000]
                b = torch.empty(n, k, device="meta", dtype=torch.float8_e4m3fn).t()
                for m in (1, 256, 257, 512, 4096, 4831, 8192):
                    a = torch.empty(m, k, device="meta", dtype=b.dtype)
                    out = torch.empty(m, n, device="meta", dtype=torch.bfloat16)
                    sa, sb = torch.empty(m, 1, device="meta"), torch.empty(1, device="meta")
                    op.project(out, a, b, sa, sb, gid)
                    if m <= 256:
                        project.assert_not_called()
                        gate.assert_called_once_with(123, gid)
                        stock.assert_called_once_with(out, a, b, sa, sb, None)
                    else:
                        gate.assert_not_called()
                        stock.assert_not_called()
                        project.assert_called_once_with(out, a, b, sa, sb, gid, 123, op.progress)
                        direct = m in (4096, 8192) and gid in (804, 1802)
                        self.assertEqual(repeat_gemm.schedule(m, gid), "pp" if direct else "co")
                    for mock in (project, gate, stock):
                        mock.reset_mock()

    def test_repeated_gate(self):
        # A fresh witness nonce can encounter the same gate multiple times on one announced step.
        for _, _, plan, _ in VARIANTS:
            allowed = cut.legal_gates(plan, engine.LAYERS, engine.BATCH)
            self.assertEqual(allowed, cut.legal_gates(combined.PLAN, engine.LAYERS, engine.BATCH))
            w = witness.Witness(bytes(32), bytes(32), m=0, layout=bytes(32), test=False)
            w.schedule(1, 0, bytes(32))
            gates = [804, 804, 1802, 1802, 1802]
            for gate in gates:
                cid, _ = w.issue()
                w.reply(cid, 0, gate, bytes(32))
            w.commit(1, bytes(32))
            events = read_witness(*witness_log.seal(w.entries), allowed)["challenges"]
            self.assertEqual([c["gate"] for c in events], gates)
            self.assertEqual(len({c["nonce"] for c in events}), len(gates))
            self.assertTrue(all(c["t"] == 0 and c["pending"] == 1 for c in events))
            self.assertEqual(combined.before_layer(804, 0, 0, engine.INGRESS_CHUNK), (0, 0))
            self.assertEqual(combined.layers_written(804), 0)


if __name__ == "__main__":
    unittest.main()
