"""CPU checks for FA3's full p2 probe. CUDA correctness uses the parent --small job."""
import hashlib
import importlib.util
import sys
from types import SimpleNamespace
import unittest

import blake3
import numpy as np

_original_path = sys.path[:]
import p2  # noqa: E402


class P2Test(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual(sys.path, _original_path)
        spec = importlib.util.spec_from_file_location("_normal", p2.FAST / "probe.py")
        normal = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(normal)
        self.assertIs(normal.build, p2._ext.build)
        self.assertIsNot(normal.build, p2.build)
        self.assertEqual(set(normal.geometry(False)["prefix"]), {50, 80, 90, 100})
        self.assertTrue(all(f.is_file() for f in p2.files()))

    def test_source(self):
        code = p2.source()
        side = p2.CHAIN.read_text()
        kernel = side[side.index("// stamp: [0]"):side.index("__global__ void mark(")]
        self.assertIn(kernel, code)
        self.assertIn("p2::side_chain<2, 2, true><<<lanes/(threads/16),threads,0,st>>>", code)
        self.assertNotIn("chain_kernel<1>", code)
        self.assertIn("event == LAST + 1", code)
        self.assertIn("if (expired(s, t, 512))", code)
        self.assertLess(code.index("p2::side_chain<2, 2, true><<<"), code.index("chunks_kernel<<<"))
        self.assertLess(code.index("reduce_kernel<<<"), code.index("publish<<<"))
        self.assertEqual(p2.digest(), hashlib.sha256(code.encode()).hexdigest())
        with self.assertRaises(ValueError):
            p2.section("aab", "a", "b")

    def test_geometry(self):
        for small, n, rounds, mib in [(True, 256, 24, 64), (False, 4224, 600, 81920)]:
            g = p2.geometry(small)
            self.assertEqual((g["lanes"], g["rounds"], g["image_mib"]), (n, rounds, mib))
            self.assertEqual(g["prefix"], {100: n})
            self.assertEqual(g["blocks"] * g["threads_per_block"] // 32 * g["lanes_per_warp"], n)
            self.assertEqual((mib << 20) % (g["page_bytes"] * g["slices"]), 0)
            self.assertEqual(n * rounds * 8 % 1024, 0)
            stub = p2.Probe.__new__(p2.Probe)
            stub.cfg = g
            with self.assertRaisesRegex(RuntimeError, "full grid"):
                stub.run(p2.IDLE, n // 2)
            with self.assertRaisesRegex(RuntimeError, "attention-only"):
                stub.run(p2.WAIT, n, span=SimpleNamespace(kv=True, unsafe=False))

    def test_resources(self):
        props = [132, 65536, 2048, 512, 2, 64, 2048, 8, 1024, 1, 64, 0, 0,
                 32, 32, 18, 0, 0, 32, 32, 20, 0, 0]
        ext = SimpleNamespace(attributes=lambda: props)
        self.assertEqual(p2.resources(ext)["kernels"]["p2"]["registers"], 64)
        props[4] = 1
        with self.assertRaisesRegex(RuntimeError, "occupancy"):
            p2.resources(ext)

    def test_timing(self):
        # Bits 63 and 127 are returned through a signed int64 tensor.
        words = [105, 235, -1, -1, 15, 11, 105, 161, 205]
        row = dict(go_ns=3, root_ns=175)
        r = p2.timing(words, 100, row, 132)
        self.assertEqual(r["sm_mask"], [2**64 - 1, 2**64 - 1, 15])
        self.assertEqual((r["first_ns"], r["last_ns"], r["chain_sms"], r["lead_mhz"]), (5, 135, 132, 1500))
        for i, bad in [(0, 99), (1, 276), (4, 31), (7, 11)]:
            invalid = words.copy()
            invalid[i] = bad
            with self.assertRaises(RuntimeError):
                p2.timing(invalid, 100, row, 132)

    def test_keyed_check(self):
        probe = p2.Probe.__new__(p2.Probe)
        n = 256
        ck = np.arange(n * 24, dtype="<u8")
        key = hashlib.sha256(b"p2 test key").digest()
        probe.expected = {n: blake3.blake3(ck.tobytes(), key=key).digest()}
        probe.mapped = np.frombuffer(probe.expected[n], dtype=np.uint8).copy()
        probe.verify(n)
        probe.mapped[-1] ^= 1
        with self.assertRaisesRegex(RuntimeError, "digest"):
            probe.verify(n)


if __name__ == "__main__":
    unittest.main()
