"""Exercise the actual CPU header gather and publication order without a CUDA runtime."""
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import blake3
import numpy as np
import torch

import engine
import publication
import seedfill
import state
import verify


class Publication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The first function in this translation unit is plain host C++.
        source = (publication.HERE/"publication.cu").read_text().split('extern "C" int prepare_rows(')[0]
        with tempfile.TemporaryDirectory() as d:
            module = Path(d)/"headers.so"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                            "-x", "c++", "-o", str(module), "-"], input=source, text=True, check=True)
            cls.lib = ct.CDLL(str(module))
        p, i = ct.c_void_p, ct.c_int
        cls.lib.prepare_headers.argtypes = [p, i, i, p, ct.c_uint] + [p]*4
        cls.lib.prepare_headers.restype = i

    def setUp(self):
        pub = publication.Publication.__new__(publication.Publication)
        self.pub = pub
        pub.lib, pub.slots = self.lib, 1024
        pub.epoch, pub.prepared = 0, None
        pub.seen = np.zeros(pub.slots, np.uint32)
        h = [torch.empty(pub.slots, dtype=t) for t in (torch.int32, torch.int64, torch.int32, torch.int64)]
        pub.header_ptrs = tuple(a.data_ptr() for a in h)
        keys = {k: verify.derive(bytes(32), k) for k in verify.KEY_NAMES}
        pub.x = NS(hdr_host=h, hdr=[torch.empty_like(a) for a in h], rec=torch.zeros((pub.slots, 8), dtype=torch.int32),
                   keys=keys, kp=dict(keys=keys), seeds=NS(_valid=seedfill.SeedFiller._valid),
                   kv=torch.empty(0), zero=torch.zeros((1, engine.HIDDEN), dtype=torch.bfloat16),
                   rec_host=torch.empty((pub.slots+1, 8), dtype=torch.int32))
        pub.stair = verify.stair_hash(pub.x.kp, [])
        pub.digest = torch.empty(8, dtype=torch.int32)

    @staticmethod
    def step(n, ni=0):
        rows = np.zeros((n, 4), dtype=np.int32)
        rows[:, 1] = np.arange(n)
        rows[:, 2] = 123456
        rows[:, 3] = 16+np.arange(n)
        inj = np.array([[0, 0, ni]] if ni else [], np.int32).reshape(-1, 3)
        return state.Step(1, np.empty(0, np.int32), np.zeros((0, 4), np.int32), inj,
                          np.empty(0, np.int32), rows)

    def test_header_validation(self):
        pub = self.pub
        for bad in (-1, 0, 15, 16, 1024):
            step = self.step(33)
            step.rows[-1, 3] = bad
            with self.assertRaisesRegex(ValueError, "publication slots"):
                pub.prepare(step)
        for rs in ([16], [100, 99], [50, 50], [1024]):
            step = self.step(33)
            step.rs = np.array(rs, np.int32)
            with self.assertRaises(ValueError):
                pub.prepare(step)
        step = self.step(33)
        step.rows = step.rows[::-1]
        with self.assertRaisesRegex(ValueError, "overlapping publication"):
            pub.prepare(step)
        step = self.step(33)
        step.rs = np.array([59, 60, 130, 131], np.int32)
        pub.epoch = 2**32-1
        pub.seen.fill(1)
        pub.prepare(step)
        self.assertEqual(pub.epoch, 1)
        self.assertEqual(np.count_nonzero(pub.seen), 33)
        for i, col in enumerate(pub.x.hdr_host):
            np.testing.assert_array_equal(col[:33].numpy(), step.rows[:, i])
        np.testing.assert_array_equal(pub.prepared[2], seedfill.units(step.rs))
        with self.assertRaisesRegex(ValueError, "overlapping publication"):
            pub.prepare(step)

    def test_visibility(self):
        # GPU calls below are stand-ins that assert the ordering and write
        # marker records. Exercise both digest choices, resets and injection.
        p, x = self.pub, self.pub.x
        for n, ni in ((1, 0), (32, 16), (33, 32), (528, 0), (529, 512)):
            s = self.step(n, ni)
            s.rs = np.array([800, 801], dtype=np.int32)
            prev = bytes(range(32))
            hidden = torch.ones((n-ni, engine.HIDDEN), dtype=torch.bfloat16)
            trace = []
            x.kt = dict(led=None)
            x.ld_scratch = None
            x.ld_root = torch.zeros(8, dtype=torch.int32)
            x.led = torch.ones((1024, 8), dtype=torch.int32)
            x.hid = torch.ones_like(x.led)
            x._mev = [Mock(), Mock()]
            x.seeds.keys = {"hid": ct.c_int(1)}
            x.seeds.units = torch.zeros((1, 3), dtype=torch.int32)

            def rows(a, b, values, ctl):
                self.assertEqual(ctl, 16)
                self.assertEqual(len(values), b-a)
                self.assertTrue(torch.all(values == int(a >= ni)))
                for i, header in enumerate(x.hdr):
                    np.testing.assert_array_equal(header[:n].numpy(), s.rows[:, i])
                trace.append("imports" if a < ni else "forward")
                x.rec[a:b].fill_(7)

            def export(count, ctl):
                self.assertEqual(count, n)
                trace.append("export")
                x.rec_host[:n].copy_(x.rec[:n])
                p.digest.fill_(-1)
                if n > 32:
                    d = blake3.blake3(x.rec_host[:n].numpy().tobytes(), key=x.keys["dstep"]).digest()
                    p.digest.numpy().view(np.uint8)[:] = np.frombuffer(d, np.uint8)

            def reset(rs, units):
                trace.append("reset_indices")
                x.hdr[1][:len(rs)].copy_(torch.tensor(rs))
                return len(units)

            def last(t):
                self.assertEqual(t, s.t)
                self.assertTrue(torch.all(x.led == 1) and torch.all(x.hid == 1))
                trace.append("handoff")

            def reset_hidden(*args):
                self.assertEqual(trace[-1], "handoff")
                self.assertTrue(torch.all(x.led[s.rs] == 0))
                x.hid[s.rs] = 0
                trace.append("clear")
                return 0

            def publish(count):
                self.assertEqual(count, n)
                self.assertTrue(torch.all(x.hid[s.rs] == 0))
                x.led[s.rows[:, 3]] = x.rec[:n]
                trace.append("write")

            def root(*args):
                self.assertTrue(torch.all(x.led[s.rows[:, 3]] == 7))
                x.ld_root.fill_(11)
                trace.append("root")

            x.seeds.lib = NS(live_fill=reset_hidden)
            x.ext = NS(gate=lambda ctl, pos: trace.append(pos), root=root)
            p._rows, p._export, p._prepare_reset, p._publish = rows, export, reset, publish
            p.prepare(s)
            with patch.object(torch.cuda, "current_stream", return_value=NS(cuda_stream=1, synchronize=lambda: None)):
                digest, chain = p.commit(s, hidden, prev, NS(commit_gate=last), 16)
            self.assertEqual(digest, x.ld_root.numpy().tobytes())
            self.assertEqual(chain, s.commit(x.kp, prev, digest))
            self.assertEqual(trace, [publication.PARK]+(["imports"] if ni else [])+
                             ["forward", "export", "reset_indices", "handoff", "clear", "write", "root"])
            self.assertIsNone(p.prepared)
