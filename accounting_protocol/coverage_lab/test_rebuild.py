"""CPU simulation of the real selective replay path, with one marker byte per KV slot and layer."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import blake3
import numpy as np
import torch

import audit
import combined
import engine
import state
import verify


def tensor_hash(*tensors):
    h = blake3.blake3()
    for t in tensors:
        h.update(t.numpy())
    return h.digest()


def copy_slots(dst, di, src, si, count, layers):
    assert len(dst) == len(src) == layers
    dst[:, di:di+count].copy_(src[:, si:si+count])


def fixture():
    # Two independent imports, crossing both physical runs and a gate.
    blocks = {0: [8, 3, 4, 6], 1: [1, 2, 5, 7]}
    rows = []
    for lo, hi in [(0, 48), (48, 52)]:
        for q, table in blocks.items():
            rows.extend([q, i, 17+i, 16*table[i//16]+i%16] for i in range(lo, hi))
    bind = [[q, i, b, 0] for q, table in blocks.items() for i, b in enumerate(table)]
    s = state.Step(1, np.empty(0, np.int32), np.array(bind, np.int32),
                   np.array([[0, 0, 48], [1, 0, 48]], np.int32), np.arange(157, 222, dtype=np.int32),
                   np.array(rows, np.int32))
    s.records = np.repeat(s.rows[:, 3:4].astype(np.uint8), 32, axis=1).tobytes()
    return s


class Rebuild(unittest.TestCase):
    def verify_image(self, gate, cleared, received, depth, *, corrupt=False):
        s = fixture()
        if corrupt:
            s.records = bytes([s.records[0]^1])+s.records[1:]
        kv = torch.full((engine.LAYERS, 256, 1), 251, dtype=torch.uint8)
        led = torch.full((256, 32), 252, dtype=torch.uint8)
        hid = torch.full_like(led, 253)
        final = gate is None
        expected, expected_led, expected_hid = kv.clone(), led.clone(), hid.clone()
        expected[:, s.rs[:cleared]] = 0
        expected[:, s.rows[:received, 3]] = 71
        expected[:depth, s.rows[s.ni:, 3]] = 72
        if final:
            expected_led[s.rs] = expected_hid[s.rs] = 0
            expected_led[s.rows[:, 3]] = 80
            expected_hid[s.rows[:, 3]] = 81
        expected_root = tensor_hash(expected_led)
        challenge = dict(cid=1, T=int(final), gate=gate, nonce=bytes(32), response_ms=0.,
                         response=tensor_hash(expected, expected_led, expected_hid))
        prefix = combined.before_layer(gate, len(s.rs), s.ni, 32) if not final else (None, None)
        window = NS(keep={0, 1}, steps=[s], resets_done=prefix[0], incoming_done=prefix[1],
                    lo=1, first=1, end=1, active=0, stale=0, ledger_root=expected_root)
        image = NS(kv=kv, led=led, hid=hid, kt={"led": None}, ld_scratch=None, ld_root=torch.empty(32, dtype=torch.uint8),
                   rec_host=torch.empty((len(s.rows), 32), dtype=torch.uint8))

        def reset(rs):
            kv[:, rs] = 0

        def reset_meta(rs):
            led[rs] = hid[rs] = 0

        def inject(img, model, batch, q, table):
            self.assertEqual(len(batch), 48)
            self.assertTrue((batch[:, 0] == q).all())
            self.assertEqual((batch[::16, 3]//16).tolist(), table[:3])
            kv[:, batch[:, 3]] = 71

        def forward(rows, tables, keep):
            self.assertTrue(torch.all(kv[:, s.rows[:s.ni, 3]] == 71))
            kv[:, rows[:, 3]] = 72
            return torch.arange(len(rows))

        def records(rows, ni, output):
            self.assertEqual((ni, len(output)), (96, 8))
            led[rows[:, 3]] = 80
            hid[rows[:, 3]] = 81
            image.rec_host[:] = torch.from_numpy(rows[:, 3:4].astype(np.uint8))

        def root(ptr, n, key, work, dst):
            self.assertEqual((ptr, n), (led.data_ptr(), led.nbytes))
            dst[:] = torch.tensor(list(tensor_hash(led)))

        def answer(nonce, gid):
            self.assertEqual((nonce, gid), (challenge["nonce"], gate))
            self.assertTrue(torch.equal(kv, expected))
            self.assertTrue(torch.equal(hid, expected_hid))
            self.assertTrue(torch.equal(led, expected_led))
            return tensor_hash(kv, led, hid)

        image.reset, image.meta_reset, image.records = reset, reset_meta, records
        image.ext, image.answer = NS(root=root), answer
        empty = torch.empty
        with (patch.object(engine, "SLOT", 1), patch.object(engine, "copy_slots", copy_slots),
              patch.object(torch, "empty", lambda *a, **k: empty(*a, **dict(k, pin_memory=False))),
              patch.object(torch.cuda, "current_stream", return_value=NS(synchronize=lambda: None))):
            result = audit.rebuild(image, NS(forward=forward), NS(inject=inject), challenge, window)
        self.assertTrue(result["response_match"])
        self.assertEqual((result["injected"], result["forward_rows"]), (96, 8))

    def test_partial_and_committed(self):
        for k, cleared in enumerate((64, 65), 1):
            self.verify_image(combined.RESET_BASE+k, cleared, 0, 0)
        for k in (1, 2, 3):
            self.verify_image(k, 65, 32*k, 0)
        self.verify_image(804, 65, 96, 0)
        for depth in range(1, 65):
            # The full KV writer precedes attention, including a partial first group.
            self.verify_image(1000*depth+1, 65, 96, depth)
        for gid in (64800, 64801, 64802, 64803, combined.VOCAB_GATE, -1, None):
            self.verify_image(gid, 65, 96, 64)

    def test_corrupt_pending_import(self):
        with self.assertRaisesRegex(verify.Reject, "differing records"):
            self.verify_image(combined.RESET_BASE+1, 64, 0, 0, corrupt=True)
