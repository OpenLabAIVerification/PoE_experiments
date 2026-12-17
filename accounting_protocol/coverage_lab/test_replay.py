"""CPU exercises for the exhaustive diagnostic. Use one byte per KV row and layer."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import combined as cfg
import full_replay as fr
from verify import Reject


class FullReplay(unittest.TestCase):
    def test_partition(self):
        def row(i, t, pending, gate):
            return dict(cid=i, T=t, pending=pending, gate=gate)
        valid = [row(0, 0, 0, None), row(1, 0, 1, 804), row(2, 0, 1, -1), row(3, 1, 0, None)]
        groups = fr.partition(dict(T=1, challenges=valid))
        self.assertEqual(groups[0, 1], valid[1:3])
        self.assertEqual(groups[1, 0], valid[-1:])
        for bad in (row(0, 1, 1, -1), row(0, 0, 0, 804), row(0, 0, 1, None), row(1, 0, 1, 804)):
            with self.assertRaises(Reject):
                fr.partition(dict(T=1, challenges=[bad]))

    def simulate(self, depth, extra):
        kv = np.full((64, 256, 1), 1, np.uint8)
        rs = np.arange(128, 198, dtype=np.int32)
        slots = np.r_[16:32, 80:112, 48:64]
        fw = np.array([114, 115, 116, 10, 11])
        rows = np.zeros((len(slots)+len(fw), 4), np.int32)
        rows[:, 3] = np.r_[slots, fw]
        s = NS(rs=rs, ni=len(slots), rows=rows)
        bank = np.arange(64, dtype=np.uint8)[None, :, None]+5
        parts = [(bank[:, :16], slots[:16]), (bank[:, 16:], slots[16:])]
        start = [(cfg.RESET_BASE+1, 64, 0, 0), (cfg.RESET_BASE+2, 70, 0, 0),
                 (1, 70, 32, 0), (2, 70, 64, 0), (804, 70, 64, 0)]
        stages = start if extra else []
        if depth:
            stages += [(1000*k+1, 70, 64, k) for k in range(depth, 65)]
            stages += [(cfg.VOCAB_GATE, 70, 64, 64), (-1, 70, 64, 64), (-1, 70, 64, 64)]
        challenges = [dict(gate=g) for g, *_ in stages]
        checked = []

        def copy(dst, di, src, si, count, layers=64):
            dst[:layers, di:di+count] = src[:layers, si:si+count]

        def save(data, batch, low):
            return data[low:, batch[:, 3]].copy() if low < 64 else None

        def reset(indices):
            kv[:, indices] = 2

        def forward(batch, tables):
            np.testing.assert_array_equal(batch[:, 3], fw)
            self.assertTrue((kv[:, rs] == 2).all() and (kv[:, slots] == bank).all())
            self.assertTrue((kv[:, fw] == 1).all())
            kv[:, fw] = 3
            return "forward"

        def answer(c, nr, ni, l):
            expected = np.full_like(kv, 1)
            expected[:, rs[:nr]] = 2
            expected[:, slots[:ni]] = bank[:, :ni]
            expected[:l, fw] = 3
            np.testing.assert_array_equal(kv, expected)
            checked.append((c["gate"], nr, ni, l))

        with (patch.object(fr.e, "copy_slots", copy), patch.object(fr.audit, "save_tail", save),
              patch.object(torch.cuda, "current_stream", return_value=NS(synchronize=lambda: None))):
            out = fr.replay_step(NS(kv=kv, ingress_chunk=32, reset=reset), NS(forward=forward), s, {},
                                 parts, challenges, answer)
        self.assertEqual(out, "forward")
        self.assertEqual(checked, stages)
        self.assertTrue((kv[:, fw] == 3).all() and (kv[:, slots] == bank).all())
        for gates in ([3], [cfg.RESET_BASE+3], [2001, 1001], [1, cfg.RESET_BASE+1]):
            with self.assertRaises(Reject):
                list(fr.checkpoints(s, [dict(gate=g) for g in gates], 32))

    def test_full_and_sparse(self):
        for depth in (0, 1, 13, 63, 64):
            for extra in (False, True):
                self.simulate(depth, extra)

    def test_partial_tail_restored(self):
        # A step can end with its last challenge partway through the forward.
        s = NS(ni=0, rows=np.array([[0, 0, 2, 3]], np.int32), rs=[])
        kv = np.zeros((64, 8, 1), np.uint8)
        stream = NS(synchronize=lambda: None)
        def save(data, batch, low):
            return data[low:, [3]].copy()

        def run(*_):
            kv[:, 3] = 2

        def copy(dst, di, src, si, n, layers):
            dst[:layers, di:di+n] = src[:layers, si:si+n]

        def check(c, r, i, d):
            self.assertEqual(kv.sum(), 2*d)

        with (patch.object(fr.e, "copy_slots", copy), patch.object(fr.audit, "save_tail", save),
              patch.object(torch.cuda, "current_stream", return_value=stream)):
            fr.replay_step(NS(kv=kv, ingress_chunk=32), NS(forward=run), s, {}, [],
                           [dict(gate=1003), dict(gate=32005)], check)
        self.assertEqual(kv.sum(), 128)

    def test_reject_response(self):
        r = fr.Replies(NS(answer=lambda nonce, gate: b"expected"))
        c = dict(cid=0, nonce=b"nonce", gate=None, T=0, response=b"wrong")
        with patch.object(torch.cuda, "current_stream", return_value=NS(synchronize=lambda: None)):
            with self.assertRaises(Reject):
                r(c)
            c["response"] = b"expected"
            r(c)
            with self.assertRaises(Reject):
                r(c)
        self.assertEqual(len(r.rows), 1)

    def test_prompts_and_output_feedback(self):
        # First forward finishes a decode prompt and a partial prefill.
        # The next one must feed back the sampled decode token exactly.
        o = fr.Outputs.__new__(fr.Outputs)
        o.bank = {0: np.zeros((64, 16, 1))}
        o.sessions = [NS(prior=16, prompt=np.arange(17), source=0, output=2),
                      NS(prior=0, prompt=np.arange(3)+47, source=None, output=1)]
        o.produced = [[], []]
        o.processed = np.zeros(2, np.int64)
        o.imported = o.forward = o.inputs_checked = 0

        def logits(hidden):
            t = torch.zeros((len(hidden), 151936))
            t[torch.arange(len(hidden)), hidden[:, 0]] = 5
            return t

        o.model = NS(compute_logits=logits)
        rows = np.zeros((19, 4), np.int32)
        rows[:, 3] = np.arange(19)+16
        rows[:17, 1] = rows[:17, 2] = np.arange(17)
        rows[17:, :3] = [[1, 0, 47], [1, 1, 48]]
        s = NS(ni=16, rows=rows, inject=np.array([[0, 0, 16]]))
        parts, last = o.inputs(s)
        self.assertEqual(len(parts), 1)
        self.assertEqual(last.tolist(), [0, 2])
        o.predict(s, torch.tensor([[19], [73], [52]]), last)
        self.assertEqual(o.produced, [[19], []])
        s = NS(ni=0, rows=np.array([[0, 17, 22, 35], [1, 2, 49, 36]]), inject=np.empty((0, 3)))
        with self.assertRaisesRegex(Reject, "feedback mismatch"):
            o.inputs(s)
        s.rows[0, 2] = 19
        parts, last = o.inputs(s)
        o.predict(s, torch.tensor([[3], [71]]), last)
        o.work = dict(generated_tokens=3, forward_tokens=5, injected_tokens=16,
                      output_hashes=[fr.token_hash([19, 3]), fr.token_hash([71])],
                      outputs_digest=fr.token_hash([19, 3, 71]))
        self.assertEqual(o.verify()["feedback"], 1)
        o.produced[1][0] = 72
        with self.assertRaisesRegex(Reject, "digest mismatch"):
            o.verify()
