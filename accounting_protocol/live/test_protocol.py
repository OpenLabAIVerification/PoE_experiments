"""CPU checks for the live profile. Run with PYTHONPATH=live:src."""
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import blake3
import numpy as np
import torch

import authority
import b3k

from agelimit import AgePolicy
import combined
import engine
import evidence
from evidence import Window, read_witness
from state import Schedule, Step
import verify as spec
import witness
import witness_log


def event(t, release, bind, writes, fill=()):
    return dict(step=t, release=release, bind=bind, write=writes, restore=[],
                obs=dict(hit=[0]*len(bind), preempted=[], fill=list(fill)))


class AuthorityTest(unittest.TestCase):
    def test_fill(self):
        # Exercise the multi-segment byte stream and the independent CPU key file.
        regions = [dict(kind=k, idx=0, pages=n) for k, n in (("kv", 9), ("hid", 1), ("pad", 1))]
        buffers = {r["kind"]: torch.empty(r["pages"], 2 << 20, dtype=torch.uint8) for r in regions}
        host = {"kv": torch.empty_like(buffers["kv"])}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key"
            authority.supply(path, dict(nled=0, regions=regions), buffers, host)
            keys = spec.filler_keys(path.read_bytes())
        self.assertTrue(torch.equal(buffers["kv"], host["kv"]))
        for kind, x in buffers.items():
            name, tag = spec.FILLER[kind]
            self.assertEqual(x.numpy().tobytes(), b3k.fill_ref(keys[name], tag, 0, x.numel()))

    def test_seed(self):
        # The bf512 path: the authority hands out a fresh seed and keeps it; the record names it, with no digests.
        import seedfill
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key"
            seed = authority.seed(path)
            self.assertEqual(path.read_bytes(), seed)
            self.assertNotEqual(authority.seed(Path(tmp) / "other"), seed)
            with self.assertRaises(FileExistsError):
                authority.seed(path)
        regions = [dict(kind=k, idx=0, pages=n) for k, n in (("kv", 9), ("hid", 1), ("pad", 1))]
        rec = seedfill.record(seed, spec.filler_map(dict(nled=0, regions=regions)))
        self.assertEqual((rec["method"], rec["seed"], [r["kind"] for r in rec["regions"]]),
                         ("bf512", seed, ["kv", "hid", "pad"]))
        self.assertNotIn("digest", rec["regions"][0])
        with self.assertRaises(ValueError):
            seedfill.record(seed, spec.filler_map(dict(nled=0, regions=regions[:2])))

    def test_profiles(self):
        # The account check's profiles name every measured part; the expected remainder adds margin and rounding.
        import account
        import remainder
        for name, pr in remainder.PROFILES.items():
            self.assertEqual(name, remainder.name(pr["unit"], pr["filler"]))
            self.assertEqual(set(pr["parts"]), set(remainder.PARTS))
            exp = remainder.expected(pr, 16)
            self.assertEqual(exp["total"], sum(pr["parts"].values()) + pr["allowance"] + pr["margin"]
                             + 16 * remainder.PAGE)
            board = account.GPU_MEMORY["NVIDIA H100 NVL"]
            ok = account.check_account(board, board - exp["total"], exp, pr["tolerance"])
            bad = account.check_account(board, board - exp["total"] - pr["tolerance"] - 1, exp, pr["tolerance"])
            self.assertTrue(ok["ok"] and not bad["ok"] and ok["breakdown"] is exp)

    def test_entry_units(self):
        # A digest-array reset touches only its runs' entries, cut at 1,024-entry blocks.
        import seedfill
        rng = np.random.default_rng(7)
        for _ in range(50):
            rs = np.flatnonzero(rng.random(5000) < rng.random()).astype(np.int32)
            u = seedfill.units(rs)
            covered = np.concatenate([np.arange(lo, hi) for _, lo, hi in u]) if len(u) else np.empty(0, int)
            np.testing.assert_array_equal(covered, rs)
            self.assertTrue(((u[:, 1] // 1024 == u[:, 0]) & ((u[:, 2] - 1) // 1024 == u[:, 0])).all())


class ScheduleTest(unittest.TestCase):
    def compare(self, age, events, sessions=()):
        slow = AgePolicy(40, age)
        fast = Schedule("decode", age, blocks=40)
        for ev in events:
            n = sum(n for q, pos, n in ev["write"])
            s = fast.make(ev, sessions, np.arange(n, dtype=np.int32))
            rs, restores = slow.step(s.t, s.release, s.bind, s.rows[:, [0, 1, 3]])
            np.testing.assert_array_equal(s.rs, rs)
            self.assertEqual(len(restores), 0)
            self.assertEqual(fast.active, np.count_nonzero(slow.rp.active))
            self.assertEqual(fast.active+fast.inactive, np.count_nonzero(slow.content_u >= 0))
            s.records = bytes(len(s.rows)*32)
            f = BytesIO()
            self.assertEqual(s.write(f), len(f.getvalue()))
            copy = Step.decode(s.t, f.getvalue())
            for key, arr in vars(s).items():
                np.testing.assert_array_equal(getattr(copy, key), arr)

    def test_rollover(self):
        def steps():
            rng = np.random.default_rng(42)
            for i in range(600):
                block = int(rng.integers(1, 40))
                n = int(rng.integers(1, 17))
                yield event(i+1, [i-1] if i else [], [[i, 0, block]], [[i, 0, n]])
        for age in (0, 1, 15, 256):
            with self.subTest(age=age):
                self.compare(age, steps())

    def test_incoming_and_tail(self):
        sessions = [SimpleNamespace(prior=16, prompt=np.arange(19)) for _ in range(2)]
        self.compare(0, [
            event(1, [], [[0, 0, 1], [0, 1, 2], [1, 0, 3], [1, 1, 4]],
                  [[1, 16, 3], [0, 16, 2]], [[0, 0, 16], [1, 0, 16]]),
            event(2, [0], [[2, 0, 1]], [[2, 0, 1], [1, 19, 1]]),
            event(3, [1], [], [[2, 1, 1]]),
            event(4, [], [], [[2, 2, 1]])], sessions)

    def test_unsupported(self):
        for flag in ("preempted", "hit"):
            ev = event(1, [], [[0, 0, 1]], [[0, 0, 1]])
            ev["obs"][flag] = [1]
            with self.assertRaises(ValueError):
                Schedule("decode", 256).make(ev, [], [1])


class CombinedDiagnostics(unittest.TestCase):
    def test_endpoint_intervals(self):
        from combined_endpoints import delays
        # Both endpoints use the same local clock, with a private origin.
        # The second send returns after the witness has already logged receipt.
        x = np.zeros((2, 12), dtype=np.int64)
        x[:, 0] = [0, 1]
        x[:, 3] = [105, 154]
        x[:, 7] = [116, 161]
        x[:, 8] = [118, 166]
        log = [dict(type=kind, cid=i, t_ns=t) for i, pair in enumerate([(3, 21), (40, 64)])
               for kind, t in zip(("nonce", "reply"), pair)]
        result = delays(x, log)
        self.assertEqual(result["width_ns"], 5)
        self.assertEqual(result["request_min_ns"], [0, 12])
        self.assertEqual(result["reply_min_ns"], [2, 0])
        x[0, 7] = 146
        with self.assertRaisesRegex(ValueError, "no compatible"):
            delays(x, log)

    def test_differing_generation(self):
        from decode_control import assess
        tokens = [1, 2, 3]
        digest = blake3.blake3(np.asarray(tokens, "<i4").tobytes()).hexdigest()
        # The reference's final token is represented only by the sequence digest.
        r = assess([tokens]*4, [[1, 2], [1, 3], [0, 2], [1, 2]], ["a", "b", "c", digest], [digest]*4)
        self.assertEqual(r["shared_prefix_tokens"], [2, 1, 0, 3])
        self.assertEqual((r["matched"], r["first_token_matches"]), (1, 3))


class EvidenceTest(unittest.TestCase):
    """Simulated commitments test metadata validation, without a model or CUDA."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        p = patch.object(evidence, "N", 16*40)
        p.start()
        self.addCleanup(p.stop)
        self.kp = dict(keys={k: spec.derive(bytes(32), k) for k in spec.KEY_NAMES})
        self.build()

    def build(self, *, skip_reset=False, gate=14000, bad_root=False, inject=False):
        sched = Schedule("prefill", 0, 40)
        prev = bytes(32)
        w = witness.Witness(bytes(32), prev, m=0, layout=bytes(32), test=False)
        ledger = np.zeros((evidence.N, 32), np.uint8)
        f = BytesIO()
        roots, offsets = [], [0]
        for q in range(30):
            t = q+1
            ev = event(t, [q-1] if q else [], [[q, 0, t]], [[q, 0, 4]])
            sessions = []
            if inject and t == 30:
                # The running step receives one block of prompt KV, then writes 4 rows after it.
                ev = event(t, [q-1], [[q, 0, t], [q, 1, t+1]], [[q, 16, 4]], [[q, 0, 16]])
                sessions = {q: SimpleNamespace(prior=16, prompt=np.arange(20))}
            s = sched.make(ev, sessions, np.arange(4))
            if t == 29 and skip_reset:
                s.rs = s.rs[:0]
            w.schedule(t, 0, s.announcement(self.kp, prev))
            if t == 30:
                w.issue()
                w.reply(0, 29, gate, bytes(32))
            s.records = bytes([t])*32*len(s.rows)
            ledger[s.rs] = 0
            ledger[s.rows[:, 3]] = t
            root = blake3.blake3(ledger, key=self.kp["keys"]["led"]).digest()
            if bad_root and t == 28:
                root = bytes(32)
            roots.append(root)
            prev = s.commit(self.kp, prev, root)
            w.commit(t, prev)
            offsets.append(s.write(f))
        self.steps = self.path / "steps.bin"
        self.steps.write_bytes(f.getvalue())
        (self.path / "roots.bin").write_bytes(b"".join(roots))
        np.array(offsets, dtype="<u8").tofile(self.path / "index.bin")
        self.log, self.receipt = witness_log.seal(w.entries)
        self.offsets = offsets

    def audit(self, chunk=0, plan=None):
        from cut import legal_gates
        gates = legal_gates(plan, engine.LAYERS, engine.BATCH) if plan else None
        st = read_witness(self.log, self.receipt, gates)
        return Window(self.path, st, st["challenges"][0], self.kp, "prefill", chunk, plan)

    def test_bounded(self):
        # Even unreadable data before the lookback must not force replay from genesis.
        with self.steps.open("r+b") as f:
            f.write(bytes(self.offsets[9]))
        w = self.audit()
        self.assertEqual((w.keep, w.first, w.end, w.active, w.stale), ({27, 28, 29}, 28, 30, 4, 4))

    def test_invalid_transcript(self):
        with self.assertRaises(spec.Reject):
            read_witness(self.log, "a"*64)
        self.build(gate=14500)
        with self.assertRaisesRegex(spec.Reject, "impossible gate"):
            self.audit()

    def test_combined_positions(self):
        chunk = engine.INGRESS_CHUNK
        reset = combined.RESET_BASE + 1
        self.assertEqual(combined.layers_written(reset), 0)
        self.assertEqual(combined.label(reset), "reset")
        for gid, done in ((reset, (4, 0)), (1, (4, 16)), (804, (4, 16)), (-1, (4, 16))):
            self.build(gate=gid, inject=True)
            w = self.audit(chunk, combined.PLAN)
            self.assertEqual((w.resets_done, w.incoming_done), done)
        for gid in (reset+1, 2, 803):
            self.build(gate=gid, inject=True)
            with self.assertRaisesRegex(spec.Reject, "impossible gate"):
                self.audit(chunk, combined.PLAN)
        for slots in (65, 8192, engine.BLOCKS * engine.BS):
            for start, width, prior in ((reset, 64, 0),
                                        (1, combined.ingress_width(slots, chunk), slots)):
                n = -(-slots // width)
                self.assertLessEqual(start + n, combined.RESET_IDS.stop if start == reset else 804)
                for k in (0, n - 1):
                    done = min(slots, (k + 1) * width)
                    self.assertEqual(combined.before_layer(start+k, slots, slots, chunk),
                                     (done, 0) if start == reset else (prior, done))
        self.assertEqual(combined.label(804), "QKV")
        self.assertEqual(combined.label(803), "incoming KV")
        self.assertEqual(combined.label(1803), "down")

    def test_ingress_gates(self):
        # Gate k of the running step's incoming KV follows its k-th chunk of received rows (engine.py).
        self.assertEqual(engine.chunks(600, 256), [(0, 256), (256, 512), (512, 600)])
        self.assertEqual(engine.chunks(600, 0), [(0, 600)])
        self.assertEqual(list(engine.ingress_gates(600, 256)), [1, 2, 3])
        self.assertEqual(list(engine.ingress_gates(600, 0)), [])
        self.assertEqual(engine.ingress_gates(16 * 2000, 16), range(1, 1000))
        # Several received requests: every row exactly once, in announced order, chunk by chunk.
        for lengths, chunk in (([48, 32, 16], 32), ([48, 32, 16], 0), ([16], 64), ([], 32), ([64, 16], 16)):
            rows = [(p, i) for k, pieces in engine.chunk_pieces(lengths, chunk) for p, lo, hi in pieces
                    for i in range(lo, hi)]
            self.assertEqual(rows, [(p, i) for p, n in enumerate(lengths) for i in range(n)])
            for k, pieces in engine.chunk_pieces(lengths, chunk):
                self.assertTrue(0 < sum(hi - lo for _, lo, hi in pieces) <= (chunk or sum(lengths)))
        self.build(gate=1)
        with self.assertRaisesRegex(spec.Reject, "impossible gate"):
            self.audit(16)          # no received rows in the running step
        self.build(gate=1, inject=True)
        self.audit(16)
        with self.assertRaisesRegex(spec.Reject, "impossible gate"):
            self.audit(0)           # the run states no chunks
        self.build(gate=2, inject=True)
        with self.assertRaisesRegex(spec.Reject, "impossible gate"):
            self.audit(16)          # one chunk only
        self.build(gate=1000, inject=True)
        self.audit(16)

    def test_changed_record(self):
        with self.steps.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"x")
        with self.assertRaisesRegex(spec.Reject, "commit"):
            self.audit()

    def test_consistently_committed_errors(self):
        self.build(skip_reset=True)
        with self.assertRaisesRegex(spec.Reject, "age rule"):
            self.audit()
        self.build(bad_root=True)
        with self.assertRaisesRegex(spec.Reject, "ledger root"):
            self.audit()


if __name__ == "__main__":
    unittest.main()
