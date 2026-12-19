"""CPU-only framing test for a challenge in flight at session close.

Use the actual witness subprocess and its explicit test schedule. No GPU,
model or replay. Frames carry placeholder commitments and response bytes.
"""
from pathlib import Path
import select
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import witness
import witness_log
import witness_proc


class Shutdown(unittest.TestCase):
    def exchange(self, reply):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"witness.log"
            link = witness_proc.Link(path, bytes(32), layout=bytes(32), m=0, gaps=[100_000_000], reader=False)
            try:
                link.schedule(1, 0, bytes(32))
                link.commit(1, bytes(32))
                self.assertTrue(select.select([link.socket], [], [], 5)[0])
                if reply:
                    self.assertEqual(witness_proc.recv(link.socket, 1), b"N")
                    cid, _, _ = witness.NONCE.unpack(witness_proc.recv(link.socket, witness.NONCE.size))
                    link.reply(cid, 1, None, bytes(32))
            finally:
                link.close()
            entries = witness_log.read(path)
            self.assertEqual([r["type"] for r in entries[:5]], ["plan", "genesis", "sched", "commit", "nonce"])
            return witness_log.state(entries)

    def test_close_with_nonce_waiting(self):
        state = self.exchange(False)
        self.assertEqual((state["T"], state["pending"]), (1, 0))
        self.assertIsNone(state["open"]["reply"])
        self.assertFalse(state["open"]["missed"])

    def test_reply_then_close(self):
        state = self.exchange(True)
        self.assertEqual((state["T"], state["pending"]), (1, 0))
        self.assertIsNone(state["open"])
        self.assertIsNotNone(state["challenges"][0]["reply"])


if __name__ == "__main__":
    unittest.main()
