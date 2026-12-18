"""Repeat a completed prefill forward before the exact same pre-commit reply.

This diagnostic is specific to the two sampled gate -1 replies from pl2.
Every additional forward reuses the verifier's original request and slot
tables. Compare every hidden row afterward, outside the timed interval.
"""
import sys
import time
from unittest.mock import patch

import torch

import condition
import rowmeta

ARMS = ("copy", "steady", "forward", "rested")
RECOVERY_US = (0, 250, 1000, 3000, 10000, 50000)


def main():
    if sys.argv[sys.argv.index("--selection")+1] != "pl2":
        raise ValueError("use --selection pl2")
    recovery = "--sampled" not in sys.argv
    waits = {f"us{us}": us for us in RECOVERY_US}
    # condition.trials omits the final, post-submit stall control when unprobed.
    arms = tuple(waits) + ("stall",) if recovery else ARMS
    actual = []
    old_step = condition.replay.replay_step
    current = {}
    counts = dict(forwards=0, matched=0, tokens=0)
    files, recheck = rowmeta.src_files, rowmeta.recheck

    def replay_step(image, model, s, tables, parts, challenges, answer):
        chosen = [c for c in challenges if c["cid"] in condition.CASES["pl2"]]
        if not chosen:
            return old_step(image, model, s, tables, parts, challenges, answer)
        challenge, = chosen
        assert challenge["gate"] == -1 and challenge["T"]+1 == s.t
        forward = model.forward

        def remember(rows, mapping):
            assert not current
            hidden = forward(rows, mapping)
            current.update(call=lambda: forward(rows, mapping), expected=hidden.cpu(), n=len(rows))
            return hidden

        with patch.object(model, "forward", remember):
            hidden = old_step(image, model, s, tables, parts, challenges, answer)
        assert torch.equal(hidden.cpu(), current["expected"])
        current.clear()
        return hidden

    class Prelude(condition.Prelude):
        def before(self, arm):
            self.hidden = None
            self.start.record()
            if arm == "copy":
                for _ in range(1536):
                    self.c.copy_(self.a)
            elif arm == "steady":
                for _ in range(1024):
                    torch.mm(self.a, self.b, out=self.c)
            else:
                assert (arm in ("forward", "rested") or arm in waits) and current
                self.hidden = current["call"]()
                counts["forwards"] += 1
                counts["tokens"] += current["n"]
                if recovery:
                    torch.cuda.current_stream().synchronize()
                    start = time.monotonic_ns()
                    if waits[arm]:
                        time.sleep(waits[arm] * 1e-6)
                    actual.append(time.monotonic_ns() - start)
                elif arm == "rested":
                    torch.cuda.current_stream().synchronize()
                    time.sleep(0.050)
            self.c.copy_(self.b)
            self.c.copy_(self.a)
            self.end.record()
            self.end.synchronize()
            return time.monotonic_ns()

        def elapsed_ns(self):
            if self.hidden is not None:
                assert torch.equal(self.hidden.cpu(), current["expected"])
                counts["matched"] += 1
                self.hidden = None
            return super().elapsed_ns()

    def finish(meta, *args, **kwargs):
        assert counts["matched"] == counts["forwards"] > 0
        if recovery:
            assert len(actual) == counts["forwards"]
            counts.update(requested_us=waits, actual_ns=actual)
        meta.update(command=meta["command"].replace("answer_time/condition.py", "answer_time/history.py", 1),
                    repeated_prefill=counts)
        return recheck(meta, *args, **kwargs)

    with (patch.object(condition.replay, "replay_step", replay_step),
          patch.object(condition, "Prelude", Prelude), patch.object(condition, "ARMS", arms),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", finish)):
        condition.main()


if __name__ == "__main__":
    main()
