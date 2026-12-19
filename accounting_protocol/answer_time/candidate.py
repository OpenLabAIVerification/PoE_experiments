"""Unprobed prefill control. Two active blocks per SM, relay on the first CTA.

Same generated GEMMs as the synthetic first-relay microbenchmarks.
Use only via this entry point. The released worker is unchanged.
"""
import sys
from unittest.mock import patch

import balance
import relay
import rowmeta


def main():
    if "prefill" not in sys.argv or "--sampled" in sys.argv:
        raise ValueError("unprobed prefill only")
    relay.install("first")
    files, recheck = rowmeta.src_files, rowmeta.recheck

    def done(meta, *args, **kwargs):
        assert "answer_time/balance.py" in meta["command"]
        meta["command"] = meta["command"].replace("answer_time/balance.py", "answer_time/candidate.py")
        meta.update(admission_relay="first")
        return recheck(meta, *args, **kwargs)

    with (patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", done)):
        balance.main()


if __name__ == "__main__":
    main()
