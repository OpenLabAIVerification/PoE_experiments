"""Diagnostic only. Join every first-pass block stamp to a marked projection.

Use with an 8,192 row prefill cap and the same model and bank as the demo.
Retain a separate progress vector per ping-pong dispatch. Download only
after serving. Warmup can use a single larger, reusable progress vector.
"""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import numpy as np
import torch

import feed
import gemm_stop
import relay
import repeat_gemm
import rowmeta

WORDS = 1536
CAPACITY = 60 * 128


class Stamps(feed.Progress):
    def __init__(self):
        super().__init__()
        self.records = torch.zeros((CAPACITY, WORDS), dtype=torch.int32, device="cuda")
        self.slots = self.records.unbind()
        self.keys = []

    @contextmanager
    def trace(self):
        dispatch = repeat_gemm.Repeat.project

        def stamp(obj, out, a, b, sa, sb, gid, ptr, progress, **kwargs):
            m = a.shape[0]
            if repeat_gemm.schedule(m, gid) == "pp":
                assert self.step > 0 and m == 8192
                progress = self.slots[len(self.keys)]
                self.keys.append((self.step, gid))
            return dispatch(obj, out, a, b, sa, sb, gid, ptr, progress, **kwargs)

        with patch.object(repeat_gemm.Repeat, "project", stamp), super().trace():
            yield

    def write(self, folder):
        super().write(folder)
        assert len(self.keys) == len(set(self.keys)) == 59 * 128
        data = self.records[:len(self.keys)].cpu().numpy()
        assert (data[:, 253] == 255).all() and (data[:, 255] == 0).all()
        assert (data[:, 254] > 0).all()
        with (folder / "admission.npz").open("xb") as f:
            np.savez(f, keys=np.array(self.keys, dtype=np.int64), data=data)
        print("Saved", len(self.keys), "first-pass grids", flush=True)


def main():
    if sys.argv[1] not in ("first", "last"):
        raise ValueError("specify relay position")
    position = sys.argv.pop(1)
    relay.install(position, trace=True)
    init = gemm_stop.Projections.__init__
    files, recheck = rowmeta.src_files, rowmeta.recheck

    def sized(obj, *args, **kwargs):
        init(obj, *args, **kwargs)
        if obj.repeat is not None:
            obj.progress = torch.zeros(WORDS, dtype=torch.int32, device="cuda")

    def done(meta, *args, **kwargs):
        assert "answer_time/feed.py" in meta["command"]
        meta["command"] = meta["command"].replace("answer_time/feed.py", "answer_time/relay_live.py " + position)
        meta.update(admission_relay=position, progress_bytes=CAPACITY * WORDS * 4)
        return recheck(meta, *args, **kwargs)

    with (patch.object(gemm_stop.Projections, "__init__", sized),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", done), patch.object(feed, "Progress", Stamps)):
        feed.main()


if __name__ == "__main__":
    main()
