"""GPU check of live/seedfill.py against reset_lab's CPU oracle, at reduced size (run under compute-sanitizer first).

A pool of 5 slots, a digest array of 2 blocks (2,048 entries) and a pad of 3 blocks: every byte after setup, KV
resets, and digest-array entry resets that cross a block boundary. Use live/job.sh <gpu> python live/seedfill_test.py.
"""
from pathlib import Path
import sys

import numpy as np
import torch

import seedfill

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reset_lab"))
from check import slot_ref  # noqa: E402  (reset_lab's CPU oracle: one slot of 4 bf512 blocks, logical order)


def linear_ref(key, nbytes):
    """A linear region's bytes: block b is the butterfly over cells 512 b .. 512 b + 511, which is slot_ref's block
    b % 4 of slot b // 4 (bf512 does not depend on the pool's slot count)."""
    slots = -(-nbytes // seedfill.lab.SLOT_BYTES)
    return np.frombuffer(b"".join(slot_ref(key, "bf512", s, slots) for s in range(slots))[:nbytes], np.uint8)


def main():
    slots = 5
    seed = bytes(range(32))
    keys = {k: seedfill.region_key(seed, k) for k in seedfill.REGIONS}
    kv = torch.empty((64, slots, 2048), dtype=torch.uint8, device="cuda")
    hid = torch.empty((2 * seedfill.PER_BLOCK, 8), dtype=torch.int32, device="cuda")
    pad = torch.empty(3 * seedfill.BLOCK, dtype=torch.uint8, device="cuda")
    f = seedfill.SeedFiller(kv, hid).bind(seed, pad)
    f.setup()
    f.warm()
    want_kv = np.frombuffer(b"".join(slot_ref(keys["kv"], "bf512", s, slots) for s in range(slots)),
                            np.uint8).reshape(slots, 64, 2048).transpose(1, 0, 2)
    want_hid = linear_ref(keys["hid"], hid.nbytes).reshape(-1, 32)
    want_pad = linear_ref(keys["pad"], pad.nbytes)
    torch.cuda.synchronize()
    np.testing.assert_array_equal(kv.cpu().numpy(), want_kv)
    np.testing.assert_array_equal(hid.cpu().numpy().view(np.uint8), want_hid)
    np.testing.assert_array_equal(pad.cpu().numpy(), want_pad)
    assert not np.array_equal(want_hid[:16].reshape(-1), want_pad[:512]), "regions must differ"

    kv.fill_(23)
    sel = np.array([0, 2, slots - 1], np.int32)
    f.reset(sel[:0])
    f.reset(sel)
    target = np.full_like(want_kv, 23)
    target[:, sel] = want_kv[:, sel]
    torch.cuda.synchronize()
    np.testing.assert_array_equal(kv.cpu().numpy(), target)

    # At each intermediate gate only the corresponding prefix may have changed.
    kv.fill_(23)
    observed = []
    def on_gate(k):
        observed.append(k)
        partial = np.full_like(want_kv, 23)
        partial[:, sel[:2*k]] = want_kv[:, sel[:2*k]]
        np.testing.assert_array_equal(kv.cpu().numpy(), partial)

    f.gated_reset(sel[:0], 2, on_gate)
    f.gated_reset(sel, 2, on_gate)
    assert observed == [1, 2]
    hid.fill_(0x17171717)
    rs = np.array([0, 1, 3, 1020, 1021, 1022, 1023, 1024, 1025, 2047], np.int32)
    assert len(seedfill.units(rs)) == 5
    f.entries(rs)
    f.entries(np.array([5, 6], np.int32))      # a second list right after: the pinned buffer waits for the copy
    torch.cuda.synchronize()
    got = hid.cpu().numpy().view(np.uint8)
    done = np.r_[rs, 5, 6]
    np.testing.assert_array_equal(got[done], want_hid[done])
    rest = np.setdiff1d(np.arange(len(got)), done)
    assert (got[rest] == 0x17).all()

    for bad in ([0, 0], [1, 0], [-1], [slots]):
        try:
            f.reset(np.asarray(bad, np.int32))
        except ValueError:
            continue
        raise AssertionError(bad)
    rec = seedfill.record(seed, [dict(kind=k, idx=0, lo=0, hi=x.nbytes, key="x", tag=0)
                                 for k, x in (("kv", kv), ("hid", hid), ("pad", pad))])
    assert rec["seed"] == seed and rec["method"] == "bf512" and "key" not in rec["regions"][0]
    print("seedfill OK: setup, KV resets, digest-array entries across blocks, record")


if __name__ == "__main__":
    import argparse
    import json
    import os
    import rowmeta
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    files = rowmeta.src_files() + seedfill.SOURCES + [seedfill.HERE.parent / "reset_lab/filler.py"]
    meta = rowmeta.meta(__file__, extra_files=files)
    meta.update(board=os.getenv("POE_BOARD_LABEL"), job_id=os.getenv("POE_JOB_ID"))
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
    if opt.out:
        with opt.out.open("x") as f:
            json.dump(dict(complete=True, meta=rowmeta.recheck(meta, __file__, files)), f, indent=2)
