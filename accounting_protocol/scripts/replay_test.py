"""CPU test of the metadata replay (src/vllm_obs/replay.py) on the event shapes vLLM produces.

  python replay_test.py [ROW.json]          (ROW.json: a result row, every case and how it was made)

The case that matters: vLLM hashes a block when it allocates it, so a request scheduled later in the same step can take
a prefix hit on a block that an earlier request binds fresh and fills in that step (vllm/v1/core/kv_cache_manager.py,
allocate_slots: cache_blocks up to num_computed + num_new tokens). Without the same-step rule the replay rejects
that step ("only a complete existing prefix can be shared"). The other cases pin what must stay rejected and what already passed.
Case 11 (requirement G1) checks coverage.py's integration on the replay: KV headroom (filler, never written) and the
remainder (where an emulation's pad would sit) are counted in the non-weight total and never credited.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vllm_obs.coverage import ROW, integrate, trace_intervals  # noqa: E402
from vllm_obs.replay import Replay, TraceError  # noqa: E402
import rowmeta  # noqa: E402

FILES = rowmeta.src_files()                 # src/*.py and the src/vllm_obs modules imported
M0 = rowmeta.meta(__file__, extra_files=FILES)      # hashes at the start; checked again when the row is written
CHECKS = []

HEADER = dict(format="kvtrace1", blocks=8, block_size=16, layers=64, kv_heads=8, head_dim=128, element_bytes=2)


def ev(step, release=(), bind=(), write=()):
    return dict(step=step, us=step, release=list(release), bind=[list(b) for b in bind], clear=[], restore=[],
                write=[list(w) for w in write])


def run(events):
    r = Replay(dict(HEADER))
    for e in events:
        r.apply(e)
    return r


def expect_ok(name, events, check=None):
    r = run(events)
    if check:
        check(r)
    CHECKS.append(dict(ok=True, what=name))
    print(f"ok      {name}")


def expect_error(name, events, text):
    try:
        run(events)
    except TraceError as e:
        assert text in str(e), (name, str(e))
        CHECKS.append(dict(ok=True, what=f"{name} (rejected: {e})"))
        print(f"ok      {name} (rejected: {e})")
        return
    raise AssertionError(f"{name}: accepted, expected TraceError '{text}'")


def owners(r, slots):
    return [tuple(int(x) for x in r.owners[s]) for s in slots]


def main():
    # 1. Same-step hit on a block bound fresh and filled in the same step (vLLM does this; the bug)
    def chk1(r):
        assert owners(r, [0, 15]) == [(1, 1, 0), (1, 1, 15)]              # block 0: written by request 1 in step 1
        assert r.active[0:16].all() and r.active[16:26].all()               # request 1's two blocks
        assert owners(r, [32, 41]) == [(1, 2, 16), (1, 2, 25)]             # request 2 wrote its block 2 from pos 16
        assert r.active[32:42].all() and not r.active[42:48].any()
        assert r._refs[0][1] == {1, 2}
    expect_ok("same-step hit on a block filled fresh in that step", [
        ev(1, bind=[(1, 0, 0), (1, 1, 1), (2, 0, 0), (2, 1, 2)], write=[(1, 0, 26), (2, 16, 10)])], chk1)

    # 2. The writer bound the block in an earlier step and completes it in the step of the hit
    def chk2(r):
        assert owners(r, [0, 9, 10, 15]) == [(1, 1, 0), (1, 1, 9), (2, 1, 10), (2, 1, 15)]
        assert r.active[0:21].all() and owners(r, [32]) == [(2, 2, 16)]
    expect_ok("same-step hit on a partial block that its writer completes in that step", [
        ev(1, bind=[(1, 0, 0)], write=[(1, 0, 10)]),
        ev(2, bind=[(1, 1, 1), (2, 0, 0), (2, 1, 2)], write=[(1, 10, 11), (2, 16, 3)])], chk2)

    # 3. Several blocks, one completed earlier and one in the same step, hit by a third request
    expect_ok("hit on an old complete block and a same-step block together", [
        ev(1, bind=[(1, 0, 0), (1, 1, 1)], write=[(1, 0, 20)]),
        ev(2, bind=[(3, 0, 0), (3, 1, 1), (3, 2, 2)], write=[(1, 20, 12), (3, 32, 5)])])

    # 4. Ordinary prefix hit across steps (passed before the fix too)
    expect_ok("hit on a block completed in an earlier step", [
        ev(1, bind=[(1, 0, 0), (1, 1, 1)], write=[(1, 0, 20)]),
        ev(2, bind=[(2, 0, 0), (2, 1, 2)], write=[(1, 20, 1), (2, 16, 4)])])

    # 5. Preemption and resume with a hit on its own old block, then the resumed request writes on
    expect_ok("preempted request resumes with a hit on its old complete block", [
        ev(1, bind=[(1, 0, 0), (1, 1, 1)], write=[(1, 0, 20)]),
        ev(2, release=[1]),
        ev(3, bind=[(1, 0, 0), (1, 1, 3)], write=[(1, 16, 5)])])

    # 6. Must stay rejected: the hit block is not completed by its writer in that step
    expect_error("same-step hit on a block its writer leaves partial", [
        ev(1, bind=[(1, 0, 0), (2, 0, 0), (2, 1, 2)], write=[(1, 0, 10), (2, 16, 3)])], "prefix")

    # 7. Must stay rejected: two holders of a same-step shared block both write it
    expect_error("two holders write the same shared block", [
        ev(1, bind=[(1, 0, 0), (2, 0, 0)], write=[(1, 0, 16), (2, 0, 16)])], "shared")

    # 8. Must stay rejected: a holder from an earlier step shares the block while another request writes it
    expect_error("write into a block held by another request since an earlier step", [
        ev(1, bind=[(1, 0, 0), (1, 1, 1)], write=[(1, 0, 20)]),
        ev(2, bind=[(2, 0, 0), (2, 1, 2)], write=[(2, 16, 1)]),
        ev(3, bind=[(3, 0, 0)], write=[(3, 0, 16)])], "")                 # any TraceError

    # 9. Must stay rejected: a hit on a block nobody wrote
    expect_error("hit on an unwritten block", [
        ev(1, bind=[(1, 0, 0), (2, 0, 0), (2, 1, 2)], write=[(2, 16, 3)])], "prefix")

    # 10. Must stay rejected: the sharer writes inside the shared block (its write starts before the hit ends)
    expect_error("sharer writes inside a same-step shared block", [
        ev(1, bind=[(1, 0, 0), (2, 0, 0)], write=[(1, 0, 16), (2, 8, 4)])], "prefix")

    # 11. G1: filler and pad get no credit. 128 slots: request 1 writes 20 (step 1), is released (step 2: its slots
    # inactive), request 2 writes 4 (step 3); the rest stays headroom. Remainder: a 64-row "pad" plus 3 rows the
    # workspace does not cover; workspace of 3 rows, each step declares its activation bytes.
    evs = [ev(1, bind=[(1, 0, 0), (1, 1, 1)], write=[(1, 0, 20)]), ev(2, release=[1]),
           ev(3, bind=[(2, 0, 3)], write=[(2, 0, 4)])]
    W_, ws, pad = 1000 * ROW, 3 * ROW, 64 * ROW
    cap = W_ + 128 * ROW + ws + pad
    act = [ROW, 2 * ROW, 0]
    iv, counts, _ = trace_intervals(evs, act, [1, 1, 1], dict(HEADER))
    assert counts == [(20, 0, 108), (0, 20, 108), (4, 20, 104)], counts
    g = integrate(iv, 3, dict(slots=128, weights=W_), cap, workspace=ws)
    m, f = g["mean_bytes"], g["fraction_of_nonweight"]
    assert m["credited"] == m["active"] + m["stale"] + m["activation"]
    assert m["initial"] == (108 + 108 + 104) * ROW / 3 and m["other"] == pad
    assert m["workspace_unused"] == (2 * ROW + ROW + 3 * ROW) / 3
    parts = ("active", "stale", "activation", "workspace_unused", "initial", "other")
    assert abs(sum(f[k] for k in parts) - 1) < 1e-12 and g["nonweight"] == cap - W_
    assert abs(f["credited"] + f["initial"] + f["workspace_unused"] + f["other"] - 1) < 1e-12
    # nothing written and nothing declared: all of it filler, headroom and pad, none of it credited
    g0 = integrate([(0, 1, 0, 0, 128, 0)], 1, dict(slots=128, weights=W_), cap, workspace=ws)
    assert g0["mean_bytes"]["credited"] == 0 and g0["mean_bytes"]["initial"] == 128 * ROW
    assert abs(g0["fraction_of_nonweight"]["initial"] + g0["fraction_of_nonweight"]["other"]
               + g0["fraction_of_nonweight"]["workspace_unused"] - 1) < 1e-12
    CHECKS.append(dict(ok=True, what=f"G1: KV headroom ({100 * f['initial']:.1f}% of non-weight) and the remainder "
                                     f"with the pad ({100 * f['other']:.1f}%) in the non-weight total, not credited "
                                     f"(credited {100 * f['credited']:.1f}% = KV active + inactive + declared "
                                     f"activation)"))
    print("ok      " + CHECKS[-1]["what"])
    print("replay_test: all cases pass")
    if len(sys.argv) > 1:              # result file (every assert above passed)
        import json
        json.dump(dict(passed=True, checks=CHECKS, meta=rowmeta.recheck(M0, __file__, FILES)), open(sys.argv[1], "w"),
                  indent=1)


if __name__ == "__main__":
    main()
