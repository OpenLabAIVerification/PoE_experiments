"""Reduced diagnostic responder test for compute-sanitizer. Compare all bytes and recompute on CPU."""
import json
import os
from pathlib import Path
import secrets
import sys

import torch

import cycles
import responder
import responder_test as rt
import rowmeta


def main():
    original = cycles.install()
    cap = "--limit" in sys.argv
    if cap:
        import limit
        limit.apply()
        sys.argv.remove("--limit")
    files = rowmeta.src_files() + [cycles.instrument.HEADER, cycles.BASE / "side_by_side/chain.cu",
                                  cycles.BASE / "live/responder_p2.py", cycles.BASE / "live/job.sh"]
    meta = rowmeta.meta(__file__, (["--limit"] if cap else []) + ["<OUT>"], files)
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command="compute-sanitizer --tool memcheck --error-exitcode 86 python -u " + meta["command"])
    print("building responder", flush=True)
    image = rt.Static(32, 256, 24, fragmented=True)
    ctl = rt.pause_words()
    probe = image.responder(ctl, p2=True)
    reference = rt.cpu_replay(image)
    print("setup checks passed", flush=True)
    nonce = secrets.token_bytes(32)
    gates = [None, 1000, 64000, -1, None, 2000]
    for i, gate in enumerate(gates):
        if i >= 4:
            nonce = secrets.token_bytes(32)
        image.ch.ck.fill_(-1)
        image.response.zero_()
        torch.cuda.synchronize()
        probe.x.answer_stall(2500 if i == 2 else 0)
        value, ns = probe.run(nonce, gate)
        ck = image.ch.ck.cpu()
        assert ns > 0 and value == image.answer(nonce, gate)
        assert torch.equal(ck, image.ch.ck.cpu())
        reference(nonce, gate, ck, value)
    probe.stop()
    records, ids, attrs = cycles.read(16)
    assert len(records) == 4 + len(gates) and len(ids) == 0
    cycles.intervals(records)
    result = dict(meta=rowmeta.recheck(meta, __file__, files), baseline=original, sampled=responder.digest(True),
                  pages=32, lanes=256, rounds=24, checked=len(gates), setup=4, samples=len(records)*16,
                  reference_checkpoints=True, reference_roots=True, resources=attrs.tolist(), limit=cap)
    with Path(sys.argv[1]).open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print("CPU replay and checkpoint check passed", len(records), "graphs", attrs.tolist(), flush=True)


if __name__ == "__main__":
    main()
