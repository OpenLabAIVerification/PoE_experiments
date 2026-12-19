"""Two-block placement control on the original responder. No clock probes or extra listener markers."""
import hashlib
import json
import os
from pathlib import Path
import sys

import limit
import responder
import responder_p2
import rowmeta

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tails"))


def install():
    marker = "// ------------------------------------------------------------------------- host side"
    body = responder.source(True).split(marker)[0]
    original = responder.digest(True)
    limit.apply()
    if responder.source(True).split(marker)[0] != body:
        raise ValueError("device source changed")
    return dict(original=original, limit=True, reservation=limit.DYNAMIC,
                device_sha256=hashlib.sha256(body.encode()).hexdigest())


def check(config, path):
    import responder_test
    files = rowmeta.src_files() + [responder_p2.CHAIN, BASE/"live/job.sh"]
    meta = rowmeta.meta(__file__, ["--check-graph", "<OUT>"], files)
    meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                command="compute-sanitizer --tool memcheck --error-exitcode 86 python -u " + meta["command"],
                responder_sha256=responder.digest(True), **config)
    out = responder_test.kernels(p2=True)
    out.update(meta=rowmeta.recheck(meta, __file__, files))
    with path.open("x") as f:
        print(json.dumps(out, indent=2), file=f)
    print("Original device code, limited launch. CPU checks passed.", flush=True)


def main():
    os.umask(0o077)
    config = install()
    if sys.argv[1] == "--check-graph":
        check(config, Path(sys.argv[2]))
        return
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import warm
    old_meta, files = rowmeta.meta, rowmeta.src_files
    rowmeta.src_files = lambda: files()+[__file__, responder_p2.CHAIN]

    def meta(*args, **kwargs):
        m = old_meta(*args, **kwargs)
        m["command"] = m["command"].replace("tails/warm.py ", "answer_time/launch.py ", 1)
        m.update(config)
        return m

    rowmeta.meta = meta
    warm.main()


if __name__ == "__main__":
    main()
