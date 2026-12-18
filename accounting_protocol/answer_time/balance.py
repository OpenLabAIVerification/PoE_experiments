"""Test SM placement without changing the amount of shared memory.

Launch 12 warps, let eight claim lanes. The four additional warps leave
after the only block barrier. With 63 registers per thread the test H100
fits two CTAs, with room for a parked gate on the same SM.
"""
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

import cycles
import responder
import responder_p2
import rowmeta

THREADS = 384


def balanced(source):
    source = cycles.once(source, "    __syncthreads();\n  } else {\n    #pragma unroll\n    for (int k = 0; k < 8; k++) K[k]",
                         "    __syncthreads();\n    if (threadIdx.x >= 256) return;\n  } else {\n    #pragma unroll\n    for (int k = 0; k < 8; k++) K[k]")
    source = cycles.once(source, "rsp_chain<1><<<(unsigned)(nlanes / 16), 256, 0, s->st>>>",
                         f"rsp_chain<1><<<(unsigned)(nlanes / 16), {THREADS}, 0, s->st>>>")
    guard = """
  int occupancy = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, rsp_chain<1>, @SIZE@, 0)
              == cudaSuccess && occupancy == 2, "expected two blocks per SM");
""".replace("@SIZE@", str(THREADS))
    source = cycles.once(source, "  s->g[2] = 0;", "  s->g[2] = 0;" + guard)
    if "answer_resources()" in source:
        source = cycles.once(source, "&blocks, rsp_chain<1>, 256, 0)", f"&blocks, rsp_chain<1>, {THREADS}, 0)")
    return source


def apply():
    plain = responder.source

    def source(p2=False):
        if not p2:
            raise ValueError("use p2")
        return balanced(plain(p2))

    responder.source = source


def main():
    os.umask(0o077)
    sampled = "--sampled" in sys.argv
    if sampled:
        sys.argv.remove("--sampled")
    config = dict(original=responder.digest(True), threads=THREADS, active=256, sampled=sampled)
    if "--check-graph" in sys.argv:
        import responder_test
        if sampled:
            cycles.install()
        apply()
        files = rowmeta.src_files()+[responder_p2.CHAIN, cycles.instrument.HEADER, cycles.BASE/"live/job.sh"]
        args = (["--sampled"] if sampled else [])+["--check-graph", "<OUT>"]
        meta = rowmeta.meta(__file__, args, files)
        meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                    command="compute-sanitizer --tool memcheck --error-exitcode 86 python -u "+meta["command"],
                    responder_sha256=responder.digest(True), **config)
        result = responder_test.kernels(p2=True)
        result["p2"].update(threads=THREADS, active=256)
        if sampled:
            stamps, ids, attrs = cycles.read(16)
            assert len(stamps) == 10 and not len(ids)
            cycles.intervals(stamps)
            result.update(resources=attrs.tolist())
        result["meta"] = rowmeta.recheck(meta, __file__, files)
        with Path(sys.argv[2]).open("x") as f:
            print(json.dumps(result, indent=2), file=f)
        print("Checked all checkpoints and responses, threads", THREADS, "sampled", sampled, flush=True)
        return

    # Use the same surrounding worker and observers as the original runs.
    files, recheck, install = rowmeta.src_files, rowmeta.recheck, cycles.install

    def enable():
        original = install()
        apply()
        return original

    def finish(meta, *args, **kwargs):
        old = "answer_time/probe_live.py --witness" if sampled else "tails/warm.py"
        entry = "answer_time/balance.py"+(" --sampled" if sampled else "")
        assert old in meta["command"]
        meta["command"] = meta["command"].replace(old, entry)
        meta.update(config)
        return recheck(meta, *args, **kwargs)

    with (patch.object(rowmeta, "src_files", lambda: files()+[__file__, responder_p2.CHAIN]),
          patch.object(rowmeta, "recheck", finish)):
        if sampled:
            import probe_live
            sys.argv.insert(1, "--witness")
            with patch.object(cycles, "install", enable):
                probe_live.main()
        else:
            import warm
            apply()
            warm.main()


if __name__ == "__main__":
    main()
