"""Opt-in startup control for live/serve.py. No extra tracing or changes to the protocol.

Exercise both commit entry points. For the combined decoder, also warm the
batches reached in the demo. Pass the ordinary live/serve.py arguments.
"""
import os
from pathlib import Path
import re

import probe
import rowmeta
import serve
import workload


def main():
    os.umask(0o077)
    args = serve.args()
    if not args.combined or args.quick or args.eager_modules:
        raise ValueError("use a full combined live run with default module loading")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online

    class Warm(online.Online):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            probe.prime(self, "both")
    online.Online = Warm

    original = workload.workload
    def workload_with_warmup(unit, count, entries, tokens, quick=False):
        if quick and unit == "decode":
            count = min(args.requests, 25)
        return original(unit, count, entries, tokens, quick)
    workload.workload = workload_with_warmup

    policy = "default"
    maps = Path("/proc/self/numa_maps")
    if maps.exists():
        with maps.open() as f:
            if re.fullmatch(r"bind:\d+", next(f).split()[1]):
                policy = "bound"
    meta, files = rowmeta.meta, rowmeta.src_files
    rowmeta.src_files = lambda: files() + [__file__]
    def metadata(script, argv, extra_files):
        m = meta(__file__, argv, extra_files+[script])
        prefix = "numactl --membind=<NODE> " if policy=="bound" else ""
        m.update(command=prefix+"python "+m["command"], prime="both", memory_policy=policy)
        return m
    rowmeta.meta = metadata
    serve.run(args)


if __name__ == "__main__":
    main()
