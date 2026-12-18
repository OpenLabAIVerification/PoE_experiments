"""Instrument the same warmed worker with device clock samples and CPU scheduling observations."""
from contextlib import contextmanager
from importlib.metadata import version
import os
from pathlib import Path
import sys

import cycles
import monitor
import rowmeta

sys.path.insert(0, str(cycles.BASE / "commit_time"))
import collect
import warm


def main():
    os.umask(0o077)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    original = cycles.install()
    trace = "--trace" in sys.argv
    if trace:
        sys.argv.remove("--trace")
        lib = collect.build()

    class Observed(online.Online):
        @contextmanager
        def installed(self):
            from contextlib import nullcontext
            with monitor.observe(self.out):
                with collect.observe(lib, self.out) if trace else nullcontext():
                    with super().installed() as live:
                        yield live
            cycles.save(self, self.out)

    online.Online = Observed
    old_files, old_meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: old_files() + [__file__, cycles.instrument.HEADER, collect.CPP]

    def meta(*args, **kwargs):
        m = old_meta(*args, **kwargs)
        entry = "answer_time/clock_live.py " + ("--trace " if trace else "")
        m["command"] = m["command"].replace("tails/warm.py ", entry, 1)
        m.update(original=original, trace=trace, cupti=version("nvidia-cuda-cupti-cu12"))
        return m

    rowmeta.meta = meta
    warm.main()


if __name__ == "__main__":
    main()
