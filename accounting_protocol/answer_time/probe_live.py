"""Instrument the same warmed worker with device clock samples and CPU scheduling observations."""
from contextlib import contextmanager
import os
import sys

import cycles
import monitor
import rowmeta

import warm


def main():
    os.umask(0o077)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    original = cycles.install()
    options = []
    if "--witness" in sys.argv:
        import witness_clock
        witness_clock.install(online)
        options.append("--witness")
        sys.argv.remove("--witness")
    if "--limit" in sys.argv:
        import limit
        limit.apply()
        options.append("--limit")
        sys.argv.remove("--limit")

    class Observed(online.Online):
        @contextmanager
        def installed(self):
            with monitor.observe(self.out):
                with super().installed() as live:
                    yield live
            cycles.save(self, self.out)

    online.Online = Observed
    old_files, old_meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: old_files() + [__file__, cycles.instrument.HEADER]

    def meta(*args, **kwargs):
        m = old_meta(*args, **kwargs)
        entry = " ".join(["answer_time/probe_live.py", *options, ""])
        m["command"] = m["command"].replace("tails/warm.py ", entry, 1)
        m.update(original=original, trace=False, limit="--limit" in options, witness_clock="--witness" in options)
        return m

    rowmeta.meta = meta
    warm.main()


if __name__ == "__main__":
    main()
