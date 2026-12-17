"""Decode control. Exercise the larger captured graph sizes during the ordinary short-request warmup."""

import decode
import rowmeta
import workload


def main():
    usual = workload.workload
    def with_warmup(unit, count, entries, tokens, quick=False):
        if quick:
            if unit != "decode" or count != 6:
                raise ValueError("unexpected warmup")
            count = 25
        return usual(unit, count, entries, tokens, quick)
    workload.workload = with_warmup
    files, meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: files() + [__file__]
    def metadata(*a, **kw):
        m = meta(*a, **kw)
        m["command"] = m["command"].replace("tails/probe.py ", "tails/expand.py ", 1)
        return m
    rowmeta.meta = metadata
    decode.main()


if __name__ == "__main__":
    main()
