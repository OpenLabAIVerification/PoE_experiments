"""Recompute every timing reply on a local GPU. Independently emulate selected full challenges."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from hbm32.engine import AUDIT, RECIPES, Engine, fixture
from hbm32.memory import Meter
from hbm32.placement import MappedImage
from hbm32.reference import emulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    a = parser.parse_args()
    if a.out.exists() or (a.skip_gpu and not a.cpu):
        raise ValueError("use a new path and at least one check")
    data = [json.loads(line) for line in a.data.read_bytes().splitlines()]
    head = data[0]
    if head["type"] != "plan" or data[-1]["type"] != "complete":
        raise ValueError("incomplete run")
    root, blind = bytes.fromhex(head["root"]), bytes.fromhex(head["blind"])
    rows = [r for r in data if r["type"] == "trial"]
    n = head["nbytes"]
    if len(set(r["nonce"] for r in rows)) != len(rows):
        raise ValueError("repeated nonce")
    out = dict(sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(), trials=len(rows))
    if not a.skip_gpu:
        m = Meter()
        with MappedImage(n, [], "tail") as buf:
            fixture(buf.base, n)
            eng = Engine(n, blind, direct=buf, max_records=AUDIT.records)
            start = perf_counter()
            for i, r in enumerate(rows):
                rec = RECIPES[r["label"]]
                if rec.header(n).hex() != head["header"][r["label"]]:
                    raise ValueError("geometry")
                got = eng.run(rec, root, bytes.fromhex(r["nonce"]), read=r["read"], schedule=False)
                if got["answer"] != r["answer"]:
                    raise ValueError(f"mismatch at row {i}")
                if not i % 500:
                    print("matched", i + 1, round(perf_counter() - start, 2))
            out["gpu"] = dict(
                info=m.info,
                matches=len(rows),
                seconds=perf_counter() - start,
                read_controls=sum(r["read"] for r in rows),
            )
    if a.cpu:
        out["cpu"] = []
        keys = sorted({(d["label"], d["read"]) for d in rows})
        for label, read in keys:
            i = next(i for i, d in enumerate(rows) if d["label"] == label and d["read"] == read)
            r = rows[i]
            start = perf_counter()
            got = emulate(RECIPES[label], n, root, bytes.fromhex(r["nonce"]), blind, read=read)
            if got["answer"] != r["answer"]:
                raise ValueError(f"CPU mismatch at row {i}")
            item = dict(
                trial_index=i,
                label=label,
                read=read,
                seconds=perf_counter() - start,
                records=len(got["records"]) // 16,
                answer=got["answer"],
            )
            out["cpu"].append(item)
            print(item)
    a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
