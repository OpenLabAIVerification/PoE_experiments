"""Record the reduced operator memchecks from their private logs without exposing a machine ID."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import offline
import rowmeta

CASES = ("fa/eagercheck01", "vocab/maskcheck01", "fused/bindcheck01")


def inspect(path):
    out = []
    for stem in CASES:
        ref = offline.BASE/"results/coverage_lab"/(stem+".json")
        row = json.loads(ref.read_bytes())
        log = path/(stem+".log")
        text = log.read_text()
        job = row["meta"]["job_id"]
        errors = re.findall(r"ERROR SUMMARY: (\d+) errors?", text)
        if (not row["check"] or not all(c["exact"] for c in row["cases"]) or errors != ["0"]
                or text.splitlines()[0] != "job "+job or "saved "+job not in text):
            raise ValueError(f"unconfirmed sanitizer log for {stem}")
        out.append(dict(stem=stem, job_id=job, log_sha256=rowmeta.sha256(log),
                        operator=row["operator"], cases=len(row["cases"]), errors=int(errors[0])))
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("logs", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    files = [offline.__file__, rowmeta.__file__, *[offline.BASE/"results/coverage_lab"/(k+".json") for k in CASES]]
    meta = offline.start(__file__, "<LOGS> <OUT>", files)
    data = inspect(a.logs)
    offline.save(a.out, meta, __file__, files, checks=data)
    for row in data:
        print(row["job_id"], row["operator"], row["cases"], "cases", row["errors"], "errors")
