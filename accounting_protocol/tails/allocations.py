"""Export only allocator warning counts and sizes from the private confirmation and verifier logs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PREFIX = "memory allocation failed with OOM"
SIZES = re.compile(r"trying to allocate (\d+) bytes \(free: (\d+), total: (\d+)\)")


def collect(logs, rows):
    jobs = {}
    for kind in ("confirm", "audits"):
        for role in ("pf1", "df1"):
            row = json.loads((rows / kind / f"{role}.json").read_bytes())
            key = ("audit-" if kind=="audits" else "") + role
            lines = (logs / f"{key}.log").read_text().splitlines()
            job = row["meta"]["job_id"]
            if lines[0] != "job " + job:
                raise ValueError("log and row differ")
            warnings = []
            for line in lines:
                if PREFIX in line:
                    attempt, free, total = map(int, SIZES.search(line).groups())
                    warnings.append(dict(requested=attempt, free=free, total=total))
            jobs[key] = dict(job_id=job, warnings=warnings)
    with (rows / "allocations.json").open("x") as f:
        out = dict(jobs=jobs, command="python tails/allocations.py <LOGS> <ROWS>",
                   derived_by=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        print(json.dumps(out, indent=2), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path)
    p.add_argument("rows", type=Path)
    args = p.parse_args()
    collect(args.logs, args.rows)
