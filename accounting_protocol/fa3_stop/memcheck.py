"""Publish reduced sanitizer outcomes without local paths or machine-specific logs."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def summary(row, log):
    meta = row["meta"]
    if re.findall(r"^job (\S+)$", log, re.M) != [meta["job_id"]]:
        raise ValueError("job ID mismatch")
    errors = re.findall(r"ERROR SUMMARY: (\d+) errors?$", log, re.M)
    if "COMPUTE-SANITIZER" not in log or len(errors) != 1 or "--small" not in meta["command"].split():
        raise ValueError("expected one reduced sanitizer run")
    return dict(job_id=meta["job_id"], tool="memcheck", errors=int(errors[0]),
                host_error="Target application returned an error" in log,
                strided_view="stride(-1) must be 1 to view Float as Byte" in log,
                complete=row["complete"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("pairs", nargs="+", help="ROW=LOG")
    args = parser.parse_args()
    runs = {}
    for pair in args.pairs:
        row, log = map(Path, pair.split("=", 1))
        if row.name in runs:
            parser.error("duplicate input row")
        runs[row.name] = summary(json.loads(row.read_text()), log.read_text(errors="replace"))
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open("x") as f:
        json.dump(dict(script_sha256=h, runs=runs), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
