"""Extract the sanitizer's actual outcome without publishing machine-specific logs.

    python fast_start/memcheck.py OUT.json ROW.json=LOG [ROW.json=LOG ...]

Use one reduced row per invocation. Both successful and incomplete runs count.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


def summary(row, log):
    meta = json.loads(row.read_text())["meta"]
    text = log.read_text(errors="replace")
    if re.findall(r"^job (\S+)$", text, re.M) != [meta["job_id"]]:
        raise ValueError("job ID mismatch")
    errors = re.findall(r"ERROR SUMMARY: (\d+) errors?$", text, re.M)
    if "COMPUTE-SANITIZER" not in text or len(errors) != 1 or "--small" not in meta["command"]:
        raise ValueError("expected one reduced sanitizer run")
    return dict(job_id=meta["job_id"], board=meta["board"], gpu=meta["gpu"], tool="memcheck",
                command=meta["command"], row=str(row), errors=int(errors[0]),
                host_error="Target application returned an error" in text,
                duplicate_contexts="multiple values for keyword argument 'contexts'" in text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("pairs", nargs="+")
    args = parser.parse_args()
    pairs = [tuple(map(Path, a.split("=", 1))) for a in args.pairs]
    if any(row.is_absolute() for row, _ in pairs):
        parser.error("supply row paths relative to accounting_protocol")
    rows = [summary(*args) for args in pairs]
    content = dict(source="compute-sanitizer summaries linked to reduced GPU rows",
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   runs=rows)
    with args.out.open("x") as f:
        json.dump(content, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
