"""Record the closing window of an independent replay on another device.

Run one verifier with the ordinary study runner. Neither CUDA nor the
worker is accessed here. All three markers use the local monotonic clock.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu")
    parser.add_argument("node")
    parser.add_argument("bank")
    parser.add_argument("private", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    os.umask(0o077)
    runner = Path(__file__).with_name("study.sh")
    result = args.private/"replay"/(args.tag+".json")
    timing = args.private/("close-"+args.tag+".json")
    if result.exists() or timing.exists():
        raise FileExistsError("use a new replay")
    files = [Path(__file__), runner]
    before = {p.name: digest(p) for p in files}
    start = time.monotonic_ns()
    proc = subprocess.Popen(["bash", str(runner), args.gpu, args.node, args.bank, str(args.private),
                             "verify", args.tag])
    # The verifier creates the result after all checks, immediately before
    # closing the engine. A delayed poll can only shorten this interval.
    created = None
    while proc.poll() is None:
        if result.exists():
            created = time.monotonic_ns()
            break
        time.sleep(0.01)
    status = proc.wait()
    exited = time.monotonic_ns()
    if status:
        raise SystemExit(status)
    if created is None or before != {p.name: digest(p) for p in files}:
        raise RuntimeError("missed result or changed observer source")
    replay = json.loads(result.read_bytes())
    row = dict(job_id=replay["meta"]["job_id"], tag=args.tag, start=start, created=created, exited=exited,
               sha256=before, replay_sha256=digest(result))
    with timing.open("x") as f:
        json.dump(row, f, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
