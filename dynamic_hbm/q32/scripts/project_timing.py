"""Publish timing columns, withholding unsealed read sinks from actual data."""

import argparse
import hashlib
import json
from pathlib import Path

from hbm32.witness import encoded


def project(data, replay):
    raw = data.read_bytes()
    if replay["sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("not the replayed record")
    rows = [json.loads(line) for line in raw.splitlines()]
    if "packet" not in rows[0] or rows[-1]["type"] != "complete":
        raise ValueError("expected an actual serving snapshot")
    count = 0
    for r in rows:
        if r["type"] == "trial" and r["read"]:
            if len(bytes.fromhex(r.pop("answer"))) != 32:
                raise ValueError("bad read control")
            count += 1
    if not count or count != replay["gpu"]["read_controls"]:
        raise ValueError("read count mismatch")
    rows[0]["projection"] = dict(source_sha256=replay["sha256"], withheld_read_sinks=count)
    return b"".join(encoded(row) for row in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, help="private raw JSONL for actual KV")
    p.add_argument("replay", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    public = project(args.data, json.loads(args.replay.read_bytes()))
    if args.out.exists():
        if args.out.read_bytes() != public:
            raise ValueError("projection disagrees with public copy")
    else:
        with args.out.open("xb") as f:
            f.write(public)
    print(hashlib.sha256(public).hexdigest(), args.out)
