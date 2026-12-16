"""Private planning diagnostic for a growing unshared trace. No authentication or credit."""

import argparse
import json
import struct
from pathlib import Path

import msgspec

ROOT = Path(__file__).resolve().parents[1]


def active(root, name, stop):
    with (root / "results" / name / "witness.jsonl").open("rb") as f:
        ts = []
        for line in f:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["type"] == "cut":
                assert row["i"] == len(ts)
                ts.append(row["received_ns"])
    m = json.loads((root / "results" / name / "metadata.json").read_bytes())
    cap = 99_951_706_112 - m["image"]["big"] - m["image"]["small"]
    out = []
    live = {}
    with (root.parent / "private" / "q32" / name / "updates.bin").open("rb") as f:
        for i, t in enumerate(ts[1:], 1):
            head = f.read(4)
            if len(head) != 4:
                break
            n = struct.unpack("<I", head)[0]
            raw = f.read(n)
            if len(raw) != n:
                break
            event, _, _ = msgspec.msgpack.decode(raw)
            assert event["step"] == i
            out.append(
                ((ts[i - 1] - ts[0]) / 1e9, (ts[i] - ts[0]) / 1e9, sum(live.values()), len(live))
            )
            for rid in event["release"]:
                live.pop(rid, None)
            for rid, pos, count in event["write"]:
                if live.get(rid, 0) != pos:
                    raise ValueError("unrecognized reuse")
                live[rid] = pos + count
            if (t - ts[0]) / 1e9 >= stop:
                break
    end = min(stop, out[-1][1])
    print(
        "Preliminary, unverified. No receipt or placement validation. Seconds through",
        round(end, 2),
        "steps",
        len(out),
    )
    for start in range(0, int(end), 60):
        high = min(end, start + 60)
        rows = [
            (max(0, min(high, b) - max(start, a)), n, k)
            for a, b, n, k in out
            if b > start and a < high
        ]
        print(
            start,
            round(high, 1),
            "seconds. Mean active",
            round(100 * sum(n * t for t, n, _ in rows) / (high - start) * 262144 / cap, 2),
            "% of nonweight. Mean concurrent",
            round(sum(k * t for t, _, k in rows) / (high - start), 2),
        )
    above=sum(min(end,b)-a for a,b,n,_ in out if 10*n*262144>=7*cap)
    print("Time at or above 70%",round(above,3),"seconds",round(100*above/end,3),"%")
    print(
        "All",
        round(100 * sum(n * (min(end, b) - a) for a, b, n, _ in out) / end * 262144 / cap, 2),
        "%",
        "end",
        round(100 * sum(live.values()) * 262144 / cap, 2),
        "%",
        "threshold positions",
        (7 * cap + 10 * 262144 - 1) // (10 * 262144),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seconds", type=int, default=1800)
    args = p.parse_args()
    active(ROOT, args.name, args.seconds)
