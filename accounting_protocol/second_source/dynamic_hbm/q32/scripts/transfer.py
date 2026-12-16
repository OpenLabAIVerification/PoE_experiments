"""Freeze and score service-to-service deadline transfer. See docs/transfer.md."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from hbm32.analysis import desc, rank, wilson
from hbm32.service import NS, check_log, read

ROOT = Path(__file__).resolve().parents[1] / "results"


def collect(folder, case, reference):
    p = read(reference / "metadata.json")
    r, stats = check_log(folder, case, p["profile"], expect_image=p["image"])
    if stats["duration_s"] < 1800 or r.mode != "random":
        raise ValueError("need a complete random trace")
    times = read(folder / "service_times.json")
    end = r.cuts[0]["received_ns"] + 1800 * NS
    data = defaultdict(list)
    for q, t in zip((q for g in r.receipts.values() for q in g), times, strict=True):
        if q["scheduled_ns"] >= end or q["law"] != "random":
            continue
        label = q["label"]
        data["wait"].append(q["issued_ns"] - q["scheduled_ns"])
        data[label + "/work"].append(t["elapsed_ns"])
        data[label + "/witness"].append(q["done_ns"] - q["issued_ns"])
        data[label + "/total"].append(q["done_ns"] - q["scheduled_ns"])
    if len(data) != 10 or any(min(v) < 0 for v in data.values()):
        raise ValueError("missing or negative measurements")
    return data


def calibrated(root, ref="expanded"):
    d = read(root / ref / "record.json")
    data = collect(root / ref, d["evidence"], root / ref)
    return dict(
        source=d["evidence"]["receipt"],
        board=d["info"]["device_index"],
        limits={k: dict(n=len(v), deadline_ns=rank(v)) for k, v in sorted(data.items())},
    )


def report(data, limits):
    if set(data) != set(limits):
        raise ValueError("wrong volumes or clocks")
    out = {}
    for k, v in data.items():
        n = len(v)
        deadline = limits[k]["deadline_ns"]
        count = sum(y > deadline for y in v)
        out[k] = dict(
            n=n, late=count, fraction=count / n, wilson95=wilson(count, n), ms=desc(v, 1e6)
        )
    for clock in ("work", "witness", "total"):
        group = [v for k, v in out.items() if k.endswith("/" + clock)]
        n = sum(v["n"] for v in group)
        hits = sum(v["late"] for v in group)
        out[clock] = dict(n=n, late=hits, fraction=hits / n)
    return out


def evaluate(root, sha):
    path = root / "serving_limits.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha or read(path) != calibrated(root):
        raise ValueError("calibration mismatch")
    limits = read(path)["limits"]
    combined = defaultdict(list)
    out = {"calibration_sha256": sha}
    for gpu in (2, 6):
        folder = root / f"crossover_{gpu}"
        online = read(folder / "online_time.json")
        e = online["evidence"]
        if (folder / "pairs.json").exists():
            d = read(folder / "pairs.json")
            if (
                d["info"]["device_index"] != gpu
                or len(d["pairs"]) != 1
                or d["pairs"][0]["online"] != online
            ):
                raise ValueError("device mismatch")
        elif (
            gpu != 6
            or e["receipt"] != "d738c3f1d19e8e904e876aae5606a23e37f60d058bffc73fbfce59b6e96e7d9c"
        ):
            raise ValueError("only the completed online leg on board 6 can lack a pair")
        data = collect(folder / "0", e, root / "expanded")
        for k, v in data.items():
            combined[k].extend(v)
        out[str(gpu)] = dict(
            source=e["receipt"],
            complete_pair=(folder / "pairs.json").exists(),
            results=report(data, limits),
        )
    out["pooled"] = report(combined, limits)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--sha", help="frozen limits SHA-256, omit to calibrate once")
    p.add_argument("--extended", action="store_true", help="calibrate on the long-context run")
    a = p.parse_args()
    if a.sha:
        if a.extended:
            p.error("use analyze_kv.py for the KV placement study")
        summary = evaluate(a.root, a.sha)
        (a.root / "transfer.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print({k: summary["pooled"][k]["fraction"] for k in ("work", "witness", "total", "wait")})
    else:
        path = a.root / ("extended_limits.json" if a.extended else "serving_limits.json")
        with path.open("x") as f:
            json.dump(calibrated(a.root, "extended" if a.extended else "expanded"), f, indent=2)
            f.write("\n")
        print(hashlib.sha256(path.read_bytes()).hexdigest())
