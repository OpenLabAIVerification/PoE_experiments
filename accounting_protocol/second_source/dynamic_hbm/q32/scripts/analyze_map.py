"""Audit disjoint capacity at monitored points. Never sum transient peaks."""

import argparse
import json
from pathlib import Path

from hbm32.analysis import desc

ROOT = Path(__file__).resolve().parents[1] / "results"
CAP = 99951706112
BOARD = 100485038080
W = 65524246528
ROW = 262144


def read(path):
    return json.loads(path.read_bytes())


def reconcile(row, prescribed):
    if (
        row["capacity"] != CAP
        or row["nvml_total"] != BOARD
        or row["nvml_reserved"] != BOARD - CAP
        or row["nvml_free"] != row["free"]
        or row["nvml_used"] + row["free"] != CAP
    ):
        raise ValueError("device accounting disagreement")
    parts = {
        "outside_torch": row["driver_or_other"],
        "free": row["free"],
        "allocator_idle": row["reserved"] - row["allocated"],
        "other_allocated": row["allocated"] - prescribed,
    }
    if min(parts.values()) < 0 or sum(parts.values()) != CAP - prescribed:
        raise ValueError("unreconciled CUDA capacity")
    return parts


def inventory(root, name):
    d = read(root / (name + ".json"))
    rows = d["series"]
    sizes = d["geometry"]["sizes"]
    k = d["profile"]["blocks"] * 16 * ROW
    if (
        sizes != {"weight": W, "kv": k}
        or d["geometry"]["weight_tensors"] != 515
        or any(a["t_ns"] >= b["t_ns"] for a, b in zip(rows, rows[1:], strict=False))
    ):
        raise ValueError("bad map geometry")
    s = [v for v in rows if "step" in v]
    if len(s) != d["run"]["events"] or s[-1]["live"] or s[-1]["label"] != "released":
        raise ValueError("missing release")
    written = 0
    for i, r in enumerate(s, 1):
        written += r["rows"] - r["rewrites"]
        if (
            r["step"] != i
            or r["written"] != written
            or r["live"] + r["stale"] != written
            or not r["batch"] <= r["rows"] <= d["profile"]["tokens"]
            or written * ROW > k
        ):
            raise ValueError("mismatched KV placement")
    by_phase = {}
    for label in ("prefill_or_mixed", "decode"):
        group = [v for v in s if v["label"] == label]
        by_phase[label] = dict(
            high_water_increase_B=desc([v["peak_allocated"] - v["allocated"] for v in group]),
            allocated_at_forward_above_image_B=desc(
                [v["forward_allocated"] - W - k for v in group]
            ),
            free_B=desc([v["free"] for v in group]),
            rows=desc([v["rows"] for v in group]),
        )
    lifecycle = []
    for r in rows:
        stage = r["label"]
        loaded = W if stage not in ("cuda_init", "load_model_enter") else 0
        # The first graph profile pass may load a small scratch KV arena.
        # Only credit the actual final arena after it is installed.
        ready = (
            stage
            in (
                "idle_before",
                "idle_after",
                "idle_trim",
                "capture_model_enter",
                "capture_model_exit",
            )
            or "step" in r
        )
        part = reconcile(r, loaded + (k if ready else 0))
        if "step" not in r:
            lifecycle.append(
                dict(label=stage, t_ns=r["t_ns"], weight=loaded, full_kv=k if ready else 0, **part)
            )
    return dict(
        info=d["info"],
        profile=d["profile"],
        geometry=dict(weights=W, kv=k, other=CAP - W - k),
        events=len(s),
        high={
            k: max(v[k] for v in s) for k in ("batch", "live", "stale", "max_position", "written")
        },
        counts={
            k: sum(v[k] for v in s) for k in ("rows", "binds", "releases", "rewrites", "reuses")
        },
        phases=by_phase,
        lifecycle=lifecycle,
    )


def accounting(root, name):
    folder = root / name
    d = read(folder / "record.json")
    shape = read(folder / "metadata.json")["image"]
    gap = CAP - shape["total"]
    if gap != d["cuda_gap"] or d["nvml_gap"] != BOARD - shape["total"]:
        raise ValueError("wrong denominator")
    if shape["total"] != shape["kv"] + shape["pad"] + W or shape["kv"] != shape["slots"] * ROW:
        raise ValueError("inconsistent image")
    series = d["series"]
    end = reconcile(series[-1], shape["total"])
    start = reconcile(series[-2], shape["total"])
    exp = dict(cuda_gap_B=gap, nvml_gap_B=d["nvml_gap"], prepared=start, served=end)
    if name not in ("history", "live"):
        x = read(folder / "coverage.json")["windows"]["evaluation"]
        a = x["mean_bytes"]
        max_gap = gap + x["max_bytes"]["potentially_inflight"]
        if x["duration_s"] != 1800 or x["capacity"] != CAP or a["other"] != gap:
            raise ValueError("wrong coverage horizon")
        exp.update(
            real_kv_fraction=x["fraction_of_nonweight"]["real_kv"],
            real_after_charging_writes=x["fraction_of_nonweight"]["real_excluding_transitions"],
            activity_adjusted_mean_gap_B=a["other_including_transitions"],
            activity_adjusted_max_gap_B=max_gap,
            margin_B_at_worst=10**9 - max_gap,
        )
    return exp


def contexts(root):
    data = []
    for idx in (3, 5):
        cases = read(root / f"context_{idx}.json")
        if len(cases) != 6 or [v["profile"] for v in cases] != ["driver", "torch"] * 3:
            raise ValueError("missing control")
        for d in cases:
            r = d["observations"]
            if (
                d["board"] != idx
                or any(v["cuda_total"] != CAP or v["nvml_total"] != BOARD for v in r)
                or any(v["cuda_used"] + v["cuda_free"] != CAP for v in r[1:])
            ):
                raise ValueError("context mismatch")
            data.append(r)
    return dict(
        device_before_B=desc([u[0]["nvml_used"] for u in data]),
        context_B=desc([u[1]["cuda_used"] for u in data]),
        torch_after_trim_B=desc([u[-1]["cuda_used"] for u in data[1::2]]),
    )


def analyze(root, additional):
    runs = ["steady", "eager_steady", "expanded", "live", *additional]
    accounts = {k: accounting(root, k) for k in runs}
    ctx = contexts(root)
    return dict(
        cuda_B=CAP,
        board_B=BOARD,
        firmware_or_reserved_B=BOARD - CAP,
        contexts=ctx,
        accounts=accounts,
        inventory={
            n: inventory(root, n) for n in ("map_graph", "map_eager", "tight_graph", "tight_eager")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--additional", nargs="*", default=["history", "extended"])
    args = p.parse_args()
    out = analyze(args.root, args.additional)
    (args.root / "map_analysis.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for name, v in out["accounts"].items():
        print(name, v["cuda_gap_B"], v.get("activity_adjusted_max_gap_B"))
