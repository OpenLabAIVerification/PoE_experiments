"""Audit the two-scope deployment, frozen deadlines and paired placement effects."""

import argparse
import hashlib
import json
from collections import defaultdict

from analyze_kv import arm, attribute, check_workloads
from hbm32.analysis import desc, rank
from hbm32.image import PRIVATE, RESULTS
from hbm32.kv_study import BYTES, KV_BYTES, PAIRS, STEPS
from hbm32.paired_clocks import compare
from hbm32.routing import LABELS, LAW, SCOPES, route, schedule
from hbm32.runner import WEIGHT_BYTES
from hbm32.service import NS, check_log, read
from thresholds import LAW as MIX

TAGS = ("local", "host")
DURATION = 1800 * NS
KEYS = [s + "/" + k for s in SCOPES for k in LABELS]


def check_placements(folder, reference, calibration):
    spec = read(folder / "placements.json")
    observed = read(folder / "observed.json")
    plan = schedule(reference)
    if (
        spec["calibration"] != calibration
        or spec["reference"] != reference
        or spec["phases"] != [list(x) for x in plan]
        or sorted(spec["physical_layer_order"]) != list(range(64))
    ):
        raise ValueError("unapproved placement order")
    last = "local"
    for (step, tag), obs in zip(plan, observed, strict=True):
        expected = (
            {"local": KV_BYTES} if tag == "local" else {"local": KV_BYTES - BYTES, "host": BYTES}
        )
        if (
            obs["after_cut"] != step
            or obs["condition"] != tag
            or obs["relocated"] != (last != tag)
            or obs["backing"] != expected
            or obs["elapsed_ns"] <= 0
            or (last != tag == "host" and obs["free_before_buffer"] - obs["free"] < BYTES)
        ):
            raise ValueError("unconfirmed placement")
        last = tag
    return observed


def inspect(root, reference, calibration=None, *, validated):
    name = "routed_reference" if reference else "routed_placement"
    folder = root / name
    expected = read(root / "extended/metadata.json")
    expected["image"]["scope_law"] = LAW
    meta = read(folder / "metadata.json")
    # Each run has a fresh blinding key. Workload equality is checked on the
    # private journals and each individual plan is reconstructed on replay.
    if len(bytes.fromhex(meta["plan"])) != 32 or meta != {**expected, "plan": meta["plan"]}:
        raise ValueError("targeting policy or image mismatch")
    record = read(folder / "record.json")
    observed = check_placements(folder, reference, calibration)
    ev = record["evidence"]
    r, totals = check_log(folder, ev, meta["profile"], expect_image=meta["image"])
    if (
        r.mode != "random"
        or r.forced
        or r.count != totals["random"]
        or totals["duration_s"] <= 1800
        or record["rebuilt_dynamic_table"]
        or record["run"]["preemptions"]
        or record["run"]["resumes"]
        or ev["steps"] <= observed[-1]["after_cut"]
    ):
        raise ValueError("untimed or incomplete reference")
    if validated:
        replay = read(folder / "replay.json")
        if (
            replay["evidence"] != ev
            or not replay["rebuilt_dynamic_table"]
            or read(folder / "coverage.json")["evidence"] != ev
            or replay["run"]["outputs"] != record["run"]["outputs"]
        ):
            raise ValueError("independent local replay")
    times = read(folder / "service_times.json")
    queries = []
    sample = defaultdict(list)
    for q, t in zip((q for g in r.receipts.values() for q in g), times, strict=True):
        scope = route(bytes.fromhex(q["nonce"]))
        if t["scope"] != scope or t["label"] not in LABELS:
            raise ValueError("scope mismatch")
        key = scope + "/" + t["label"]
        when = q["scheduled_ns"] - r.cuts[0]["received_ns"]
        clock = q["done_ns"] - q["issued_ns"]
        lag = q["issued_ns"] - q["scheduled_ns"]
        queries.append((key, when, q["i"], clock, lag))
        if when < DURATION:
            sample[key].append(clock)
    if set(sample) != set(KEYS):
        raise ValueError("no measurements for some recipes")
    return r, record, observed, queries, sample


def calibrate(root):
    r, record, _, _, measurements = inspect(root, True, validated=False)
    return dict(
        reference=r.digest,
        policy=LAW,
        board=record["info"]["device_index"],
        limits={k: dict(n=len(measurements[k]), deadline_ns=rank(measurements[k])) for k in KEYS},
    )


def timing(queries, limits, *, first, last):
    out = {}
    for k in KEYS:
        v = [clock for label, t, _, clock, _ in queries if k == label and first <= t < last]
        if v:
            late = sum(x > limits[k]["deadline_ns"] for x in v)
            out[k] = dict(n=len(v), late=late, fraction=late / len(v), ms=desc(v, 1e6))
        else:
            out[k] = None
    return out


def gaps(queries):
    data = {}
    for name, prefix in (("joint", "joint/"), ("joint_bulk", "joint/bulk"), ("bulk", "bulk")):
        selected = [
            t
            for k, t, _, _, _ in queries
            if t < DURATION and (k.endswith(prefix) if name == "bulk" else k.startswith(prefix))
        ]
        edges = [0] + selected + [DURATION]
        dt = [b - a for a, b in zip(edges, edges[1:], strict=False)]
        data[name] = dict(n=len(selected), mean_s=sum(dt) / len(dt) / NS, largest_s=max(dt) / NS)
    return data


def analyze(root, sha, private=None):
    f = root / "routed_limits.json"
    frozen = read(f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != sha or frozen != calibrate(root):
        raise ValueError("stale calibration")
    limits = frozen["limits"]
    a, orig, _, ref, _ = inspect(root, True, validated=True)
    b, d, observed, probes, _ = inspect(root, False, sha, validated=True)
    if (
        d["info"]["device_index"] != frozen["board"]
        or d["run"]["outputs"] != orig["run"]["outputs"]
        or d["evidence"]["steps"] != orig["evidence"]["steps"]
        or d["evidence"]["writes"] != orig["evidence"]["writes"]
    ):
        raise ValueError("mismatched services")
    cells = {k: {tag: [[] for _ in range(PAIRS)] for tag in TAGS} for k in KEYS}
    waits = defaultdict(list)
    pairs = []
    for j in range(PAIRS):
        both = observed[2 * j : 2 * j + 2]
        row = {r["condition"]: {"observed": r} for r in both}
        if set(row) != set(TAGS):
            raise ValueError("unmatched assignment")
        row["first"] = both[0]["condition"]
        pairs.append(row)
    for key, _, step, duration, lag in probes:
        pos = (step - 1) // STEPS - 1
        if not 0 <= pos < 2 * PAIRS:
            continue
        tag = observed[pos]["condition"]
        cells[key][tag][pos // 2].append(duration)
        waits[tag].append(lag)
    scores = compare(cells, limits, [p["first"] for p in pairs], MIX)
    flags = timing(
        ref, limits, first=DURATION, last=a.cuts[-1]["received_ns"] - a.cuts[0]["received_ns"] + 1
    )
    out = dict(
        reference=a.digest,
        placement=b.digest,
        board=frozen["board"],
        calibration=sha,
        limits=limits,
        reference_tail=flags,
        replayed=dict(reference=a.count, placement=b.count),
        scored=sum(map(len, waits.values())),
        wait_ms={k: desc(v, 1e6) for k, v in waits.items()},
        first_1800s_gaps=dict(reference=gaps(ref), placement=gaps(probes)),
        **scores,
    )
    if private is not None:
        src = private / "routed_reference"
        dest = private / "routed_placement"
        folder = root / "routed_placement"
        if (
            any(
                read(path / "plan.json") != dict(name="extended", seed=8350, reps=32)
                for path in (src, dest)
            )
            or not check_workloads(src / "updates.bin", dest / "updates.bin")
            or not check_workloads(private / "extended/updates.bin", src / "updates.bin")
        ):
            raise ValueError("different request stream")
        counts = attribute(folder, dest, b, d, read(folder / "coverage.json"))
        for j in range(2 * PAIRS):
            tag = observed[j]["condition"]
            pairs[j // 2][tag]["counts"] = counts[j]
        denom = d["series"][-1]["capacity"] - WEIGHT_BYTES
        out["arms"] = {tag: arm(pairs, tag, denom)[1] for tag in TAGS}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sha", help="omit to freeze the reference before placement")
    args = p.parse_args()
    if args.sha is None:
        out = RESULTS / "routed_limits.json"
        data = calibrate(RESULTS)
        with out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        print(data)
        print(hashlib.sha256(out.read_bytes()).hexdigest())
    else:
        data = analyze(RESULTS, args.sha, PRIVATE)
        (RESULTS / "live_scope.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(data["replayed"], data["scored"])
        print(data["dynamic_minus_joint"])
