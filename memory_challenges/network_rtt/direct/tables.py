"""Validate and print the GPU responder tables without a GPU or external packages."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nearest(hist, pct):
    rank = (sum(hist.values()) * pct + 99) // 100
    for ns, count in sorted(hist.items()):
        rank -= count
        if rank <= 0:
            return ns
    raise ValueError("empty distribution")


def check(path):
    plan = json.loads((path / "plan.json").read_text())
    require(plan["n"] == plan["per"] * plan["blocks"], "inconsistent block size")
    require(not plan["inference"] or plan["overlap_cycles"] > 1, "missing load")
    metrics = {"witness", "answer", "publish"}
    if plan["mode"] == "udp":
        metrics.add("verified")
    dist = {metric: Counter() for metric in metrics}
    stopped = plan["schedule"] == "pause"
    if stopped:
        dist["stopped"] = Counter()
    for r in read(path / "timings.csv"):
        h = dist[r["metric"]]
        ns, count = int(r["ns"]), int(r["count"])
        require(ns > 0 and count > 0 and ns not in h, "invalid duration bin")
        h[ns] = count
    blocks = read(path / "blocks.csv")
    require(len(blocks) == plan["blocks"] * len(metrics), "unexpected block count")
    medians = {}
    for metric in metrics:
        h = dist[metric]
        group = [r for r in blocks if r["metric"] == metric]
        medians[metric] = [int(r["median_ns"]) for r in group]
        require(
            [int(r["block"]) for r in group] == list(range(1, plan["blocks"] + 1)),
            "block order",
        )
        require(all(int(r["n"]) == plan["per"] for r in group), "block length")
        require(sum(h.values()) == plan["n"], "wrong number of observations")
        require(not (Counter(medians[metric]) - h), "block median outside distribution")
        require(max(int(r["max_ns"]) for r in group) == max(h), "inconsistent maximum")
        require(
            sum(int(r["over_100us"]) for r in group)
            == sum(n for t, n in h.items() if t > 100000),
            "inconsistent tail count",
        )
    if stopped:
        stop = json.loads((path / "stop.json").read_text())
        require(plan["mode"] == "split" and stop["threads"] > 0, "invalid pause mode")
        require(
            stop["n"]
            == sum(dist["stopped"].values())
            == stop["last_seq"] - stop["first_seq"] + 1,
            "inconsistent pause sample",
        )
        require(
            not (dist["stopped"] - dist["witness"]), "pause sample outside full trial"
        )
        bins = read(path / "bins.csv")
        require(
            sum(int(b["completions"]) for b in bins) == plan["n"], "chart sample count"
        )
        require(
            0 < stop["begin_ns"] < stop["end_ns"] < len(bins) * stop["bin_ns"],
            "stop time",
        )
    return plan, dist, medians


def reference(folder):
    # Existing listener trial, both backups enabled.
    path = HERE.parent / "results" / folder
    hist = {
        int(r["ns"]): int(r["2x2"])
        for r in read(path / "timings.csv")
        if r["metric"] == "rtt" and int(r["2x2"])
    }
    medians = [
        int(r["median_rtt_ns"])
        for r in read(path / "rounds.csv")
        if r["listeners"] == "2x2"
    ]
    return hist, medians


def us(ns):
    return f"{ns / 1000:.3f}"


def row(label, hist, medians=()):
    n = sum(hist.values())
    median = us(nearest(hist, 50))
    if medians:
        median += f" [{us(min(medians))}–{us(max(medians))}]"
    p99 = us(nearest(hist, 99)) if n >= 100 else "—"
    slow = sum(v for t, v in hist.items() if t > 100000)
    return f"| {label} | {n:,} | {median} | {p99} | {us(max(hist))} | {slow:,} |"


def table(rows):
    return "\n".join(
        [
            "| Trial and interval | Replies | Median [block range] | p99 | Max | >100 µs |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )


def report():
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    model = json.loads((HERE.parent / "results/protocol.json").read_text())
    trials = {
        job["job_id"]: check(RESULTS / job["job_id"]) for job in protocol["trials"]
    }
    stop = json.loads((RESULTS / "pause/stop.json").read_text())
    seconds = (stop["end_ns"] - stop["begin_ns"]) / 1e9

    def trial(job, metric="witness"):
        _, hist, medians = trials[job]
        return row(f"{job} · {metric}", hist[metric], medians.get(metric, ()))

    parts = [
        (
            f"**The witness verified {stop['n']:,} replies during a {seconds:.6f} s stop of all "
            f"{stop['threads']} responder threads.** Requests {stop['first_seq']:,}–{stop['last_seq']:,} "
            "began and ended inside the confirmed interval. Both processes used the same adapter. "
            "The GPU ran without added inference load."
        ),
        "![Witness completions and p99 around the responder process stop](pause.png)",
        "### Local process stop",
        table([trial("control"), trial("pause"), trial("pause", "stopped")]),
        "### During inference",
        (
            f"Trials used an {protocol['gpu_model']} serving {model['model']} {model['precision']}. "
            "The listener rows are earlier two-host UDP measurements with both backups active. "
            "Only the UDP witness rows measure a two-host RTT."
        ),
    ]
    for kind, baseline in [("dense", "baseline"), ("sparse", "sparse")]:
        udp, rc = "udp-" + kind, "rc-" + kind
        plan = trials[udp][0]
        other = trials[rc][0]
        for key in ("per", "blocks", "hz", "n"):
            require(plan[key] == other[key], "different schedules")
        h, m = reference(baseline)
        require(
            sum(h.values()) == plan["n"] and len(m) == plan["blocks"],
            "different baseline size",
        )
        parts += [
            (
                f"**{kind.title()}** · {plan['blocks']} blocks of {plan['per']:,} · exponential waits "
                f"with mean {1e6 / plan['hz']:,.1f} µs after each reply."
            ),
            table(
                [
                    row("UDP listeners · witness", h, m),
                    trial(udp),
                    trial(udp, "verified"),
                    trial(udp, "answer"),
                    trial(udp, "publish"),
                    trial(rc),
                    trial(rc, "answer"),
                    trial(rc, "publish"),
                ]
            ),
        ]
    tests = protocol["frame_test"]
    p = trials["udp-dense"][0]
    parts += [
        "### Protocol and checks",
        (
            f"The witness sends {protocol['request_bytes']} bytes. The GPU reads {model['response_bytes']} "
            f"bytes from a synthetic {model['allocation_gib']} GiB allocation and returns "
            f"{protocol['reply_bytes']} bytes. We exclude {p['warm']} warmups per run and the first "
            f"{p['skip']} requests of each UDP block."
        ),
        (
            f"The frame test verified {tests['valid']:,} replies against libsodium and rejected "
            f"{tests['invalid']:,} altered, replayed or wrong-key requests."
        ),
        "\n".join(
            [
                "| Check | Outcome |",
                "|---|---|",
                *[
                    f"| {r['check']} | {r['outcome']} |"
                    for r in read(RESULTS / "checks.csv")
                ],
            ]
        ),
    ]
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument(
        "--trial", type=Path, help="summary directory from a fresh trial"
    )
    args = parser.parse_args()
    if args.trial:
        plan, hist, medians = check(args.trial)
        print(plan)
        print(table([row(k, hist[k], medians.get(k, ())) for k in sorted(hist)]))
        return
    text = report()
    if args.check:
        md = (HERE / "README.md").read_text()
        recorded = (
            md.split("<!-- tables -->", 1)[1].split("<!-- end tables -->", 1)[0].strip()
        )
        require(text == recorded, "README differs from the rows")
        print("All GPU responder tables match the shipped rows.")
    else:
        print(text)


if __name__ == "__main__":
    main()
