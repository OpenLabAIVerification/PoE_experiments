"""Reproduce the management Ethernet and local component tables from portable records."""

import csv
import gzip
import itertools
import re
from collections import Counter, defaultdict

from .common import quantile, read_rows, require, table, us

POLL = ("off", "witness", "responder", "both")
READERS = ("1x1", "1x2", "2x1", "2x2")


def packets(path):
    """Check each exchange before pooling. Block -1 holds only the first RTT of a flow."""
    groups = defaultdict(list)
    starts = {}
    blocks = Counter()
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            job, arm = row.pop("job"), row.pop("arm")
            r = {k: int(v) for k, v in row.items()}
            require(
                r["verified_ns"] >= r["rtt_ns"] >= r["service_ns"] >= r["call_ns"] > 0,
                f"{job} interval order",
            )
            flow, block = r["flow"], r["block"]
            if block == -1:
                require(job == "flows" and flow not in starts, "unexpected first exchange")
                starts[flow] = (arm, r["rtt_ns"])
            else:
                groups[job, arm].append(r)
                blocks[job, flow, block, arm] += 1

    require(set(starts) == set(range(8)), "first exchange per flow")
    expected = Counter()
    for flow, active in enumerate((False, True, True, False, True, False, False, True)):
        arm = "matrix" if active else "probe"
        require(starts[flow][0] == arm, "startup workload")
        for block in range(2):
            expected["flows", flow, block, arm] = 128
    for job, arms, per in [
        ("poll3", POLL, 12),
        ("poll80", POLL, 128),
        ("readers", READERS, 128),
        ("route", ("cpu", "tagged"), 6),
    ]:
        schedule = {b: a for j, _, b, a in blocks if j == job}
        for start in range(0, 32, len(arms)):
            cycle = range(start, start + len(arms))
            require({schedule.get(b) for b in cycle} == set(arms), f"{job} unbalanced cycle")
            for b in cycle:
                expected[job, 0, b, schedule[b]] = per
    require(blocks == expected, "packet counts or block order")
    return groups, [rtt for _, rtt in starts.values()]


def percentile(rows, field="rtt_ns", p=50):
    return quantile(Counter(r[field] for r in rows), p)


def median_range(rows):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["flow"], r["block"]].append(r)
    medians = [percentile(b) for b in blocks.values()]
    return f"{us(percentile(rows))} [{us(min(medians))}–{us(max(medians))}]"


def ethernet(data, jobs):
    groups, starts = packets(data / "ethernet.csv.gz")
    rows = []
    for arm, label in [("probe", "Probe only"), ("matrix", "Probe + BF16 matmul")]:
        rs = groups["flows", arm]
        rows.append(
            [
                label,
                "**" + median_range(rs) + "**",
                us(percentile(rs, p=99)),
                us(percentile(rs, p=100)),
                us(percentile(rs, "service_ns")),
                us(percentile(rs, "call_ns")),
                us(percentile(rs, "verified_ns")),
            ]
        )
    flow = jobs["flows"]
    rs = groups["flows", "matrix"]
    headline = (
        f"**With matrix work on the responding GPU, median RTT was {us(percentile(rs))} µs "
        f"and p99 was {us(percentile(rs, p=99))} µs.**\n\n"
    )
    headline += table("GPU load|RTT median [range]|p99|Max|Service|GPU call|Verified", rows)
    headline += (
        f"\n\nOn the {flow['model']} ({flow['power_limit_w']} W), each row covers "
        f"{len(rs):,} verified replies across {len(starts) // 2} fresh flows, two blocks per flow. "
        f"The first request on each of the {len(starts)} flows took "
        f"**{us(min(starts))}–{us(max(starts))} µs** and is excluded from the table."
    )
    poll = []
    for arm in POLL:
        slow, fast = groups["poll3", arm], groups["poll80", arm]
        poll.append([arm, median_range(slow), median_range(fast), us(percentile(fast, p=99))])
    readers = []
    for arm in READERS:
        rs = groups["readers", arm]
        readers.append([arm, median_range(rs), us(percentile(rs, p=99)), us(percentile(rs, p=100))])
    route = []
    for arm, label in [("cpu", "CPU control"), ("tagged", "GPU read")]:
        rs = groups["route", arm]
        worst = max(rs, key=lambda r: r["rtt_ns"])
        route.append(
            [
                label,
                len(rs),
                median_range(rs),
                us(worst["rtt_ns"]),
                us(worst["service_ns"]),
                us(worst["rtt_ns"] - worst["service_ns"]),
            ]
        )
    return {
        "ethernet": headline,
        "poll": table("Busy polling|3/s median [range]|80/s median [range]|80/s p99", poll),
        "readers": table("Witness × responder|Median [range]|p99|Max", readers),
        "route": table(
            "Reply|Count|Median [range]|Max RTT|Service at max|Outside service at max", route
        ),
    }


def total(rows, field):
    return sum(int(r[field]) for r in rows)


def binding(rows):
    """All six orders of three memory policies, one process per leg."""
    policies = ("default", "bind", "rebalance")
    output = []
    for job in ("bind-a", "bind-h"):
        runs = [r for r in rows if r["job"] == job]
        ordered = sorted(runs, key=lambda r: (int(r["round"]), int(r["position"])))
        require(
            [(int(r["round"]), int(r["position"])) for r in ordered]
            == list(itertools.product(range(6), range(3))),
            job + " legs",
        )
        orders = [tuple(r["policy"] for r in ordered[i : i + 3]) for i in range(0, 18, 3)]
        require(set(orders) == set(itertools.permutations(policies)), job + " order")
        for key in policies:
            legs = [r for r in runs if r["policy"] == key]
            for r in legs:
                require(
                    0 <= int(r["hits"]) <= int(r["scans"])
                    and 0 <= int(r["shifted_hits"]) <= int(r["shifted"]) <= 2 * int(r["scans"]),
                    job + " window counts",
                )
            output.append(
                [
                    job,
                    key,
                    f"{total(legs, 'calls'):,}",
                    f"{total(legs, 'hits')}/{total(legs, 'scans')}",
                    f"{total(legs, 'shifted_hits')}/{total(legs, 'shifted')}",
                    us(max(int(r["max_ns"]) for r in legs)),
                ]
            )
    require(len(rows) == 36, "unexpected policy rows")
    return table("Job|Policy|Reads|Scan windows with pauses|Shifted controls|Max call (µs)", output)


def transfers(rows):
    expected = set(itertools.product(("copy-a", "copy-h"), ("copy", "mailbox"), ("quiet", "paced")))
    output = []
    for r in rows:
        key = r["job"], r["method"], r["load"]
        require(key in expected, "unexpected transfer series")
        expected.remove(key)
        require(int(r["rounds"]) == 8 and int(r["calls"]) > 0, "transfer sample count")
        lo, hi, median, tail, peak = (
            int(r[k + "_ns"]) for k in ("lo", "hi", "median", "p99", "max")
        )
        require(0 < lo <= median <= hi <= peak and median <= tail <= peak, "transfer order")
        output.append(
            [
                *key,
                r["rounds"],
                f"{int(r['calls']):,}",
                f"{us(median)} [{us(lo)}–{us(hi)}]",
                us(tail),
                us(peak),
            ]
        )
    require(not expected, "missing transfer series")
    return table("Job|Method|Load|Rounds|Calls|Median [range]|p99|Max", output)


def sections(data):
    jobs = {r["job"]: r for r in read_rows(data / "followup.csv")}
    require(
        set(jobs) == {"flows", "poll3", "poll80", "route", "bind-a", "bind-h", "copy-a", "copy-h"},
        "follow-up job index",
    )
    for name, job in jobs.items():
        require(re.fullmatch("[0-9a-f]{64}", job["measured_script_sha256"]), name + " hash")
    return {
        **ethernet(data, jobs),
        "binding": binding(read_rows(data / "binding.csv")),
        "transfers": transfers(read_rows(data / "transfers.csv")),
    }
