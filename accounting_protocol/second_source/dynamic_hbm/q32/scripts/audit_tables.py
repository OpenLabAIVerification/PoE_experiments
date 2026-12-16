"""Cross-check displayed tables at their published precision against aggregate records."""

import math
import re
from pathlib import Path

from hbm32.service import read

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results"
K = ("bulk", "scatter", "chunk_c2")
TAGS = ("joint", "dynamic")
ARMS = ("local", "host")


def tables(path):
    out = {}
    header = None
    for line in path.read_text().splitlines():
        if not line.startswith("| "):
            header = None
        elif header is None:
            header = line
            out[header] = []
        elif not line.startswith("| ---"):
            out[header].append([s.strip().replace("**", "") for s in line.strip("|").split("|")])
    return out


def numeric(cell):
    cell = re.sub(r"(?<=\d),(?=\d{3}(?:,|\b))", "", cell.replace("−", "-"))
    return re.findall(r"[+-]?\d+(?:\.\d+)?", cell)


def check(expected, path):
    groups = tables(path)
    count = 0
    failed = []
    for title, rows in expected.items():
        matches = [data for h, data in groups.items() if h.startswith("| " + title)]
        if len(matches) != 1:
            raise ValueError(f"{title} missing or ambiguous")
        for actual, ref in zip(matches[0], rows, strict=True):
            values = [n for cell in actual[1:] for n in numeric(cell)]
            if len(values) != len(ref):
                raise ValueError(f"{title} {actual} vs {ref}")
            for shown, raw in zip(values, ref, strict=True):
                count += 1
                dec = len(shown.split(".")[1]) if "." in shown else 0
                tol = 0.50000001 * 10 ** (-dec)
                if not math.isclose(float(shown), raw, rel_tol=0, abs_tol=tol):
                    failed.append((title, actual[0], shown, raw))
    if failed:
        raise ValueError(f"unmatched table values {failed}")
    return count


def report():
    def item(name):
        return read(OUT / (name + ".json"))

    values = {}
    tags = ("expanded", "extended")
    covers = [item(t + "/coverage")["windows"]["evaluation"] for t in tags]
    ages = [item(t + "/age") for t in tags]
    active = [
        [s["demand"][k] for s in ages]
        for k in ("mean_concurrent", "active_rows_per_active_request", "mean_active_rows")
    ]
    for k in ("active", "stale", "initial", "pad", "other", "real_kv"):
        active.append([100 * c["fraction_of_nonweight"][k] for c in covers])
    values["Same 7,968-block arena"] = active
    history = []
    for i in ("128", "512", "1024", "2048", "4096"):
        a, b = [v["origin_eligibility"][i] for v in ages]
        history.append(
            [
                100 * a["active_share"],
                100 * b["active_share"],
                100 * b["stale_share"],
                b["average_older_B"] / (1e6 if i == "2048" else 1e9),
            ]
        )
    values["History in steps"] = history
    im = item("extended/metadata")["image"]
    c = covers[1]
    add = c["nvml_nonweight"] - c["nonweight"]
    values["Long-context image"] = [
        [x]
        for x in (
            im["big"] + im["small"],
            im["kv"],
            im["pad"],
            im["total"],
            c["capacity"] - im["total"],
            c["capacity"],
            add,
            c["capacity"] + add,
        )
    ]
    idle = item("idle")
    unbound = []
    for t in ("0", "1", "5", "10", "20", "30", "60"):
        m, h = [idle[name]["skipped_seconds"]["0"]["1"][t] for name in tags]
        late = idle["extended"]["skipped_seconds"]["180"]["1"][t]
        unbound.append(
            [
                m["mean_B"] / 1e9,
                h["mean_B"] / (1e6 if int(t) >= 20 else 1e9),
                100 * h["at_least_500_mib"],
                100 * late["at_least_500_mib"],
            ]
        )
    values["Window | Mean unbound"] = unbound
    speeds = {
        (v["label"], v["gap_ms"], v["read"]): v["peak_pct"]
        for v in item("rates_analysis")["rates"]
        if v["mode"] == "direct"
    }
    values["Recipe | Read,"] = [
        [speeds[k, g, r] for g in (10, 0) for r in (True, False)]
        for k in ("bulk", "scatter", "chunk", "chunk_c2")
    ]
    service = item("service_analysis")["service"]["extended"]["evaluation"]["random_only"]
    medians = []
    for k, volume in zip(K, (im["total"], 4224 * 600 * 2048, 4224 * 600 * 1024), strict=True):
        clocks = [service[k][t + "_ms"]["median"] for t in ("work", "witness", "total")]
        medians.append([volume / 1e9, *clocks, *[100 * volume / (3.9e9 * x) for x in clocks[1:]]])
    values["Challenge | Requested"] = medians
    short = item("thresholds")
    displacement = []
    for site in ("real_host", "real_peer"):
        for clock in ("direct", "indexed"):
            s = next(v for v in short[site] if v["mode"] == clock)
            by_size = {c["mib"]: c["mix"] for c in s["cells"] if c["mib"]}
            displacement.append(
                [100 * s["local"], *[100 * by_size[n] for n in (100, 250, 500, 1024, 2048)]]
            )
    values["Displaced | Host"] = list(zip(*displacement, strict=True))
    kv = item("kv_study")
    windows = []
    for t in kv["windows"]:
        windows.append(
            [
                100 * t["completed"]["host"],
                100 * t["bulk"]["host"],
                100 * t["late"]["local"],
                100 * t["late"]["host"],
            ]
        )
    values["Window | Any complete"] = windows
    obs = []
    for k in K:
        d = kv["timing"][k + "/witness"]
        obs.append(
            [
                *[d[a]["time_ms"]["median"] for a in ARMS],
                d["deadline_ms"],
                *[d[a][name] for a in ARMS for name in ("late", "n")],
                100 * d["auc"],
            ]
        )
    values["Nonce to reply | Local median"] = obs
    snap = item("scope_analysis")
    rates = []
    for k in K:
        for tag in TAGS:
            r = snap["rates"][tag + "/" + k]
            rates.append(
                [v for t in ("read", "answer") for v in (r[t]["ms"]["median"], r[t]["peak_pct"])]
            )
    values["Recipe and scope | Read time"] = rates
    by_size = []
    for n in ("0", "100", "250", "500", "1024", "2048"):
        row = [100 * snap["samples"][tag + "/" + n]["mix_fraction"] for tag in TAGS]
        if n != "0":
            d = snap["treatment_effects"][n]["dynamic_minus_joint"]
            row.extend([100 * x for x in (d["mean"], *d["paired_block95"])])
        by_size.append(row)
    values["KV on host | Late, whole"] = by_size
    sparse = item("footprint_analysis")["recipes"]
    touched = []
    for k in K[1:]:
        for tag in TAGS:
            d = sparse[tag + "/" + k]
            touched.append(
                [
                    100 * d["unique_fraction"]["mean"],
                    *[
                        d["distinct_B"][part]["mean"] / (1 << 20)
                        for part in ("selected", "selected_active")
                    ],
                    100 * d["affected_lane_fraction"]["mean"],
                    100 * d["selected_covered_fraction"][-1],
                ]
            )
    values["Sparse recipe and scope"] = touched
    live = item("live_scope")["cells"]
    values["Live scope and recipe"] = [
        [
            *[cell[a][k] for a in ARMS for k in ("late", "n")],
            *[cell[a]["ms"]["median"] for a in ARMS],
            *[100 * x for x in (cell["auc"]["estimate"], *cell["auc"]["paired_block95"])],
        ]
        for tag in TAGS
        for recipe in K
        for cell in [live[tag + "/" + recipe]]
    ]
    levels = item("live_sizes")
    values["Live KV on host"] = [
        [
            row["late"],
            row["n"],
            100 * row["fraction"],
            *(
                [100 * x for x in (effect["estimate"], *effect["paired_block95"])]
                if n != "0"
                else []
            ),
            *[100 * win[t]["mean"] for t in ("late", "twice")],
            100 * levels["occupancy"][n]["confirmed_local_active"],
        ]
        for n in ("0", "100", "250", "500", "1024", "2048")
        for row in [levels["samples"][n]]
        for effect in [row["excess"]]
        for win in [levels["windows"]["10"]["by_mib"][n]]
    ]
    overlap = item("deadline_overlap")["whole_image"]
    points = [overlap[name]["overall"]["at_most_local_percent"] for name in ("nonce", "timer")]
    values["Allowed local rejection rate"] = [
        [points[0][p]["local_budget"], *[v[p]["max_host"] for v in points]]
        for p in ("0", "1", "5", "10")
    ]
    clocks = item("clock_analysis")["studies"]
    values["Run, first 1,800 s"] = [
        [
            d["all"]["late"],
            d["all"]["n"],
            d["all"]["outside_gpu_ms"]["median"],
            d["all"]["outside_gpu_ms"]["p99"],
            d["outside_ge_1ms"],
            d["late_and_outside_ge_1ms"],
        ]
        for k in ("extended", "kv_service", "long_0_first/0", "long_2/0", "long_0/0")
        for d in [clocks[k]["combined"]]
    ]
    long = item("long_comparison")
    short = item("service_analysis")["pairs_expanded"]
    values["Serving comparison"] = [
        [d["base_rate"], d["online_rate"], d["loss_pct"]]
        for d in [long["comparisons"][f"long_{i}"] for i in (0, 2)]
    ] + [[d["base_tokens_s"], d["online_tokens_s"], d["pooled_loss_pct"]] for d in (long, short)]
    layer = item("layers/analysis")
    comp = item("layers/comparison")
    b = comp["bare"]["seconds"]
    t = comp["online"]["seconds"]
    c = layer["comparison"]
    values["Four-layer throughput"] = [
        [t + extra, comp["online"]["outputs"] / (t + extra), 100 * (1 - b / (t + extra))]
        for extra in (0, c["initialize_s"], c["initialize_s"] + c["final_check_s"])
    ]
    evaluations = (layer["reference"]["evaluation"], layer["evaluation"])
    values["Witness interval"] = [
        [e["all"][k][s] for s in ("median", "p95", "p99") for e in evaluations]
        for k in ("wait_ms", "response_ms", "end_to_end_ms")
    ]
    values["Four-layer service"] = [
        [
            r["count"],
            *[r[k]["median"] for k in ("gpu_ms", "response_ms", "end_to_end_ms")],
            *[r["median_pct_3_9_TBs"][k] for k in ("response_ms", "end_to_end_ms")],
        ]
        for recipe in K
        for r in [layer["evaluation"]["recipes"][recipe]]
    ]
    reach = item("layers/reach_summary")
    values["Scheduled KV during pauses"] = [
        [
            row["replies"],
            100 * row["pieces_touched"] / row["pieces"],
            100 * row["sectors_touched"] / row["sectors"],
            row["changed"],
            row["modified"],
        ]
        for key in K
        for row in [reach["recipes"][key]]
    ]
    return check(values, BASE / "REPORT.md")


if __name__ == "__main__":
    print(report(), "table values agree with source records")
