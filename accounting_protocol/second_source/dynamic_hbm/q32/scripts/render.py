"""Build the offline report using aggregate measurements only."""

import argparse
import json
from pathlib import Path

from hbm32.service import read

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "results"
LABELS = {
    "extended": "Larger cache · long contexts",
    "expanded": "Larger cache · mixed",
    "eager_steady": "Small cache · eager",
    "steady": "Small cache · graphs",
}
VARS = ["bulk", "scatter", "chunk", "chunk_c2"]


def trace(root, name):
    f = root / name
    d = read(f / "coverage.json")["windows"]["evaluation"]
    config = read(f / "metadata.json")["profile"]
    a = d["mean_bytes"]
    total = d["nonweight"]
    ages = read(f / "age.json")
    if abs(ages["active_mean_B"] - a["active"]) > 0.01:
        raise ValueError("unmatched residual")

    def compact(row):
        return [
            round(100 * x / total, 6)
            for x in (row["active"], row["stale"], row["initial"] + a["pad"], a["other"])
        ]

    result = dict(
        name=LABELS[name],
        capacity=d["capacity"],
        nonweight=total,
        config=config,
        gap=a["other"],
        mean_gap=a["other_including_transitions"],
        conservative=a["other"] + d["max_bytes"]["potentially_inflight"],
        average=compact(a),
        age=ages["origin_eligibility"],
        demand=ages["demand"],
        above=ages["fraction_time_at_least_70"],
        series=[compact(row) for row in d["series"]],
        probes=d["receipts"]["random"],
        steps=d["cuts"],
    )
    if (
        len(result["series"]) != 180
        or d["bin_seconds"] != 10
        or any(abs(sum(v) - 100) > 1e-4 for v in result["series"])
    ):
        raise ValueError("chart partition")
    return result


def display_rates(d, gap, mode):
    rows = [row for row in d["rates"] if row["gap_ms"] == gap and row["mode"] == mode]
    result = {}
    for label in VARS:
        group = {x["read"]: x for x in rows if x["label"] == label}
        if group:
            result[label] = [
                dict(
                    pct=r["peak_pct"],
                    ms=r["time_ms"]["median"],
                    gpu=r["gpu_ms"]["median"],
                    n=r["time_ms"]["n"],
                    sm=r["telemetry"]["sm_mhz"]["median"],
                    watts=r["telemetry"]["watts"]["median"],
                )
                for r in (group[True], group[False])
            ]
    return result


def snapshot(d):
    """Keep only measurements needed by the two interactive comparisons."""
    data = {k: d[k] for k in ("sizes", "treatment_effects", "deadlines_ns")}
    source = d["source"]
    data["step"] = source["step"]
    data["displaced"] = source["displaced"]
    data["n"] = d["replay"]["matches"]
    data["samples"] = {
        key: {
            "mix": row["mix_fraction"],
            **{name: row[name]["fraction"] for name in ("bulk", "scatter", "chunk_c2")},
        }
        for key, row in d["samples"].items()
    }

    def rates(scope):
        return {
            name: [
                dict(
                    pct=r["peak_pct"],
                    ms=r["ms"]["median"],
                    n=r["ms"]["n"],
                    sm=r["sm_mhz"]["median"],
                    watts=r["watts"]["median"],
                )
                for r in (pair["read"], pair["answer"])
            ]
            for key, pair in d["rates"].items()
            for tag, name in [key.split("/")]
            if tag == scope
        }

    return data, [rates(k) for k in ("joint", "dynamic")]


def render(partial=False):
    a = read(ROOT / "rates_analysis.json")
    host = read(ROOT / "real_host_analysis.json")
    peer = read(ROOT / "real_peer_analysis.json")
    service = read(ROOT / "service_analysis.json")
    traces = {k: trace(ROOT, k) for k in LABELS if not partial or k != "extended"}
    rates = [
        display_rates(d, ms, mode)
        for d, ms, mode in [
            (a, 10, "direct"),
            (a, 0, "direct"),
            (host, 30, "direct"),
            (host, 30, "indexed"),
        ]
    ]
    scores = {}
    summaries = read(ROOT / "thresholds.json")
    for kind, study in (("host", host), ("peer", peer)):
        scores[kind] = {}
        for j, c in enumerate(study["comparisons"]):
            s = summaries["real_" + kind][j]
            if s["mode"] != c["baseline"]:
                raise ValueError("mismatched baselines")
            scores[kind][c["baseline"]] = dict(
                limits={k: v["deadline_ns"] / 1e6 for k, v in c["calibration"].items()},
                local=s["local"],
                cells=s["cells"],
                timing=[
                    {k: x[k] for k in ("mib", "target", "label", "n", "late", "auc", "cluster95")}
                    for x in c["cells"]
                ],
            )
    b = read(ROOT / "budget.json")
    long_run = service.get("crossover")
    if not long_run and not partial:
        raise ValueError("pending full comparison")

    def rates_and_costs(study):
        return {
            key: study[key]
            for key in (
                "base_tokens_s",
                "online_tokens_s",
                "pairs",
                "pooled_loss_pct",
                "including_per_leg_setup_pct",
                "including_final_check_pct",
                "answers",
                "losses",
                "outputs_per_arm",
            )
        }

    data = dict(
        traces=traces,
        rates=rates,
        scores=scores,
        witness=service["service"]["expanded"]["evaluation"]["random_only"],
        temporal=b["empirical_opportunity"],
        deadline=b["observed_bulk_witness_deadline_s"],
        context=b["context_assumption_B"],
        mixed=rates_and_costs(long_run) if long_run else None,
    )
    if (ROOT / "long_comparison.json").exists():
        data["high"] = rates_and_costs(read(ROOT / "long_comparison.json"))
    if (ROOT / "layers/analysis.json").exists() and (ROOT / "layers/retention.json").exists():
        study = read(ROOT / "layers/analysis.json")
        comp = read(ROOT / "layers/comparison.json")
        cost = study["comparison"]
        bare = comp["bare"]["seconds"]
        elapsed = comp["online"]["seconds"] + cost["initialize_s"]
        data["gated"] = dict(
            base_tokens_s=cost["bare_tps"],
            online_tokens_s=cost["online_tps"],
            pooled_loss_pct=cost["loss_pct"],
            including_per_leg_setup_pct=100 * (1 - bare / elapsed),
            including_final_check_pct=100 * (1 - bare / (elapsed + cost["final_check_s"])),
            outputs_per_arm=comp["online"]["outputs"],
            pairs=1,
            losses=[cost["loss_pct"]],
            answers=study["evidence"]["answers"],
        )
        data["layers"] = dict(
            evaluation=[study["reference"]["evaluation"], study["evaluation"]],
            delayed=[
                read(ROOT / name / "retention.json")["snapshot_bytes_by_additional_forwards"]
                for name in ("extended", "layers")
            ],
            board=study["board"],
            interior=study["interior"],
            matched=study["evidence"]["answers"],
            checked=study["pieces"]["pieces"],
            two_sided=study["two_sided"],
            forecasts=study["traffic"]["forwards"],
        )
    data["intervals"] = {}
    for name in ("layers", "layers_pilot"):
        reports = list((ROOT / name).glob("window-*-cpu.json"))
        if not reports or not (ROOT / name / "reach_summary.json").is_file():
            continue
        (path,) = reports
        local = read(path)
        reached = read(ROOT / name / "reach_summary.json")
        if local["receipt"] != reached["receipt"]:
            raise ValueError("two different recordings in the interval summary")
        data["intervals"][name] = dict(
            name="Long contexts" if name == "layers" else "Short pilot",
            start=local["start"],
            end=local["end"],
            writes=local["writes"],
            replies=len(local["answers"]),
            packet=local["packet_bytes"],
            private=local["private_window_bytes"],
            static=local["static_input_bytes"],
            changes=[
                [recipe, r["modified"], r["changed"]]
                for recipe, k in (("Bulk", "bulk"), ("Scatter", "scatter"), ("Chunk", "chunk_c2"))
                for r in [reached["recipes"][k]]
                if r
            ],
        )
    if (ROOT / "clock_analysis.json").exists():
        audit = read(ROOT / "clock_analysis.json")["studies"]
        data["clocks"] = [
            {
                "board": tag,
                "n": c["all"]["n"],
                "late": c["all"]["late"],
                "outside": c["late_and_outside_ge_1ms"],
            }
            for k, tag in (
                ("long_0_first/0", "GPU 0, first"),
                ("long_2/0", "GPU 2"),
                ("long_0/0", "GPU 0, repeat"),
            )
            if k in audit
            for c in [audit[k]["combined"]]
        ]
    if (ROOT / "deadline_overlap.json").exists():
        overlap = read(ROOT / "deadline_overlap.json")
        data["ceiling"] = {
            k: {clock: v[clock]["overall"] for clock in ("nonce", "timer")}
            for k, v in overlap.items()
        }
    if (ROOT / "live_sizes.json").exists():
        scale = read(ROOT / "live_sizes.json")
        data["sizes"] = {
            "samples": {
                k: {
                    "n": v["n"],
                    "late": v["late"],
                    "active": scale["occupancy"][k]["confirmed_local_active"],
                    "excess": v["excess"],
                }
                for k, v in scale["samples"].items()
            },
            "windows": {
                length: {
                    k: [v[s]["mean"] for s in ("question", "late", "twice")]
                    for k, v in w["by_mib"].items()
                }
                for length, w in scale["windows"].items()
                if w["blocks"]
            },
            "scored": scale["scoring"]["n"],
        }
    if (ROOT / "kv_study.json").exists():
        data["kv"] = read(ROOT / "kv_study.json")
    if (ROOT / "scope_analysis.json").exists():
        data["scope"], extra = snapshot(read(ROOT / "scope_analysis.json"))
        rates.extend(extra)
    if (ROOT / "footprint_analysis.json").exists():
        footprints = read(ROOT / "footprint_analysis.json")
        data["footprints"] = {
            k: dict(
                selected=x["distinct_B"]["selected"]["mean"],
                active=x["distinct_B"]["selected_active"]["mean"],
                lane=x["affected_lane_fraction"]["mean"],
                unique=x["unique_fraction"]["mean"],
                curve=x["selected_covered_fraction"],
            )
            for k, x in footprints["recipes"].items()
        }
    if (ROOT / "rank_windows.json").exists():
        windows = read(ROOT / "rank_windows.json")
        data["ranks"] = windows["placement"]["windows"]
        data["false_flags"] = [s["flagged"] for s in windows["ordinary"].values()]
    if (ROOT / "idle.json").exists():
        data["idle"] = {
            name: {
                skip: {
                    group: {
                        width: [s["mean_B"], s["at_least_500_mib"], s["max_B"]]
                        for width, s in durations.items()
                    }
                    for group, durations in groups.items()
                }
                for skip, groups in v["skipped_seconds"].items()
            }
            for name, v in read(ROOT / "idle.json").items()
        }
    if (ROOT / "live_scope.json").exists():
        dataset = read(ROOT / "live_scope.json")
        data["routed"] = {
            k: dataset[k]
            for k in (
                "replayed",
                "scored",
                "first_1800s_gaps",
                "cells",
                "dynamic_minus_joint",
            )
        }
    if not partial:
        a = read(ROOT / "extended_budget.json")
        data.update(
            outputs=read(ROOT / "extended/outputs.json"),
            witness=service["service"]["extended"]["evaluation"]["random_only"],
            temporal=a["empirical_opportunity"],
            deadline=a["observed_bulk_witness_deadline_s"],
        )
    template = (BASE / "ui/explorer.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    if template.count("__REPORT__") != 1:
        raise ValueError("missing template marker")
    return template.replace("__REPORT__", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    (BASE / "explorer.html").write_text(render(args.partial))
