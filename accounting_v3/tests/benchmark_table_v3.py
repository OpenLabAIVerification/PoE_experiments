"""Sanitized aggregate row exporter & Markdown table renderer for repeated V3 matched controls."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

RUN_RE = re.compile(r"^(decode|prefill)-r(\d+)-(bare|sync|schedule|live)$")
MODES = ("bare", "sync", "schedule", "live")


def sanitize_row(unit: str, repeat: int, mode: str, raw: dict) -> dict:
    w = raw["work"]
    row: dict = dict(
        unit=unit,
        repeat=repeat,
        mode=mode,
        job_id=raw.get("job_id"),
        device=raw.get("device"),
        source_sha256=raw.get("source_sha256"),
        source_end_sha256=raw.get("source_end_sha256"),
        vllm=raw.get("vllm"),
        torch=raw.get("torch"),
        cuda=raw.get("cuda"),
        async_scheduling=raw.get("async_scheduling"),
        coverage=raw.get("coverage"),
        stride=raw.get("stride"),
        quick=raw.get("quick"),
        requests=w["requests"],
        steps=w["steps"],
        forward_tokens=w["forward_tokens"],
        injected_tokens=w["injected_tokens"],
        generated_tokens=w["generated_tokens"],
        max_concurrent=w.get("max_concurrent"),
        seconds=w["seconds"],
        tokens_per_second=w["tokens_per_second"],
        ttft_p50_ms=w["first_token_ms"].get("p50"),
        gap_p50_ms=w["token_gap_ms"].get("p50"),
        request_latency_p50_ms=w["request_latency_ms"].get("p50"),
        outputs_digest=w["outputs_digest"],
        output_hashes=w["output_hashes"],
    )
    p = raw.get("protocol")
    if p is not None:
        m = p["memory"]
        row["protocol"] = dict(
            public_log_ok=p["public_log_ok"],
            commitments=p["commitments"],
            challenges=p["challenges"],
            reply_ms=p["reply_ms"],
            max_reply_ms=p["max_reply_ms"],
            gpu_challenge_ms=p["gpu_challenge_ms"],
            max_span_b0_ms=p["max_span_b0_ms"],
            on_time=p["on_time"],
            slightly_late=p["slightly_late"],
            very_late=p["very_late"],
            reset_rows=p["reset_rows"],
            before_step_p50_ms=p["before_step_ms"].get("p50"),
            after_step_p50_ms=p["after_step_ms"].get("p50"),
            max_after_ms=p["max_after_ms"],
            replies_after_commit=p.get("responder_stats", {}).get("replies_after_commit", 0),
            memory=dict(
                total_bytes=m["total"],
                challenged_bytes=m["challenged"],
                remainder_bytes=m["remainder"],
                limit_bytes=m["limit"],
                total_weight_param_bytes=m["weights"],
                weight_tail_bytes=m["weight_tails"],
                challenged_weight_bytes=m["weights"] - m["weight_tails"],
                kv_bytes=m["kv"],
                pad_bytes=m["pad"],
                checkpoints_bytes=m["checkpoints"],
                ledger_bytes=m["ledger"],
                ok=m["ok"],
                profile=m["profile"],
            ),
        )
    return row


def _seq_matches(a_hashes: List[str], b_hashes: List[str]) -> str:
    n = min(len(a_hashes), len(b_hashes))
    same = sum(1 for x, y in zip(a_hashes, b_hashes) if x == y)
    return f"{same}/{n}"


def aggregate_benchmark(base_dir: Path) -> dict:
    rows: List[dict] = []
    for sub in sorted(base_dir.iterdir()):
        if not sub.is_dir():
            continue
        m = RUN_RE.match(sub.name)
        if not m:
            continue
        sf = sub / "summary_v3.json"
        if not sf.exists():
            continue
        unit, rep_s, mode = m.group(1), m.group(2), m.group(3)
        raw = json.loads(sf.read_text())
        if raw.get("source_sha256") != raw.get("source_end_sha256"):
            raise RuntimeError(f"source_sha256 changed in {sub.name}")
        rows.append(sanitize_row(unit, int(rep_s), mode, raw))

    if not rows:
        raise ValueError(f"no matched control runs found under {base_dir}")

    src_hashes = sorted({r["source_sha256"] for r in rows})
    devices = sorted({r["device"] for r in rows})
    by_unit_mode: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_unit_mode[r["unit"]][r["mode"]].append(r)

    summary: dict = dict(
        source_sha256=src_hashes[0] if len(src_hashes) == 1 else src_hashes,
        devices=devices,
        vllm=rows[0]["vllm"],
        torch=rows[0]["torch"],
        cuda=rows[0]["cuda"],
        units={},
        runs=[{k: v for k, v in r.items() if k != "output_hashes"} for r in rows],
    )

    for unit in ("decode", "prefill"):
        if unit not in by_unit_mode:
            continue
        u_modes = by_unit_mode[unit]
        mode_aggs: dict = {}
        ref_bare_med = float(np.median([r["seconds"] for r in u_modes["bare"]])) if "bare" in u_modes else None
        ref_sync_med = float(np.median([r["seconds"] for r in u_modes["sync"]])) if "sync" in u_modes else None
        ref_sched_med = float(np.median([r["seconds"] for r in u_modes["schedule"]])) if "schedule" in u_modes else None
        bare_hashes = u_modes["bare"][0]["output_hashes"] if "bare" in u_modes else None
        sched_hashes = u_modes["schedule"][0]["output_hashes"] if "schedule" in u_modes else None

        for mode in MODES:
            mlist = sorted(u_modes.get(mode, []), key=lambda x: x["repeat"])
            if not mlist:
                continue
            secs = [r["seconds"] for r in mlist]
            tps = [r["tokens_per_second"] for r in mlist]
            med_s = float(np.median(secs))
            med_tps = float(np.median(tps))
            # Check determinism across repeats of same mode
            self_match = all(r["output_hashes"] == mlist[0]["output_hashes"] for r in mlist)
            agg: dict = dict(
                repeats=len(mlist),
                steps=sorted({r["steps"] for r in mlist}),
                requests=mlist[0]["requests"],
                forward_tokens=mlist[0]["forward_tokens"],
                injected_tokens=mlist[0]["injected_tokens"],
                max_concurrent=max(r["max_concurrent"] or 0 for r in mlist),
                seconds_median=med_s,
                seconds_min=min(secs),
                seconds_max=max(secs),
                seconds_spread=max(secs) - min(secs),
                tps_median=med_tps,
                tps_min=min(tps),
                tps_max=max(tps),
                ttft_p50_median_ms=float(np.median([r["ttft_p50_ms"] for r in mlist if r["ttft_p50_ms"] is not None])),
                gap_p50_median_ms=float(np.median([r["gap_p50_ms"] or 0.0 for r in mlist])),
                vs_bare_pct=(100.0 * (med_s / ref_bare_med - 1.0)) if ref_bare_med else None,
                vs_sync_pct=(100.0 * (med_s / ref_sync_med - 1.0)) if ref_sync_med else None,
                vs_schedule_pct=(100.0 * (med_s / ref_sched_med - 1.0)) if ref_sched_med else None,
                repeat_deterministic=self_match,
                match_vs_bare=_seq_matches(bare_hashes, mlist[0]["output_hashes"]) if bare_hashes else None,
                match_vs_schedule=_seq_matches(sched_hashes, mlist[0]["output_hashes"]) if sched_hashes else None,
            )
            if mode == "live":
                plist = [r["protocol"] for r in mlist]
                agg["live"] = dict(
                    all_public_log_ok=all(p["public_log_ok"] for p in plist),
                    total_challenges=sum(p["challenges"] for p in plist),
                    challenges_per_run=[p["challenges"] for p in plist],
                    reply_p50_ms_median=float(np.median([p["reply_ms"]["p50"] for p in plist])),
                    reply_p95_ms_max=max(p["reply_ms"]["p95"] for p in plist),
                    reply_max_ms_overall=max(p["max_reply_ms"] for p in plist),
                    gpu_chal_p50_ms_median=float(np.median([p["gpu_challenge_ms"]["p50"] for p in plist])),
                    reset_rows_per_run=[p["reset_rows"] for p in plist],
                    replies_after_commit_total=sum(p["replies_after_commit"] for p in plist),
                    memory=plist[0]["memory"],
                )
            mode_aggs[mode] = agg
        summary["units"][unit] = mode_aggs

    # Optional handoff summary rows (sanitized)
    handoff: dict = {}
    for name in ("handoff-prefill", "handoff-decode-c1", "handoff-decode-c150"):
        sf = base_dir / name / "summary_v3.json"
        if sf.exists():
            raw = json.loads(sf.read_text())
            handoff[name] = sanitize_row(raw["unit"], 1, raw["mode"], raw)
            handoff[name].pop("output_hashes", None)
    if handoff:
        summary["handoff"] = handoff
    return summary


def render_markdown(agg: dict) -> str:
    lines: List[str] = []
    lines.append(f"Device: `{agg['devices'][0] if len(agg['devices']) == 1 else agg['devices']}` | `source_sha256`: `{str(agg['source_sha256'])[:16]}`")
    lines.append("")
    for unit in ("decode", "prefill"):
        if unit not in agg["units"]:
            continue
        um = agg["units"][unit]
        any_m = um.get("live") or um.get("bare")
        lines.append(
            f"### {unit.capitalize()} ({any_m['requests']} requests, {any_m['forward_tokens']:,} forward tok, "
            f"{any_m['repeats']} interleaved repeats; `bare` steps={um['bare']['steps']}, others={um['live']['steps']})"
        )
        lines.append("")
        lines.append("| Mode | Elapsed med [min–max] (s) | Throughput med (tok/s) | vs `bare` | vs `sync` | vs `schedule` | Match `bare` | Match `schedule` | Deterministic |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for mode in MODES:
            if mode not in um:
                continue
            m = um[mode]
            vb = "—" if mode == "bare" else f"{m['vs_bare_pct']:+.2f}%"
            vs = "—" if mode == "sync" else f"{m['vs_sync_pct']:+.2f}%"
            vc = "—" if mode == "schedule" else f"{m['vs_schedule_pct']:+.2f}%"
            lines.append(
                f"| `{mode}` | {m['seconds_median']:.3f} [{m['seconds_min']:.3f}–{m['seconds_max']:.3f}] | "
                f"{m['tps_median']:.1f} | {vb} | {vs} | {vc} | {m['match_vs_bare']} | {m['match_vs_schedule']} | "
                f"{'yes' if m['repeat_deterministic'] else 'NO'} |"
            )
        if "live" in um and "live" in um["live"]:
            lv = um["live"]["live"]
            mem = lv["memory"]
            lines.append("")
            lines.append(
                f"*Live (`C=1`, `2 Hz`, `--check`):* {lv['total_challenges']} challenges across {um['live']['repeats']} repeats "
                f"(`public_log_ok={lv['all_public_log_ok']}`), reply p50 **{lv['reply_p50_ms_median']:.2f} ms**, "
                f"max p95 **{lv['reply_p95_ms_max']:.2f} ms**, overall max **{lv['reply_max_ms_overall']:.2f} ms**, "
                f"GPU chal p50 **{lv['gpu_chal_p50_ms_median']:.2f} ms**, "
                f"post-`commit_gate` `l=L` hits={lv['replies_after_commit_total']}, resets/run={lv['reset_rows_per_run']}, "
                f"challenged={mem['challenged_bytes']/(1<<30):.2f} GiB (W={mem['challenged_weight_bytes']/(1<<30):.2f} GiB + "
                f"KV={mem['kv_bytes']/(1<<30):.2f} GiB + pad={mem['pad_bytes']/(1<<30):.2f} GiB; tails={mem['weight_tail_bytes']:,} B)."
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench_dir", type=Path)
    ap.add_argument("--export-json", type=Path, default=None)
    args = ap.parse_args()
    agg = aggregate_benchmark(args.bench_dir)
    if args.export_json is not None:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(agg, indent=2) + "\n")
    print(render_markdown(agg))


if __name__ == "__main__":
    main()
