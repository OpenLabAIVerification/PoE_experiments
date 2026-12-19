"""Reproduce the live demonstration's tables from summary rows, on a CPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "live"
GIB = 1 << 30
UNITS = ("prefill", "decode")


def read(path):
    return json.loads((RESULTS / path).read_text())


def series(xs, places=2):
    xs = list(xs)
    return f"{median(xs):.{places}f} [{min(xs):.{places}f}, {max(xs):.{places}f}]"


def comparisons(unit, pairs):
    """Match fixed work, on the same board. Ratios are per pair, never pooled across units."""
    ratios = []
    for label, bare, live in pairs:
        assert bare["mode"] == "bare" and live["mode"] == "live"
        assert not any(x["check"] or x["quick"] for x in (bare, live))
        assert bare["async_scheduling"] and not live["async_scheduling"]
        assert bare["unit"] == live["unit"] == unit
        assert bare["profile"] == live["profile"] and bare["bank"] == live["bank"]
        a, b = bare["work"], live["work"]
        for field in ("requests", "input_tokens", "injected_tokens", "forward_tokens", "generated_tokens",
                      "max_context", "pcie_bytes", "transfers", "inputs_digest", "stagger"):
            assert a.get(field) == b.get(field), field
        ratio = b["seconds"]/a["seconds"]
        ratios.append(100*(ratio-1))
        print(f'{label}  {a["seconds"]:.3f} {b["seconds"]:.3f} s  {ratios[-1]:+.2f}%  '
              f'{a["tokens_per_second"]:.1f} {b["tokens_per_second"]:.1f} forward tokens/s  '
              f'outputs identical {a["outputs_digest"] == b["outputs_digest"]}')
        if "output_hashes" in a:
            same = sum(x == y for x, y in zip(a["output_hashes"], b["output_hashes"], strict=True))
            print(f'  {same}/{a["requests"]} requests with identical outputs')
    print(unit, "pairs", len(pairs), "wall overhead %, median [min, max]", series(ratios))


def describe(rows):
    for r in rows:
        p = r["protocol"]
        w = r["work"]
        m = p["end_memory"]
        print(r["unit"], r["meta"]["job_id"], "duration min", round(w["seconds"]/60, 2),
              "requests", w["requests"], "transfers", w["transfers"], "max context", w["max_context"],
              "p50 input", w["input_lengths"]["p50"], "peak clients", w["max_concurrent"],
              "median batch tokens", p["forward_rows"]["p50"])
        print("  steps", p["commitments"], "rows", p["rows"], "incoming", p["injected"],
              "GB transferred", round(w["pcie_bytes"]/1e9, 2), "reset slots", p["reset_slots"],
              "GB reset", round(p["reset_slots"]*m["kv"]/393216/1e9, 2))
        print("  setup s", round(r["setup_seconds"], 1), "step median ms before/after",
              round(p["median_before_ms"], 3), round(p["median_after_ms"], 3))
        print("  challenges", p["challenges"], "at gates",
              sum(v for k, v in p["gates"].items() if k not in ("None", "-1")),
              "response ms p50 p95 p99 max",
              *(round(v, 3) for v in [*p["reply_ms"].values(), p["max_reply_ms"]]))
        print("  private/witness GB/day", *(round(p[k] / w["seconds"] * 86400 / 1e9, 3)
                                            for k in ("private_bytes", "witness_bytes")))
        print("  memory GiB", {k: round(m[k]/GIB, 4) for k in
              ("total", "cuda_visible", "weights", "kv", "ledger", "hidden_digests", "pad",
               "challenged", "remainder", "checkpoints", "free")})
        active, inactive, act = (p[f"average_{key}_bytes"] for key in ("active", "inactive", "declared"))
        classes = {"active": active, "inactive": inactive, "declared": act,
                   "headroom": m["kv"]-active-inactive, "pad": m["pad"],
                   "ledger+digests": m["ledger"]+m["hidden_digests"]}
        for k in ("total", "cuda_visible"):
            nonweight = m[k]-m["weights"]
            other = nonweight-sum(classes.values())
            assert min(other, *classes.values()) >= 0
            print(f'  nonweight % of {k} ({nonweight/GIB:.3f} GiB)',
                  {cl: round(n/nonweight*100, 3) for cl, n in (classes | {"other": other}).items()})


def matched_rows(path):
    if not path.exists():
        return {}
    rows = {}
    for unit in UNITS:
        for i, board in enumerate(("a", "b")):
            for r in (1, 2):
                mode = "live" if (r+i) % 2 == 0 else "bare"
                name = f"{unit}-{board}-{mode}"
                d = path/str(r)
                f = d/name/"summary.json"
                if not f.exists():
                    f = d/(name+".json")
                if not f.is_file():
                    raise ValueError(f"incomplete paired round, missing {f}")
                row = json.loads(f.read_text())
                assert row["unit"] == unit and row["mode"] == mode
                assert not row["meta"]["files_changed_during_run"]
                rows[unit, board, mode] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", type=Path, default=RESULTS / "matched",
                        help="read a fresh paired.sh output tree in place of the shipped comparison")
    matched = matched_rows(parser.parse_args().matched)
    bank = read("tests/bank.json")
    print("Environment", {k: bank["meta"][k] for k in ("vllm", "python", "torch", "driver", "cublas")})
    print("Source prefixes", Counter(e["n"] for e in bank["entries"]))
    print("Profile", bank["profile"])
    gate = read("tests/gates.json")
    print("Parked snapshots by dispatch", [(r["mode"], r["gates"]) for r in gate["rows"]])
    replay = read("tests/recompute.json")
    print(replay["kernel"], replay["weight"], replay["activation"])
    for k in ("replay", "compact_control"):
        print(k, {name: sum(r[name] for r in replay[k]) for name in
                  ("n", "retained", "kv_mismatch", "hidden_mismatch")})
    for unit in UNITS:
        print("\nPilot, overlapping setup and teardown")
        root = Path("pilot") / unit
        pairs = [(f"{unit} {r}", read(root/f"{r}-bare.json"), read(root/f"{r}-live.json"))
                 for r in (1, 2) if (RESULTS / root / f"{r}-bare.json").exists()]
        if pairs:
            comparisons(unit, pairs)
            describe([live for _, _, live in pairs])
        if matched:
            pairs = [(unit+" "+board, matched[unit, board, "bare"], matched[unit, board, "live"])
                     for board in ("a", "b")]
            print("\nMatched, same board in opposite orders")
            comparisons(unit, pairs)
            runs = [r for label, bare, live in pairs for r in (bare, live)]
            print("  all timed durations in minutes", series(r["work"]["seconds"]/60 for r in runs))
            for r in runs:
                print(" ", r["meta"]["job_id"], r["mode"], r["meta"]["gpu"], r["meta"]["power_cap_w"],
                      "W", r["work"]["forward_tokens"], "forward tokens", r["work"]["generated_tokens"],
                      "generated tokens", r["work"]["steps"], "steps")
            live_runs = [live for _, _, live in pairs]
            describe(live_runs)
            print("  live output digests match across boards",
                  live_runs[0]["work"]["outputs_digest"] == live_runs[1]["work"]["outputs_digest"])
            total = sum(r["protocol"]["challenges"] for r in live_runs)
            print("  total replies", total)
    if (RESULTS / "control" / "decode.json").is_file():
        checks = [read(f"control/{name}.json") for name in ("bare", "control", "decode")]
        assert len({r["work"]["inputs_digest"] for r in checks}) == 1
        print("\nStaggered decode diagnostic")
        for r in checks:
            a = r["work"]["output_hashes"]
            b = checks[1]["work"]["output_hashes"]
            print(r["mode"], r["work"]["steps"], "steps,", sum(x == y for x, y in zip(a, b, strict=True)),
                  "of", len(b), "outputs match uninstrumented V1")
        burst = read("control/burst.json")["work"]
        print("Burst V1 control, pilot outputs identical", [
            burst["outputs_digest"] == read(f"pilot/decode/{i}-live.json")["work"]["outputs_digest"]
            for i in (1, 2)])
    if (RESULTS / "control" / "full.json").exists():
        control = read("control/full.json")["work"]
        for board in ("a", "b"):
            for mode in ("bare", "live"):
                sample = matched["decode", board, mode]["work"]
                if sample["inputs_digest"] == control["inputs_digest"]:
                    same = sum(x == y for x, y in zip(sample["output_hashes"], control["output_hashes"], strict=True))
                    print("Full decode control vs", board, mode, "match", same, "differ",
                          control["requests"]-same, "of", control["requests"], "control steps", control["steps"])
    print("\nAudits, all record and response comparisons")
    samples = Counter()
    measured = {unit: [] for unit in UNITS}
    for path in sorted((RESULTS / "audits").glob("*.json")):
        row = read(path)
        print(path.stem, row["input_source"], row["selection"], len(row["verified"]), "of", row["challenges"])
        if row["selection"] == "random":
            unit = row["unit"]
            candidates = [read(f)["protocol"] for f in (RESULTS / "matched").glob(f"*/{unit}-*-live.json")]
            source, = [p for p in candidates if p["receipt"] == row["receipt"]]
            assert source["challenges"] == row["challenges"] and source["commitments"] == row["commitments"]
            assert len({c["cid"] for c in row["verified"]}) == len(row["verified"])
        for c in row["verified"]:
            assert c["response_match"]
            if row["selection"] == "random":
                measured[row["unit"]].append(c)
                assert c["scheduler_labels_match"]
                samples[row["unit"]] += 1
                samples["records"] += c["records"]
            print("  cid T gate metadata_from first last requests forwards retained inert incoming records match",
                  *(c[k] for k in ("cid", "T", "gate", "metadata_from", "first_replayed", "last_replayed",
                     "requests", "forwards", "forward_rows", "shape_only_rows", "injected", "records",
                     "response_match")), "label comparison", c.get("scheduler_labels_match", "n/a"))
    print("Random audit totals", dict(samples))
    for role, checks in measured.items():
        if checks:
            print(role, "records", sum(c["records"] for c in checks), "incoming", sum(c["injected"] for c in checks),
                  "forwards", series((c["forwards"] for c in checks), 1),
                  "requests", series((c["requests"] for c in checks), 1),
                  "same labels", sum(c["scheduler_labels_match"] for c in checks))
            print("  window + rebuild s", series(c["window_seconds"] + c["rebuild_seconds"] for c in checks))
    if matched:
        print("All sustained replies", sum(row["protocol"]["challenges"] for row in matched.values()
                                            if row["mode"] == "live"))
    print("\nJob, GPU, power cap and source differences from each recorded snapshot")
    def measurements(obj, stem):
        # A summary can hold multiple jobs. Derived tables and detailed sidecars
        # have no job of their own and must not hide a missing primary measurement.
        if isinstance(obj, dict):
            if "meta" in obj and isinstance(obj["meta"], dict) and "script_sha256" in obj["meta"]:
                yield stem, obj["meta"]
                return
            for key, value in obj.items():
                if isinstance(value, (dict, list)):
                    yield from measurements(value, f"{stem}.{key}")
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                if isinstance(value, (dict, list)):
                    yield from measurements(value, f"{stem}[{i}]")

    for path in sorted(RESULTS.rglob("*.json")):
        stem = path.relative_to(RESULTS)
        entries = list(measurements(read(path), str(stem)))
        if not entries:
            if stem.parts[0] in ("matched", "pilot", "audits", "control"):
                raise ValueError(f"{stem} missing job metadata")
            print(stem, "supplementary record without independent source hashes")
        for name, m in entries:
            diffs = [f for f, h in m["script_sha256"].items()
                     if not (ROOT/f).is_file() or hashlib.sha256((ROOT/f).read_bytes()).hexdigest() != h]
            print(name, m["job_id"], m["gpu"], m["power_cap_w"], "W", m.get("vllm", "n/a"),
                  "changed since", diffs, "during", m.get("files_changed_during_run", []))


if __name__ == "__main__":
    main()
