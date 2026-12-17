"""Recompute the live combined demo from public summary, timing and audit rows on a CPU."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import combined
import remainder

ROOT = Path(os.environ.get("POE_COMBINED_ROWS", HERE.parent / "results" / "combined"))
MIB, GIB = 2**20, 2**30


def series(values, digits=2):
    a = np.asarray(list(values))
    return f"{np.median(a):.{digits}f} [{a.min():.{digits}f}, {a.max():.{digits}f}]"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def details(path, r):
    d = read(path.with_suffix(".detail.json"))
    p = r["protocol"]
    assert d["receipt"] == p["receipt"] and d["job_id"] == r["meta"]["job_id"]
    assert p["commitments"] == r["work"]["steps"] == len(d["steps"]["interval_ns"])
    assert p["challenges"] == len(d["replies"]["witness"])
    assert p["setup_memory"]["ok"] and p["responder"]["kind"] == "native_p2"
    assert p["reset_slots"] == sum(d["resets"]["slots"])
    assert r["decode_attention_cut"] == combined.PLAN
    w, s = r["warm_dispatch"], r["dispatch"]
    g, a = s["projections"], s["prefill"]
    assert g["gate_sites"] == g["cooperative_sites"] == 256 and s["grouped_decode_calls"]
    issued = g["cooperative_calls"] - w["projections"]["cooperative_calls"]
    counts = Counter(a["counts"]) - Counter(w["prefill"]["counts"])
    fallback = Counter(a["fallback"]) - Counter(w["prefill"]["fallback"])
    print(path.stem, "serving host calls (excl. graph replays): GEMM", issued,
          "FA3", dict(counts), "fallback", dict(fallback))
    if r["unit"] == "prefill":
        assert issued and counts["layer_calls"]
    replies = {k: np.asarray(v) for k, v in d["replies"].items()}
    assert np.allclose(np.percentile(replies["witness"], [50, 95, 99])/1e6,
                       [p["reply_ms"][k] for k in ("p50", "p95", "p99")])
    endpoints = read(ROOT / "endpoints" / path.name)
    assert endpoints["receipt"] == d["receipt"] and endpoints["job_id"] == d["job_id"]
    assert endpoints["derived_by"] == sha(HERE / "combined_endpoints.py")
    assert endpoints["cid"] == d["replies"]["cid"]
    width = endpoints["width_ns"]
    replies["pickup_min"] = np.asarray(endpoints["request_min_ns"])
    replies["return_min"] = np.asarray(endpoints["reply_min_ns"])
    core = sum(replies[k] for k in ("lock", "enqueued", "gate_wait", "answer"))
    assert np.array_equal(replies["witness"], replies["pickup_min"] + core + replies["return_min"] + width)
    print("  endpoint interval width us", width/1000, "max request / reply lower limits ms",
          *(round(replies[k].max()/1e6, 3) for k in ("pickup_min", "return_min")))
    for i in np.flatnonzero(replies["witness"] > 10_000_000):
        print("  over 10 ms", replies["cid"][i], "T", replies["t"][i], combined.label(replies["gate"][i]),
              {k: round(float(replies[k][i])/1e6, 3) for k in
               ("witness", "pickup_min", "lock", "enqueued", "gate_wait", "answer", "gpu", "return_min")})
    labels = [combined.label(g) for g in replies["gate"]]
    print("  gate counts", dict(Counter(labels)))
    for i, label in enumerate(labels):
        if label == "reset":
            # Challenges refer to the committed step t. The running step t+1 is at array index t.
            t = replies["t"][i]
            slots = d["resets"]["slots"][t]
            done, _ = combined.before_layer(replies["gate"][i], slots, 0, p["ingress"]["chunk"])
            print("  reset cid", replies["cid"][i], "slots", done, "of", slots,
                  "witness ms", round(replies["witness"][i]/1e6, 3))
    return replies


def compare(rows):
    unit = rows[0][1]["unit"]
    bare = [r for _, r in rows if r["mode"] == "bare"]
    live = [r for _, r in rows if r["mode"] == "live"]
    assert len(bare) == len(live) >= 2
    assert [r["mode"] for _, r in rows] in (["bare", "live", "live", "bare"], ["live", "bare", "bare", "live"])
    assert all(r["async_scheduling"] for r in bare) and not any(r["async_scheduling"] for r in live)
    assert len({(r["meta"]["gpu"], r["meta"]["board"], r["meta"]["power_cap_w"],
                 r["meta"]["torch"], r["meta"]["vllm"]) for _, r in rows}) == 1
    assert len({r["meta"]["job_id"] for _, r in rows}) == len(rows)
    w = bare[0]["work"]
    print("\n", unit, "rounds", len(live), "order", [r["mode"] for _, r in rows])
    print("  peak clients per run", [r["work"]["max_concurrent"] for _, r in rows])
    print("  work", {k: w[k] for k in ("requests", "max_context", "max_concurrent", "forward_tokens",
                                        "input_tokens", "generated_tokens", "injected_tokens", "pcie_bytes")})
    replies = []
    for path, r in rows:
        a = r["work"]
        assert not r["check"] and not r["quick"] and r["bank"] == bare[0]["bank"]
        assert all(w[k] == a[k] for k in ("inputs_digest", "requests", "forward_tokens",
                                          "generated_tokens", "injected_tokens", "pcie_bytes"))
        assert r["profile"] == bare[0]["profile"]
        print(path.stem, r["meta"]["job_id"], r["mode"], round(a["seconds"], 3), "s",
              round(a["tokens_per_second"], 2), "tokens/s", a["steps"], "steps",
              "different outputs vs first stock", sum(x != y for x, y in zip(w["output_hashes"],
                                                                             a["output_hashes"], strict=True)))
        if r["mode"] == "live":
            replies.append(details(path, r))
    for group in (bare, live):
        print("  matches of all outputs within", group[0]["mode"], [
            sum(x == y for x, y in zip(group[0]["work"]["output_hashes"], r["work"]["output_hashes"], strict=True))
            for r in group])
        print(" ", group[0]["mode"], "distinct output digests", len({r["work"]["outputs_digest"] for r in group}))
        for label in ("seconds", "tokens_per_second", "first_token_ms", "token_gap_ms", "request_latency_ms"):
            for pct in (("p50", "p99") if label.endswith("_ms") else ("",)):
                values = [r["work"][label] for r in group]
                if pct and not values[0]:
                    continue
                print(" ", label, pct, series((v[pct] if pct else v for v in values)))
    for key in ("cuda_used", "torch_allocated", "torch_reserved"):
        def after_pin(r):
            stage = r["bank_stages"][-1]
            assert stage["tag"] == "bank pinned"
            return stage[key]/MIB
        print("  after engine and bank, before warmup, live minus stock", key, "MiB",
              series(after_pin(l) - after_pin(b) for b, l in zip(bare, live, strict=True)))
    for label in ("seconds", "tokens_per_second"):
        print(" ", label, "paired change %", series(100*(l["work"][label]/b["work"][label] - 1)
                                                     for b, l in zip(bare, live, strict=True)))
    return replies


def timing(replies, verbose=True):
    """All witness observations, including delayed replies. No filtering by duration."""
    def q(a, pct):
        return np.percentile(a, pct)/1e6

    for metric in (("witness", "gpu", "gate_wait", "enqueued", "pickup_min", "return_min", "answer") if verbose else ("witness",)):
        print(" ", metric, "ms per run p50 / p95 / p99 / max",
              " / ".join(series((q(reply[metric], pct) for reply in replies), 3) for pct in (50, 95, 99, 100)))
    parked = []
    for r in replies:
        # The launch timestamps cover the final attempt only. The residual also
        # includes any retry, lock or other work before that launch returned.
        keep = (r["parked"] >= 0) & (r["gate"] > 0) & (r["started"] >= 0)
        if keep.any():
            parked.append((r["gate_wait"][keep] - np.maximum(r["parked"], r["started"])[keep], r["parked"][keep]))
    if parked:
        for i, stage in enumerate(("before launch return (residual)", "from launch return to observed park")):
            print(" ", stage, "ms, positive gates, p50 / p95 / p99",
                  " / ".join(series((q(pair[i], pct) for pair in parked), 3) for pct in (50, 95, 99)))
    pooled = {k: np.concatenate([r[k] for r in replies]) for k in replies[0]}
    print("  pooled replies", len(pooled["cid"]), "over 3 / 5 / 10 ms",
          *(int((pooled["witness"] > t * 1e6).sum()) for t in (3, 5, 10)))
    if verbose:
        print("  pooled p50/p95/p99/max ms", q(pooled["witness"], [50, 95, 99, 100]).round(3))
        print("  pooled largest GPU duration ms", round(float(max(pooled["gpu"]))/1e6, 3))
        labels = np.array([combined.label(int(g)) for g in pooled["gate"]])
        for name in sorted(set(labels)):
            keep = labels == name
            print(" ", name, "n", keep.sum(), "pooled p50/p99/max ms",
                  q(pooled["witness"][keep], [50, 99, 100]).round(3))
        for r in replies:
            i = np.argmax(r["witness"])
            print("  slowest", r["cid"][i], combined.label(int(r["gate"][i])),
                  {k: round(float(r[k][i])/1e6, 3) for k in ("witness", "pickup_min", "lock", "enqueued", "gate_wait", "answer", "gpu", "return_min")})


def memory(live):
    data = [r["protocol"]["setup_memory"] for r in live]
    for k in ("total", "challenged", "remainder", "pad", "kv", "weights"):
        print(" ", k, "GiB", series((m[k]/GIB for m in data), 3))
    print("  challenged %", series(100*m["challenged"]/m["total"] for m in data))
    print("  min free between steps MiB", series(r["protocol"]["serving_memory"]["min_free"]/MIB for r in live))
    print("  measured memory breakdown MiB")
    measured = [remainder.measured(r) for r in live]
    for k in measured[0]["parts"]:
        print("   ", k, series(m["parts"][k]/MIB for m in measured))
    print("  reset GiB per run", [round(r["protocol"]["reset_slots"] *
           r["protocol"]["setup_memory"]["kv"] / (combined.engine.BLOCKS * combined.engine.BS) / GIB, 3) for r in live])
    for k in ("commitments", "challenges", "reset_slots", "record_bytes", "private_bytes", "witness_bytes"):
        print(" ", k, [r["protocol"][k] for r in live])


def primary(folder):
    for p in sorted((ROOT / folder).glob("*.json")):
        if p.name.endswith((".detail.json", ".native.json")):
            continue
        r = read(p)
        m = r["meta"]
        assert m["gpu"] and m["power_cap_w"] and m["script_sha256"] and not m["files_changed_during_run"]
        changed = [f for f, h in m["script_sha256"].items()
                   if not (HERE.parent/f).is_file() or sha(HERE.parent/f) != h]
        if changed:
            print("  sources changed since", p.stem, changed)
        yield p, r


def verify_audits(receipts):
    seen = set()
    checks = Counter()
    for path, audit in primary("audits"):
        run, r = receipts[audit["receipt"]]
        seen.add(run)
        p = r["protocol"]
        assert (audit["commitments"], audit["challenges"]) == (p["commitments"], p["challenges"])
        assert audit["meta"].get("calibration_sha256") == r["meta"].get("calibration_sha256")
        assert audit["decode_attention_cut"] == r["decode_attention_cut"]
        d = read(run.with_suffix(".detail.json"))["replies"]
        print("audit", path.stem, audit["meta"]["job_id"], run.stem, audit["selection"], audit.get("random_ids", ""))
        cohort = run.parent.name
        checks[cohort + " audited workers"] += 1
        checks[cohort + " random"] += len(audit.get("random_ids",
                                                    audit["verified"] if audit["selection"] == "random" else []))
        print("  audit totals", len(audit["verified"]), "replies",
              sum(c["records"] for c in audit["verified"]), "record checks",
              round(sum(c["rebuild_seconds"] for c in audit["verified"]), 2), "rebuild seconds")
        selected = {c["cid"] for c in audit["verified"]}
        assert set(audit.get("random_ids", ())) <= selected
        for group in audit.get("cover", ()):
            if group == "slowest":
                assert d["cid"][int(np.argmax(d["witness"]))] in selected
            else:
                assert any(combined.label(c["gate"]) == group for c in audit["verified"])
        for row in audit["verified"]:
            checks[cohort + " records"] += row["records"]
            checks[cohort + " matches"] += 1
            i = d["cid"].index(row["cid"])
            gate = row["gate"]
            assert (d["gate"][i], d["t"][i]) == (-2 if gate is None else gate, row["T"])
            assert row["response_match"] and row["scheduler_labels_match"]
            assert row["reply_ms"] == d["witness"][i]/1e6
            if gate is not None:
                s = row["pending_step"]
                done = combined.before_layer(gate, s["resets"], s["incoming"], p["ingress"]["chunk"])
                assert done == (s["resets_done"], s["incoming_done"])
                assert s["layers_written"] == combined.layers_written(gate)
            print(" ", row["cid"], combined.label(gate), gate, "T", row["T"], "records", row["records"],
                  "reply ms", round(row["reply_ms"], 3), "rebuild s", round(row["rebuild_seconds"], 3),
                  row.get("pending_step", ""))
    print("verified totals", dict(checks))
    print("  timed supplemental samples", checks["rounds matches"] - checks["rounds random"])
    return seen


def main():
    all_live = {}
    if not (ROOT / "rounds").is_dir():
        raise FileNotFoundError("no serving rounds in " + str(ROOT))
    for p, r in primary("checks"):
        print(p.stem, r["meta"]["job_id"], r["meta"]["gpu"], r["meta"]["power_cap_w"], "W")
        if "trials" in r:
            assert all(t["bitwise"] for t in r["trials"])
            print("  FA3", r["queries"], "stops", [t["stopped"] for t in r["trials"]])
        if "forced_graph_exact" in r:
            assert r["forced_graph_exact"]
            print("  GEMM", r["exact_m"], "forced K steps", r["forced_k_steps"])
        if r.get("mode") == "protocol":
            assert r["all_fit_the_log_and_match"]
            print("  responder protocol replies", r["replies"])
    refs = {}
    ref_outputs = {}
    for path, r in primary("reference"):
        w = r["work"]
        all_live[r["protocol"]["receipt"]] = path, r
        print(" ", r["profile"]["model"], r["meta"]["gpu"], r["meta"]["power_cap_w"], "W",
              "requests", w["requests"], "challenged GiB", r["protocol"]["setup_memory"]["challenged"]/GIB)
        refs[sha(path)] = path
        prior = ref_outputs.setdefault(r["unit"], w["outputs_digest"])
        print("  same outputs as first calibration of role", prior == w["outputs_digest"])
        print("calibration", path.stem, r["meta"]["job_id"], r["unit"], "window", r.get("submission_window", 0),
              "s", round(w["seconds"], 3), "tokens/s", round(w["tokens_per_second"], 2), "steps", w["steps"])
        assert r["check"] and r["account"] == "fixed"
        replies = details(path, r)
        if "parked" not in replies:
            aux = read(path.with_suffix(".native.json"))
            assert aux["receipt"] == r["protocol"]["receipt"]
            replies.update({k: np.asarray(aux[k]) for k in ("started", "parked")})
        timing([replies], False)
    timed = sorted(primary("rounds"), key=lambda x: x[1]["start_utc_ns"])
    for (_, a), (_, b) in zip(timed, timed[1:]):
        assert a["end_utc_ns"] < b["start_utc_ns"]
    timed_live = [r for _, r in timed if r["mode"] == "live"]
    print("  total timed challenges", sum(r["protocol"]["challenges"] for r in timed_live),
          "commitments", sum(r["protocol"]["commitments"] for r in timed_live))
    print("  reset cap", combined.RESET_CHUNK, "slots,", combined.RESET_CHUNK * combined.engine.SLOT *
          combined.engine.LAYERS / MIB, "MiB")
    print("  extra profile margin MiB", 2*remainder.MARGIN/MIB, "allowance MiB", remainder.ALLOWANCE/MIB)
    for unit in ("prefill", "decode"):
        rows = [(p, r) for p, r in timed if r["unit"] == unit]
        if not rows:
            continue
        m = rows[0][1]["meta"]
        print(m["gpu"], m["power_cap_w"], "W", m["torch"], m["vllm"], rows[0][1]["profile"])
        live = []
        for p, r in rows:
            if r["mode"] == "live":
                all_live[r["protocol"]["receipt"]] = p, r
                ref = refs[r["meta"]["calibration_sha256"]]
                name = combined.calibration(unit, ref)
                assert name == r["protocol"]["setup_memory"]["profile"]
                assert read(ref)["work"]["inputs_digest"] == r["work"]["inputs_digest"]
                print(" ", p.stem, "ref", ref.stem, "identical to calibration output",
                      read(ref)["work"]["outputs_digest"] == r["work"]["outputs_digest"])
                live.append(r)
        if len(rows) == 4:
            replies = compare(rows)
            print("  rate Hz", [r["protocol"]["rate_hz"] for r in live])
            timing(replies)
            memory(live)
        for ctrl, control in primary("validation"):
            if control["unit"] == unit:
                assert control["work"]["inputs_digest"] == rows[0][1]["work"]["inputs_digest"]
                print(ctrl.stem, control["meta"]["job_id"], control["mode"], "schedule", control["decode_attention_cut"])
                if "agreement" in control:
                    c = control["agreement"]
                    run, ref = all_live[control["live_receipt"]]
                    assert control["runner"] == ref["runner"] and not control["async_scheduling"]
                    assert control["work"]["active_clients"] == ref["work"]["active_clients"]
                    assert control["work"]["steps"] == ref["work"]["steps"]
                    assert sum(x == y for x, y in zip(control["work"]["output_hashes"],
                                                       ref["work"]["output_hashes"], strict=True)) == c["matched"]
                    print("  against", run.stem, "matching sequences", c["matched"], "first token matches",
                          c["first_token_matches"], "shared prefix", c["tokens_before_first_difference"], "tokens",
                          "median [min,max]", series(c["shared_prefix_tokens"]))
                for p, r in rows:
                    changed = sum(x != y for x, y in zip(control["work"]["output_hashes"],
                                                        r["work"]["output_hashes"], strict=True))
                    print(" ", p.stem, "matching", r["work"]["requests"] - changed, "differing", changed)
    seen = verify_audits(all_live)
    print("Timed live runs without replay", [p.stem for p, r in timed if r["mode"] == "live" and p not in seen])


if __name__ == "__main__":
    main()
