"""Validate complete private runs before exporting timings and aggregate counts."""
import argparse
from pathlib import Path
import sys

import numpy as np

import budget

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RESULTS = BASE / "results"
sys.path.insert(0, str(BASE / "answer_time"))
import export as study
import combined
import offline
import rowmeta
import witness_log

TAGS = ("p1", "d1", "d2", "p2")
REFS = RESULTS / "coverage_demo/rounds"
CHECKS = RESULTS / "answer_time/checks.json"
RELAY = RESULTS / "answer_time/admission/sc3.json"


def serving(root, tag):
    path = root / tag
    summary = study.read(path / "summary.json")
    meta, work, protocol = (summary[k] for k in ("meta", "work", "protocol"))
    ref = study.read(REFS / (tag[0]+"l2.json"))
    assert not meta["files_changed_during_run"] and meta["memory_policy"] == "bound"
    assert meta["prime"] == "both" and not meta["sampled"] and not meta.get("trace")
    assert meta["allocator_warmup"]["rows"] > 0
    assert "validation/serve_combined.py" in meta["command"]
    assert {"validation/serve_combined.py", "validation/run.sh"} <= set(meta["script_sha256"])
    study.sources_match(meta)
    for k in ("gpu", "power_cap_w", "board", "calibration_sha256"):
        assert meta[k] == ref["meta"][k]
    for k in ("profile", "unit", "mode", "quick", "bank", "submission_window", "account",
              "filler", "decode_attention_cut"):
        assert summary[k] == ref[k]
    for k in ("inputs_digest", "outputs_digest", "output_hashes", "steps", "requests",
              "forward_tokens", "generated_tokens", "injected_tokens"):
        assert work[k] == ref["work"][k]
    assert summary["mode"] == "live" and not summary["quick"] and summary["account"] == "profile"
    assert protocol["rate_hz"] == 4 and protocol["setup_memory"]["ok"]
    assert protocol["rows"] == work["forward_tokens"] + work["injected_tokens"]
    dispatch = summary["dispatch_check"]
    assert not any(dispatch[k] for k in ("mismatches", "fused_fallback", "attention_fallback"))
    checks = study.read(CHECKS)
    assert meta["original"] == ref["meta"]["responder_sha256"] == checks["variants"]["release"]
    assert meta["responder_sha256"] == checks["checks"]["check6"]["meta"]["responder_sha256"]
    assert meta["responder_sha256"] == checks["variants"]["balanced"]
    prefill = summary["unit"] == "prefill"
    assert meta.get("admission_relay") == ("first" if prefill else None)
    generated = (study.read(RELAY)["meta"]["generated_sha256"] if prefill else
                 ref["dispatch"]["projections"]["generated_sha256"])
    for stage in ("warm_dispatch", "dispatch"):
        assert summary[stage]["projections"]["generated_sha256"] == generated

    native, endpoints, ns = study.durations(path, summary)
    reported = study.read(root / "endpoints" / (tag+".json"))
    assert reported["receipt"] == protocol["receipt"] and reported["job_id"] == meta["job_id"]
    assert all(reported[k] == v for k, v in endpoints.items())
    records = witness_log.read(path / "witness.log", protocol["receipt"])
    state = witness_log.state(records)
    plan = state["plan"]
    assert state["open"] is None and not state["pending"]
    assert plan["reply_timeout_ns"] is None and plan["rate_hz"] == 4 and not plan["test"]
    assert not any(e["type"] in ("stray", "missed") for e in records)
    timing = budget.schedule(state["challenges"])
    assert np.array_equal(timing["witness"], ns["witness"])
    events = state["challenges"]
    timing["since_previous"] = [-1] + [e["time_issue"]-prev["time_reply"]
                                       for prev, e in zip(events, events[1:])]
    stats = study.commitments(path, summary, native)
    assert stats["ledger_on_cpu"] and stats["ledger_steps"] == work["steps"]
    fields = ("cid", "t", "gate", "pending", "ready", "gpu", "host", "pickup_min", "return_min",
              "lock", "start_seen", "park_seen")
    timing.update({k: ns[k].tolist() for k in fields})
    files = ("summary.json", "reply_stages.npy", "witness.log")
    site = {str(g): combined.label(int(g)) for g in np.unique(ns["gate"])}
    return summary, dict(meta=meta, unit=summary["unit"], rate_hz=protocol["rate_hz"], gate_sites=site,
                         matched_reference=tag[0]+"l2", generated_sha256=generated,
                         work={k: work[k] for k in ("seconds", "steps", "requests", "forward_tokens",
                                                     "injected_tokens", "generated_tokens")},
                         rows=protocol["rows"], retries=protocol["responder"]["retries"],
                         cpu_ledger_steps=stats["ledger_steps"], serving_memory=protocol["serving_memory"],
                         ns=timing, width_ns=endpoints["width_ns"],
                         raw_sha256={k: rowmeta.sha256(path / k) for k in files})


def full(root, tag):
    summary, row = serving(root, tag)
    source = root / "replay" / (tag+".json")
    replay = study.replayed(source, summary, row["ns"])
    study.sources_match(replay["meta"])
    assert replay["meta"]["job_id"] != row["meta"]["job_id"]
    assert replay["meta"]["board"] in ("verifier", "verifier 2", "verifier 3", "verifier 4")
    for k in ("gpu", "power_cap_w", "calibration_sha256"):
        assert replay["meta"][k] == row["meta"][k]
    assert replay["summary_sha256"] == row["raw_sha256"]["summary.json"]
    account = study.read(source)["account"]
    assert all(summary["protocol"]["setup_memory"][k] == v for k, v in account.items())
    row.update(account=account, replay=replay)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    files = rowmeta.src_files() + [CHECKS, RELAY, REFS/"pl2.json", REFS/"dl2.json"]
    meta = offline.start(__file__, "<PRIVATE> <OUT>", files)
    data = {}
    for tag in TAGS:
        data[tag] = full(args.root, tag)
        print(tag, data[tag]["replay"]["challenges"], "replies matched", flush=True)
    jobs = [v["meta"]["job_id"] for row in data.values() for v in (row, row["replay"])]
    assert len(set(jobs)) == 2*len(TAGS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    offline.save(args.out, meta, __file__, files, rounds=data)


if __name__ == "__main__":
    main()
