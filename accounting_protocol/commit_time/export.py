"""Check private evidence against the run and its matched demo, then export only durations and counts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "src"))
import witness_log


def load(path):
    return json.loads(path.read_bytes())


def evidence(run):
    row = load(run / "summary.json")
    meta, unit, work, protocol = (row[k] for k in ("meta", "unit", "work", "protocol"))
    samples = load(run / "timings.json")
    times = {key: [v[key] for v in samples] for key in samples[0]}
    receipt = protocol["receipt"]
    log = witness_log.state(witness_log.read(run / "witness.log", receipt))
    assert not log["pending"] and not log["open"]
    assert log["T"] == len(samples) == work["steps"] == protocol["commitments"]
    assert protocol["challenges"] == len(log["challenges"])
    quiet = meta.get("quiet", False)
    assert bool(log["plan"]["test"]) == quiet == (protocol["challenges"] == 0)
    assert all("reply" in c for c in log["challenges"])
    stages = np.load(run / "reply_stages.npy")
    assert stages.shape == (protocol["challenges"], 12)
    assert np.array_equal(stages[:,0], np.arange(len(stages)))
    assert not meta["files_changed_during_run"] and meta["memory_policy"] == "bound"
    assert row["mode"] == "live" and row["account"] == "profile" and not row["quick"]
    ref = BASE / "results/tails/confirm" / ("pf1" if unit == "prefill" else "df1")
    refrow, detail = load(ref.with_suffix(".json")), load(ref.with_suffix(".detail.json"))
    for k in ("inputs_digest", "outputs_digest", "requests", "steps", "forward_tokens", "injected_tokens"):
        assert refrow["work"][k] == work[k], k
    for k in ("bank", "profile", "warmup_requests", "submission_window", "decode_attention_cut"):
        assert row[k] == refrow[k], k
    for k in ("board", "gpu", "power_cap_w", "responder_sha256", "calibration_sha256"):
        assert meta[k] == refrow["meta"][k], k
    assert protocol["rate_hz"] == refrow["protocol"]["rate_hz"]
    assert times["step"] == list(range(1, len(samples)+1))
    assert times["forward"] == detail["steps"]["tokens"]
    assert times["reset_slots"] == detail["resets"]["slots"]
    counts = dict(zip(detail["ingress"]["t"], detail["ingress"]["rows"]))
    assert times["incoming"] == [counts.get(t, 0) for t in times["step"]]
    resets = np.load(run / "resets.npy")
    assert np.max(np.abs(resets[:,4] - times["meta_ns"])) <= 1
    assert sum(times["forward"]) + sum(times["incoming"]) == protocol["rows"]
    assert sum(times["incoming"]) == protocol["injected"]
    for s in samples:
        assert bool(s["incoming"]) == bool(s["incoming_ns"])
        pieces = ("meta", "headers", "incoming", "between", "forward", "copy", "ledger")
        assert abs(sum(s[k+"_ns"] for k in pieces) - s["stream_ns"]) <= 64
    cost = protocol["setup_memory"]
    result = dict(meta=meta, receipt=receipt, profile=row["profile"], unit=unit, bank=row["bank"],
                  reference_receipt=detail["receipt"], kv_bytes=cost["kv"], ledger_bytes=cost["ledger"],
                  rate_hz=protocol["rate_hz"], challenges=protocol["challenges"],
                  ingress_chunk=protocol["ingress"]["chunk"], seconds=work["seconds"],
                  inputs_digest=work["inputs_digest"], outputs_digest=work["outputs_digest"],
                  derived_by=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), steps=times)
    result.update(warmup_requests=row["warmup_requests"], responder=protocol["responder"],
                  reply_ns=[c["time_reply"] - c["time_issue"] for c in log["challenges"]],
                  commit_wait_ns=(stages[:,5] - stages[:,4]).tolist(),
                  reply_steps=[c["T"] for c in log["challenges"]])
    return result


def export(run, out):
    result = evidence(run)
    meta = result["meta"]
    with (out / (run.name + ".json")).open("x") as f:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=f)
    print(run.name, meta["job_id"], result["unit"], len(result["steps"]["step"]), "steps", result["challenges"],
          "challenges, matching schedule and output digest")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for path in args.runs:
        export(path, args.out)
