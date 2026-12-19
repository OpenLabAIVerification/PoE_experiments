"""CPU checks and tables for original and instrumented challenge delays (all times in ms unless labelled)."""
import json
import os
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
ROOT = Path(os.environ.get("POE_TAIL_ROWS", RESULTS / "tails"))
ORIGINAL = RESULTS / "combined"


def read(path):
    return json.loads(path.read_bytes())


def fmt(xs):
    return " ".join(f"{v / 1e6:.3f}" for v in xs)


def original():
    print("Original >10 ms | run cid T gate | RTT pickup>= lock launch+gate last-start last-park commit GPU return>= | us slack")
    count, long, gpu = 0, 0, []
    for name in ("pl1", "pl2", "dl1", "dl2"):
        d = read(ORIGINAL / f"rounds/{name}.detail.json")
        e = read(ORIGINAL / f"endpoints/{name}.json")
        r = d["replies"]
        assert d["receipt"] == e["receipt"] and r["cid"] == e["cid"]
        count += len(r["cid"])
        for i, t in enumerate(r["witness"]):
            before, after = e["request_min_ns"][i], e["reply_min_ns"][i]
            assert t == before + after + e["width_ns"] + sum(r[k][i] for k in ("lock","gate_wait","enqueued","answer"))
            if t <= 10_000_000:
                continue
            long += 1
            gpu.append(r["gpu"][i])
            timing = [t, before, r["lock"][i], r["gate_wait"][i], r["started"][i], r["parked"][i],
                      r["enqueued"][i], r["gpu"][i], after]
            print(name, i, r["t"][i], r["gate"][i], " ".join(fmt([v]) if v >= 0 else "-" for v in timing),
                  f'{e["width_ns"]/1000:.3f}')
            if r["gate"][i] == -1:
                print("  until final launch returned, approx", fmt([r["gate_wait"][i]-r["parked"][i]]))
                step = r["t"][i]+1
                ing = dict(zip(d["ingress"]["t"], d["ingress"]["rows"]))
                print("  step", step, "batch", d["steps"]["tokens"][step-1], "incoming", ing.get(step,0))
    print(long, "/", count, "GPU", spread([x/MS for x in gpu]))


MS = 1_000_000


def system_spans(row):
    return [s for s in row["spans"] if s["system"] >= 5*MS and s["wall"] >= 5*MS]


def pct(values, levels=(50, 95, 99, 100)):
    return fmt(np.percentile(values, levels)) if len(values) else "-"


def spread(values):
    if len(values) == 0:
        return "-"
    return f"{np.median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def cases(row):
    return [s for s in row["cases"] if s["witness"] > 10*MS]


def verify(rows):
    checks = [read(ROOT / "checks" / (name+".json")) for name in ("san01", "proto01")]
    assert checks[0]["p2"]["full_checkpoints_and_keyed_roots_match_cpu_and_stock"]
    assert checks[1]["all_fit_the_log_and_match"]
    print("Checks", *(c["meta"]["job_id"] for c in checks), "protocol", checks[1]["replies"])
    assert rows
    for label, r in rows.items():
        m = r["meta"]
        ref = read(ORIGINAL / "rounds" / ("pl1.json" if r["unit"] == "prefill" else "dl1.json"))
        for k in ("profile", "module_loading", "bank", "account"):
            assert r[k] == ref[k], (label, k)
        for k in ("inputs_digest", "outputs_digest", "requests", "steps"):
            assert r["work"][k] == ref["work"][k], (label, k)
        for k in ("responder_sha256", "unchanged_device_sha256", "board", "gpu", "power_cap_w"):
            assert m[k] == checks[0]["meta"][k] == checks[1]["meta"][k]
        assert not m["files_changed_during_run"] and m["calibration_sha256"] == ref["meta"]["calibration_sha256"]
        assert len({len(v) for v in r["ns"].values()}) == 1
        assert r["responder"]["replies"] == len(r["ns"]["witness"])
        assert [c["cid"] for c in cases(r)] == list(np.flatnonzero(np.asarray(r["ns"]["witness"]) > 10*MS))
        for c in r["cases"]:
            assert all(c[k] == v[c["cid"]] for k, v in r["ns"].items())
            assert c["witness"] == sum(c[k] for k in ("pickup","lock","enqueued","gate_wait","answer","delivery")) + r["width_ns"]
    print(checks[0]["meta"]["gpu"], checks[0]["meta"]["power_cap_w"], "W")
    for name, row in rows.items():
        m, w = row["meta"], row["work"]
        print(name, m["job_id"], row["unit"], w["requests"], w["steps"], row["rate"], "Hz", row["policy"],
              m["prime"], row["warmup_requests"], f'{w["seconds"]:.3f} s', "outputs match", f'startup {row["ready_seconds"]:.3f} s')


def timing(rows):
    print("run n | witness median p95 p99 max | GPU median p95 p99 max | >10 | poll max | Linux >=5 | releases")
    for name, r in rows.items():
        s = r["ns"]
        poll = [p["wall"] for p in r["spans"] if p["phase"]=="poll"]
        print(name, len(s["witness"]), pct(s["witness"]), pct(s["gpu"]), len(cases(r)),
              fmt([max(poll)]) if poll else "<0.25", len(system_spans(r)), r["responder"]["released_before_start"])
    print("Step one | run | gate call, first records call, gate submission to sync | in window (cid, gate, offset, RTT)")
    for name, r in rows.items():
        f = r["first"]
        dt = [next(x[2] for x in f["calls_ns"] if x[0]==k) for k in (2,6)] + [f["sync_ns"]]
        print(name, fmt(dt), *(f'{c["cid"]} {c["gate"]} '+fmt([c["commit1_offset_ns"],c["witness"]])
                             for c in r["cases"] if c["cid"] in f["in_window"]))
        for c in r["cases"]:
            if "unstarted" in c["phases"]:
                print("  released", c["cid"], "marker offset / CPU / system since nonce")
                for k, v in zip(c["phases"], np.cumsum([[0,0,0]] + c["intervals_ns"], axis=0)):
                    print("   ", k, fmt(v))


def linux(rows):
    print("run | scan changes | system spans | PTE change overlaps (-100,0,+100 ms) | spans with no switches")
    for name,r in rows.items():
        spans = system_spans(r)
        ptes = [p["ptes"] for p in spans if p["ptes"] is not None]
        print(name, r["observer"]["scans"], len(spans),
              np.count_nonzero(ptes, axis=0).tolist() if ptes else "-",
              sum(p["preempt"] + p["voluntary"] == 0 for p in spans))
        if spans:
            for field in ("wall", "cpu", "system", "offset_ns"):
                print(" ", field, spread([p[field]/MS for p in spans]))
            print("  distance to ms tick in us", spread([abs(p["tick_ns"])/1000 for p in spans]))
            if ptes:
                for k in range(3):
                    print("  PTE updates", k, spread([p[k] for p in ptes]))


def details(rows):
    print("run cid T gate | RTT pickup lock wait launch(in wait/answer) commit answer GPU delivery | slow phase")
    for name, r in rows.items():
        for c in cases(r):
            values = [c[k] for k in ("witness","pickup","lock","gate_wait","launch","enqueued","answer","gpu","delivery")]
            ids = [p for p in system_spans(r) if p["cid"]==c["cid"]]
            print(name, c["cid"], c["t"], c["gate"], fmt(values), *(p["phase"] for p in ids))
            if "commit" in c:
                v = c["commit"]
                print("  forward, incoming, reset slots", v["forward"], v["incoming"], v["reset_slots"],
                      "reset, pickup to sync, sync to step end", fmt([v[k] for k in ("meta_reset_ns","pickup_to_sync_ns","sync_to_commit_ns")]))
            for p in ids:
                print("  wall, cpu, system, overlap", fmt([p[k] for k in ("wall","cpu","system")] + [p.get("pickup_overlap",0)]))


def predictions(rows):
    h = read(ROOT / "host.json")
    tick = 1000 / h["hz"]
    assert tick == 1
    print("Linux", h["kernel"], h["hz"], "Hz, balancing", h["numa_balancing"],
          "threshold", h["min_gap_ms"], "ms, tolerance", h["tolerance_ms"], "ms")
    print("Model in ms", h["initial_ms"], "+", h["ticks"], "ticks +", h["multiplier"],
          "x elapsed full ticks. Shifted controls +/-", h["shift_ms"], "ms")
    print("run | poll >=5 ms, elapsed range | next start within tolerance / pairs | next-gap control | abs error")
    for name,r in rows.items():
        gaps = [p for p in r["spans"] if p["phase"]=="poll" and p["wall"]>=h["min_gap_ms"]*MS]
        if len(gaps) < 2:
            print(name, len(gaps), "insufficient pairs")
            continue
        # The old sample can precede the scheduler tick. Quantize the end
        # relative to the nearest tick to the old sample. Keep every pair,
        # even when another event happened inside a reply in between.
        k = np.array([(p["wall"]+p["tick_ns"])//MS for p in gaps])
        estimate = h["initial_ms"] + h["ticks"] * tick + h["multiplier"]*k*tick
        starts = np.array([p["cpu_offset_ns"] for p in gaps])
        dt = np.diff(starts)/MS
        err = abs(dt - estimate[:-1])
        control = abs(dt - estimate[1:])
        print(name, len(gaps), spread([p["wall"]/MS for p in gaps]),
              int(sum(err<=h["tolerance_ms"])), "/", len(dt), int(sum(control<=h["tolerance_ms"])), spread(err))
        print("  start intervals", spread(dt), "ms", "errors", np.round(err,3).tolist())


def reasons(rows):
    """Report unambiguous signatures. Leave unmatched and overlapping signatures visible."""
    from collections import Counter
    counts = Counter()
    seen = []
    for r in rows:
        for c in cases(r):
            events = [p for p in system_spans(r) if p["cid"]==c["cid"]]
            marks = []
            if events:
                marks.append("system")
            if "unstarted" in c["phases"]:
                marks.append("released")
            if c["enqueued"]>5*MS:
                marks.append("commit")
            if c["launch"]>5*MS:
                marks.append("launch")
            counts["+".join(marks) or "other"] += 1
            if marks == ["system"]:
                seen.extend(events)
    print("   ", sum(counts.values()), dict(counts), "system locations", dict(Counter(p["phase"] for p in seen)))
    if seen:
        print("    switches absent",sum(p["preempt"] + p["voluntary"] == 0 for p in seen),
              "min pickup overlap",fmt([min((p["pickup_overlap"] for p in seen if p["phase"]=="poll"),default=0)]))


def metrics(rows):
    print("Default/bound prefill pairs, excluding the balancing reversal")
    for policy in ("default", "bound"):
        runs = [r for r in rows.values() if r["unit"]=="prefill" and r["policy"]==policy and r["rate"]==48]
        if not runs:
            continue
        print(policy, len(runs), "runs", sum(len(r["ns"]["witness"]) for r in runs), "replies")
        for key in ("witness","gpu"):
            values = [np.percentile(r["ns"][key], [50,95,99,100])/MS for r in runs]
            print(key, "median p95 p99 max across runs", *(spread(x) for x in zip(*values)))
        print("  poll max", spread([max((p["wall"] for p in r["spans"] if p["phase"]=="poll"), default=0)/MS
                                    for r in runs]), "seconds", spread([r["work"]["seconds"] for r in runs]))
    print("Original factorial prefill controls")
    reasons([r for r in rows.values() if r["unit"]=="prefill" and r["policy"]!="balanced"])
    print("All diagnostic rows")
    reasons(list(rows.values()))
    print("Max GPU ms", fmt([max(max(r["ns"]["gpu"]) for r in rows.values())]))
    print("By run | >10 ms | in system span | released | commit wait >5ms | other | max launch ms")
    for name,r in rows.items():
        ids = {x["cid"] for x in system_spans(r)}
        tally = [0]*4
        for c in cases(r):
            i = 0 if c["cid"] in ids else 1 if "unstarted" in c["phases"] else 2 if c["enqueued"]>5*MS else 3
            tally[i] += 1
        print(name, len(cases(r)), *tally, fmt([max(r["ns"]["launch"])]))
        if r["model_replay"]:
            graph = r["model_replay"]
            print("  warm requests", r["warmup_requests"], "step, batch, replay, post-replay to gate call ms")
            for v in graph["ramp"]:
                if v["step"] in (1,9,17,25) or v["wall"]>MS:
                    print("   ", v["step"], v["batch"], fmt([v["wall"],v["until_gate_call_ns"]]))
            print("  model replays", graph["count"], "median max", fmt([graph["median_ns"], graph["max_ns"]]))
            print("  challenge launch >=1ms", len(graph["slow"]), "overlap >50%",
                  sum(g["model_overlap_ns"]>g["wall"]*.5 for g in graph["slow"]))
            if "cupti" in r["meta"]:
                attrs = [a for a in graph["engine_api"] if a["name"]=="cuKernelSetAttribute"]
                print("  CUPTI", r["meta"]["cupti"], "cuKernelSetAttribute >=0.5 ms", len(attrs),
                      *(f'{a["step"]} {a["duration_ns"]/MS:.3f}' for a in attrs))
            for g in graph["slow"]:
                if g["wall"] >= 5*MS:
                    print("   ", g["cid"], "wall CPU system overlap",
                          fmt([g[k] for k in ("wall","cpu","system","model_overlap_ns")]),
                          "step", g["step"], "voluntary switches", g["voluntary"])
                    if "since_replay_ns" in g:
                        print("       since replay, until commit gate submitted", fmt([g["since_replay_ns"],g["until_gate_call_ns"]]))
                    for api in g["engine_api"]:
                        print("      ", api["name"], "duration, overlap", fmt([api["duration_ns"],api["overlap_ns"]]))


def grouped(rows):
    for unit in ("prefill", "decode"):
        ds = [row for row in rows.values() if row["unit"]==unit]
        if not ds:
            continue
        print(unit, "replies", sum(len(r["ns"]["witness"]) for r in ds),
              "over 10 ms", sum(len(cases(r)) for r in ds))
        print("  warm replies in first window", spread([c["witness"]/MS for r in ds if r["meta"]["prime"]=="both"
                for c in r["cases"] if c["cid"] in r["first"]["in_window"]]))
        if unit=="decode":
            for requests in (6,25):
                reps = [r for r in ds if r["warmup_requests"]==requests]
                if not reps:
                    continue
                print("  warmup requests", requests, len(reps), "runs")
                print("    ready s", spread([r["ready_seconds"] for r in reps]))
                print("    median p99 max across runs",
                      *(spread(x) for x in zip(*(np.percentile(r["ns"]["witness"],[50,99,100])/MS for r in reps))))
                print("    replay to gate", spread([v["until_gate_call_ns"]/MS for r in reps
                      for v in r["model_replay"]["ramp"] if v["step"] in (9,17,25)]))
    print("All", len(rows), "runs", sum(len(r["ns"]["witness"]) for r in rows.values()), "replies",
          sum(len(cases(r)) for r in rows.values()), "over 10 ms")
    checks = confirmation()
    matched = 0
    for p in sorted((ROOT / "audits").glob("*.json")):
        audit = read(p)
        r = checks[p.stem] if p.stem in checks else rows[p.stem]
        assert audit["receipt"] == r["receipt"] and audit["unit"] == r["unit"]
        assert not audit["meta"]["files_changed_during_run"]
        for v in audit["verified"]:
            assert v["response_match"] and v["scheduler_labels_match"]
            print("  audit", v["cid"], "T", v["T"], "gate", v["gate"], v.get("pending_step",{}))
            assert abs(v["reply_ms"]-r["ns"]["witness"][v["cid"]]/MS) < .001
        matched += len(audit["verified"])
        print("Audit", p.stem, audit["meta"]["job_id"], [v["cid"] for v in audit["verified"]],
              len(audit["verified"]), "responses and", sum(v["records"] for v in audit["verified"]), "records matched")
    print("Audited replies",matched)
    if (ROOT / "allocations.json").exists():
        for key, row in read(ROOT / "allocations.json")["jobs"].items():
            src = "audits" if key.startswith("audit-") else "confirm"
            ref = read(ROOT / src / (key.split("-")[-1]+".json"))
            assert ref["meta"]["job_id"] == row["job_id"]
            print(key, "allocator warnings", len(row["warnings"]))
            for event in row["warnings"]:
                print("   requested, free MiB", event["requested"]/2**20, round(event["free"]/2**20,2))


def confirmation():
    """The original-rate confirmations use the unmodified responder and its original row format."""
    checked = {}
    print("Original-rate confirmation | run job replies | p50 p95 p99 max | GPU max | >10 ms | elapsed s | ready s")
    for f in sorted((ROOT / "confirm").glob("*.detail.json")):
        name = f.name.split(".")[0]
        d = read(f)
        summary = read(f.with_name(name + ".json"))
        m = summary["meta"]
        unit = summary["unit"]
        ref = read(ORIGINAL / "rounds" / ("pl1.json" if unit=="prefill" else "dl1.json"))
        for k in ("responder_sha256","calibration_sha256","board","gpu","power_cap_w"):
            assert m[k] == ref["meta"][k], (k, name)
        assert not m["files_changed_during_run"] and m["memory_policy"]=="bound" and m["prime"]=="both"
        for k in ("profile","bank","module_loading","account","submission_window"):
            assert summary[k]==ref[k]
        for k in ("inputs_digest","outputs_digest","requests","steps"):
            assert summary["work"][k] == ref["work"][k]
        r, protocol = d["replies"], summary["protocol"]
        assert d["receipt"] == protocol["receipt"] and m["job_id"] == d["job_id"]
        assert protocol["rate_hz"] == ref["protocol"]["rate_hz"] and len(r["cid"]) == protocol["challenges"]
        assert protocol["max_reply_ms"] == max(r["witness"])/MS
        assert r["cid"] == list(range(len(r["witness"])))
        e = read(ROOT / "endpoints" / (name+".json"))
        assert e["receipt"] == d["receipt"] and e["cid"] == r["cid"] and e["job_id"] == m["job_id"]
        observed = np.sum([r[k] for k in ("lock","gate_wait","enqueued","answer")],axis=0)
        lower = np.asarray(e["request_min_ns"])
        assert np.array_equal(lower + observed + e["reply_min_ns"] + e["width_ns"], r["witness"])
        print("  max pickup interval", fmt([lower.max(), lower.max()+e["width_ns"]]), "warm requests",summary["warmup_requests"])
        checked[name] = dict(receipt=d["receipt"], unit=unit, ns=r)
        print(name, m["job_id"], len(r["witness"]), pct(r["witness"]), fmt([max(r["gpu"])]),
              sum(t>10*MS for t in r["witness"]), f'{summary["work"]["seconds"]:.3f}', f'{summary["ready_seconds"]:.3f}',
              "releases", protocol["responder"]["released_before_start"])
        i = int(np.argmax(r["witness"]))
        print("  slowest", i, r["t"][i], r["gate"][i], "wait commit answer gpu",
              fmt([r[k][i] for k in ("gate_wait","enqueued","answer","gpu")]))
        if r["gate"][i]==-2 and r["pending"][i]:
            t = r["t"][i]
            ing = dict(zip(d["ingress"]["t"], d["ingress"]["rows"]))
            print("  committed forward, incoming, resets, metadata reset ms",
                  d["steps"]["tokens"][t-1], ing.get(t,0), d["resets"]["slots"][t-1],
                  fmt([d["resets"]["meta_gpu_ns"][t-1]]))
    print("Confirmation replies", sum(len(r["ns"]["witness"]) for r in checked.values()),
          "over 10 ms", sum(t>10*MS for r in checked.values() for t in r["ns"]["witness"]))
    return checked


if __name__ == "__main__":
    original()
    rows = {p.stem: read(p) for p in sorted((ROOT / "runs").glob("*.json"))}
    verify(rows)
    timing(rows)
    linux(rows)
    predictions(rows)
    metrics(rows)
    grouped(rows)
    details(rows)
