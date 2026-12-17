"""What commitment and challenge timing can explain about the serving totals.

Historical commitment events, isolated wall times and live challenge events
overlap. These separate comparisons cannot be added as causal effects.
"""
from collections import Counter

import numpy as np

from rows import BASE, publish, quiet


def check_schedule(steps, detail):
    arrivals = dict(zip(detail["ingress"]["t"], detail["ingress"]["rows"], strict=True))
    assert steps["step"] == list(range(1, len(detail["steps"]["tokens"])+1))
    assert len(arrivals) == len(detail["ingress"]["t"]) and all(1 <= i <= len(steps["step"]) for i in arrivals)
    assert steps["forward"] == detail["steps"]["tokens"]
    assert steps["reset_slots"] == detail["resets"]["slots"]
    assert steps["incoming"] == [arrivals.get(i, 0) for i in steps["step"]]


def old_calls(r, reference, detail):
    s = r["steps"]
    assert all(r[k] == reference[k] for k in ("bank", "profile", "unit"))
    assert all(r[k] == reference["work"][k] for k in ("inputs_digest", "outputs_digest"))
    assert all(r["meta"][k] == reference["meta"][k] for k in ("board", "gpu", "power_cap_w", "torch", "vllm"))
    assert not r["meta"]["files_changed_during_run"] and r["rate_hz"] == reference["protocol"]["rate_hz"]
    assert r["ledger_bytes"] == 12*2**20 and r["kv_bytes"] == 48*2**30
    check_schedule(s, detail)
    values = {}
    for key in ("incoming", "forward", "ledger", "host_chain"):
        v = np.asarray(s[key+"_ns"])
        assert len(v) == len(s["step"]) and np.all(v >= 0)
        expected = np.asarray(s["incoming"] if key == "incoming" else s["forward"]) > 0
        assert np.array_equal(v > 0, expected)
        values[key] = v.sum()/1e9
    values["records"] = values["incoming"] + values["forward"]
    values["hash"] = values["records"] + values["ledger"]
    assert values["hash"] <= sum(s["stream_ns"])/1e9 <= r["seconds"]
    parts = ("meta", "headers", "incoming", "between", "forward", "copy", "ledger")
    subtotal = sum(np.asarray(s[k+"_ns"]) for k in parts)
    assert np.max(np.abs(subtotal-s["stream_ns"])) <= 64
    return values


def weighted(step, cases):
    """Cover every decode step once, using the measured frequency of each clean shape."""
    clean = Counter(n for n, incoming, reset in zip(step["forward"], step["incoming"], step["reset_slots"],
                                                     strict=True) if not (incoming or reset))
    special = {i for i, (ni, nr) in enumerate(zip(step["incoming"], step["reset_slots"], strict=True), 1)
               if ni or nr}
    assert sorted(clean) == sorted(c["new"] for c in cases if not (c["imports"] or c["resets"]))
    assert sorted(special) == sorted(c["source_step"] for c in cases if c["imports"] or c["resets"])
    result = []
    for c in cases:
        i = c["source_step"]-1
        assert 0 <= i < len(step["step"])
        assert (c["new"], c["imports"], c["resets"]) == (step["forward"][i], step["incoming"][i], step["reset_slots"][i])
        count = 1 if c["imports"] or c["resets"] else clean[c["new"]]
        ns = [sum(t["total_ns"]+t["prepare_ns"] for t in pair)/2 for pair in quiet(c, "staged")]
        result.append((count, np.asarray(ns)))
    assert sum(n for n, _ in result) == len(step["step"])
    return sum(n*x for n, x in result)/1e9


def quartiles(x):
    return "/".join(f"{z:.3f}" for z in np.percentile(x, [25, 50, 75]))


def historical(role, data, read, spread):
    old = [read(BASE/"results/commit_time"/(role+i+".json")) for i in ("1", "2")]
    serving = [data[role+"l"+i] for i in ("2", "3")]
    stock = [data[role+"b"+i][0]["work"]["seconds"] for i in ("2", "3")]
    current = [r["work"]["seconds"] for r, *_ in serving]
    reference, _, detail, _ = serving[0]
    for r in old:
        check_schedule(r["steps"], serving[1][2])
    unit = reference["unit"]
    elapsed = np.median(current)
    gap = elapsed - np.median(stock)
    costs = [old_calls(r, reference, detail) for r in old]
    comparison = dict(events=[dict(job=r["meta"]["job_id"], seconds=r["seconds"], calls=c)
                              for r, c in zip(old, costs, strict=True)])
    print(unit, "previous calls", [r["meta"]["job_id"] for r in old],
          "seconds", spread([r["seconds"] for r in old], 3), "current live minus stock s", round(gap, 3))
    for key in costs[0]:
        v = np.array([c[key] for c in costs])
        print(unit, "previous", key, "seconds", spread(v, 4), "share %", spread(100*v/[r["seconds"] for r in old], 3))
    if role == "d":
        # No complete isolated projection is available for prefill resets.
        x = publish("trace528b")
        assert gap > 0
        assert x["chunk"] == reference["decode_attention_cut"]["record_chunk"]
        assert all(x["meta"][k] == reference["meta"][k] for k in ("board", "gpu", "power_cap_w"))
        cases = [c for c in x["cases"] if c["role"] == "decode"]
        v = weighted(old[0]["steps"], cases)
        comparison["projected"] = dict(job=x["meta"]["job_id"], seconds=v.tolist(), placements=len(cases))
        print(unit, "previous hash seconds as % of current time gap", round(100*np.median([c["hash"] for c in costs])/gap, 2))
        print(unit, "projected commitment from", x["meta"]["job_id"], len(cases), "placements", len(v), "rounds",
              "quartiles in s", quartiles(v), "% current live", quartiles(100*v/elapsed),
              "% current time gap", quartiles(100*v/gap))
    return comparison


if __name__ == "__main__":
    import demo_tables as t

    if t.ROOT.resolve() != t.BUNDLED:
        raise SystemExit("unset POE_COVERAGE_ROWS to compare the archived runs")
    for role, names in t.ORDER.items():
        data = {n: t.booked(n) for n in names.split()}
        historical(role, data, t.read, t.spread)
        active = [data[k] for k in names.split() if k[1] == "l"]
        answer = [100*a["gpu"].sum()/1e9/r["work"]["seconds"] for r, a, _, _ in active]
        print(t.ROLES[role], "current GPU challenge answers / elapsed %", t.spread(answer, 3))
