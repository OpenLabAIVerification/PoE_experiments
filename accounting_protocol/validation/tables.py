"""Reproduce the combined timing and illustrative exposure tables on a CPU."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

import budget

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
ROWS = RESULTS / "combined_validation/rounds.json"
DEMO = RESULTS / "coverage_demo/rounds"
MIB = 1 << 20
MS = 1_000_000
FIXED_N = 14400


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    data = read(path)
    rounds = data["rounds"]
    assert set(rounds) == {"p1", "d1", "d2", "p2"}
    jobs = set()
    for tag, row in rounds.items():
        check = row["replay"]
        for m in (row["meta"], check["meta"]):
            assert not m["files_changed_during_run"] and m["job_id"] not in jobs
            jobs.add(m["job_id"])
        assert all(check[k] for k in ("commitments_match", "records_match", "outputs_match", "all_responses_match"))
        assert row["cpu_ledger_steps"] == row["work"]["steps"] == check["steps"]
        assert row["rate_hz"] == 4 and row["retries"] == 0
        assert row["matched_reference"] == tag[0]+"l2"
        assert row["account"]["ok"] and row["unit"][0] == tag[0]
        n = check["challenges"]
        x = vectors(row)
        assert np.array_equal(x["cid"], np.arange(n)) and all(len(a) == n for a in x.values())
        assert np.array_equal(x["gpu"]+x["ready"]+x["host"]+x["pickup_min"]+x["return_min"]+row["width_ns"],
                              x["witness"])
        assert np.all((0 <= x["backlog"]) & (x["backlog"] <= x["issue_lag"]))
        assert x["since_previous"][0] == -1 and np.all(x["since_previous"][1:] >= 0)
        assert np.array_equal(x["backlog"][1:], np.maximum(0, x["issue_lag"][1:] - x["since_previous"][1:]))
        assert row["rows"] == row["work"]["forward_tokens"] + row["work"]["injected_tokens"]
        m = row["account"]
        assert m["total"] == m["challenged"]+m["remainder"] and m["remainder"] <= m["limit"]
    for role in ("p", "d"):
        ref = DEMO / (role+"l2.json")
        assert hashlib.sha256(ref.read_bytes()).hexdigest() == data["meta"]["script_sha256"][str(ref.relative_to(BASE))]
    return rounds


def vectors(row):
    return {k: np.asarray(v, dtype=np.int64) for k, v in row["ns"].items()}


def together(rows):
    return {k: np.concatenate([r["ns"][k] for r in rows]) for k in rows[0]["ns"]}


def quantiles(x, scale=MS):
    return " / ".join(f"{z/scale:.3f}" for z in np.percentile(x, [50, 99, 100]))


def spread(x):
    return f"{np.median(x):,.2f} [{min(x):,.2f}, {max(x):,.2f}]"


def memory(role):
    # Fix both bases using the previous release, regardless of the new outcome.
    m = read(DEMO / (role+"l2.json"))["protocol"]["setup_memory"]
    return m["total"], {"layout": m["remainder"],
                        "reuse": sum(m["breakdown"][k] for k in budget.REUSABLE)}


def describe(tag, row):
    x = vectors(row)
    i = int(x["witness"].argmax())
    gate = x["gate"][i]
    endpoints = x["pickup_min"][i]+x["return_min"][i]+row["width_ns"]
    print(tag, row["meta"]["job_id"], row["replay"]["meta"]["job_id"],
          "steps / rows / replies", row["work"]["steps"], row["rows"], len(x["cid"]),
          "full ms", quantiles(x["witness"]))
    print("  slowest", i, "completed steps", x["t"][i], "gate", gate, row["gate_sites"][str(gate)],
          "previous reply gap ms", x["since_previous"][i]/MS)
    print("  µs  ready / GPU / host / endpoints", *(round(x[k][i]/1000, 3) for k in ("ready", "gpu", "host")),
          round(endpoints/1000, 3))
    print("  launch to observed start / park, ns", x["start_seen"][i], x["park_seen"][i],
          "reservation delta MiB", row["meta"]["allocator_warmup"]["reserved_delta"]/MIB)


def show(role, rounds):
    tags = (role+"1", role+"2")
    rows = [rounds[tag] for tag in tags]
    m, w = rows[0]["meta"], rows[0]["work"]
    print("\n", rows[0]["unit"], m["board"], m["gpu"], m["power_cap_w"], "W", rows[0]["rate_hz"], "Hz")
    print("per run", {k: v for k, v in w.items() if k != "seconds"})
    ref = read(DEMO / (role+"l2.json"))
    print(ref["profile"]["model"], "batch cap", ref["profile"]["max_num_batched_tokens"],
          "allocator warmup", [r["meta"]["allocator_warmup"] for r in rows])
    for tag in tags:
        describe(tag, rounds[tag])
    x = together(rows)
    n = len(x["witness"])
    rates = [r["work"]["forward_tokens"]/r["work"]["seconds"] for r in rows]
    print("serving s", spread([r["work"]["seconds"] for r in rows]), "tokens/s", spread(rates))
    print("peak allocated / reserved bytes", [(r["serving_memory"]["peak_allocated"],
                                               r["serving_memory"]["peak_reserved"]) for r in rows])
    print("challenged / remainder MiB", [(r["account"]["challenged"]/MIB, r["account"]["remainder"]/MIB)
                                        for r in rows])
    print(n, "replies   p50 / p99 / max")
    for k in ("witness", "gpu", "ready", "issue_lag", "backlog"):
        print(k, "ms", quantiles(x[k]))
    print("arrivals due before previous reply", int(sum(x["backlog"] > 0)))
    print("ready >1 ms", int(sum(x["ready"] > MS)), "in first step", int(sum((x["ready"] > MS) & (x["t"] == 0))))
    print("gate-up replies", sum(row["gate_sites"][str(g)] == "gate-up" for row in rows for g in row["ns"]["gate"]))
    for tag in tags:
        row = rounds[tag]
        v = vectors(row)
        for i in np.flatnonzero(v["witness"] > budget.DEADLINES_NS[0]):
            g = v["gate"][i]
            print("  over 3 ms", tag, i, "gate", g, row["gate_sites"][str(g)], "witness / ready / GPU, µs",
                  *(round(v[k][i]/1000, 3) for k in ("witness", "ready", "gpu")))
    print("deadline ms | late valid | percent | one-sided 95% upper percent under iid")
    for cutoff in budget.DEADLINES_NS:
        k = int(sum(x["witness"] > cutoff))
        print(cutoff/MS, k, f"{100*k/n:.4f}", f"{100*budget.upper_rate(n, k):.4f}")
    total, bases = memory(role)
    print("reference board MiB", total/MIB, "example share", budget.SHARE)
    print("basis | MiB | % board | target % | zero-late n | cap at observed n | cap at", FIXED_N)
    for name, reference in bases.items():
        target = budget.exposure_rate(total, reference)
        print(name, f"{reference/MIB:.3f}", f"{100*reference/total:.4f}", f"{100*target:.5f}",
              budget.zero_miss_size(target), budget.count_limit(n, target), budget.count_limit(FIXED_N, target))
        print("  stricter example, alpha=1e-6, zero-late n", budget.zero_miss_size(target, 1e-6),
              "cap", budget.count_limit(FIXED_N, target, 1e-6))
    prior = [read(DEMO / (role+"l"+i+".json")) for i in ("2", "3")]
    previous = np.concatenate([read(DEMO / (role+"l"+i+".detail.json"))["replies"]["witness"] for i in ("2", "3")])
    print("published live reference", len(previous), "full ms", quantiles(previous), "tokens/s",
          spread([r["work"]["tokens_per_second"] for r in prior]))
    print("reference peak allocated / reserved bytes", [(r["protocol"]["serving_memory"]["peak_allocated"],
                                                        r["protocol"]["serving_memory"]["peak_reserved"]) for r in prior])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, default=ROWS, nargs="?")
    rounds = load(parser.parse_args().rows)
    for role in ("p", "d"):
        show(role, rounds)
    print("\nTotal steps / records / responses", sum(r["work"]["steps"] for r in rounds.values()),
          sum(r["rows"] for r in rounds.values()), sum(r["replay"]["challenges"] for r in rounds.values()))


if __name__ == "__main__":
    main()
