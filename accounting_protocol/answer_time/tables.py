"""Reproduce the answer-time tables with Python and NumPy on a CPU."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import random

import numpy as np

import allocation_rows
import entry_rows
import launch_rows
import post_rows
import relay_tables

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent/"results"
ROWS = RESULTS/"answer_time"
DEMO = RESULTS/"coverage_demo"
MS = 1_000_000
US = 1000


def read(path):
    return json.loads(path.read_bytes())


def arrays(row):
    x = {k: np.asarray(v) for k, v in row["ns"].items()}
    assert len({len(v) for v in x.values()}) == 1
    return x


def pool(rows):
    fields = set.intersection(*(set(r) for r in rows))
    return {k: np.concatenate([r[k] for r in rows]) for k in sorted(fields)}


def verify(x, width):
    assert np.array_equal(x["cid"], np.arange(len(x["gpu"])))
    assert np.array_equal(x["witness"], x["gpu"]+x["ready"]+x["host"]+
                          x["pickup_min"]+x["return_min"]+width)
    for k in ("gpu", "host", "ready", "return_min", "pickup_min"):
        assert (x[k] >= 0).all()
    if "pickup" in x:
        assert np.array_equal(x["pickup"]+x["ret"], x["pickup_min"]+x["return_min"]+width)
        offset, = np.unique(x["pickup"]-x["pickup_min"])
        assert 0 <= offset <= width
        assert (x["poll_min"] <= x["poll_overlap"]).all() and (x["poll_overlap"] <= x["poll_max"]).all()
        assert (x["poll_overlap"] <= x["poll_gap"]).all() and (x["poll_overlap"] <= x["pickup"]).all()
    if "span" in x:
        assert np.array_equal(x["gpu"], x["pre"]+x["span"]+x["post"])
        assert (x["last_ns"] <= x["span"]).all()
        assert np.array_equal(x["all_overlap"], x["delayed"] == 0)
        assert np.allclose(x["last_ticks"]*1e6/x["last_ns"], x["last_khz"], rtol=0, atol=0.51)
    return x


def verify_trials(tag, row, x):
    cases = {"pl2": [21, 184], "pl3": [6, 11, 66, 130, 171, 174]}[row["run"]]
    arms = ["copy", "gemm", "recover", "idle"]
    if tag == "r2d":
        arms = [f"us{k}" for k in (0, 250, 1000, 3000, 10000, 50000)]
        assert (x["rest"] >= [int(s[2:])*US for s in x["arm"]]).all()
    elif tag == "r2h":
        arms = ["copy", "steady", "forward", "rested"]
    elif row["sampled"]:
        arms.append("stall")
    rng = random.Random(row["seed"])
    expected = []
    for cid in cases:
        for i in range(row["repetitions"]):
            order = arms.copy()
            rng.shuffle(order)
            expected.extend((cid, i, arm) for arm in order)
    assert list(zip(x["cid"], x["block"], x["arm"], strict=True)) == expected
    assert len(expected) == row["matched_roots_and_checkpoints"]
    assert (x["gpu"] > 0).all() and (x["wall"] > x["gpu"]).all()
    if row["sampled"]:
        assert (x["gpu"] >= x["span"]).all()
    if tag in ("r2h", "r2d"):
        counts = row["meta"]["repeated_prefill"]
        n = len(expected) if tag == "r2d" else len(expected)//2
        assert counts["matched"] == counts["forwards"] == n and counts["tokens"] == n*8192


def original(tag):
    base = read(DEMO/"rounds"/(tag+".json"))
    details = read(DEMO/"rounds"/(tag+".detail.json"))
    ep = read(DEMO/"endpoints"/(tag+".json"))
    assert base["meta"]["job_id"] == details["job_id"] == ep["job_id"]
    assert base["protocol"]["receipt"] == details["receipt"] == ep["receipt"]
    s = {k: np.asarray(v) for k, v in details["replies"].items()}
    s.update(ready=s["lock"]+s["enqueued"]+s["gate_wait"], host=s["answer"]-s["gpu"],
             pickup_min=np.asarray(ep["request_min_ns"]), return_min=np.asarray(ep["reply_min_ns"]))
    return base, verify(s, ep["width_ns"]), ep["width_ns"]


def load(root):
    checks = read(root/"checks.json")
    assert not checks["meta"]["files_changed_during_run"]

    def group(name):
        out = {}
        for tag, digest in checks[name].items():
            data = (root/name/(tag+".json")).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest
            r = json.loads(data)
            assert not r["meta"]["files_changed_during_run"]
            assert r["meta"]["board"] == "board c" and r["meta"]["power_cap_w"] == 400
            assert r["meta"]["gpu"] == "NVIDIA H100 NVL"
            assert r["replay"]["outputs_match"] and r["replay"]["commitments_match"]
            assert r["replay"]["records_match"] and r["replay"]["all_responses_match"]
            if name == "live":
                x = verify(arrays(r), r["width_ns"])
                assert len(x["cid"]) == r["checks"]["replies"] == r["replay"]["challenges"]
                assert r["replay"]["steps"] == r["checks"]["ledger_steps"]
                assert r["meta"]["responder_sha256"] == checks["variants"][r["kind"]]
                rate = 16 if tag.startswith(("pf", "px", "py", "pe", "ph")) and tag != "pf1" else 4
                assert r["rate_hz"] == (48 if tag.startswith(("pw", "pq", "pa", "pn")) else rate)
                if "span" in x:
                    assert r["observations"]["resources"][0] == checks["binaries"][r["kind"]]["registers"]
            else:
                x = arrays(r)
                verify_trials(tag, r, x)
                assert r["meta"]["responder_sha256"] == checks["variants"]["probe" if r["sampled"] else "release"]
            out[tag] = r
        return dict(sorted(out.items(), key=lambda p: p[1]["meta"]["date_utc"]))

    return checks, group("live"), group("repeat")


def q(x, percentiles=(50, 99, 100), divisor=MS, places=3):
    return "/".join(f"{n:.{places}f}" for n in np.percentile(x, percentiles)/divisor)


def mid(x, divisor=MS):
    return q(x, (25, 50, 75), divisor)


def number(x):
    return f"{x/MS:.3f}"


def case(name, x, i, width=0):
    keys = ["witness", "gpu", "ready", "host"]
    keys += ["pickup", "ret"] if "pickup" in x else ["pickup_min", "return_min"]
    print(name, i, "commits", x["t"][i], "gate", x["gate"][i],
          *(f"{x[k][i]/US:.3f}" for k in keys), f"{width/US:.3f}",
          "both endpoints", f"{(x['witness'][i]-x['gpu'][i]-x['ready'][i]-x['host'][i])/US:.3f}")


def historical():
    print("\nRelease by role. Replies, witness and device p50/p99/max ms, number over 3 ms")
    for role in ("p", "d"):
        rows = []
        for tag in (role+"l2", role+"l3"):
            base, x, width = original(tag)
            rows.append(x)
            w = base["work"]
            print("  work", tag, w["steps"], "steps,", w["requests"], "requests,", w["forward_tokens"],
                  "forward,", w["injected_tokens"], "imported,", w["generated_tokens"], "generated,",
                  base["protocol"]["rate_hz"], "Hz,", base["meta"]["gpu"], base["meta"]["power_cap_w"], "W")
            print(tag, base["meta"]["job_id"], len(x["gpu"]), q(x["witness"]), q(x["gpu"]),
                  (x["witness"] > 3*MS).sum(), f'{base["work"]["seconds"]:.3f} s')
        x = pool(rows)
        print(role, "pooled", len(x["gpu"]), q(x["witness"]), q(x["gpu"]),
              (x["witness"] > 3*MS).sum(), "outside device", q(x["witness"]-x["gpu"]))
    print("Selected µs. Witness, device, readiness, listener excess, minimum pickup, minimum return, shared uncertainty")
    for tag in ("pl2", "pl3", "dl2", "dl3"):
        _, x, width = original(tag)
        ids = np.unique(np.r_[np.flatnonzero(x["witness"] > 3*MS), x["witness"].argmax(),
                             x["host"].argmax(), x["pickup_min"].argmax(), x["return_min"].argmax()])
        for i in ids:
            case(tag, x, i, width)


def previous(checks):
    print("\nEarlier worker, unmodified device code. CUPTI p50/p99/max µs")
    print("Device source", checks["sources"]["device_sha256"])
    for tag, r in checks["traces"].items():
        src = read(RESULTS/"commit_time"/(tag+".json"))
        assert r["job_id"] == src["meta"]["job_id"]
        assert src["meta"]["responder_sha256"] == checks["sources"]["earlier_sha256"]
        assert r["stats"]["dropped"] == r["stats"]["invalid"] == r["stats"]["status"] == 0
        x = verify(arrays(r), r["width_ns"])
        assert np.array_equal(x["witness"], src["reply_ns"])
        root = x["chunks"]+x["reduce1"]+x["reduce2"]
        other = x["gpu"]-x["chain"]-root
        assert (other > 0).all()
        side = x["kernel_overlap"]+x["copy_overlap"]
        i = x["gpu"].argmax()
        print(tag, r["job_id"], len(x["gpu"]), "replies,", r["stats"]["entries"], "activities",
              "adjacent spacing excess ns", r["excess_ns"])
        print("  GPU", q(x["gpu"], divisor=US), "chain", q(x["chain"], divisor=US),
              "root", q(root, divisor=US), "residual", q(other, divisor=US),
              "gaps", q(x["gaps"], divisor=US), "correlation", round(np.corrcoef(x["gpu"], x["chain"])[0, 1], 4))
        print("  coincident work", (side > 0).sum(), "in slowest 20 device intervals",
              (side[np.argsort(x["gpu"])[-20:]] > 0).sum(), "maximum device CID", i,
              "chain/root/gaps µs", *(f"{v[i]/US:.3f}" for v in (x["chain"], root, x["gaps"])))

    print("\nEarlier 48 Hz listener controls. Over 1 ms listener excess in the answer phase")
    cases, total = [], 0
    for tag, r in checks["controls"].items():
        src = read(RESULTS/"tails/runs"/(tag+".json"))
        assert r["job_id"] == src["meta"]["job_id"]
        assert src["meta"]["unchanged_device_sha256"] == checks["sources"]["device_sha256"]
        assert src["rate"] == r["rate_hz"] == 48
        assert r["n"] == len(src["ns"]["gpu"])
        x = {k: np.asarray(v) for k, v in r["observations"].items()}
        print("tails/"+tag, r["job_id"], r["policy"], r["n"], len(x["cid"]))
        for i, cid in enumerate(x["cid"]):
            assert x["gpu"][i] == src["ns"]["gpu"][cid] and x["host"][i] > MS
            print("  ", cid, "witness/GPU/host/system ms",
                  *(number(x[k][i]) for k in ("witness", "gpu", "host", "answer_system")))
        cases.append(x)
        total += r["n"]
    x = pool(cases)
    print(total, "replies,", len(x["cid"]), "cases, switches", (x["answer_invol"]+x["answer_vol"]).sum())
    for k in ("host", "gpu", "answer_system"):
        print(k, "min/median/max ms", q(x[k], (0, 50, 100)))


def serving(rows):
    print("\nLive H100 NVL board c, 400 W. Witness and device p50/p99/max ms. Durations exclude setup.")
    for name, r in rows.items():
        x = arrays(r)
        print(name, r["kind"], r["meta"]["job_id"], r["replay"]["meta"]["job_id"],
              len(x["cid"]), q(x["witness"]), q(x["gpu"]), "witness >3", (x["witness"] > 3*MS).sum(),
              "GPU >2", (x["gpu"] > 2*MS).sum(), f'{r["seconds"]:.3f} s', r["rate_hz"], "Hz")
    print("Verified", sum(r["checks"]["replies"] for r in rows.values()), "answers and",
          sum(r["checks"]["ledger_steps"] for r in rows.values()), "steps in", len(rows), "serving jobs")
    print("Observed after a commit passed", sum(r["checks"]["replies_after_commit"] for r in rows.values()))
    print("Challenge parameters", sorted({tuple(r["checks"][k] for k in ("lanes", "rounds", "checkpoints"))
                                         for r in rows.values()}), "lanes, rounds and bytes per checkpoint array")
    print("Pooled by launch and role, including between-run ranges of medians")
    for prefix in sorted({k[:2] for k in rows}):
        if prefix in ("pf", "pe", "ph"):
            continue
        rr = [r for k, r in rows.items() if k.startswith(prefix)]
        x = pool([arrays(r) for r in rr])
        print(prefix, len(rr), "rounds", len(x["cid"]), "witness", q(x["witness"]), "GPU", q(x["gpu"]),
              "witness >3", (x["witness"] > 3*MS).sum(), "GPU >2", (x["gpu"] > 2*MS).sum(),
              "GPU median range", q([np.median(r["ns"]["gpu"]) for r in rr], (0, 100)),
              "seconds", q([r["seconds"] for r in rr], (0, 50, 100), 1))
        print("  ready, listener excess, combined endpoints in µs",
              *(q(col, divisor=US) for col in (x["ready"], x["host"], x["witness"]-x["ready"]-x["host"]-x["gpu"])))
    for role in ("p", "d"):
        for a, b in (("m", "b"), ("u", "v"), ("v", "z"), ("u", "z")):
            # Use completion order within each series. A rejected round
            # keeps its own tag and does not enter any pair.
            left, right = ([r for k, r in rows.items() if k.startswith(role+letter)] for letter in (a, b))
            pairs = list(zip(left, right, strict=True)) if left and right and len(left) == len(right) else []
            if pairs:
                print(role+a, "vs", role+b, "paired percent change, min/median/max")
                for name, field in (("seconds", lambda r: r["seconds"]),
                                    ("forward throughput", lambda r: r["checks"]["forward"]/r["seconds"]),
                                    ("GPU median", lambda r: np.median(r["ns"]["gpu"])),
                                    ("GPU p99", lambda r: np.percentile(r["ns"]["gpu"], 99)),
                                    ("witness p99", lambda r: np.percentile(r["ns"]["witness"], 99))):
                    z = [100*(field(v)/field(u)-1) for u, v in pairs]
                    print("  ", name, q(z, (0, 50, 100), 1, 2))


def plain(rows):
    """Unprobed serving. Use the same host boundaries as in the published demo."""
    jobs = [r for k, r in rows.items() if k.startswith(("pu", "pv", "pz", "du", "dv"))]
    print("Ordinary 4 Hz, fresh", len(jobs), "runs", sum(v["checks"]["replies"] for v in jobs),
          "replies", sum(v["checks"]["ledger_steps"] for v in jobs), "steps")
    for prefix in ("pu", "pv", "pz", "du", "dv"):
        tags = [k for k in rows if k.startswith(prefix)]
        if not tags:
            continue
        rr = [rows[k] for k in tags]
        assert all(r["observations"] is None and r["rate_hz"] == 4 for r in rr)
        xt = [arrays(r) for r in rr]
        x = pool(xt)
        speeds = [r["checks"]["forward"]/r["seconds"] for r in rr]
        print("Plain", prefix, len(rr), "runs", len(x["cid"]), "replies, forward tok/s min/median/max",
              q(speeds, (0, 50, 100), 1, 1))
        ends = components(x)[:, -1]
        print("  p50/p99/max µs, ready, GPU, witness, excess, endpoints",
              *(q(y, divisor=US) for y in (x["ready"], x["gpu"], x["witness"], x["host"], ends)))
        print("  ≥1 ms ready / excess / endpoints", *(int((z >= MS).sum()) for z in (x["ready"], x["host"], ends)),
              "device >2 ms", (x["gpu"] > 2*MS).sum(), "reply >3 ms", (x["witness"] > 3*MS).sum())
        for tag, r, values in zip(tags, rr, xt, strict=True):
            durations = components(values)
            worst = [int(np.argmax(values["witness"])), *np.argmax(durations, axis=0).tolist()]
            slow = np.flatnonzero((values["witness"] >= 3.5*MS) | (durations[:, 1:] >= 500*US).any(axis=1))
            for i in np.unique(np.r_[worst, slow]):
                case(tag, values, int(i), r["width_ns"])


def diagnostics(rows):
    print("\nProbed jobs. One warp per block, sample span and start spread, plus clock and placement")
    for tag, r in rows.items():
        if not r["observations"]:
            continue
        x = arrays(r)
        busy = x["max_blocks"] > 2
        late = x["delayed"] > 0
        triple = busy & ~late
        print(tag, "n", len(busy), "delayed", late.sum(), "only last two",
              ((x["delayed"] == 2) & (x["delayed_last_two"] == 2)).sum(),
              "fewer than 132 SMs", (x["sms"] < 132).sum(), "concurrent triples", triple.sum(),
              "last there", (triple & (x["busy_last"] > 2)).sum(), "extra launches", int((x["launches"]-1).sum()),
              "resources", r["observations"]["resources"])
        print("  GPU span ms", q(x["span"]), "starts µs", q(x["starts"], divisor=US),
              "outside span µs", q(x["gpu"]-x["span"], divisor=US),
              "corr", round(np.corrcoef(x["gpu"], x["span"])[0, 1], 4))
        print("  listener answer switches", (x["answer_invol"]+x["answer_vol"]).sum(), "largest wall minus CPU µs",
              round(max(x["answer_wall"]-x["answer_cpu"])/US, 3), "maximum system µs", x["answer_system"].max()/US)
        print("  board", r["observations"]["board"], "pre-sample power flag", ((x["prior_reasons"] & 4) != 0).sum())
        for label, m in [("two", ~busy & ~late), ("three", triple), ("later", late)]:
            if not m.any():
                continue
            print("  ", label, m.sum(), "GPU min/p50/max", q(x["gpu"][m], (0, 50, 100)),
                  "MHz", q(x["khz"][m], (0, 50, 100), US, 1), "last Mcycles", mid(x["last_ticks"][m]),
                  "lag µs", q(x["extra"][m], (0, 50, 100), US))
        parked = x["park_seen"] >= 0
        for label, m in (("parked", parked), ("stable", ~parked)):
            print("  ", label, m.sum(), "delayed", (m & late).sum(), "concurrent triples", (m & triple).sum(),
                  "GPU ms", q(x["gpu"][m]) if m.any() else "-")
        if "pickup" in x:
            print("  pickup, return, run-queue delay µs", *(q(x[k], divisor=US) for k in ("pickup", "ret", "witness_runq")))
        extras = [x[k].argmax() for k in ("witness_runq", "pickup", "ret", "ready", "host")
                  if k in x and max(x[k]) > 350*US]
        for i in sorted({x["witness"].argmax(), x["gpu"].argmax(), *extras}):
            case(tag, x, i, 0 if "pickup" in x else r["width_ns"])
            print("    span/pre/post/lag µs, MHz, last Mcycles", *(round(x[k][i]/US, 3) for k in
                  ("span", "pre", "post", "extra", "khz")), f'{x["last_ticks"][i]/MS:.3f}')
            if "pickup" in x:
                print("    ready wall, listener CPU, kernel CPU, launch, start observed, park observed µs",
                      *(round(x[k][i]/US, 3) for k in ("ready_wall", "ready_cpu", "ready_system",
                                                         "launch_time", "start_seen", "park_seen")),
                      "switches", x["ready_vol"][i]+x["ready_invol"][i], "faults", x["ready_faults"][i])
                print("    poll overlap/width/off, witness runq/bracket, armed wait µs",
                      *(round(x[k][i]/US, 3) for k in ("poll_overlap", "poll_gap", "poll_off", "witness_runq",
                                                        "witness_bracket", "armed_wait")),
                      "switches", x["poll_switches"][i])
    print("Ordinary placement, prefill cases over 3 ms, by CID")
    for tag, r in rows.items():
        if not tag.startswith("pm"):
            continue
        x = arrays(r)
        for i in np.flatnonzero(x["witness"] > 3*MS):
            print(tag, i, "witness/GPU/span ms, percent of GPU, median MHz, last block cycles, excess µs",
                  *(number(x[k][i]) for k in ("witness", "gpu", "span")),
                  f'{100*x["span"][i]/x["gpu"][i]:.1f}', round(x["khz"][i]/US), x["last_ticks"][i], x["host"][i]/US)
    print("By instrumented launch, pooled. Clock groups consider only two blocks on each SM")
    for prefix in ("pm", "dm", "pb", "db"):
        runs = [arrays(r) for k, r in rows.items() if k.startswith(prefix)]
        if not runs:
            continue
        x = pool(runs)
        balanced = (x["max_blocks"] == 2) & (x["all_overlap"] == 1)
        triple = (x["max_blocks"] > 2) & (x["all_overlap"] == 1)
        assert x["max_blocks"].max() <= 3
        print(prefix, len(x["cid"]), "replies, two", balanced.sum(), "triples", triple.sum(),
              "last there", (x["busy_last"][triple] == 3).sum(), "late", (x["delayed"] > 0).sum(),
              "lag quartiles µs", mid(x["extra"][triple], US) if triple.any() else "—")
        slow = x["witness"] > 3*MS
        if slow.any():
            print("  full >3 ms", slow.sum(), "including triples", triple[slow].sum(),
                  "sampled span >2.5 ms", (x["span"][slow] > 2.5*MS).sum())
        for label, m in [("balanced", balanced), ("below 900", balanced & (x["khz"] < 900_000)),
                         ("at least 1100", balanced & (x["khz"] >= 1_100_000)),
                         ("uneven", (x["max_blocks"] > 2) & (x["all_overlap"] == 1))]:
            if not m.any():
                continue
            print(prefix, label, m.sum(), "GPU quartiles ms", mid(x["gpu"][m]),
                  "last Mcycles", mid(x["last_ticks"][m]), "MHz", mid(x["khz"][m], US),
                  "range ms", q(x["gpu"][m], (0, 100)))
        if balanced.sum() > 2:
            print(prefix, "GPU vs inverse within-kernel MHz, prior NVML MHz (balanced)",
                  *(round(np.corrcoef(x["gpu"][balanced], 1/x[k][balanced])[0, 1], 4)
                    for k in ("khz", "prior_mhz")))


def components(x):
    """The two endpoint durations have an exact sum even without an absolute origin."""
    ends = x["witness"]-x["gpu"]-x["ready"]-x["host"]
    assert (ends >= 0).all()
    return np.column_stack((x["gpu"], x["ready"], x["host"], ends))


def tail(rows):
    print("\nDifferences from pooled component medians. GPU, readiness, listener excess, endpoints in µs")
    for role in ("p", "d"):
        for mode in ("l", "m", "b", "u", "v", "z"):
            prefix = role+mode
            runs = ([original(prefix+s)[1] for s in ("2", "3")] if mode == "l" else
                    [arrays(r) for k, r in rows.items() if k.startswith(prefix)])
            if not runs:
                continue
            x = pool(runs)
            part = components(x)
            median = np.median(part, axis=0)
            change = part-median
            print(prefix, "component medians", (median/US).round(3), "maximum reply differences",
                  (change[np.argmax(x["witness"])]/US).round(3))
            for label, m in (("≥p99", x["witness"] >= np.percentile(x["witness"], 99)),
                             (">3 ms", x["witness"] > 3*MS)):
                if not m.any():
                    continue
                tally = np.bincount(change[m].argmax(axis=1), minlength=4)
                print("  ", label, m.sum(), "largest increase", tally, "mean change",
                      (change[m].mean(axis=0)/US).round(3), "min GPU share",
                      round(100*(x["gpu"][m]/x["witness"][m]).min(), 1))
            if "span" in x:
                large = (x["witness"] > 3*MS)
                print("  inside span ms", q(x["span"]), "outside µs", q(x["gpu"]-x["span"], divisor=US),
                      "correlation", round(np.corrcoef(x["gpu"], x["span"])[0, 1], 4))
                if large.any():
                    print("   >3 ms", large.sum(), "span/GPU %", q(x["span"][large]/x["gpu"][large]*100,
                          (0, 50, 100), 1, 1), "clock MHz", q(x["khz"][large], (0, 50, 100), US, 1),
                          "triples", (x["max_blocks"][large] > 2).sum())
            for i, v in enumerate(("GPU", "readiness", "host", "endpoints")):
                print("   ", v, q(part[:, i], divisor=US))


def mean_depth(checks):
    step, n, total, maximum = np.asarray(checks["prefill"]).T
    assert np.array_equal(step, np.arange(1, len(step)+1))
    assert np.all((0 < n) & (n <= 8192))
    assert np.all((n <= total) & (total <= n*maximum))
    return total/n


def context(checks, rows):
    """Descriptive stratification using all queries on the step with an outstanding announcement."""
    depth = mean_depth(checks)
    group = np.digitize(depth, [8192, 16384])
    step, n, total, maximum = np.asarray(checks["prefill"]).T
    assert np.array_equal(np.flatnonzero(n != 8192), [len(step)-1])
    print("\nPrefill by mean query depth. Gates other than −2. Columns are <8192, 8192–16383, ≥16384.")
    print("Forward counts", np.unique(n, return_counts=True), "steps per group", np.bincount(group))
    for k in (5, 39):
        i = k-1
        print("Step", k, n[i], "new tokens, mean depth", round(depth[i], 1), "max", maximum[i])
    for tag in ("pl2", "pl3"):
        _, x, _ = original(tag)
        for i in np.flatnonzero(x["witness"] > 3*MS):
            assert x["gate"][i] != -2
            j = x["t"][i]
            print(tag, i, "step", j+1, "mean depth", round(depth[j], 1), "max", maximum[j])
    for tag, row in rows.items():
        if not tag.startswith(("pm", "pb")):
            continue
        ev = row["observations"]["background"]
        clock = np.array(ev["median_mhz"])
        assert len(clock) == row["checks"]["ledger_steps"] == len(group)
        print(tag, "NVML outside answer ±", ev["margin_ns"]/MS, "ms, changes every",
              number(ev["between_changes_ns"]), "ms (median), cap flag", sum(ev["cap"]), "of", sum(ev["accepted"]),
              "corr", round(np.corrcoef(depth, clock)[0, 1], 3),
              "step MHz quartiles", *(mid(clock[group == i], 1) for i in range(3)))
    for prefix in ("pl", "pm", "pb", "pu", "pv", "pz"):
        sets = ([original(tag)[1] for tag in ("pl2", "pl3")] if prefix == "pl" else
                [arrays(r) for k, r in rows.items() if k.startswith(prefix)])
        if not sets:
            continue
        x = pool(sets)
        active = x["gate"] != -2
        t = x["t"][active]
        assert ((t >= 0) & (t < len(group))).all()
        f = {k: v[active] for k, v in x.items()}
        print(prefix, "active", len(t), "between", (~active).sum(),
              "GPU vs mean depth", round(np.corrcoef(depth[t], f["gpu"])[0, 1], 3))
        for j in range(3):
            use = group[t] == j
            if not use.any():
                continue
            per_step = [np.median(f["gpu"][t == s]) for s in np.unique(t[use])]
            print("  ", j, use.sum(), "GPU ms", q(f["gpu"][use]), "witness ms", q(f["witness"][use]),
                  "w >3", (f["witness"][use] > 3*MS).sum(), "GPU >2.5", (f["gpu"][use] > 2.5*MS).sum(),
                  "MHz", mid(f["khz"][use], US) if "khz" in f else "unprobed",
                  "steps", len(per_step), "step median quartiles ms", mid(per_step))


def forward_stream(rows):
    for tag, r in rows.items():
        obs = r.get("observations") or {}
        if "progress" not in obs:
            continue
        p = obs["progress"]
        x = arrays(r)
        cid, step, gid, wait, before, after = np.array(p["observations"], dtype=np.int64).T
        assert np.array_equal(x["t"][cid]+1, step) and np.array_equal(x["gate"][cid], gid)
        assert np.all((before >= 0) & (after >= 0) & (wait >= before+after))
        assert np.all(wait <= x["armed_wait"][cid]) and len(np.unique(cid)) == len(cid)
        print("\nSubmission study", tag, r["rate_hz"], "Hz", p["steps"], "steps,", p["events"], "events,",
              len(cid), "projection or fused parks")
        print("  ready, arm to decision, projection wait µs each p50/p99/max",
              *(q(v, divisor=US) for v in (x["ready"], x["armed_wait"], wait)))
        print("  event API bracket µs", (np.array(p["event_call_ns"])/US).round(3),
              "anchor width and absolute offset µs", q(p["anchor_widths"], divisor=US),
              q(np.abs(p["anchor_offsets"]), divisor=US))
        print("  submission lower bounds p50/p99/max µs, before first and after last",
              q(before, divisor=US), q(after, divisor=US))
        slow = np.flatnonzero(wait >= 250*US)
        assert {int(k) for k in p["excerpts"]} == set(cid[slow])
        print("  projection waits ≥250 µs", len(slow), "≥1 ms", (wait >= MS).sum(),
              "all ready ≥1 ms", (x["ready"] >= MS).sum())
        for i in np.unique(np.r_[slow, np.argmax(wait)]):
            print("  ", cid[i], step[i], gid[i], "armed, pre-call lower, submitted lower µs",
                  *(round(a[i]/US, 3) for a in (wait, before, after)))
            if str(cid[i]) in p["excerpts"] and wait[i] >= 500*US:
                print("     op gate side host-before/after GPU-relative CPU system µs invol vol faults")
                for a in p["excerpts"][str(cid[i])]["markers"]:
                    print("    ", *a[:3], *(round(v/US, 3) for v in a[3:8]), *a[8:])
        b = p["background_long"]
        print("  inter-call gaps outside replies", p["background"], "over 500 µs on both clocks", len(b))
        if b:
            a = np.array(b)
            print("    host, device gap µs", q(a[:, 5], divisor=US), q(a[:, 6], divisor=US),
                  "off CPU ≥500 µs", (a[:, 5]-a[:, 7] >= 500*US).sum())
            for i in np.argsort(a[:, 6])[-5:]:
                print("   ", *a[i, :5], "host/stream/CPU/system µs", *np.round(a[i, 5:9]/US, 3),
                      "switches", *a[i, 9:])


def repeats(rows):
    print("\nFixed input, same nonce and gate within each CID. Quartiles by treatment")
    for tag, r in rows.items():
        counts = r["meta"].get("repeated_prefill", {})
        print(tag, r["meta"]["job_id"], r["run"], "seed", r["seed"], "blocks", r["repetitions"], "matched",
              r["matched_roots_and_checkpoints"], {k: counts[k] for k in ("forwards", "matched", "tokens") if k in counts})
        x = arrays(r)
        groups = {}
        labels = sorted(np.unique(x["arm"]), key=(lambda v: int(v[2:])) if tag == "r2d" else None)
        for arm in labels:
            i = np.flatnonzero(x["arm"] == arm)
            i = i[np.lexsort((x["block"][i], x["cid"][i]))]
            groups[arm] = i
            print(" ", arm, len(i), "prior/GPU/host/thread ms",
                  *(mid(x[k][i]) for k in ("prior", "gpu", "wall", "cpu")), "GPU max", number(x["gpu"][i].max()),
                  "MHz", mid(x["khz"][i], US) if "khz" in x else "unprobed")
        for arm, i in groups.items():
            ref = "us0" if tag == "r2d" else "forward" if arm == "rested" else "copy"
            if arm == ref:
                continue
            j = groups[ref]
            for k in ("cid", "block"):
                assert np.array_equal(x[k][i], x[k][j])
            print(" ", arm, "minus", ref, "within block µs",
                  *(mid(x[k][i]-x[k][j], US) for k in ("gpu", "wall")))
        for cid in np.unique(x["cid"]):
            print(" ", r["run"], cid, "historical", number(original(r["run"])[1]["gpu"][cid]),
                  *(f'{a} {number(np.median(x["gpu"][i][x["cid"][i] == cid]))}' for a, i in groups.items()))
            if tag not in ("r2d", "r2h"):
                continue
            ref = groups["us0" if tag == "r2d" else "forward"]
            ref = ref[x["cid"][ref] == cid]
            for arm, ii in groups.items():
                i = ii[x["cid"][ii] == cid]
                diff = x["gpu"][ref]-x["gpu"][i]
                print("    ", arm, "GPU ms", mid(x["gpu"][i]), "range", q(x["gpu"][i], (0, 100)),
                      "MHz / last Mcycles" if tag == "r2h" else "elapsed rest µs",
                      mid(x["khz"][i], US)+" "+mid(x["last_ticks"][i]) if tag == "r2h" else mid(x["rest"][i], US),
                      "immediate minus arm µs", mid(diff, US), "positive", (diff > 0).sum())
    print("All repeats", sum(r["matched_roots_and_checkpoints"] for r in rows.values()))
    for ending in ("s", "u"):
        ordinary = [arrays(r) for tag, r in rows.items() if tag.endswith(ending)]
        if not ordinary:
            continue
        x = pool(ordinary)
        print("Standard controls", ending, len(x["gpu"]), "GPU ms", q(x["gpu"]))
        for arm in sorted(set(x["arm"])):
            m = x["arm"] == arm
            print("  ", arm, m.sum(), "GPU / wall / thread ms", *(mid(x[k][m]) for k in ("gpu", "wall", "cpu")))
            if arm == "stall":
                print("   within-block paired stall minus copy µs",
                      *(mid(x[k][m]-x[k][x["arm"] == "copy"], US) for k in ("gpu", "wall")))


def job_index(checks, live, repeats, tests):
    print("# Jobs for the challenge timing study\n")
    print("Use [the study](README.md) for the controls and clocks. Each new live row contains the serving and")
    print("replay metadata. Job labels below link to the public measurement rows.\n")
    print("## Fresh measurements\n")
    print("| Run | Role | Mean Hz | Added hold, µs | Replies | Serving job | Exhaustive replay job | Replay board |")
    print("|---|---|---:|---:|---:|---|---|---|")
    for tag, r in live.items():
        link = f"[{tag}](../results/answer_time/live/{tag}.json)"
        print(f'| {link} | {r["unit"]} | {r["rate_hz"]:g} | {r["meta"].get("hold_us", 0)} | {r["checks"]["replies"]} | '
              f'{r["meta"]["job_id"]} | {r["replay"]["meta"]["job_id"]} | {r["replay"]["meta"]["board"]} |')
    additional = [(k, r["additional_replay"]) for k, r in live.items() if r.get("additional_replay")]
    if additional:
        print("\n## Concurrent replay controls\n")
        print("These repeated verifications supplied the second concurrent process. They add no new serving replies.\n")
        print("| Serving during launch | Transcript | Verification job | Verified replies |")
        print("|---|---|---|---:|")
        for k, r in additional:
            assert r["all_responses_match"] and r["challenges"] == live[r["run"]]["checks"]["replies"]
            print(f'| {k} | {r["run"]} | {r["meta"]["job_id"]} | {r["challenges"]} |')
    print("\n## Fixed-input replays\n")
    print("| Run | Input | Seed | Matched trials | Job |")
    print("|---|---|---:|---:|---|")
    for tag, r in repeats.items():
        link = f"[{tag}](../results/answer_time/repeat/{tag}.json)"
        print(f'| {link} | {r["run"]} | {r["seed"]} | {r["matched_roots_and_checkpoints"]} | {r["meta"]["job_id"]} |')
    if tests:
        relay_tables.jobs(tests)
    print("\n## Checks and exclusions\n")
    print("The [check records](../results/answer_time/checks.json) include log hashes for excluded diagnostics.\n")
    print("| Test | Outcome | Job |")
    print("|---|---|---|")
    for tag, row in checks["checks"].items():
        print(f'| {tag} | Memcheck and reference comparisons passed | {row["meta"]["job_id"]} |')
    if "entry_test" in checks:
        print(f'| Synthetic prefill entry | Roots and checkpoints matched | {checks["entry_test"]["meta"]["job_id"]} |')
    for tag, row in checks["excluded"].items():
        label = ("Synthetic pilot" if tag == "last3" else "Replay" if tag.startswith("verify-") else
                 "Incomplete live exchange" if "issued_after_commit_ns" in row else "New activity capture")
        print(f'| {label} {tag} | Excluded, {row["stage"]} | {row["job_id"]} |')
    print("\n## Earlier measurements\n")
    print("The activity traces and listener controls refer to the earlier jobs below. Short names repeat across studies.\n")
    print("| Source | Replies | Job |")
    print("|---|---:|---|")
    for tag in ("pl2", "pl3", "dl2", "dl3"):
        row, x, _ = original(tag)
        print(f'| [Demo {tag}](../results/coverage_demo/rounds/{tag}.json) | {len(x["cid"])} | {row["meta"]["job_id"]} |')
    for tag, r in checks["traces"].items():
        print(f'| [Activity {tag}](../results/commit_time/{tag}.json) | {len(r["ns"]["cid"])} | {r["job_id"]} |')
    for tag, r in checks["controls"].items():
        print(f'| [Listener {tag}](../results/tails/runs/{tag}.json) | {r["n"]} | {r["job_id"]} |')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument("--jobs", action="store_true", help="print the job index as Markdown")
    args = parser.parse_args()
    checks, live, repeat = load(args.rows)
    tests = relay_tables.load(args.rows, checks)
    if args.jobs:
        job_index(checks, live, repeat, tests)
        return
    historical()
    previous(checks)
    serving(live)
    plain(live)
    tail(live)
    diagnostics(live)
    context(checks, live)
    forward_stream(live)
    entry_rows.summary(checks, live, arrays, q)
    launch_rows.summary(checks, live, arrays, q)
    post_rows.summary(live, arrays, q)
    allocation_rows.summary(live, arrays, q)
    if tests:
        relay_tables.timed(tests)
        relay_tables.live(live)
    repeats(repeat)
    print("\nChecks")
    for tag, row in checks["checks"].items():
        print(tag, row["meta"]["job_id"], "passed", row["meta"]["gpu"], row["meta"]["power_cap_w"], "W")
    print("Release / shared limit / balance, launched and active",
          checks["checks"]["check4"]["p2"]["threads"], checks["checks"]["check4"]["meta"]["reservation"],
          checks["checks"]["check6"]["p2"]["threads"], checks["checks"]["check6"]["p2"]["active"])
    print("Full live SHA", checks["variants"]["release"], "original history wrapper at", checks.get("first_history"))
    for tag, r in checks["binaries"].items():
        print(tag, r["registers"], "registers", r["local"], "local bytes", r["chain_sha256"][:12])
    for tag, r in checks["excluded"].items():
        print("Excluded", tag, r["job_id"], r["stage"])
        if "issued_after_commit_ns" in r:
            print("  steps", r["steps"], "complete replies and last open ID", r["completed"],
                  "µs after final commit due / issued", r["due_after_commit_ns"]/US, r["issued_after_commit_ns"]/US)
        if "last_step" in r:
            print("  last recorded progress", r["last_step"], "of", r["steps"], "steps",
                  r["responses_at_last_step"], "replies")


if __name__ == "__main__":
    main()
