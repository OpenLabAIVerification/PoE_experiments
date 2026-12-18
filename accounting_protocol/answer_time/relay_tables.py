"""CPU tables for the synthetic paired relay study and live first-pass markers."""
import hashlib
import json

import numpy as np

import admission_rows as ar

US, MS = 1_000, 1_000_000


def q(x, unit=US, pct=(50, 99, 100)):
    return "/".join(f"{n:.3f}" for n in np.percentile(x, pct)/unit)


def mid(x, unit=US):
    return q(x, unit, (25, 50, 75))


def load(root, checks):
    rows = {}
    if "admission" not in checks:
        return rows
    builds, ids = {}, set()
    for k, variant in {**ar.CHECKS, **ar.TIMING}.items():
        b = (root/"admission"/(k+".json")).read_bytes()
        assert hashlib.sha256(b).hexdigest() == checks["admission"][k]
        r = json.loads(b)
        ar.validate(r, k in ar.CHECKS)
        assert (r["relay"], r["trace"]) == variant
        assert r["meta"]["responder_sha256"] == checks["variants"]["release"]
        assert r["meta"]["job_id"] not in ids
        ids.add(r["meta"]["job_id"])
        module = r["meta"]["generated_sha256"]
        if k in ar.CHECKS:
            assert r["memcheck_errors"] == 0
            builds[variant] = module
        else:
            assert module == builds[variant]
        rows[k] = r
    return rows


def jobs(tests):
    print("\n## Synthetic projection tests\n")
    print("The last and first block variants use the same release responder. Each reduced job ran under memcheck.\n")
    print("| Run | Relay block | Block timestamps | Rows per matrix | Blocks of trials | Job |")
    print("|---|---|---|---:|---:|---|")
    for tag, r in tests.items():
        link = f"[{tag}](../results/answer_time/admission/{tag}.json)"
        print(f'| {link} | {r["relay"]} | {"Yes" if r["trace"] else "No"} | {r["m"]:,} | '
              f'{r["rounds"]} | {r["meta"]["job_id"]} |')


def timed(tests):
    print("\nSynthetic relay test. Device elapsed for uninterrupted. All waits in µs.")
    print("Flag uses the request thread. Native waits start at return from graph submission.")
    ordered = sorted(ar.TIMING, key=lambda k: tests[k]["meta"]["date_utc"])
    for k in ordered:
        row = tests[k]
        print(k, row["meta"]["job_id"], row["relay"], "trace", row["trace"], row["rounds"],
              "blocks, replies including warmup", row["stats"]["replies"], "retries", row["stats"]["retries"])
    for pos in ("last", "first"):
        for probe in (False, True):
            rr = [tests[k] for k, v in ar.TIMING.items() if v == (pos, probe)]
            for gid in (804, 26802):
                shape = rr[0]["shape"][str(gid)]
                print(pos, "probed" if probe else "ordinary", "gate", gid, "M K N", rr[0]["m"], *shape)
                for arm in ("none", "flag", "before", "after"):
                    rows = [r for doc in rr for r in doc["rows"]
                            if r["gid"] == gid and r["arm"] == arm and r["block"] >= 0]
                    vals = [r.get("wait", r["elapsed"]) for r in rows]
                    print(" ", arm, len(vals), "median/p99/max", q(vals), "quartiles", mid(vals),
                          "range", q(vals, pct=(0, 100)), "resumed", sum(r["passes"] > 1 for r in rows),
                          "fallback", sum(r.get("gate") == 999 for r in rows),
                          "≥1 ms", sum(t >= MS for t in vals))
                    if arm == "before":
                        print("   lead after flag", q([r["lead"] for r in rows]), "start observation",
                              q([r["started"] for r in rows]), "submit", q([r["submit"] for r in rows]))
                    if not probe:
                        continue
                    a, d, z = [np.asarray([r["trace"][key] for r in rows]) for key in ("init", "finish", "stop")]
                    relay = rows[0]["trace"]["relay"]
                    t = a[:, relay]
                    published = [r["trace"]["publish"] for r in rows if r["trace"]["publish"] is not None]
                    print("   relay block", relay, "init", q(t), "first 130 max", q(a[:, :130].max(1)),
                          "final pair both late", (a[:, -2:].min(1) > ar.THRESHOLD).sum(),
                          "only final pair late", ((a[:, -2:].min(1) > ar.THRESHOLD) &
                                                   (a[:, :130].max(1) <= ar.THRESHOLD)).sum())
                    if len(published) == len(t):
                        print("   publish", q(published), "after relay init", q(published-t),
                              "only two stopped", ((z > 0).sum(1) == 2).sum(),
                              "all stopped", ((z > 0).sum(1) == 132).sum())
                    print("   finished issuing before relay init", q((d < t[:, None]).sum(1), 1))
                if not probe:
                    rels = []
                    for row in rr:
                        costs = row["costs"][str(gid)]
                        x = np.array([[np.mean([t for t, s in zip(b["ns"], b["order"], strict=True) if s == arm])
                                       for arm in "AB"] for b in costs])
                        rel = 100*(x[:, 1]/x[:, 0]-1)
                        rels.extend(rel)
                        print("  ABBA / BAAB", row["meta"]["job_id"], len(rel), "blocks, stock, interruptible ms",
                              mid(x[:, 0], MS), mid(x[:, 1], MS), "paired %", mid(rel, 1))
                    print("  pooled cost vs stock %", mid(rels, 1), len(rels), "blocks")


def live(runs):
    for k, r in runs.items():
        details = (r["observations"] or {}).get("admission")
        if not details:
            continue
        x = {name: col for name, col in zip(details["columns"], np.asarray(details["rows"]).T, strict=True)}
        assert tuple(x) == ar.FIELDS
        ids = x["first_cid"]
        parks = ids >= 0
        stops = x["stopped"] > 0
        late = x["late"] > 0
        slow = x["first_wait_ns"] >= 250*US
        assert np.array_equal(stops, x["passes"] > 1)
        assert np.array_equal(x["park_count"] > 0, parks)
        n = {name: np.asarray(col) for name, col in r["ns"].items()}
        assert (n["gate"][ids[parks]] == x["gid"][parks]).all()
        assert (n["t"][ids[parks]]+1 == x["step"][parks]).all()
        print("\nMarked grids", k, details["relay"], len(ids), "progress bytes", r["meta"]["progress_bytes"],
              "grid starts past", details["threshold_ns"] / US, "µs", late.sum(), "parked keys", parks.sum(),
              "multi", (x["park_count"] > 1).sum(), "genuine first-pass stops", stops.sum())
        print("  first-pair, last-pair, relay init µs", *(q(x[j]) for j in ("first_pair_ns", "last_pair_ns", "relay_ns")))
        print("  slow", slow.sum(), "late and slow", (late & slow).sum(),
              "other slow", (slow & ~late).sum(), "max first wait", q(x["first_wait_ns"][parks]))
        for gid in (802, 804):
            u = (x["gid"] % 1000 == gid) & ~parks & ~stops
            print("  dispatches without a recorded park at that gate", gid, u.sum(), "ms", q(x["call_ns"][u], MS))
        for i in np.flatnonzero(late | slow):
            step, gate = x["step"][i], x["gid"][i]
            t = details["examples"][f"{step}/{gate}"]
            a, z = np.asarray(t["init"]), np.asarray(t["stop"])
            assert x["relay_ns"][i] == a[t["relay"]]
            assert x["late"][i] == (a > ar.THRESHOLD).sum() and x["stopped"][i] == (z > 0).sum()
            print(" ", step, gate, "grids", x["passes"][i], "parks", x["park_count"][i], "cid", ids[i],
                  "stops", x["stopped"][i], "first 130 max and last pair µs", a[:130].max()/US, a[-2:]/US,
                  "publish µs", x["publish_ns"][i]/US, "wait µs", x["first_wait_ns"][i]/US)
            if t["publish"] is not None:
                print("   publish minus relay init µs", (t["publish"]-a[t["relay"]])/US)
            if parks[i]:
                fields = ("witness", "pickup", "ready", "gpu", "host", "ret", "ready_cpu", "poll_overlap")
                print("   ", *fields, "µs", *(n[field][ids[i]]/US for field in fields))
        print("  first waits at gates with an interrupted first pass", q(x["first_wait_ns"][parks & stops]))
    for pos in ("last", "first"):
        group = [r for r in runs.values() if r["meta"].get("admission_relay") == pos and
                 (r["observations"] or {}).get("admission")]
        if not group:
            continue
        values = np.asarray([a for r in group for a in r["observations"]["admission"]["rows"]])
        allgrids = dict(zip(ar.FIELDS, values.T, strict=True))
        observations = [a for r in group for a in r["observations"]["progress"]["observations"]]
        wait = np.asarray(observations)[:, 3]
        full = np.asarray([n for r in group for n in r["ns"]["witness"]])
        ready = np.asarray([n for r in group for n in r["ns"]["ready"]])
        late = allgrids["late"] > 0
        actual = allgrids["passes"] > 1
        print("Pooled", pos, len(group), "runs", len(values), "dispatches", actual.sum(), "stopped",
              len(full), "replies", len(wait), "projection or fused parks",
              "≥250 µs", (wait >= 250*US).sum(), "≥1 ms", (wait >= MS).sum())
        print("  wait µs", q(wait), "readiness µs", q(ready), "full ms", q(full, MS))
        print("  late", late.sum(), "including waits ≥250 µs",
              (allgrids["first_wait_ns"][late] >= 250*US).sum())
        if late.any():
            for f in ("relay_ns", "last_pair_ns", "publish_ns", "stopped", "first_wait_ns"):
                print("   ", f, q(allgrids[f][late], 1 if f == "stopped" else US, (0, 50, 100)))
