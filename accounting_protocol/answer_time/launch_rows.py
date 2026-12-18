"""CPU analysis of time outside the wait between launch return and observing a park."""
import numpy as np

import metrics

US = 1_000
MS = 1_000_000


def event_deltas(events, count):
    before, after = (events[events[:, 1] == phase] for phase in (4, 5))
    assert np.array_equal(before[:, [0, 2]], after[:, [0, 2]])
    assert np.all(after[:, 3:9] >= before[:, 3:9])
    assert np.array_equal(np.unique(before[:, 0]), np.arange(count))
    dst = np.zeros((count, 6), np.int64)
    np.add.at(dst, before[:, 0], after[:, 3:9]-before[:, 3:9])
    return dict(zip(("launch_time", "launch_cpu", "launch_system", "launch_invol", "launch_vol", "launch_faults"),
                    dst.T, strict=True))


def before_or_after(x):
    # At a GPU park the saved park_seen is relative to the final launch's
    # return marker, not to the receipt of the frame. The unknown residual is
    # the sum of two disjoint pieces. Never equate it to launch time.
    seen = x["park_seen"]
    ok = seen >= 0
    assert (x["ready"][ok] >= seen[ok]).all()
    return np.where(ok, x["ready"]-seen, -1)


def archive(events, x, old):
    """Check original marked launch spans against the earlier published tables."""
    stages = event_deltas(events, len(x["cid"]))
    assert np.array_equal(stages["launch_time"], old["ns"]["launch"])
    out = []
    remaining = before_or_after(x)
    for i in np.flatnonzero(stages["launch_time"] >= MS):
        item = {k: int(v[i]) for k, v in stages.items()}
        attr = []
        if old.get("model_replay"):
            trace, = [a for a in old["model_replay"]["slow"] if a["cid"] == i]
            assert trace["wall"] == item["launch_time"]
            attr = [a for a in trace["engine_api"] if a["name"] == "cuKernelSetAttribute"]
        out.append(dict(item, cid=int(i), gate=int(x["gate"][i]), ready=int(x["ready"][i]),
                        remainder=int(remaining[i]), park_seen=int(x["park_seen"][i]), attr=attr))
    return out


def site_rows(sites, steps):
    """Order and deltas for each model-thread interval, excluding absolute time."""
    assert sites.shape[1] == 10 and np.array_equal(np.unique(sites[:, 0]), np.arange(1, steps+1))
    assert (np.diff(sites[:, 4:10], axis=0) >= 0).all() and (np.diff(sites[:, 0]) >= 0).all()
    out, start, end = [], [], []
    labels = ["last down", "before head", "head setup", "descriptors", "submit", "checkpoint",
              "read and retry", "head finish", "before commit", "finish"]
    for step in range(1, steps+1):
        m = sites[sites[:, 0] == step]
        n, tail = divmod(len(m)-6, 4)
        assert not tail and n > 0
        # The TMA path checks once per pass after making the descriptors.
        assert m[:, 1:3].tolist() == ([[1, 0], [1, 1], [2, 0]]+
                [[3, 0], [3, 1], [4, 0], [4, 1]]*n+[[2, 1], [5, 0], [5, 1]])
        assert 0 < m[2, 3] == m[-3, 3] <= 32
        assert m[0, 3] == m[1, 3] and m[0, 3] > 256
        phases = [0, 1, 2]+[3, 4, 5, 6]*(n-1)+[3, 4, 5, 7, 8, 9]
        for j, phase in enumerate(phases):
            start.append(int(m[j, 4]))
            end.append(int(m[j+1, 4]))
            out.append([step, int(m[2, 3]), phase, *(m[j+1, 4:]-m[j, 4:]).tolist()])
    return dict(phases=labels, columns=["step", "batch", "phase", "ns", "cpu", "system", "invol", "vol", "faults"],
                intervals=out), np.asarray(start), np.asarray(end)


def measure(path, native, entries, endpoints, steps, passes):
    buf = np.load(path/"launch.npz")
    events = buf["listener"]
    x, gaps, info = metrics.listener(events, native)
    launch = event_deltas(events, len(native))
    assert np.array_equal(x["launch_time"], launch["launch_time"])
    x.update(launch)
    x.update(metrics.pickup_overlap(native, endpoints, gaps))
    x.update(metrics.witness(path, native, entries, endpoints, gaps))
    desc, start, end = site_rows(buf["sites"], steps)
    assert sum(a[2] == 4 for a in desc["intervals"]) == passes
    desc.update(listener=info, overlaps=[])
    # Include every launch of at least 250 us, plus any occurring at a
    # vocabulary gate. Report overlaps with consecutive clock brackets.
    a, b = [events[events[:, 1] == k] for k in (4, 5)]
    for first, last in zip(a, b, strict=True):
        cid = int(first[0])
        if last[3]-first[3] < 250*US and native[cid, 2] != 64805:
            continue
        overlap = np.maximum(0, np.minimum(last[3], end)-np.maximum(first[3], start))
        assert overlap.sum() <= last[3]-first[3]
        desc["overlaps"].append(dict(cid=cid, wall=int(last[3]-first[3]),
                                     start=int(first[3]-native[cid, 3]),
                                     matched=[[int(i), int(overlap[i])] for i in np.flatnonzero(overlap)],
                                     sites=[[int(i), int(start[i]-native[cid, 3])] for i in np.flatnonzero(overlap)]))
    return x, desc


def summary(checks, live, arrays, q):
    print("\nLaunch observations. All times µs. Older listener controls with at least 1 ms in launch.")
    for key, old in checks["controls"].items():
        for r in old.get("launches", []):
            print(key, r["cid"], "gate", r["gate"], "remainder, directly timed launch, CPU, switch count",
                  r["remainder"]/US, r["launch_time"]/US, r["launch_cpu"]/US, r["launch_invol"]+r["launch_vol"],
                  "attribute duration / overlap", [(d["duration_ns"]/US, d["overlap_ns"]/US) for d in r["attr"]])
    for key, row in live.items():
        x = arrays(row)
        residual = before_or_after(x)
        for i in np.flatnonzero(residual >= 500*US):
            print(key, i, "step", 1+x["t"][i], "gate", x["gate"][i], "full / ready / device / host / lock / start / park",
                  *(x[k][i]/US for k in ("witness", "ready", "gpu", "host", "lock", "start_seen", "park_seen")),
                  "ready outside launch return to park", residual[i]/US,
                  "endpoints", (x["witness"][i]-x["ready"][i]-x["gpu"][i]-x["host"][i])/US,
                  "retries in job", row["checks"]["retries"], "wait limit ms", row["checks"]["wait_ms"])
        if not row.get("launch_detail"):
            continue
        d = row["launch_detail"]
        n = len(x["cid"])
        print(key, n, "launch median/p99/max", q(x["launch_time"], divisor=US),
              "at least 1 ms", (x["launch_time"] >= MS).sum(), "max residual", residual.max()/US)
        v = x["gate"] == 64805
        if v.any():
            print("  vocab", v.sum(), "launch", q(x["launch_time"][v], divisor=US),
                  "park", q(x["park_seen"][v], divisor=US))
        for r in d["overlaps"]:
            i = r["cid"]
            if r["wall"] >= 250*US:
                print("  launch", i, "gate", x["gate"][i], "wall, CPU, system, switches", r["wall"]/US,
                      x["launch_cpu"][i]/US, x["launch_system"][i]/US, x["launch_invol"][i]+x["launch_vol"][i],
                      "overlap", [(d["phases"][d["intervals"][j][2]], ns/US) for j, ns in r["matched"]])
                print("    start / end µs relative to receipt", r["start"]/US, (r["start"]+r["wall"])/US,
                      "involuntary / voluntary / faults", x["launch_invol"][i], x["launch_vol"][i], x["launch_faults"][i])
                for (j, v), (k, t) in zip(r["matched"], r["sites"], strict=True):
                    step, count, phase, ns, cpu, system, invol, vol, faults = d["intervals"][j]
                    assert j == k and v == min(t+ns, r["start"]+r["wall"])-max(t, r["start"])
                    print("    model", step, count, d["phases"][phase], "start, end, wall, CPU µs",
                          t/US, (t+ns)/US, ns/US, cpu/US, "switches & faults", invol, vol, faults)
        data = np.asarray(d["intervals"])
        for j, name in enumerate(d["phases"]):
            s = data[data[:, 2] == j]
            if not len(s):
                continue
            worst = s[np.argmax(s[:, 3])]
            print(" ", name, len(s), q(s[:, 3], divisor=US), "step 2", (s[s[:, 0] == 2, 3]/US).tolist(),
                  "max at step", worst[0], "CPU", worst[4]/US)
    observed = [arrays(r) for r in live.values() if r.get("launch_detail")]
    if not observed:
        return
    initial = [arrays(r)["launch_time"] for k, r in live.items() if k.startswith("pw")]
    if initial:
        lens = np.concatenate(initial)
        print("Initial launch probes", len(initial), "jobs", len(lens), "launch µs", q(lens, divisor=US))
    print("New prefill listener probes together", len(observed), "jobs")
    all_launch = np.concatenate([x["launch_time"] for x in observed])
    gates = np.concatenate([x["gate"] for x in observed])
    step = np.concatenate([x["t"]+1 for x in observed])
    full = np.concatenate([x["witness"] for x in observed])
    wait = np.concatenate([x["ready"] for x in observed])
    residual = np.concatenate([before_or_after(x) for x in observed])
    for label, include in (("all", np.ones(len(gates), dtype=bool)), ("vocabulary", gates == 64805),
                           ("step 2 vocabulary", (gates == 64805) & (step == 2))):
        if include.any():
            print(" ", label, include.sum(), "launch µs", q(all_launch[include], divisor=US),
                  "at least 1 ms", (all_launch[include] >= MS).sum(), "max residual µs", residual[include].max()/US,
                  "wait µs", q(wait[include], divisor=US), "reply ms", q(full[include]))
        else:
            print(" ", label, 0)
    slow = list(zip(gates[wait >= MS].tolist(), step[wait >= MS].tolist()))
    print("  Wait at least 1 ms by gate, step", slow)
