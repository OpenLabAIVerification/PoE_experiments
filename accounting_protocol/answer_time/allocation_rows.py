"""CPU analysis of the vocabulary output allocation and pause state clear."""
import numpy as np

US = 1000
MS = 1_000_000
COUNTERS = ["device_alloc", "device_free", "retries", "small_segments", "large_segments",
            "reserved_bytes", "allocated_bytes"]


def measure(path, steps, prime, native):
    with np.load(path/"allocation.npz") as buf:
        rows, width = int(buf["rows"]), int(buf["width"])
        warm, obs = buf["prime"], buf["observations"]
    assert width == 151936 and rows == (1 << 20)//(width*2)
    assert warm.shape == (2, 7) and warm[0, -1] == warm[1, -1]
    if not prime:
        assert np.array_equal(warm[0], warm[1])
    assert obs.shape == (steps*2, 29)
    assert np.array_equal(obs[:, 0], np.repeat(np.arange(1, steps+1), 2))
    assert np.array_equal(obs[:, 2], np.tile([0, 1], steps))
    assert np.array_equal(obs[::2, 1], obs[1::2, 1])
    assert np.all(np.diff(obs[:, 3:15].reshape(-1, 6), axis=0) >= 0)
    assert not obs[1::2, 15:].any()
    with np.load(path/"launch.npz") as buf:
        marks, ev = buf["sites"], buf["listener"]
    head = marks[(marks[:, 1] == 2) & (marks[:, 2] == 0)]
    descriptors = marks[(marks[:, 1] == 3) & (marks[:, 2] == 0)]
    first = descriptors[np.unique(descriptors[:, 0], return_index=True)[1]]
    assert np.array_equal(head[:, 3], obs[::2, 1])
    assert np.all((head[:, 4] <= obs[::2, 3]) & (obs[1::2, 9] <= first[:, 4]))
    launch, end = [ev[ev[:, 1] == k] for k in (4, 5)]
    assert np.array_equal(launch[:, [0, 2]], end[:, [0, 2]])
    records, overlaps = [], []
    for r in obs:
        step, count, site = r[:3]
        dt = r[9:15]-r[3:9]
        delta = r[22:]-r[15:22]
        if site == 0:
            assert (delta[:5] >= 0).all() and delta[-1] >= 2*count*width
        records.append([int(step), int(count), int(site), int(r[3]-head[step-1, 4]),
                        *dt.tolist(), *delta.tolist()])
        shared = np.minimum(end[:, 3], r[9])-np.maximum(launch[:, 3], r[3])
        for i in np.flatnonzero(shared > 0):
            cid = int(launch[i, 0])
            overlaps.append(dict(cid=cid, step=int(step), site=int(site), overlap_ns=int(shared[i]),
                                 begin_ns=int(r[3]-native[cid, 3]), launch_ns=int(launch[i, 3]-native[cid, 3]),
                                 duration_ns=int(end[i, 3]-launch[i, 3])))
    return dict(prime=prime, rows=rows, width=width, warm=(warm[1]-warm[0]).tolist(), counters=COUNTERS,
                columns=["step", "batch", "site", "start_ns", "ns", "cpu", "system", "invol", "vol", "faults",
                         *COUNTERS], records=records, overlaps=overlaps)


def summary(live, arrays, q):
    print("\nVocabulary output and flag clear, BF16. Intervals in µs unless specified.")
    all_runs = []
    for key, row in live.items():
        d = row.get("allocation")
        if not d:
            continue
        x = arrays(row)
        a = np.asarray(d["records"])
        assert d["counters"] == COUNTERS
        assert np.array_equal(a[:, 0], np.repeat(np.arange(1, row["checks"]["ledger_steps"]+1), 2))
        assert np.array_equal(a[:, 2], np.tile([0, 1], len(a)//2))
        assert np.all(a[::2, 3]+a[::2, 4] <= a[1::2, 3])
        print(key, "prime", d["prime"], "rows / width / bytes", d["rows"], d["width"], 2*d["rows"]*d["width"],
              "warmup deltas", dict(zip(d["counters"], d["warm"], strict=True)))
        if "serving_memory" in d:
            print("  serving allocator in bytes", d["serving_memory"])
        print("  all launches µs, full reply ms, arrival count at step 2 vocabulary gate",
              q(x["launch_time"], divisor=US), q(x["witness"]),
              ((x["t"] == 1) & (x["gate"] == 64805)).sum())
        all_runs.append((d["prime"], a[a[:, 2] == 0], x))
        for site, label in enumerate(["output", "clear"]):
            s = a[a[:, 2] == site]
            print(" ", label, len(s), "median/p99/max", q(s[:, 4], divisor=US),
                  "device allocations / retries", s[:, 10].sum(), s[:, 12].sum())
            for r in s[(s[:, 0] == 2) | (s[:, 4] >= MS) | (s[:, 10] > 0)]:
                print("   step / batch", *r[:2], "wall / CPU", r[4]/US, r[5]/US, "switches & faults", *r[7:10],
                      "deltas", dict(zip(COUNTERS, r[10:].tolist(), strict=True)))
        for z in d["overlaps"]:
            i = z["cid"]
            r, = a[(a[:, 0] == z["step"]) & (a[:, 2] == z["site"])]
            t, u, v = z["begin_ns"], z["launch_ns"], z["duration_ns"]
            assert min(t+r[4], u+v)-max(t, u) == z["overlap_ns"] > 0
            assert v <= x["launch_time"][i]
            if z["overlap_ns"] >= 100*US:
                print("  overlap", i, z["step"], z["site"], "µs", z["overlap_ns"]/US, "of", v/US,
                      "site start/end vs receipt", t/US, (t+r[4])/US, "launch start/end", u/US, (u+v)/US,
                      "site return minus launch end µs", (t+r[4]-u-v)/US)
    for prime in (False, True):
        pooled = [r for p, r, _ in all_runs if p == prime]
        if not pooled:
            continue
        out = np.concatenate(pooled)
        runs = [x for p, _, x in all_runs if p == prime]
        times = np.concatenate([x["witness"] for x in runs])
        launches = np.concatenate([x["launch_time"] for x in runs])
        print("  Prime", prime, "jobs", len(runs), "outputs", len(out), "device allocations", out[:, 10].sum(),
              "step 2 µs min/median/max", q(out[out[:, 0] == 2, 4], (0, 50, 100), US),
              "allocation quartiles µs", q(out[:, 4], (25, 50, 75), US),
              "replies", len(times), "launch µs", q(launches, divisor=US), "launches ≥1 ms", (launches >= MS).sum(),
              "full ms", q(times))
