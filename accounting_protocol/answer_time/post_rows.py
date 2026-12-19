"""Host work between a synchronized commit and the end of the model hook."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


US = 1_000
MS = 1_000_000
SECOND = 1_000*MS
FIRST_RUNNER = "25432329208db0d584286592bc55397c336e02cc"
SITES = ["commit frame", "published", "reset timing", "mem_get_info", "memory_reserved",
         "memory_allocated", "step write"]


def after_sync(clock, native, steps):
    """Same monotonic clock for worker and native listener. Keep relative times only."""
    assert clock.shape == (steps, 3) and np.all(np.diff(clock.ravel()) >= 0)
    durations = clock[:, 2]-clock[:, 1]
    result = dict(ns=durations.tolist(), long=[])
    for j in np.flatnonzero(durations >= SECOND):
        a, b = clock[j, 1:]
        ids = np.flatnonzero((native[:, 3] >= a) & (native[:, 3] < b))
        result["long"].append(dict(step=int(j+1), ids=ids.tolist(),
                                   done=int((native[ids, 7] <= b).sum()),
                                   start_ns=(native[ids, 3]-a).tolist()))
    return result


def site_rows(clock, samples):
    """Time the calls after sync. Four and five are only made at a new memory low."""
    assert samples.shape[1] == 9
    assert np.array_equal(np.unique(samples[:, 0]), np.arange(1, len(clock)+1))
    first, last = samples[::2], samples[1::2]
    assert np.array_equal(first[:, :2], last[:, :2])
    assert not first[:, 2].any() and np.all(last[:, 2] == 1)
    assert np.all(np.diff(samples[:, 3:], axis=0) >= 0)
    out = []
    for j, (_, a, b) in enumerate(clock):
        sel = first[:, 0] == j+1
        beg, end = first[sel], last[sel]
        assert a <= beg[0, 3] <= end[-1, 3] <= b
        assert beg[:, 1].tolist() in [[0, 1, 2, 3, 6], list(range(len(SITES)))]
        out += [[j+1, int(m[1]), int(m[3]-a), *(n[3:]-m[3:]).tolist()]
                for m, n in zip(beg, end, strict=True)]
    return dict(sites=SITES, columns=["step", "site", "start_ns", "ns", "cpu", "system", "invol", "vol", "faults"],
                intervals=out)


def measure(path, native, steps, observer, files):
    if "step_clock.npy" not in files:
        files.append("step_clock.npy")
    clock = np.load(path/"step_clock.npy")
    result = after_sync(clock, native, steps)
    if observer:
        files.append("post.npy")
        result["calls"] = site_rows(clock, np.load(path/"post.npy"))
        results = []
        for t, j, start, ns, *_ in result["calls"]["intervals"]:
            if SITES[j] != "mem_get_info" or ns < 10*MS:
                continue
            a = clock[t-1, 1]+start
            ids = np.flatnonzero((native[:, 3] >= a) & (native[:, 3] < a+ns))
            results.append(dict(step=t, ids=ids.tolist(), offsets=(native[ids, 3]-a).tolist()))
        result["calls"]["query_arrivals"] = results
    return result


def paired(root, live):
    """Place independent verifiers' teardown windows on each instrumented run's clock."""
    times = list(root.glob("close-*.json")) + list(root.glob("companions/*/close-*.json"))
    for f in sorted(times):
        m = json.loads(f.read_bytes())
        key = m["tag"]
        assert f.name == f"close-{key}.json"
        replay = live[key]["replay"] if f.parent == root else live[f.parent.name]["additional_replay"]
        assert m["job_id"] == replay["meta"]["job_id"]
        digest = hashlib.sha256((f.parent/"replay"/(key+".json")).read_bytes()).hexdigest()
        assert m["replay_sha256"] == digest
        assert m["start"] < m["created"] < m["exited"]
        assert set(m["sha256"]) == {"study.sh", "paired.py"}
        for name, value in m["sha256"].items():
            src = Path(__file__).with_name(name)
            if hashlib.sha256(src.read_bytes()).hexdigest() != value:
                # The earlier study launcher predates the output allocator control.
                assert name == "study.sh"
                old = subprocess.check_output(["git", "show", FIRST_RUNNER+":accounting_protocol/answer_time/"+name],
                                              cwd=src.parent)
                assert hashlib.sha256(old).hexdigest() == value
        replay["closing"] = dict(observation_ns=m["exited"]-m["created"], sources=m["sha256"],
                                 command="python -u answer_time/paired.py <GPU> <NODE> <BANK> <PRIVATE> "+key,
                                 sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for tag, row in live.items():
            post = row["post"]
            if "calls" not in post:
                continue
            clock = np.load(root/tag/"step_clock.npy")
            if clock[-1, 2] < m["start"] or clock[0, 0] > m["exited"]:
                continue
            post.setdefault("concurrent", []).append(dict(verifier=key, job_id=m["job_id"],
                start_ns=int(m["start"]-clock[0, 0]),
                created_ns=int(m["created"]-clock[0, 0]), exited_ns=int(m["exited"]-clock[0, 0]),
                total_ns=int(clock[-1, 2]-clock[0, 0]), step_two_ns=int(clock[1, 1]-clock[0, 0])))
            for j, (_, a, b) in enumerate(clock):
                if a < m["exited"] and b > m["created"]:
                    post.setdefault("overlap", []).append(dict(verifier=key, step=j+1,
                        created_ns=int(m["created"]-a), exited_ns=int(m["exited"]-a)))


def relative_start(path, target, job):
    """Bounds from locally generated job IDs (whole seconds, host set to UTC).

    The synchronized and listener markers all fit between the two outer wall
    clock reads. Allow all clock slack at either end. Assumes no wall clock
    step during this job. The job ID predates exec of the Python verifier.
    """
    meta = json.loads((path/"summary.json").read_bytes())
    clock = np.load(path/"step_clock.npy")
    assert clock[0, 0] <= target <= clock[-1, 2]
    stamp = datetime.strptime(job.rsplit("-", 1)[0], "local-%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    second = int(stamp.timestamp())*SECOND
    lo = meta["start_utc_ns"]+int(target-clock[0, 0])-second-SECOND
    hi = meta["end_utc_ns"]+int(target-clock[-1, 2])-second
    assert hi-lo >= SECOND
    return dict(job_id=job, low_ns=lo, high_ns=hi)


def startup(root, live, excluded):
    # The first dv2 verifier was interrupted. Its replacement began later.
    if "verify-dv2" in excluded and "pe1" in live and "dv1" in live:
        jobs = [live["dv1"]["replay"]["meta"]["job_id"], excluded["verify-dv2"]["job_id"]]
        path = root/"pe1"
        n = np.load(path/"reply_stages.npy")
        i = int(np.argmax(n[:, 6]-n[:, 3]))
        live["pe1"]["post"]["other_starts"] = dict(event=f"receipt {i}",
            jobs=[relative_start(path, n[i, 3], job) for job in jobs])
    for tag, row in live.items():
        p = row["post"]
        jobs = [v["job_id"] for v in p.get("concurrent", [])
                if -5*SECOND < v["start_ns"] < v["step_two_ns"]]
        if not jobs:
            continue
        path = root/tag
        with np.load(path/"launch.npz") as buf:
            sites = buf["sites"]
        head, = sites[(sites[:, 0] == 2) & (sites[:, 1] == 2) & (sites[:, 2] == 0), 4]
        p["other_starts"] = dict(event="step 2 vocabulary call",
            jobs=[relative_start(path, head, job) for job in jobs])


def validate(post, x, steps):
    assert len(post["ns"]) == steps
    durations = np.asarray(post["ns"])
    assert np.all(durations >= 0)
    assert [w["step"] for w in post["long"]] == (np.flatnonzero(durations >= SECOND)+1).tolist()
    for window in post["long"]:
        t = window["step"]
        ids = np.asarray(window["ids"], dtype=int)
        starts = np.asarray(window["start_ns"], dtype=np.int64)
        assert np.all(np.diff(ids) > 0) and np.all(np.diff(starts) > 0)
        assert len(starts) == len(ids) and np.all((0 <= starts) & (starts < durations[t-1]))
        answer = x["ready"][ids]+x["host"][ids]+x["gpu"][ids]
        assert window["done"] == int((starts+answer <= durations[t-1]).sum())
    if "calls" in post:
        a = np.asarray(post["calls"]["intervals"])
        assert post["calls"]["sites"] == SITES
        for t, ns in enumerate(durations, 1):
            s = a[a[:, 0] == t]
            assert s[:, 1].tolist() in [[0, 1, 2, 3, 6], list(range(len(SITES)))]
            assert (s[:, 2:] >= 0).all() and (s[:-1, 2]+s[:-1, 3] <= s[1:, 2]).all()
            assert s[-1, 2]+s[-1, 3] <= ns
        queries = a[(a[:, 1] == SITES.index("mem_get_info")) & (a[:, 3] >= 10*MS)]
        for r, window in zip(queries, post["calls"]["query_arrivals"], strict=True):
            ids = np.asarray(window["ids"], dtype=int)
            offsets = np.asarray(window["offsets"])
            assert window["step"] == r[0] and len(ids) == len(offsets)
            assert ((offsets >= 0) & (offsets < r[3])).all() and (np.diff(ids) > 0).all()
            assert np.all((x["gate"][ids] == -2) & (x["t"][ids] == r[0]))
            if r[3] >= SECOND:
                w, = [v for v in post["long"] if v["step"] == r[0]]
                starts = np.asarray(w["start_ns"])-r[2]
                use = (0 <= starts) & (starts < r[3])
                assert np.array_equal(starts[use], offsets)
                assert np.array_equal(np.asarray(w["ids"])[use], ids)


def summary(rows, arrays, q):
    print("\nAfter sync until hook returns. Steps lasting at least one second in this interval.")
    long, other, full, before = [], [], [], []
    total_done = 0
    inside_query = []
    committed = 0
    excluded = {}
    for tag, row in rows.items():
        p = row["post"]
        x = arrays(row)
        validate(p, x, row["checks"]["ledger_steps"])
        if "other_starts" in p:
            marks = p["other_starts"]
            for record in marks["jobs"]:
                print(tag, marks["event"], "seconds since verifier job ID", record["job_id"],
                      record["low_ns"]/SECOND, record["high_ns"]/SECOND)
        before.extend(p["ns"])
        slow = np.zeros(len(x["cid"]), dtype=bool)
        for w in p["long"]:
            ids = np.asarray(w["ids"], dtype=int)
            assert not slow[ids].any()
            slow[ids] = True
            ns = p["ns"][w["step"]-1]
            long.append(ns)
            total_done += w["done"]
            committed += int(((x["gate"][ids] == -2) & (x["t"][ids] == w["step"])).sum())
            print(tag, "step", w["step"], "ms", round(ns/MS, 3), "arrivals", len(ids), "done within", w["done"],
                  "on committed image", ((x["gate"][ids] == -2) & (x["t"][ids] == w["step"])).sum(),
                  "full p50/p99/max ms", q(x["witness"][ids]) if len(ids) else "-")
        if slow.any():
            other.extend(x["witness"][~slow])
            full.extend(x["witness"][slow])
        excluded[tag] = slow
        if "calls" not in p:
            continue
        a = np.asarray(p["calls"]["intervals"])
        print(tag, "model thread calls, µs p50/p99/max. Number of steps during an observed close",
              len(p.get("overlap", [])))
        for r in p.get("concurrent", []):
            print("  overlapping verification of", r["verifier"],
                  "seconds from first step to wrapper start / result observed / wrapper exit",
                  q([r["start_ns"], r["created_ns"], r["exited_ns"]], (0, 50, 100), SECOND),
                  "through sync on step 2 / through end of last step", r["step_two_ns"]/SECOND, r["total_ns"]/SECOND)
        for j, name in enumerate(SITES):
            s = a[a[:, 1] == j]
            if len(s):
                print(" ", name, len(s), q(s[:, 3], divisor=US))
                if name == "mem_get_info":
                    print("   p25 / p50 / p75 µs", q(s[:, 3], (25, 50, 75), US),
                          "sum ms", s[:, 3].sum()/MS, "max ms", s[:, 3].max()/MS,
                          "CPU during maximum ms", s[np.argmax(s[:, 3]), 4]/MS)
        for r in a[a[:, 3] >= 10*MS]:
            t, j, start, ns, cpu, system, invol, vol, faults = r
            print("  slow", t, SITES[j], "wall ms", ns/MS, "CPU/system ms", cpu/MS, system/MS,
                  "involuntary/voluntary switches", invol, vol, "minor faults", faults)
            for window in p["calls"]["query_arrivals"]:
                if window["step"] != t or SITES[j] != "mem_get_info":
                    continue
                offsets = np.asarray(window["offsets"])
                assert ((offsets >= 0) & (offsets < ns)).all()
                ids = np.asarray(window["ids"], dtype=int)
                if SITES[j] == "mem_get_info" and ns >= SECOND:
                    inside_query.extend(x["witness"][ids])
                completed = offsets+x["ready"][ids]+x["gpu"][ids]+x["host"][ids]
                print("   received within call", len(ids), "done within", (completed <= ns).sum(),
                      "reply ms", q(x["witness"][ids]) if len(ids) else "-",
                      "launch µs", q(x["launch_time"][ids], divisor=US) if len(ids) else "-")
            for w in p.get("overlap", []):
                if w["step"] == t:
                    overlap = max(0, min(w["exited_ns"], start+ns)-max(w["created_ns"], start))
                    print("   verifier", w["verifier"], "overlap ms", overlap/MS, "of", ns/MS,
                          "before call / after return ms", (start-w["created_ns"])/MS,
                          (w["exited_ns"]-start-ns)/MS)
    print("All", len(before), "steps, ms", q(before), "at least one second", len(long))
    if inside_query:
        print("  During queries of at least one second", len(inside_query), "replies ms", q(inside_query))
    if full:
        print("Long intervals", len(long), "seconds", q(long, divisor=SECOND), "total s", sum(long)/SECOND,
              "replies", len(full), "on committed image", committed, "listener done before return", total_done,
              "reply ms", q(full),
              "remaining replies from the same runs", len(other), q(other))
    for label, prefixes in (("4 Hz unprobed", ("pu", "pv", "pz", "du", "dv")),
                            ("natural preparation", ("pe1", "pe4", "ph1", "ph4")),
                            ("ordinary decode probes", ("dm",)), ("balanced decode probes", ("db",)),
                            ("launch probes", ("pw",)), ("post probes", ("pq",))):
        names = [name for name in rows if name.startswith(prefixes)]
        if not names:
            continue
        mask = np.concatenate([excluded[k] for k in names])
        x = {key: np.concatenate([rows[k]["ns"][key] for k in names]) for key in ("witness", "gpu")}
        ns = [v for k in names for v in rows[k]["post"]["ns"]]
        print(label, len(names), "jobs", len(ns), "steps, ms after sync", q(ns),
              "replies", len(mask), "arriving during long intervals", mask.sum(), "remaining", (~mask).sum(),
              "remaining reply and GPU ms", q(x["witness"][~mask]), q(x["gpu"][~mask]))
