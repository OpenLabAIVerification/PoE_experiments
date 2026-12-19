"""Relative clocks for gate 804. No worker/witness timestamp subtraction without an origin."""
import json
import random

import numpy as np


def measurement(path, native, x, records, resets, *, stream=False, setup=False, opened=False, hold=0):
    sched = {e["t"]: e["t_ns"] for e in records if e["type"] == "sched"}
    issued = {e["cid"]: e["t_ns"] for e in records if e["type"] == "nonce"}
    assert sorted(sched) == list(range(1, len(resets)+1))
    steps = np.arange(1, len(sched)+1)
    ids = np.flatnonzero(x["gate"] == 804)
    assert np.array_equal(native[:, 2], x["gate"])
    assert (native[ids, 1] == 1).all()
    # Both times here come from the witness, without a clock offset.
    result = dict(issues=[[int(i), issued[i]-sched[x["t"][i]+1]] for i in ids])
    if stream:
        origin = json.loads((path/"witness_clock.json").read_bytes())["origin"]
        marks = np.load(path/"progress.npz")["rows"]
        q = marks[(marks[:, 1] == 1) & (marks[:, 2] == 804) & (marks[:, 3] == 0)]
        assert np.array_equal(q[:, 0], steps)
        result["call_after_sched"] = (q[:, 10]-origin-[sched[t] for t in steps]).tolist()
    if not setup:
        return result

    # Host timestamps from the same CLOCK_MONOTONIC as the native listener.
    m = np.load(path/"entry.npy")
    assert m.shape == (len(steps), 13) and np.array_equal(m[:, 0], steps)
    assert np.array_equal(m[:, 1:3], resets)
    _, slots, incoming, begin, after, active, bridge, cpu0, call, cpu1, close, sent, busy = m.T
    assert (begin <= after).all() and (after <= call).all() and (call <= close).all()
    assert (close <= sent).all() and (sent[:-1] < begin[1:]).all()
    assert (cpu1 >= cpu0).all() and (cpu1[:-1] < cpu0[1:]).all()
    assert np.isin(bridge, [0, 1]).all() and np.isin(busy, [0, 1]).all()
    allowed = (slots <= 64) & (incoming == 0)
    assert np.array_equal(active > 0, allowed & opened)
    assert np.all((active == 0) | ((after <= active) & (active <= call)))
    assert not (bridge[active == 0].any() or busy[active == 0].any())
    start = np.maximum(after, active)
    assert ((call-start)[allowed] >= hold*1000).all()
    clock = np.load(path/"step_clock.npy")
    assert clock.shape == (len(steps), 3)
    assert np.all((clock[:, 0] <= begin) & (sent <= clock[:, 1]))
    assert np.all(clock[:-1, 2] <= start[1:])
    result.update(open=opened, hold_us=hold, eligible=allowed.astype(int).tolist(),
                  announce=(after-begin).tolist(), opening=(start-after).tolist(),
                  prep=(call-start).tolist(), thread=(cpu1-cpu0).tolist(),
                  through_next=(start[1:]-call[:-1]).tolist(),
                  through_next_thread=(cpu0[1:]-cpu1[:-1]).tolist(),
                  through_sync=(clock[:, 1]-call).tolist(),
                  closing=(close-call).tolist(), submission=(sent-close).tolist(),
                  bridge=bridge.tolist(), busy=busy.tolist())
    # Select every nonce received in the eligible interval, even if the
    # eventual gate was elsewhere. Include all first-QKV replies too.
    relevant = np.zeros(len(native), bool)
    for i in np.flatnonzero(allowed):
        mask = (start[i] <= native[:, 3]) & (native[:, 3] < call[i])
        assert (x["t"][mask] == i).all()
        relevant |= mask
    assert ((native[:, 2] != -2) | (native[:, 11] < 0)).all()
    stable = np.flatnonzero((native[:, 2] == 804) & (native[:, 11] == -1))
    j = x["t"][stable]
    assert (active[j] > 0).all() and (native[stable, 7] <= close[j]).all()
    assert (native[stable, 6] <= close[j]).all()
    result["during_prep"] = np.flatnonzero(relevant).tolist()
    result["calls"] = [[int(cid), int(call[x["t"][cid]]-native[cid, 3])]
                       for cid in np.union1d(ids, np.flatnonzero(relevant))]
    return result


def synthetic(data, digest):
    assert data["synthetic"] and data["roots_and_checkpoints"] and data["preparation"] == 1_000_000
    assert data["meta"]["responder_sha256"] == digest
    assert not data["meta"]["files_changed_during_run"] and data["meta"]["board"] == "board c"
    assert data["stats"]["replies"] == len(data["rows"]) and not data["stats"]["retries"]
    arms = ("ordinary", "armed", "inside", "race", "closed")
    rng = random.Random(data["seed"])
    order = [(b, arm) for b in range(data["rounds"]) for arm in rng.sample(arms, len(arms))]
    for i, (r, key) in enumerate(zip(data["rows"], order, strict=True)):
        assert (r["block"], r["arm"]) == key and r["cid"] == i
        assert r["bridge"] == (r["arm"] == "armed")
        assert not r["busy"] or (not r["parked"] and r["done_to_close"] >= 0)
        assert r["parked"] or r["arm"] in ("inside", "race")
        assert min(r["ready"], r["gpu"], r["close"]) > 0
    return data


def summary(checks, live, arrays, q):
    us = 1000
    controls = checks.get("entry_test")
    if controls:
        synthetic(controls, checks["variants"]["entry"])
        print("\nSynthetic entry test", controls["meta"]["job_id"], controls["rounds"], "blocks",
              controls["preparation"]/us, "µs deliberate interval", controls["stats"]["replies"], "responses")
        for arm in ("ordinary", "armed", "inside", "race", "closed"):
            a = [r for r in controls["rows"] if r["arm"] == arm]
            print(arm, "parked / busy", sum(r["parked"] for r in a), sum(r["busy"] for r in a),
                  "ready p50/p99/max µs", q([r["ready"] for r in a], divisor=us),
                  "close", q([r["close"] for r in a], divisor=us))
    rows = {k: v for k, v in live.items() if v.get("first_projection")}
    if not rows:
        return
    resets = np.asarray(next(iter(rows.values()))["checks"]["counts"])
    assert all(np.array_equal(r["checks"]["counts"], resets) for r in rows.values())
    allowed = (resets[:, 0] <= 64) & (resets[:, 1] == 0)
    print("\nFirst prefill QKV, gate 804. Eligible steps", allowed.sum(), "of", len(allowed),
          "slots reset", np.unique(resets[allowed, 0], return_counts=True))
    traced = {k: np.array(r["first_projection"]["call_after_sched"]) for k, r in rows.items()
              if "call_after_sched" in r["first_projection"]}
    if traced:
        for i in (31, 43):
            print("step", i+1, "resets, imports", resets[i], "time from announcement receipt to first QKV call, µs",
                  *(f"{k} {v[i]/us:.1f}" for k, v in traced.items()))
    for k, row in rows.items():
        x = arrays(row)
        e = row["first_projection"]
        assert [cid for cid, _ in e["issues"]] == np.flatnonzero(x["gate"] == 804).tolist()
        for cid, issue in e["issues"]:
            if x["ready"][cid] < 500_000 or "calls" in e:
                continue
            low = issue+x["pickup_min"][cid]+x["ready"][cid]
            print(k, cid, "step", 1+x["t"][cid], "µs from sched to issue, go low/high", issue/us, low/us,
                  (low+row["width_ns"])/us, "ready / start / park", x["ready"][cid]/us, x["start_seen"][cid]/us,
                  x["park_seen"][cid]/us)
        if "calls" not in e:
            continue
        assert np.array_equal(allowed, e["eligible"])
        if "through_next" in e:
            wall = np.asarray(e["through_next"])
            cpu = np.asarray(e["through_next_thread"])
            assert len(wall) == len(cpu) == len(allowed)-1
            print(k, "step 2 first projection to next preparation, wall / CPU / difference in µs",
                  wall[1]/us, cpu[1]/us, (wall[1]-cpu[1])/us,
                  "at least before commit sync", max(0, e["through_sync"][1]-cpu[1])/us)
        cids = np.asarray(e["during_prep"], dtype=int)
        lead = dict(e["calls"])
        print(k, "entry", e["open"], "hold µs", e["hold_us"], "eligible", allowed.sum(),
              "bridge", sum(e["bridge"]), "close busy", sum(e["busy"]),
              "replies received in prep", len(cids), "at stable gate",
              sum(int(gid == 804 and x["park_seen"][cid] == -1) for cid, gid in enumerate(x["gate"])))
        for key in ("announce", "opening", "prep", "thread", "closing", "submission"):
            print(" ", key, "eligible p50/p99/max µs", q(np.asarray(e[key])[allowed], divisor=us))
        for i in cids:
            assert 0 < lead[i] <= e["prep"][x["t"][i]]
            print(" ", k, i, "step", x["t"][i]+1, "gate", x["gate"][i], "stable", x["park_seen"][i] == -1,
                  "µs until QKV, ready, GPU, full", lead[i]/us, x["ready"][i]/us, x["gpu"][i]/us,
                  x["witness"][i]/us, "prep wall / CPU / close / busy",
                  *(e[field][x["t"][i]]/us for field in ("prep", "thread", "closing")), e["busy"][x["t"][i]])
    for hold in (0, 18000):
        tagged = [r for r in rows.values() if r["first_projection"].get("hold_us") == hold]
        if tagged:
            total = sum(len(r["ns"]["cid"]) for r in tagged)
            arrivals = sum(len(r["first_projection"]["during_prep"]) for r in tagged)
            print("  hold µs", hold, "rounds", len(tagged), "arrivals in prep", arrivals,
                  "of", total, "replies", f"{100*arrivals/total:.3f}%", "eligible windows",
                  sum(sum(r["first_projection"]["eligible"]) for r in tagged))
        for opened in (False, True):
            group = [r for r in rows.values() if r["first_projection"].get("hold_us") == hold and
                     r["first_projection"]["open"] == opened]
            if not group:
                continue
            replies = []
            for r in group:
                e = r["first_projection"]
                data = arrays(r)
                calls = dict(e["calls"])
                replies.extend((data, i, calls[i]) for i in e["during_prep"])
            print("Entry", opened, "hold µs", hold, len(group), "rounds", len(replies), "arrivals in prep")
            print("  across all eligible steps p25/p50/p75 µs")
            for field in ("opening", "prep", "thread", "closing"):
                samples = [np.asarray(r["first_projection"][field])[np.asarray(r["first_projection"]["eligible"], bool)]
                           for r in group]
                print("   ", field, q(np.concatenate(samples), (25, 50, 75), divisor=us))
            if replies:
                print("  p50/p99/max µs for lead", q([lead for _, _, lead in replies], divisor=us),
                      "ready, GPU, full", *(q([x[k][i] for x, i, _ in replies], divisor=us)
                                            for k in ("ready", "gpu", "witness")))
                outside = [x["ready"][i]+x["host"][i] for x, i, _ in replies]
                print("  listener receive to observed done less GPU, p50/p99/max µs", q(outside, divisor=us))
                print("  stable, ready before QKV, done before QKV",
                      sum(int(x["park_seen"][i] == -1) for x, i, _ in replies),
                      sum(int(x["ready"][i] < lead) for x, i, lead in replies),
                      sum(int(x["ready"][i]+x["gpu"][i]+x["host"][i] < lead) for x, i, lead in replies))
                print("  total time before first QKV call within readiness / total readiness, µs",
                      sum(min(x["ready"][i], lead) for x, i, lead in replies)/us,
                      sum(x["ready"][i] for x, i, _ in replies)/us)
