"""CPU checks for the synthetic relay tests and marked full prefill dispatches."""
from collections import defaultdict
import hashlib
import json
import random

import numpy as np


# All device times in this file are elapsed nanoseconds. CTA indices are
# logical indices within a grid. No physical identifiers are in the rows.
CHECKS = {"sc1": ("last", False), "sc2": ("last", True),
          "sc3": ("first", False), "sc4": ("first", True)}
TIMING = {"front1": ("first", False), "back1": ("last", False),
          "back2": ("last", False), "front2": ("first", False),
          "backt": ("last", True), "frontt": ("first", True)}
FIELDS = ("step", "gid", "passes", "first_pair_ns", "last_pair_ns", "relay_ns", "publish_ns",
          "late", "stopped", "completed_before_relay", "call_ns", "park_count", "first_cid", "first_wait_ns")
THRESHOLD = 30_000


def fingerprint(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def validate(row, small):
    trace = row["trace"]
    shape = row["shape"]
    assert row["synthetic"] and row["exact"] and row["m"] == (4096 if small else 8192)
    assert shape == {"804": [5120, 10240], "26802": [5120, 51200]}
    assert row["static"] == dict(pages=32, lanes=256, steps=24, fragmented=True)
    stats = row["stats"]
    assert row["relay"] in ("first", "last")
    assert not row["meta"]["files_changed_during_run"] and row["meta"]["gpu"] == "NVIDIA H100 NVL"
    assert row["meta"]["power_cap_w"] == 400
    assert row["meta"]["board"] == ("check" if small else "board c")
    blocks = range(-1, row["rounds"])
    arms = ["none", "flag"] if small else ["none", "flag", "before", "after"]
    expected = []
    rng = random.Random(row["seed"])
    for b in blocks:
        plan = [(b, g, a) for g in (804, 26802) for a in arms]
        rng.shuffle(plan)
        expected.extend(plan)
    assert expected == [(r["block"], r["gid"], r["arm"]) for r in row["rows"]]
    assert [r["cid"] for r in row["rows"] if "cid" in r] == list(range(stats["replies"]))
    assert stats["replies"] == (0 if small else 4*len(blocks))
    for r in row["rows"]:
        assert r["passes"] in (1, 2) and r["elapsed"] > 0 and r["submit"] > 0
        if r["arm"] == "none":
            assert r["passes"] == 1 and "wait" not in r
        else:
            assert r["wait"] > 0
        if r["arm"] in ("flag", "before"):
            assert r["lead"] >= 20_000 and r["arm_width"] > 0
        if r["arm"] in ("before", "after"):
            assert r["gate"] == r["gid"] or (r["arm"] == "after" and r["gate"] == 999)
            assert r["ready"] >= r["wait"] and r["gpu"] > 0 and r["started"] >= 0
        assert ("trace" in r) == trace
        if trace:
            t = r["trace"]
            ix = 0 if row["relay"] == "first" else 131
            assert t["relay"] == ix
            a, d, z = [np.asarray(t[k]) for k in ("init", "finish", "stop")]
            assert a.shape == d.shape == z.shape == (132,)
            assert a.min() == 0 and (d >= a).all() and d.max() <= r["elapsed"]+10_000
            assert np.array_equal(z[::2], z[1::2])
            assert (z > 0).any() == (r["passes"] == 2)
            if t["publish"] is not None:
                assert a[ix] <= t["publish"] <= r["elapsed"]+10_000
    if small or trace:
        assert not row["costs"]
    else:
        assert set(row["costs"]) == set(shape)
        for blocks in row["costs"].values():
            assert len(blocks) == 31
            for i, b in enumerate(blocks):
                assert b["order"] == ("BAAB" if i % 2 else "ABBA")
                assert len(b["ns"]) == len(b["submit_ns"]) == 4
                assert min(b["ns"]) > 0 and min(b["submit_ns"]) > 0


def micros(root, responder_sha256, sources_match):
    results, builds = {}, {}
    for key, variant in {**CHECKS, **TIMING}.items():
        f = root/"admission"/(key+".json")
        row = json.loads(f.read_bytes())
        validate(row, key in CHECKS)
        assert row["rounds"] == (1 if key in CHECKS else 101)
        assert row["seed"] == (944 if key in ("front2", "back2") else 943)
        assert (row["relay"], row["trace"]) == variant
        meta = row["meta"]
        assert meta["responder_sha256"] == responder_sha256
        sources_match(meta)
        log = root/"logs"/(key+".log")
        text = log.read_text()
        assert text.splitlines()[0] == "job " + meta["job_id"]
        row["log_sha256"] = fingerprint(log)
        build = meta["generated_sha256"]
        if key in CHECKS:
            assert "ERROR SUMMARY: 0 errors" in text
            row["memcheck_errors"] = 0
            builds[variant] = build
        else:
            assert build == builds[variant]
        results[key] = row
    assert len({b["pp_first"] for b in builds.values()}) == 4
    for other in ("co_first", "co_more", "pp_more", "graph"):
        assert len({b[other] for b in builds.values()}) == 1
    return results


def dispatches(path, pos, observations, call_counts):
    """Match first passes to marked submissions by step and gate.

    Multiple challenges can have the same key. The fused operation after
    the projection can park at the same gate. Preserve multiplicity and
    first-pass evidence instead of inferring a stop from a gate number.
    """
    import relay
    with np.load(path / "progress.npz") as f:
        marks = f["rows"]
    left, right = marks[::2], marks[1::2]
    selected = (left[:, 1] == 1) & np.isin(left[:, 2] % 1000, [802, 804]) & (left[:, 0] < 60)
    with np.load(path / "admission.npz") as f:
        keys, rows = f["keys"], f["data"]
    assert rows.shape == (59*128, 1536) and np.array_equal(keys, left[selected][:, [0, 2]])
    assert len(keys) == len(set(map(tuple, keys))) == call_counts
    assert np.all(rows[:, 253] == 255) and np.all(rows[:, 255] == 0)
    offs = defaultdict(list)
    for cid, step, gid, wait, *_ in observations:
        offs[step, gid].append((cid, wait))
    examples, out = {}, []
    for key, raw, elapsed in zip(keys.tolist(), rows, (right[selected, 11]-left[selected, 11]).tolist(), strict=True):
        t = relay.observe(raw, pos, elapsed)
        a, d, stop = [np.asarray(t[k]) for k in ("init", "finish", "stop")]
        relay_ns, passes = int(a[t["relay"]]), int(raw[254])
        count = int((stop > 0).sum())
        assert (count > 0) == (passes > 1)
        available = offs[tuple(key)]
        cid, wait = available[0] if available else (-1, -1)
        delay = int((a > THRESHOLD).sum())
        if delay or wait >= 250_000:
            examples["/".join(map(str, key))] = t
        out.append([*key, passes, int(a[:2].max()), int(a[-2:].max()), relay_ns,
                    -1 if t["publish"] is None else t["publish"], delay, count, int((d < relay_ns).sum()),
                    elapsed, len(available), cid, wait])
    return dict(columns=list(FIELDS), rows=out, examples=examples, threshold_ns=THRESHOLD, relay=pos)
