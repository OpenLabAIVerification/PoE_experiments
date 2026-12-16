"""Audit denominators, byte-time eligibility, placement phases and paired estimates."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hbm32.intervals import at_least, phase_windows
from hbm32.kv_study import BYTES, PAIRS, STEPS, phases
from hbm32.randomization import assignment_family, compare_assignments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from age import NS, ROW, demand_stats, durations
from analyze_kv import contributions, estimate, remaining_ns
from outputs import scores


def test_seven_tenths_threshold():
    cap = 99_951_706_112 - 65_524_246_528
    assert 91_931 * 262144 * 10 < 7 * cap <= 91_932 * 262144 * 10


def test_duration_threshold_and_ramp():
    rows = [(2, 0, 0, 0), (3, 7, 1, 2), (1, 5, 1, 0), (2, 6, 1, 1), (2, 8, 2, 0)]
    d = demand_stats([(t * NS, n, k, r) for t, n, k, r in rows], 10 * ROW, 11 * ROW, 3 * NS)
    assert d["first_70_s"] == 2 and d["seconds_above_or_equal_70"] == 5
    assert d["later_dips"] == 1 and d["longest_later_dip_s"] == d["below_after_first_s"] == 3
    assert d["mean_active_rows"] == 5.4 and d["mean_concurrent"] == 1
    assert d["fraction"] == pytest.approx(0.54)
    assert d["after_warmup"]["fraction"] == pytest.approx(47 / 70)
    assert d["after_warmup"]["time_above_or_equal_70"] == pytest.approx(4 / 7)
    assert d["excluding_next_releases"]["fraction"] == pytest.approx(0.46)
    assert d["nvml"]["time_above_or_equal_70"] == 0.2
    assert d["nvml"]["fraction"] == pytest.approx(54 / 110)
    never = demand_stats([(1, 1, 1, 1)], 2 * ROW, 2 * ROW, 0)
    assert never["first_70_s"] is None and never["later_dips"] == 0
    with pytest.raises(ValueError):
        demand_stats([(1, 1, 1, 2)], 2 * ROW, 2 * ROW, 0)


def test_last_writer_age_tenures():
    # An initial pad has no eligible interval. A step-k write lasts until the
    # cut at k+32, including the first 32 intervals even if their lengths differ.
    t = np.arange(100, dtype=np.int64) ** 2
    rows = np.array([0, 2, 50, 68])
    a = durations(rows, 99, t)
    assert a["all"] == sum(t[99] - t[i] for i in rows[1:])
    assert a[32] == sum(t[min(99, i + 32)] - t[i] for i in rows[1:])
    assert a[128] == a["all"]


def test_pair_plan():
    s = phases()
    assert len(s) == 2 * PAIRS + 1
    assert s[0][0] == STEPS and s[-1] == ((2 * PAIRS + 1) * STEPS, "local")
    assert sum(t == "host" for _, t in s[:-1:2]) == PAIRS // 2
    for i in range(PAIRS):
        assert {k for _, k in s[2 * i : 2 * i + 2]} == {"local", "host"}
    weight = contributions()
    assert weight.size == 127488
    assert int(weight.sum()) == BYTES and np.all(weight % 4096 == 0)
    assert int(weight[:512].sum()) == 512 * int(weight[0])


def test_pair_metrics():
    pairs = []
    for i in range(PAIRS):
        p = {"first": phases()[2 * i][1]}
        for k, r in enumerate(("local", "host")):
            dt = 10**9 * (1 + k)
            placement = 10**8 * (1 + k)
            p[r] = dict(
                counts=dict(
                    duration=dt,
                    outputs=20,
                    live=2000 * dt,
                    active=20 * dt,
                    never=2 * dt,
                    steps=STEPS,
                    updates=50000,
                ),
                observed=dict(elapsed_ns=placement, relocated=True),
                times={"wait": [1, 2 + 2 * k]},
            )
        pairs.append(p)
    out = estimate(pairs, 4000, {"wait": dict(deadline_ns=2)})
    assert out["generated_s_loss_pct_block95"] == pytest.approx([50, 50])
    assert out["generated_s_excluding_placement_loss_pct_block95"] == pytest.approx([50, 50])
    assert out["arms"]["host"]["local_active_fraction"] == pytest.approx(0.495)
    assert out["timing"]["wait"]["paired_delta_block95"] == pytest.approx([0.5, 0.5])
    assert out["timing"]["wait"]["host"]["late"] == PAIRS
    with pytest.raises(ValueError):
        estimate(pairs[1:], 4000, {})


def test_balanced_assignments_with_ties():
    pairs = [
        {
            "first": "host" if j % 2 else "local",
            "host": {"times": {"x/witness": [3, 3], "y/witness": [7]}},
            "local": {"times": {"x/witness": [1], "y/witness": [7]}},
        }
        for j in range(6)
    ]
    limits = {k + "/witness": dict(deadline_ns=1) for k in ("x", "y")}
    out = assignment_family(pairs, limits, ["x", "y"])
    a, b = [out[k + "/witness"] for k in ("x", "y")]
    assert a["assignments"] == a["eligible"] == 20
    assert a["delta"] == a["auc"] == 1
    assert a["p_late"] == a["p_rank"] == 0.1
    assert a["p_late_holm"] == a["p_rank_holm"] == 0.4
    assert b["auc"] == 0.5 and b["delta"] == 0
    assert b["p_late"] == b["p_rank"] == b["p_rank_holm"] == 1
    with pytest.raises(ValueError):
        compare_assignments(pairs[1:], "x/witness", 1)


def test_interval_pauses_and_replies():
    rec = SimpleNamespace(
        cuts=[{"received_ns": i * 100} for i in range(10)],
        receipts={
            1: [{"done_ns": 101}, {"done_ns": 105}],
            2: [{"done_ns": 211}],
            4: [{"done_ns": 425}],
        },
    )
    assert remaining_ns(rec, 1, 3) == 284
    assert remaining_ns(rec, 4, 1) == 75
    rec.receipts[2][0]["done_ns"] = 301
    with pytest.raises(ValueError):
        remaining_ns(rec, 1, 3)


def test_client_counts_no_prefill_or_finished_request():
    req = [SimpleNamespace(rid=1, limit=3, prompt=[6, 2, 4, 1])]
    steps = [[], [(1, 19)], [], [], [(1, 20)], [], [], [(1, 23)]]
    clocks = [i * NS for i in range(9)]
    data = scores(req, clocks, steps, 5 * ROW, 8 * NS, 2)
    assert data["after_first_until_last"] == pytest.approx((4 * 3 + 5 * 3) / 40)
    assert data["prompt_only"] == pytest.approx((4 * 6) / 40)
    assert data["generated_input_only"] == pytest.approx(3 / 40)
    assert data["rounded_inward"] == pytest.approx(4 * 4 / 40)
    partial = scores(req, clocks, steps, 5 * ROW, 6 * NS, 2)
    assert partial["after_first_until_last"] == pytest.approx((4 * 3 + 5) / 30)
    assert partial["rounded_inward"] == 0
    with pytest.raises(ValueError):
        scores(req, clocks, steps[:-1], 5 * ROW, 6 * NS, 2)


def test_window_fractions_include_both_edges():
    # Starts with a complete reply are [2,6] and [4,7], out of [0,10].
    q = [(6, 7), (7, 9), (-1, 1), (14, 16)]
    assert at_least((0, 15), q, 5) == 0.5
    assert at_least((0, 15), q, 5, 2) == 0.2
    assert at_least((0, 15), q, 5, 3) == 0
    assert at_least((0, 15), [], 5) == 0
    with pytest.raises(ValueError):
        at_least((0, 15), q, 15)
    with pytest.raises(ValueError):
        at_least((0, 15), [(7, 6)], 5)
    # A probe may become due during a switch. Only stable observation time counts.
    rec = SimpleNamespace(
        cuts=[{"received_ns": t} for t in (0, 10, 17, 18, 25)],
        receipts={
            1: [dict(law="random", label="bulk", scheduled_ns=3, issued_ns=10, done_ns=13)],
            2: [dict(law="random", label="bulk", scheduled_ns=16, issued_ns=17, done_ns=18)],
        },
    )
    d = phase_windows(rec, 0, 4, {"bulk/witness": {"deadline_ns": 1}}, 5)
    assert d == dict(completed=0.3, bulk=0.3, late=0, late_twice=0)


def test_expected_page_geometry():
    # The repeated 249-page layer geometry does not spread the treatment
    # uniformly over physical token positions. Check the actual weights.
    n = contributions() // 4096
    levels, freq = np.unique(n, return_counts=True)
    assert dict(zip(levels, freq, strict=True)) == {0: 124416, 1: 1024, 59: 512, 63: 1536}
    assert int(n[n >= 59].sum()) * 4096 == 496 << 20


def test_scope_sampling_and_scheduled_sizes():
    from collections import Counter

    from analyze_scope import design
    from hbm32.selection import original
    from hbm32.targeting import LABELS, LEVELS, SCOPES

    rec = SimpleNamespace(
        cuts=[
            {"received_ns": 101, "end": str(i % 128 == 0) if not i % 128 else ""}
            for i in range(391)
        ],
        receipts={
            128: [dict(law="random", i=128, scheduled_ns=180 * NS + 100)],
            256: [
                dict(law="fixed", i=256, scheduled_ns=180 * NS + 101),
                dict(law="random", i=256, scheduled_ns=180 * NS + 102),
            ],
            384: [dict(law="random", i=384, scheduled_ns=185 * NS + 101)],
        },
    )
    assert original(rec)["i"] == 256
    del rec.receipts[256]
    assert original(rec)["i"] == 384
    plan = list(design())
    assert sum(r["type"] == "trial" for r in plan) == 10950
    c = Counter(
        (r["scope"], r["label"], r["mib"], r["block"]) for r in plan if r.get("phase") == "heldout"
    )
    assert len(c) == len(SCOPES) * len(LABELS) * (len(LEVELS) + 1) * 20
    assert set(c.values()) == {10}


def test_exact_assignment_statistic_at_full_scale():
    rng = np.random.default_rng(21638)
    pairs = []
    for i in range(20):
        row = {"first": "local" if i % 2 else "host"}
        for k in ("local", "host"):
            row[k] = {"times": {"x": rng.integers(1, 9, size=i + 1).tolist()}}
        pairs.append(row)
    result = compare_assignments(pairs, "x", 7)
    a, b = [np.concatenate([p[k]["times"]["x"] for p in pairs]) for k in ("host", "local")]
    assert result["assignments"] == result["eligible"] == 184756
    assert result["delta"] == pytest.approx((a > 7).mean() - (b > 7).mean())
    assert result["auc"] == pytest.approx((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())
    assert 0 < result["p_late"] <= 1 and 0 < result["p_rank"] <= 1


def test_rank_events_against_all_subintervals():
    """Compare exact event sweep with exhaustive half-tick starts on tiny traces."""
    from collections import Counter
    from fractions import Fraction
    from random import Random

    from hbm32.rank_windows import Reference, distribution, flagged, percentile99, separation

    training = {"x": [2, 4, 4], "y": [1, 2, 2, 3, 5]}
    ref = Reference(training)
    assert ref.weight("x", 4) == ref.scale // 6
    rng = Random(839150)
    observed = []
    for _ in range(25):
        trips = []
        for _ in range(16):
            schedule = rng.randrange(-8, 39)
            issue = schedule + rng.randrange(3)
            trips.append((schedule, issue, issue + rng.randrange(8), rng.choice(("x", "y"))))
        width = rng.randrange(1, 16)
        actual = distribution((2, 35), width, ref, trips)
        want = Counter()
        for start in range(2, 35 - width):
            contributions = []
            for t, i, done, key in trips:
                if start + 0.5 <= t and done <= start + 0.5 + width:
                    sample = training[key]
                    contributions.append(
                        Fraction(
                            sum(int(done - i > z) - int(done - i < z) for z in sample),
                            2 * len(sample),
                        )
                    )
            tot = sum(contributions, Fraction(0))
            want[tot * abs(tot) / max(1, len(contributions))] += 1
        assert want == actual
        assert flagged(actual, percentile99(actual)) <= 0.01
        assert separation(actual, actual) == 0.5
        observed.append(actual)
    assert separation(*observed[:2]) + separation(*reversed(observed[:2])) == pytest.approx(1)


def test_timing_ranks_empty_and_ties():
    from hbm32.rank_windows import (
        Reference,
        decoded_score,
        distribution,
        flagged,
        percentile99,
        separation,
    )

    r = Reference({"kernel": [2, 4]})
    assert distribution((0, 100), 5, r, []) == {0: 95}
    assert distribution((0, 100), 5, r, [(1, 2, 7, "kernel")]) == {0: 95}
    assert decoded_score(-0.25) == -0.5
    assert percentile99({1: 99, 2: 1}) == 1
    assert flagged({1: 99, 2: 1}, 1) == 0.01
    assert separation({2: 1, 0: 1}, {2: 1}) == 0.25
    with pytest.raises(ValueError):
        distribution((3, 9), 6, r, [])
    with pytest.raises(ValueError):
        distribution((3, 9), 5, r, [(1, 5, 4, "kernel")])
    with pytest.raises(ValueError):
        percentile99({})
    with pytest.raises(ValueError):
        Reference({"kernel": []})


@pytest.mark.parametrize("kind", ["scatter", "chunk"])
def test_sparse_footprint_exact(kind):
    from hbm32.engine import Recipe
    from hbm32.footprint import Footprint
    from hbm32.placement import PAGE

    sectors = PAGE // 128
    recipe = Recipe(kind, steps=3, lanes=4, slices=2)
    unit = 128 if kind == "scatter" else 1024
    live = np.arange(512) == 0
    untouched = np.arange(512) == 1
    # A page of weights, two KV pages and a pad. Only the second KV page is selected.
    tracker = Footprint(4 * PAGE, PAGE, live, untouched, np.array([False, True]), recipe)
    ids = np.empty((4, 3, recipe.width), dtype=np.uint32)
    for lane in range(recipe.lanes):
        origin = (lane % 2 + 1) * sectors
        for step in range(3):
            s = (0, 32, 0)[step]
            ids[lane, step] = origin + s + (0 if kind == "scatter" else np.arange(8))
    data = tracker.add(ids.ravel())
    assert data["requested_B"]["kv"] == recipe.volume(0)
    assert data["requested_B"]["selected"] == recipe.volume(0) // 2
    assert data["distinct_B"]["selected_active"] == unit
    assert data["distinct_B"]["selected_initial"] == unit
    assert data["distinct_B"]["active"] == 2 * unit
    assert data["distinct_B"]["scope"] == 4 * unit
    assert data["lanes_by_slice"] == [0, 2]
    assert data["rounds_with_hits"] == 6
    assert data["selected_covered_B"] == 2 * unit
    assert tracker.add(ids.ravel()) == data
    ids[3, 2] += 64
    more = tracker.add(ids.ravel())
    assert more["selected_covered_B"] == 3 * unit
    ids[3, 2] += sectors
    assert tracker.add(ids.ravel())["rounds_with_hits"] == 5
    with pytest.raises(ValueError):
        tracker.add(ids.ravel()[:-1])
    ids[0, 0] += 2 * sectors
    with pytest.raises(ValueError):
        tracker.add(ids.ravel())
    if kind == "chunk":
        ids[0, 0] -= 2 * sectors
        ids[0, 1, 1] += 1
        with pytest.raises(ValueError, match="misaligned"):
            tracker.add(ids.ravel())


def test_heldout_sparse_selection():
    from analyze_scope import design
    from hbm32.targeting import diagnostic_trials

    trials = [r for r in design() if r["type"] == "trial"]
    assert len(trials) == 10950
    indexes = diagnostic_trials(trials)
    assert indexes == sorted(set(indexes))
    assert len(indexes) == 80
    for i in indexes:
        t = trials[i]
        assert t["mib"] == 500 and t["label"] != "bulk" and t["phase"] == "heldout"
        assert not t["read"] and trials.index(t) == i
    with pytest.raises(ValueError):
        diagnostic_trials(trials[:1000])


def test_idle_spans_against_every_step():
    from collections import Counter
    from random import Random

    from hbm32.idle import Unassigned, time_distribution

    rng = Random(274)
    for group in (1, 2, 4):
        for _ in range(12):
            hist = Unassigned(16, group)
            now = {0}
            hist.update(0, [], now)
            busy = []
            for t in range(1, 40):
                then = {0} | {k for k in range(1, 16) if rng.random() < 0.19}
                rebind = set(rng.sample(sorted(now & then), 1))
                hist.update(t, (now - then) | rebind, (then - now) | rebind)
                busy.append({k // group for k in now | then})
                now = then
            spans = hist.intervals()
            for length in (0, 1, 2, 8, 15):
                for start in (0, 7):
                    want = Counter()
                    # Half-tick starts in each unit interval. The right edge can
                    # partially intersect the last tick, so include it too.
                    for k in range(start, len(busy) - length):
                        used = set.union(*busy[k : k + length + 1])
                        want[16 // group - len(used)] += 1
                    assert time_distribution(spans, start, len(busy), length) == want
    with pytest.raises(ValueError):
        time_distribution({}, 3, 5, 2)
    with pytest.raises(ValueError):
        hist.update(10, [], [])


def test_nonce_routes_and_reversed_phases():
    from hbm32.routing import route, schedule

    assert [route(bytes([i]) * 32) for i in range(256)].count("dynamic") == 128
    assert route(bytes(32)) == "joint"
    assert route(bytes([1]) + bytes(31)) == "dynamic"
    for bad in (b"", bytes(31), bytes(33)):
        with pytest.raises(ValueError):
            route(bad)
    assert all(v == "local" for _, v in schedule(True))
    assert all(
        i == j and a != b
        for (i, a), (j, b) in zip(schedule(False)[:-1], phases()[:-1], strict=True)
    )
    assert schedule(False)[-1] == phases()[-1]


def test_scope_estimates_match_direct_repeated_draws():
    from hbm32.analysis import auc
    from hbm32.paired_clocks import timing

    host = [[1, 2, 2], [9, 9], [], [11]]
    local = [[], [1, 2, 2], [8, 9, 10], [11]]
    counts = np.array([[1, 1, 1, 1], [2, 1, 0, 1], [0, 2, 2, 0], [4, 0, 0, 0]])
    summary, boot = timing(local, host, 8, counts)
    for i, c in enumerate(counts[:-1]):
        h, baseline = [
            np.array(sum((a * int(n) for a, n in zip(samples, c, strict=True)), []))
            for samples in (host, local)
        ]
        assert boot["auc"][i] == pytest.approx(auc(h, baseline))
        assert boot["delta"][i] == pytest.approx((h > 8).mean() - (baseline > 8).mean())
    assert summary["auc"]["resamples"] == 3
    assert summary["auc"]["estimate"] == boot["auc"][0]
    assert np.isnan(boot["delta"][-1]) and np.isnan(boot["auc"][-1])


def test_scope_contrast_and_empty_cells():
    from hbm32.paired_clocks import compare, multiplicities
    from hbm32.routing import LABELS, SCOPES

    keys = [s + "/" + k for s in SCOPES for k in LABELS]
    orders = ["host", "local"] * 2
    mult = multiplicities(orders)
    assert np.all(mult[:, ::2].sum(axis=1) == 2) and np.all(mult[:, 1::2].sum(axis=1) == 2)
    limits = {key: dict(deadline_ns=4) for key in keys}
    weights = dict(zip(LABELS, [1 / 30, 10 / 30, 19 / 30], strict=True))
    cells = {key: dict(host=[[8 if "dynamic" in key else 3]] * 4, local=[[3]] * 4) for key in keys}
    res = compare(cells, limits, orders, weights)
    assert res["dynamic_minus_joint"]["mix"]["delta"]["estimate"] == 1
    assert res["dynamic_minus_joint"]["bulk"]["auc"]["paired_block95"] == [0.5, 0.5]
    cells["joint/bulk"]["host"] = [[]] * 4
    res = compare(cells, limits, orders, weights)
    assert res["dynamic_minus_joint"]["mix"] is None
    assert res["cells"]["joint/bulk"] is None
    assert res["cells"]["dynamic/mix"]["delta"]["estimate"] == 1


def test_delay_overlap_matches_every_deadline_with_ties():
    from itertools import product
    from random import Random

    from hbm32.overlap import curve, describe

    generator = Random(87)
    for count in (1, 2, 3):
        for _ in range(25):
            cells = [
                (
                    [generator.randint(1, 5) for _ in range(generator.randint(1, 5))],
                    [generator.randint(1, 5) for _ in range(generator.randint(1, 5))],
                )
                for _ in range(count)
            ]
            raw = [(0, 0)]
            for limits in product(range(6), repeat=count):
                raw.append(
                    tuple(
                        sum(v > t for group, t in zip(cells, limits, strict=True) for v in group[j])
                        for j in (0, 1)
                    )
                )
            n = sum(len(a) for a, _ in cells)
            m = sum(len(b) for _, b in cells)
            answer = [max(h for a, h in raw if a <= p) for p in range(n + 1)]
            assert curve(cells) == answer
            assert curve(cells[::-1]) == answer
            data = describe(cells)
            for k, point in data["at_most_local_percent"].items():
                assert point["max_host"] == answer[int(k) * n // 100]
            for k, point in data["at_least_host_percent"].items():
                assert point["min_local"] == min(a for a, h in raw if h * 100 >= int(k) * m)


def test_delay_overlap_boundaries():
    from hbm32.overlap import curve

    assert curve([([2, 2], [1, 2, 3])]) == [1, 1, 3]
    assert curve([([9], [9]), ([1], [1])]) == [0, 1, 2]
    for cells in ([], [([1], [])], [([], [1])], [([0], [1])]):
        with pytest.raises(ValueError):
            curve(cells)


def test_size_schedule_and_balanced_resampling():
    from collections import Counter
    from itertools import pairwise, permutations

    from hbm32.scale import SIZES, order, repeats, schedule

    rows = order()
    assert len(rows) == 12
    assert len(schedule()) == 73 and schedule()[0][0] == 4096 and schedule()[-1] == (50176, 0)
    assert [s for _, s in schedule()[:-1]] == [s for row in rows for s in row]
    assert set(s for _, s in schedule(True)) == set(SIZES)
    for group in (rows[:6], rows[6:]):
        assert all(sorted(row) == list(SIZES) for row in group)
        assert all(sorted(col) == list(SIZES) for col in zip(*group, strict=True))
        assert Counter(p for row in group for p in pairwise(row)) == Counter(permutations(SIZES, 2))
    keep = [0, 4, 5, 6, 8]
    weights = repeats(keep)
    assert weights.shape == (20000, 5)
    assert (weights[:, :3].sum(axis=1) == 3).all()
    assert (weights[:, 3:].sum(axis=1) == 2).all()
    assert np.array_equal(repeats(keep), weights)
    assert (repeats([7]) == 1).all()
    for bad in ([2, 2], [], [13], [-1, 0]):
        with pytest.raises(ValueError):
            repeats(bad)


def test_nested_pages_and_measured_size_checks():
    from copy import deepcopy

    from analyze_sizes import check_backing, page_weights
    from hbm32.kv_study import KV_BYTES
    from hbm32.scale import MIB, SIZES, schedule

    weights = page_weights()
    assert np.array_equal(weights.sum(axis=1), MIB * np.array(SIZES))
    assert np.array_equal(np.count_nonzero(weights, axis=1), [0, 512, 1536, 3072, 6656, 13312])
    assert np.all(weights[1:] >= weights[:-1])
    assert np.array_equal(weights[3], contributions())
    rows = []
    prev = 0
    for after, mib in schedule(True):
        b = mib * MIB
        actual = {"local": KV_BYTES - b}
        if b:
            actual["host"] = b
        rows.append(
            dict(
                backing=actual,
                after_cut=after,
                mib=mib,
                relocated=mib != prev,
                free=123456,
                free_before_buffer=123456 + b,
                elapsed_ns=100,
            )
        )
        prev = mib
    check_backing(rows, True)
    for col in ("mib", "free", "elapsed_ns", "after_cut", "relocated", "backing"):
        corrupt = deepcopy(rows)
        corrupt[3][col] = 123457 if col == "free" else 0
        with pytest.raises(ValueError):
            check_backing(corrupt, True)


def test_sizes_use_actual_mix_and_tied_clocks():
    from hbm32.scale import SIZES, repeats, summarize

    cells = {
        n: [
            dict(a=[10, 11], b=[2]),
            dict(a=[10, 10, 11]),
        ]
        for n in SIZES
    }
    cells[2048] = [dict(a=[12]), dict(a=[10, 10, 9])]
    result = summarize(cells, {"a": {"deadline_ns": 10}, "b": {"deadline_ns": 1}}, repeats([0, 1]))
    assert result["0"]["fraction"] == 0.5
    assert result["0"]["excess"]["paired_block95"] == [0, 0]
    assert result["500"]["cells"]["a"]["comparison"]["auc"]["estimate"] == 0.5
    assert result["2048"]["fraction"] == 0.25
    assert result["2048"]["excess"]["estimate"] == -0.25
    assert result["2048"]["cells"]["b"]["comparison"] is None
    assert result["2048"]["cells"]["a"]["comparison"]["auc"]["estimate"] == (5 + 1.5 * 2) / 20


def test_sizes_stable_windows_and_normalized_costs():
    from hbm32.scale import SIZES, intervals, matched_times, repeats
    from hbm32.service import NS

    # Start times range from 0 to 4 s. Both point replies at 2 s occur
    # inside half the windows, including every complete window with two hits.
    blocks = [
        {
            n: dict(
                start=0,
                end=6 * NS if n or j else 2 * NS,
                eligible=[(2 * NS, 2 * NS)] * 2,
                late=[(2 * NS, 2 * NS)] * (2 if n else 0),
            )
            for n in SIZES
        }
        for j in range(2)
    ]
    assert intervals(blocks, 7)["blocks"] == 0
    trial = intervals(blocks, 2)
    assert trial["blocks"] == 1
    assert trial["by_mib"]["0"]["late"]["mean"] == 0
    assert trial["by_mib"]["500"]["twice"]["excess"]["estimate"] == 0.5
    assert trial["by_mib"]["500"]["question"]["excess"]["estimate"] == 0
    raw = {n: [(8, 4), (4, 2)] if n else [(3, 3), (6, 6)] for n in SIZES}
    cost = matched_times(raw, repeats([0, 1]))
    assert cost["0"]["relative_change"]["estimate"] == 0
    assert cost["100"]["relative_change"]["paired_block95"] == [1, 1]
