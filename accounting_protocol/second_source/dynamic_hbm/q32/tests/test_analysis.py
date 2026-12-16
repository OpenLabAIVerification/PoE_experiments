import math

import numpy as np
import pytest
from hbm32.analysis import auc, binomial_tail, count_threshold, desc, rank, score, wilson
from hbm32.coverage import ROW, integrate
from hbm32.service import compare, pooled


def test_nearest_rank_and_tail():
    x = [1, 4, 4, 2, 6]
    assert rank(x, 0.6) == 4 and rank(range(400)) == 395
    assert desc(x)["median"] == 4 and desc(x)["p95"] == 6
    assert auc(x, x) == 0.5 and auc([4, 3], [1, 2]) == 1
    for p in (0, 0.01, 0.3, 0.5, 1.0):
        for n in (1, 5, 11):
            for k in range(n + 2):
                exact = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
                assert binomial_tail(n, p, k) == pytest.approx(exact, abs=1e-13)
    for n in [10, 30, 60, 300, 1800]:
        k = count_threshold(n)
        assert binomial_tail(n, 0.01, k) <= 0.01 < binomial_tail(n, 0.01, k - 1)
    assert 0 < wilson(0, 200)[1] < 0.02


@pytest.mark.parametrize(
    "call",
    [
        lambda: rank([]),
        lambda: rank([1], 0),
        lambda: wilson(3, 2),
        lambda: desc([1, float("nan")]),
        lambda: binomial_tail(-1, 0.1, 0),
    ],
)
def test_bad_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_pair_bootstrap():
    x = np.array([10, 12, 16, 18], dtype=float)
    y = x * 1.04
    dat = [
        dict(
            order=(["a", "b"] if i % 2 else ["b", "a"]),
            outputs_match=True,
            loss_pct=100 * (1 - a / b),
            a=dict(s=a, outputs=1),
            b=dict(s=b, outputs=1),
        )
        for i, (a, b) in enumerate(zip(x, y, strict=True))
    ]
    out = compare(dat, ("a", "b"), "s")
    assert out["pooled95_pct"] == pytest.approx([pooled(x, y)] * 2)
    assert out["over_two"] == 4
    dat[1]["b"]["outputs"] = 2
    with pytest.raises(ValueError):
        compare(dat, ("a", "b"), "s")
    delay = score([[1, 2], [4, 4]], [[1, 2], [1, 1]], 2)
    assert delay["late"] == 2 and delay["range"] == [0, 1]


def test_cut_accounting():
    # Two synthetic seconds. A blocking answer covers the first quarter
    # of each interval. End halfway through the second interval.
    sec = 10**9
    slots = 16
    image = dict(slots=slots, big=5 * ROW, small=ROW, pad=ROW, total=23 * ROW)
    intervals = [
        (0, sec, 0, 0, 16, 0, sec // 4, 6, 0),
        (sec, 2 * sec, 4, 2, 10, 1, 5 * sec // 4, 2, 1),
    ]
    out = integrate(intervals, 3 * sec // 2, image, 25 * ROW, bin_seconds=1)
    a = out["mean_bytes"]
    assert out["completed_writes"] == 6 and out["cuts"] == 2
    assert [b["seconds"] for b in out["series"]] == [1, 0.5]
    assert a["real_kv"] == 2 * ROW and a["other"] == 2 * ROW
    assert a["potentially_inflight"] == pytest.approx(ROW * (6 * 0.75 + 2 * 0.25) / 1.5)
    assert a["real_excluding_transitions"] == pytest.approx(ROW * (2 - 0.25 / 1.5))
    assert a["duplicate_rows_bytes"] == pytest.approx(ROW / 3)
    assert a["prescribed_excluding_transitions"] + a["other_including_transitions"] == 19 * ROW
    assert a["real_kv"] + a["initial"] + a["pad"] == a["prescribed"]
    with pytest.raises(ValueError):
        integrate(intervals, 3 * sec, image, 25 * ROW)
    with pytest.raises(ValueError):
        integrate(intervals[1:], sec, image, 25 * ROW)
    with pytest.raises(ValueError):
        integrate(intervals, sec, image, 22 * ROW)


def test_time_opportunity_and_finite_audit():
    from hbm32.budget import miss, need, observation_fraction

    # In a 10 s trace, a two-second interval can start anywhere in [0,8].
    # [1,2], [1.5,3], [7,8] together cover three seconds of that domain.
    assert observation_fraction([(2, 3), (3, 3.5), (9, 9)], 10, 2) == 3 / 8
    assert observation_fraction([(1, 4)], 10, 2) == 0
    assert observation_fraction([], 10, 2) == 0
    with pytest.raises(ValueError):
        observation_fraction([(1, 1)], 10, 10)
    for n in (1, 9, 16, 101):
        for b in range(1, n + 1):
            k = need(n, b)
            for draw in {k - 1, k, n, 0}:
                exact = math.comb(n - b, draw) / math.comb(n, draw)
                assert miss(n, b, draw) == pytest.approx(exact, abs=1e-14)
            assert miss(n, b, k) <= 0.010000000001
            assert miss(n, b, k - 1) > 0.01 - 1e-12
    assert need(158400, 1) == 156816
