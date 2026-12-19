"""Align prefill submission markers to the listener using host timestamps.

Each event is recorded on the forward stream. Its elapsed time since the
step's anchor is a device duration. Only the diagnostic excerpts use an
approximate offset to compare events with host timestamps. The bounds on
whether a submission could have happened use host clocks alone.
"""
import numpy as np


def projection_waits(events, native):
    arms = events[events[:, 1] == 6]
    parks = events[events[:, 1] == 22]
    assert np.array_equal(arms[:, 0], parks[:, 0])
    assert (arms[:, 3] <= parks[:, 3]).all()
    # Restrict to a successful park at a projection or the fused operation
    # sharing its gate. A step crossing the commit is ineligible.
    for a, b in zip(arms, parks, strict=True):
        cid, step, gid = int(a[0]), int(a[2]), int(b[2])-1
        if not (0 <= gid < 65000 and gid % 1000 in (801, 802, 803, 804)):
            continue
        if gid != native[cid, 2] or native[cid, 11] < 0:
            continue
        assert native[cid, 3] <= a[3] <= b[3] <= native[cid, 6]
        yield cid, step, gid, int(a[3]), int(b[3])


def relative_excerpt(x, left, right, armed, seen, base):
    """Report nearby markers in host order. No absolute clocks or SM identifiers."""
    lo, hi = max(0, left-2), min(len(x), right+3)
    records = []
    for j in range(lo, hi):
        t = x[j]
        records.append([int(t[1]), int(t[2]), int(t[3]), int(t[4]-armed), int(t[10]-armed),
                        int(t[11]+base-armed), *(t[5:10]-x[lo, 5:10]).tolist()])
    return dict(wait=seen-armed, markers=records)


def submit_interval(x, gid, armed, seen):
    """Use all marked operations with the same gate, including fused callers.

    A pre-call marker finishes before that operation can launch. A post-call
    marker starts after it has submitted its work. Clamp both bounds to
    the duration observed by the listener.
    """
    matches = np.flatnonzero(x[1::2, 2] == gid)
    assert len(matches) and (x[2*matches+1, 1] == 1).sum() == 1
    left, right = 2*matches[0], 2*matches[-1]+1
    first, last = int(x[left, 10]), int(x[right, 4])
    assert first <= last and first <= seen
    before = max(0, first-armed)
    after = max(0, seen-max(armed, last))
    assert before+after <= seen-armed
    return left, right, before, after


def timing(path, native, reply_t):
    raw = np.load(path / "progress.npz")
    anchors, rows = raw["anchors"], raw["rows"]
    events = np.load(path / "clocks.npz")["listener"]
    # step, op, gid, side, host_before, cpu, system, invol, voluntary,
    # minor faults, host_after, elapsed stream nanoseconds since anchor.
    assert rows.shape[1] == 12 and anchors.shape[1] == 6
    assert np.array_equal(anchors[:, 0], np.arange(len(anchors))+1)
    assert np.array_equal(np.unique(rows[:, 0]), anchors[:, 0])
    assert (rows[:, 4] <= rows[:, 10]).all() and (rows[:-1, 10] <= rows[1:, 4]).all()
    assert np.all(np.diff(rows[:, 5:10], axis=0) >= 0)
    assert np.all(np.diff(anchors[:, 1:5], axis=1) >= 0)
    steps = {}
    background = []
    offsets, brackets = [], []
    for s, a, b, c, d, ticks in anchors:
        x = rows[rows[:, 0] == s]
        assert len(x) % 2 == 0 and not x[::2, 3].any() and (x[1::2, 3] == 1).all()
        assert np.array_equal(x[::2, 1], x[1::2, 1])
        assert ((x[::2, 2] == x[1::2, 2]) | (x[::2, 1] == 2)).all()
        # A fused caller only resolves its gate during its first invocation.
        x[::2, 2] = x[1::2, 2]
        assert (np.diff(x[:, 11]) >= 0).all() and 0 <= x[0, 11] <= x[-1, 11] <= ticks
        assert b <= x[0, 4] <= x[-1, 10] <= c
        assert np.bincount(x[::2, 1], minlength=4)[[1, 3]].tolist() == [256, 64]
        base = (a+b)//2
        drift = int((c+d)//2 - base - ticks)
        offsets.append(drift)
        brackets.append(max(int(b-a), int(d-c)))
        steps[s] = x, base
        # The time from one post-call marker to the next pre-call marker
        # may include other work. Exclude known listener intervals and
        # a generous margin when summarizing these inter-call gaps.
        left, right = x[1:-1:2], x[2::2]
        margin = abs(drift) + brackets[-1] + 500_000
        start = np.minimum(left[:, 4], left[:, 11]+base)-margin
        stop = np.maximum(right[:, 10], right[:, 11]+base)+margin
        mask = np.searchsorted(native[:, 7], start) == np.searchsorted(native[:, 3], stop, side="right")
        for l, r in zip(left[mask], right[mask], strict=True):
            host, gpu, cpu = r[4]-l[4], r[11]-l[11], r[5]-l[5]
            background.append((s, l[1], l[2], r[1], r[2], host, gpu, cpu, r[6]-l[6], r[7]-l[7], r[8]-l[8]))
    background = np.array(background, dtype=np.int64)
    long = np.flatnonzero((background[:, 5] > 500_000) & (background[:, 6] > 500_000))
    observations, examples = [], {}
    for cid, step, gid, armed, seen in projection_waits(events, native):
        assert step == reply_t[cid]+1
        x, base = steps[step]
        left, right, before, after = submit_interval(x, gid, armed, seen)
        observations.append([cid, step, gid, seen-armed, before, after])
        if seen-armed >= 250_000:
            examples[str(cid)] = relative_excerpt(x, left, right, armed, seen, base)
    assert observations and len({a[0] for a in observations}) == len(observations)
    return dict(events=len(rows), steps=len(steps), anchor_offsets=offsets, anchor_widths=brackets,
                observations=observations, excerpts=examples, background=len(background),
                background_long=background[long].tolist(), event_call_ns=np.percentile(
                    rows[:, 10]-rows[:, 4], [50, 99, 100]).tolist())
