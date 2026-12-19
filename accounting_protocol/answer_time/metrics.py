"""CPU attribution of individual responses. Inputs are private worker observations."""
import json

import numpy as np

SW_POWER_CAP = 4  # NVML nvmlClocksEventReasonSwPowerCap


def blocks(records, device):
    """One warp per CTA. The span is a lower bound on wall time *inside* the chain."""
    t0, c0, t1, c1 = np.moveaxis(records, -1, 0)
    assert t0.shape == (len(device), 264)
    sm = (c0 >> 32).astype(np.int64)
    assert (sm == c1 >> 32).all()
    assert ((t0 > 0) & (t0 < t1)).all()
    ticks = ((c1 - c0) & 0xffffffff).astype(np.int64)
    dt = (t1 - t0).astype(np.int64)
    assert (dt < 1_000_000_000).all() and (ticks > 0).all()
    khz = np.rint(1e6 * ticks / dt).astype(np.int64)
    assert ((khz > 0) & (khz < 2_000_000)).all()
    span = (t1.max(axis=1)-t0.min(axis=1)).astype(np.int64)
    assert (span <= device).all()
    # Placement per response. Count assigned blocks, without inferring
    # simultaneous residence unless their recorded intervals intersect.
    counts = np.asarray([np.bincount(x)[x] for x in sm])
    maxi = counts.max(axis=1)
    late = np.arange(len(sm)), t1.argmax(axis=1)
    other = np.where(counts <= 2, t1, 0).max(axis=1)
    assert (other > 0).all()
    extra = (t1.max(axis=1)-other).astype(np.int64)
    delayed = t0 >= t1.min(axis=1, keepdims=True)
    return dict(span=span, starts=np.ptp(t0, axis=1), ends=np.ptp(t1, axis=1),
                khz=np.median(khz, axis=1).round().astype(np.int64),
                ticks=np.median(ticks, axis=1).round().astype(np.int64),
                last_ticks=ticks[late], last_khz=khz[late], last_ns=dt[late],
                busy_last=counts[late], sms=np.asarray([np.unique(x).size for x in sm]),
                overfull=(counts > 2).sum(axis=1), max_blocks=maxi,
                all_overlap=(~delayed.any(axis=1)).astype(np.int64), delayed=delayed.sum(axis=1),
                delayed_last_two=delayed[:, -2:].sum(axis=1),
                extra=extra)


def board(path, start):
    """Use only NVML calls that had *completed* before permission / the standalone call."""
    b = np.load(path / "board.npy")
    a, z, core, mem, reasons, mw, temp = b.T
    assert (a <= z).all() and (z[:-1] <= a[1:]).all()
    i = np.searchsorted(z, start, side="right")-1
    assert (i >= 0).all() and (i < len(z)-1).all()
    by_id = dict(prior_mhz=core[i], prior_mem=mem[i], prior_reasons=reasons[i],
                 prior_mw=mw[i], prior_age=start-a[i])
    meta = dict(samples=len(a), power_cap=int(np.count_nonzero(reasons & SW_POWER_CAP)),
                mem_mhz=np.unique(mem).tolist(), flags=np.unique(reasons).tolist(),
                temp_c=[int(temp.min()), int(temp.max())], spacing_ns=int(np.median(np.diff(a))))
    return by_id, meta


def background(path, native, steps):
    """NVML observations during prefill, excluding the listener intervals and a margin.

    Polling more frequently than the reported value changes does not
    produce independent observations. Use one median per step.
    """
    a, z, core, mem, reasons, mw, temp = np.load(path / "board.npy").T
    begin, synced, end = np.load(path / "step_clock.npy").T
    assert len(begin) == steps and begin[0] >= z[0] and end[-1] <= a[-1]
    assert (begin < synced).all() and (synced <= end).all() and (end[:-1] <= begin[1:]).all()
    assert (native[:-1, 7] < native[1:, 3]).all()
    margin = 5_000_000
    finished = np.searchsorted(native[:, 7]+margin, a)
    started = np.searchsorted(native[:, 3]-margin, z, side="right")
    nf, sm, low, flags = [], [], [], []
    for left, right in zip(begin, synced, strict=True):
        used = (a >= left) & (z < right) & (finished == started)
        assert used.any()
        nf.append(int(used.sum()))
        sm.append(float(np.median(core[used])))
        low.append(int((core[used] < 900).sum()))
        flags.append(int(((reasons[used] & SW_POWER_CAP) != 0).sum()))
    changes = a[1:][np.diff(core) != 0]
    return dict(margin_ns=margin, accepted=nf, median_mhz=sm, below_900=low, cap=flags,
                between_changes_ns=int(np.median(np.diff(changes))) if len(changes) >= 2 else None)


def listener(events, native):
    phase = events[:, 1]
    go, done = events[(phase == 16) | (phase == 19)], events[phase == 17]
    recv, send = events[phase == 3], events[phase == 18]
    for e in recv, go, done, send:
        assert np.array_equal(e[:, 0], native[:, 0])
    assert (recv[:, 3] >= native[:, 3]).all() and (go[:, 3] >= native[:, 6]).all()
    assert (done[:, 3] >= native[:, 7]).all() and (send[:, 3] >= native[:, 8]).all()
    x = {}
    for key, first, final in (("launch_time", 4, 5), ("armed_wait", 6, 22)):
        a = events[phase == first]
        b = events[phase == final]
        assert np.array_equal(a[:, 0], b[:, 0]) and (a[:, 3] <= b[:, 3]).all()
        v = np.zeros(len(native), np.int64)
        np.add.at(v, a[:, 0], b[:, 3]-a[:, 3])
        x[key] = v
    for key, begin, end in (("ready", recv, go), ("answer", go, done), ("send", done, send)):
        wall, cpu, system, preempt, voluntary, minor = (end - begin)[:, 3:9].T
        assert (wall >= 0).all() and (cpu >= 0).all()
        x.update({key+"_"+k: v for k, v in dict(wall=wall, cpu=cpu, invol=preempt, vol=voluntary,
                                                 faults=minor, system=system).items()})
    g0, g1 = events[phase == 1], events[phase == 2]
    assert len(g0) == len(g1) and (g1[:, 3] >= g0[:, 3] + 250000).all()
    # The listener takes a sample once per 50 us of polling and records
    # pairs separated by at least 250 us. A pair may end before recv.
    meta = dict(long_polls=len(g1), max_poll=int((g1[:, 3]-g0[:, 3]).max(initial=0)))
    return x, (g0, g1), meta


def pickup_overlap(native, endpoints, polls):
    """Time before pickup coinciding with a recorded 250 us or longer poll gap.

    The native and witness origins differ, so use both endpoints of the
    feasible issue window. A gap does not by itself identify an OS stall.
    """
    g0, g1 = polls
    start, stop = g0[:, 3], g1[:, 3]
    assert (stop[:-1] <= start[1:]).all()
    picked = native[:, 3]
    latest = picked-np.asarray(endpoints["request_min_ns"])

    def intersection(issued):
        span = np.minimum(picked[:, None], stop) - np.maximum(issued[:, None], start)
        return np.maximum(0, span).sum(axis=1)

    return dict(poll_min=intersection(latest), poll_max=intersection(latest-endpoints["width_ns"]))


def witness(path, native, entries, endpoints, polls):
    """Align the clocks using the observed origin. Check against independent causal bounds."""
    child = json.loads((path / "witness_clock.json").read_text())
    ids, before, after = zip(*child["rows"])
    assert np.array_equal(ids, native[:, 0])
    before, after = np.asarray(before), np.asarray(after)
    events = {(e["type"], e["cid"]): child["origin"]+e["t_ns"] for e in entries
              if e["type"] in ("nonce", "reply")}
    issue, received = [np.asarray([events[k, i] for i in ids]) for k in ("nonce", "reply")]
    req, ret = native[:, 3]-issue, received-native[:, 7]
    assert (req >= 0).all() and (ret >= 0).all()
    for vec, lower in ((req, "request_min_ns"), (ret, "reply_min_ns")):
        offset, = np.unique(vec - endpoints[lower])
        assert 0 <= offset <= endpoints["width_ns"]
    assert (issue >= before[:, -1]).all() and (received <= after[:, 0]).all()
    runq = after[:, 2]-before[:, 2]
    assert (runq >= 0).all()
    # The read of schedstat adds no work between issue and receipt. Timer
    # brackets include a little work on either side. A thread blocked in
    # select is asleep and does not accrue run-queue delay while asleep.
    slack = issue-before[:, 0] + after[:, -1]-received
    g0, g1 = polls
    poll = np.zeros(len(native), np.int64)
    off = np.zeros_like(poll)
    elapsed = np.zeros_like(poll)
    switched = np.zeros_like(poll)
    for i, t in enumerate(issue):
        overlap = np.minimum(native[i, 3], g1[:, 3])-np.maximum(t, g0[:, 3])
        mask = overlap > 0
        if mask.any():
            poll[i] = overlap[mask].sum()
            delta = g1[mask]-g0[mask]
            off[i] = (delta[:, 3]-delta[:, 4]).sum()
            elapsed[i] = delta[:, 3].sum()
            switched[i] = delta[:, 6:8].sum()
    assert (poll <= req).all()
    return dict(pickup=req, ret=ret, witness_runq=runq, witness_bracket=slack,
                witness_invol=after[:, 4]-before[:, 4], poll_overlap=poll, poll_off=off,
                poll_gap=elapsed, poll_switches=switched)


def samples(path, native, entries, endpoints):
    rec = np.load(path / "clocks.npz")
    events, ids, records = rec["listener"], rec["ids"], rec["clocks"]
    # A nonce arriving as a commit passes can cause a skip before the real
    # answer. Match the sampled sequence to the *last* launch for its CID.
    launches = events[events[:, 1] == 5]
    assert np.array_equal(events[events[:, 1] == 4][:, [0, 2]], launches[:, [0, 2]])
    assert np.array_equal(launches[:, 2], np.arange(len(launches))+5)  # four setup calls
    last = np.r_[np.diff(launches[:, 0]) != 0, True]
    assert np.array_equal(launches[last][:, [0, 2]], ids[:, :2])
    assert np.array_equal(ids[:, 0], native[:, 0])
    assert np.array_equal(ids[:, 3]-ids[:, 2], native[:, 9])
    assert (records[:, :, 0] >= ids[:, 2, None]).all() and (records[:, :, 2] <= ids[:, 3, None]).all()
    out = blocks(records, native[:, 9])
    host, gaps, info = listener(events, native)
    out.update(host)
    out["launches"] = np.bincount(launches[:, 0], minlength=len(native))
    assert (out["launches"] > 0).all()
    data, status = board(path, native[:, 6])
    out.update(data)
    out.update(pickup_overlap(native, endpoints, gaps))
    if (path / "witness_clock.json").is_file():
        out.update(witness(path, native, entries, endpoints, gaps))
    out.update(pre=records[:, :, 0].min(axis=1).astype(np.int64)-ids[:, 2],
               post=ids[:, 3]-records[:, :, 2].max(axis=1).astype(np.int64))
    assert np.array_equal(out["pre"]+out["span"]+out["post"], native[:, 9])
    return out, dict(listener=info, board=status, resources=rec["attrs"].tolist())
