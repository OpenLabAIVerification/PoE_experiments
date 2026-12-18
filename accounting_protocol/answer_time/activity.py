"""One-to-one matching of CUPTI activity and native response intervals, on CPU."""
import json

import numpy as np

# commit_time/trace.cpp. Raw timestamps, pointer values and symbols stay private.
DTYPE = np.dtype([(name, "<u8" if name in {"start", "end", "bytes"} else "<u4") for name in
                  "start end bytes name stream graph x y z bx by bz kind".split()])
ORDER = ("rsp_wait", "rsp_chain", "chunks_kernel", "reduce_kernel", "reduce_kernel", "rsp_end")
EXPECTED_X = [1, 264, 155, 20, 1, 1]
EXPECTED_THREADS = [32, 256, 128, 1024, 1024, 32]


def matches(name, token):
    return name.startswith(f"_Z{len(token)}{token}") or name == token


def graph(path):
    stats = json.loads((path / "activity.json").read_bytes())
    assert stats["entries"] and stats["dropped"] == stats["invalid"] == stats["status"] == 0
    assert (path / "activity.bin").stat().st_size == DTYPE.itemsize * stats["entries"]
    rows = np.memmap(path / "activity.bin", dtype=DTYPE, mode="r")
    names = {int(i): n for i, n in (row.split("\t") for row in (path / "names.tsv").read_text().splitlines())}
    wait, = [i for i, n in names.items() if matches(n, "rsp_wait")]
    assert (rows["end"] > rows["start"]).all()
    key, = np.unique(rows["graph"][rows["name"] == wait])
    assert key != 0
    own = rows["graph"] == key
    g = rows[own]
    g = g[np.argsort(g["start"])].reshape(-1, len(ORDER))
    assert np.unique(g["stream"]).size == 1
    assert not g["kind"].any()
    assert (g["x"] == EXPECTED_X).all() and (g["bx"] == EXPECTED_THREADS).all()
    for field in ("y", "z", "by", "bz"):
        assert (g[field] == 1).all()
    for j, name in enumerate(ORDER):
        symbol, = np.unique(g["name"][:, j])
        assert matches(names[symbol], name)
    # CUPTI times are in a different domain from both CLOCK_MONOTONIC
    # and %globaltimer. Only subtract timestamps in one clock domain.
    assert (g["start"].ravel()[1:] >= g["end"].ravel()[:-1]).all()
    return g, rows, own, names, stats


def concurrent(rows, own, names, start, end):
    """Which worker activity overlapped rsp_chain? A spinning gate is expected."""
    # The answer intervals are disjoint. A single worker activity could span
    # several of them. Search for both interval boundaries in sorted order.
    left = np.searchsorted(end, rows["start"], side="right")
    right = np.searchsorted(start, rows["end"], side="left")
    gate = np.zeros(len(start), np.int64)
    work = np.zeros(len(start), np.int64)
    copies = np.zeros(len(start), np.int64)
    other = {}
    for idx in np.flatnonzero((right > left) & ~own):
        row = rows[idx]
        name = names[int(row["name"])]
        is_gate = any(matches(name, k) for k in ("gate_kernel", "rsp_commit_gate"))
        for j in range(left[idx], right[idx]):
            overlap = min(int(end[j]), int(row["end"])) - max(int(start[j]), int(row["start"]))
            assert overlap > 0
            if is_gate:
                gate[j] += overlap
            elif row["kind"] != 0:
                copies[j] += overlap
            else:
                work[j] += overlap
                other[name] = other.get(name, 0) + 1
    return dict(gate_overlap=gate, kernel_overlap=work, copy_overlap=copies), other


def split(g):
    dt = (g["end"] - g["start"]).astype(np.int64)
    gap = (g["start"][:, 1:] - g["end"][:, :-1]).astype(np.int64)
    assert (gap >= 0).all()
    span = (g["end"][:, -1] - g["start"][:, 1]).astype(np.int64)
    assert np.array_equal(span, dt[:, 1:].sum(axis=1) + gap[:, 1:].sum(axis=1))
    return dict(wait=dt[:, 0], chain=dt[:, 1], chunks=dt[:, 2], reduce1=dt[:, 3],
                reduce2=dt[:, 4], publish=dt[:, 5], gaps=gap.sum(axis=1), largest_gap=gap.max(axis=1))


def trace(path, native):
    g, rows, own, names, stats = graph(path)
    assert np.array_equal(native[:, 0], np.arange(len(g)))
    assert not json.loads((path / "summary.json").read_text())["protocol"]["responder"]["retries"]
    spans = split(g)
    concurrent_ns, other = concurrent(rows, own, names, g["start"][:, 1], g["end"][:, 1])
    spans.update(concurrent_ns)
    # Check order independently by comparing *intervals* and inter-answer
    # spacing. The device starts its timer inside wait and stops inside end.
    gt = native[:, 9]
    inner = (g["end"][:, -2] - g["start"][:, 1]).astype(np.int64)
    outer = (g["end"][:, -1] - g["start"][:, 0]).astype(np.int64)
    # Allow up to 2 us of cross-clock scaling / timestamp resolution.
    assert ((inner - 2000 <= gt) & (gt <= outer + 2000)).all()
    # Host t3 is before go. t4 is after the GPU writes the result. In
    # their respective domains, compare *adjacent* start spacings. The
    # unknown t3-to-chain delay cannot exceed the sum of host slack and
    # the part of the device timer outside the inner interval.
    cu_gap = np.diff(g["start"][:, 1].astype(np.int64))
    host_gap = np.diff(native[:, 6])
    slack = native[:, 7] - native[:, 6] - gt
    startup = gt - inner
    delta = np.abs(cu_gap - host_gap)
    uncertainty = slack + startup
    excess = delta - np.maximum(uncertainty[1:], uncertainty[:-1])
    assert (slack >= 0).all() and (excess <= 2000).all()
    return spans, stats, other, int(excess.max(initial=0))
