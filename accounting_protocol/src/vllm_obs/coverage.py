"""Private attribution oracle. Report aggregate coverage without per-request identifiers.

SPEC section 11:
- `integrate`: integer byte-time accumulation over left-continuous intervals, with the classes of SPEC 11: KV
  active, KV inactive ("stale"), KV headroom ("initial": never written), the activation workspace declared by
  inference (the bytes the step's forward allocated), the part of the workspace the step does not use (with
  `workspace`: the workspace's size minus the step's bytes; not credited), and the remainder (everything else that
  is not weights, "other"). Fractions are reported over the non-weight bytes of the CUDA-visible total and, with `board`, of the
  board total (NVML's), which adds NVML's reserve to the remainder.
- `trace_intervals` builds the intervals from a recorded vLLM trace with the metadata replay
  (src/vllm_obs/replay.py).
"""

from collections import Counter

import numpy as np

from .replay import Replay

ROW = 1 << 18


def integrate(intervals, stop, image, capacity, *, board=None, bin_seconds=None, workspace=0):
    """Left-continuous inventory at settled cuts. Integer byte-time accumulation.

    intervals: (start, end, active, stale, never, act): slots per KV class and the workspace bytes, held over
    [start, end) in integer time units. image: dict(slots, weights). capacity: CUDA-visible total; board: NVML's.
    workspace: the activation workspace's size in bytes; a step's unused part of it is its own class."""
    slots = image["slots"]
    weights = image["weights"]
    residual = capacity - weights - slots * ROW
    if residual < 0:
        raise ValueError("inconsistent image geometry")
    bins = []
    total = Counter()
    maxima = Counter()
    count = 0
    elapsed = 0
    for start, end, active, stale, never, act in intervals:
        if start >= stop:
            break
        if start != elapsed or min(active, stale, never, act) < 0 or active + stale + never != slots \
                or max(act, workspace) > residual:
            raise ValueError("invalid partition")
        end = min(end, stop)
        d = end - start
        if d < 0:
            raise ValueError("bad interval")
        counts = dict(
            active=active * ROW,
            stale=stale * ROW,
            initial=never * ROW,
            activation=act,
            workspace_unused=max(act, workspace) - act,
            other=residual - max(act, workspace),
            weights=weights,
        )
        if sum(counts.values()) != capacity:
            raise ValueError("overlap")
        for k, v in counts.items():
            total[k] += v * d
            maxima[k] = max(maxima[k], v)
        u = start
        while bin_seconds and u < end:
            index = u // bin_seconds
            if index == len(bins):
                bins.append(Counter())
            n = min(end, (index + 1) * bin_seconds) - u
            for k in ("active", "stale", "initial", "activation"):
                bins[index][k] += counts[k] * n
            bins[index]["ns"] += n
            u += n
        elapsed = end
        count += 1
    if elapsed != stop or not stop:
        raise ValueError("insufficient duration")
    avg = {k: v / stop for k, v in total.items()}
    avg["real_kv"] = avg["active"] + avg["stale"]
    avg["credited"] = avg["real_kv"] + avg["activation"]
    non_weight = capacity - weights
    binned = [
        {k: v / b["ns"] for k, v in b.items() if k != "ns"} | dict(span=b["ns"])
        for b in bins
    ]
    out = dict(
        duration=stop,
        cuts=count,
        capacity=capacity,
        nonweight=non_weight,
        mean_bytes=avg,
        max_bytes=dict(maxima),
        fraction_of_nonweight={k: n / non_weight for k, n in avg.items() if k != "weights"},
        bin_span=bin_seconds,
        series=binned,
    )
    if board is not None:
        bnw = board - weights
        fb = {k: n / bnw for k, n in avg.items() if k != "weights"}
        fb["other"] = (avg["other"] + board - capacity) / bnw          # the board's reserve is remainder too
        out.update(board=board, board_nonweight=bnw, fraction_of_board_nonweight=fb)
    return out


def trace_intervals(events, act, weights_t, header, check=None):
    """Intervals for `integrate` from one workload of a recorded trace.

    events: per step the replay's event dict (step, us, release, bind, clear, restore, write; request ids >= 1);
    act: per step the workspace bytes; weights_t: per step its integer duration. The state of step t is the one
    after its event (its binds, hits and writes; requests released at its schedule gone). Returns the intervals and
    per step (active, inactive, headroom) slot counts."""
    rp = Replay(header)
    slots = header["blocks"] * header["block_size"]
    out, counts, t = [], [], 0
    for ev, a, w in zip(events, act, weights_t, strict=True):
        rp.apply(ev, check=check)
        written = int(np.count_nonzero(rp.owners[:, 0]))
        active = int(np.count_nonzero(rp.active))
        out.append((t, t + int(w), active, written - active, slots - written, int(a)))
        counts.append((active, written - active, slots - written))
        t += int(w)
    return out, counts, rp
