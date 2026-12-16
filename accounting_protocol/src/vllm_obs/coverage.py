"""Private attribution oracle. Report aggregate coverage without per-request identifiers.

SPEC section 11:
- `integrate`: integer byte-time accumulation over left-continuous intervals, with the classes of SPEC 11: KV
  active, KV inactive ("stale"), KV headroom ("initial": never written), the activation workspace declared by
  inference (`declared_activation`: computed from the step's token and sampled-row counts and the architecture; the
  bytes the step's forward allocated can be passed instead, as measured), the part of the workspace the step does not use (with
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

# Qwen3-32B in vLLM's fused layout (one GPU, BF16): rows x columns of the tensors a forward pass materialises
HID = 5120            # hidden size: the residual stream, the normed input, the o_proj and down_proj outputs
QKV = 10240           # qkv_proj output: 64 query heads x 128 + 2 x 8 KV heads x 128
ATT = 8192            # attention output (o_proj input): 64 heads x 128
INTER = 25600         # MLP width: gate_up_proj outputs 2 x 25,600 (gate | up), SiLU-and-mul outputs 25,600
VOCAB = 151936        # logits per sampled row (lm_head, 151,936 x 5,120)
BF16 = 2


def declared_activation(n, r):
    """The activation bytes a forward over n tokens with r sampled rows must hold at its peak (SPEC 3.1, declared by
    inference), under the assumption that activations are not compressible: every operator of vLLM's fused layout
    reads its whole input and writes its whole output (no recomputation, no chunking within the step's batch), and a
    tensor lives from its producer to its last consumer. The largest live set of the step:

      decoder layer, at the MLP's SiLU-and-mul: residual [n, 5120] + gate_up [n, 51200] + its output [n, 25600]
                                                   = n x 81,920 x 2 B = 163,840 B per token
      decoder layer, at attention:               residual [n, 5120] + qkv [n, 10240] + output [n, 8192]
                                                   = n x 23,552 x 2 B (always smaller)
      after the last layer, the logits:          final hidden rows of the sampled tokens [r, 5120] + logits
                                                   [r, 151936] = r x 157,056 x 2 B = 314,112 B per sampled row

    declared = 2 B x max(81,920 n, 23,552 n, 157,056 r). KV writes go to the KV pool and are not counted; the
    sampler's float32 copy of the logits and vLLM's padding of a step to a CUDA-graph size are not required."""
    return BF16 * max(n * (HID + 3 * INTER), n * (HID + QKV + ATT), r * (HID + VOCAB))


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
