"""CPU reanalysis of archived decode activity and reply timings. No model or GPU required."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "commit_time/cpu"))
import kernels as k

# Descriptive checks chosen after inspecting the trace. These are not CUPTI settings.
PERIOD, RADIUS, REPORT_NS = 100_000, 100, 10_000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summarize(gaps):
    median, p99 = np.percentile(gaps, [50, 99])
    return dict(n=len(gaps), median_ns=median, p99_ns=p99, max_ns=int(gaps.max()),
                total_ns=int(gaps.sum()), ge_ms=int((gaps >= k.MS).sum()))


def analyze(run, ref):
    rows, names, stats = k.read(run)
    a = ref["activity"]
    assert stats == a["stats"] and a["reducer_sha256"] == digest(Path(k.__file__))
    labels = [k.symbol(s) for s in names]

    def find(label, records):
        return np.flatnonzero(np.array([s == label for s in labels])[records["name"]])

    # The collector records graphId. Infer positions in each replay by stream order.
    commit = find("rsp_commit_gate", rows)
    waits = find("rsp_wait", rows)
    assert len(waits) == ref["challenges"] and not ref["responder"]["retries"]
    stream, = np.unique(rows["stream"][commit])
    ix = np.flatnonzero(rows["stream"] == stream)
    w = rows[ix]
    assert len(rows) - len(w) == a["summary"].get("response", {}).get("n", 0)
    assert len(np.unique(rows["stream"])) == 1 + bool(len(waits))
    g = w["graph"] != 0
    assert not g[0] and not g[-1]
    trans = 2*g[:-1] + g[1:]
    first = np.flatnonzero(trans == 1) + 1
    last = np.flatnonzero(trans == 2)
    batch = ref["steps"]["forward"]
    assert len(first) == len(last) == len(commit) == len(batch)
    assert np.all(ix[last] < commit) and np.all(commit[:-1] < ix[first[1:]])
    assert not np.any((trans == 3) & (w["graph"][1:] != w["graph"][:-1]))
    assert all("embedding" in labels[j] for j in w["name"][first])
    assert all(labels[j] == "cutlass_3x_gemm_sm90_fp8" for j in w["name"][first+1])
    assert all(labels[j] == "gate_kernel" for j in w["name"][first+2])
    lengths = last - first + 1

    # Charge only time uncovered by all previous activities in the worker stream.
    start = w["start"].astype(np.int64)
    until = np.maximum.accumulate(w["end"].astype(np.int64))
    gaps = np.maximum(0, start[1:] - until[:-1])
    assert np.all(until[first-1] == w["end"][first-1])
    interior = np.flatnonzero(trans == 3) + 1
    phase = (ix[interior] + PERIOD//2) % PERIOD - PERIOD//2
    near = abs(phase) <= RADIUS
    out = dict(streams=1+int(bool(len(waits))), dropped=stats["dropped"],
               graphs=len(np.unique(w["graph"][first])),
               regions={name:summarize(gaps[trans == i])
                        for i, name in enumerate(("outside", "entry", "exit", "inside"))},
               entry_by_nodes={str(n):summarize(gaps[first[lengths == n]-1]) for n in np.unique(lengths)},
               near_period=int(near.sum()), far_max_ns=int(gaps[interior[~near]-1].max()),
               stalls=[], waits=[])

    def label(j):
        s = labels[w["name"][j]]
        if "embedding" in s:
            return "embedding"
        if "fused_add_rms_norm_max_mul" in s:
            return "fused_add_rms_norm_quant"
        if "abs_clamp_cooperative_mm_div_max" in s:
            return "quant"
        return s

    def sides(j):
        assert until[j-1] == w["end"][j-1]
        return dict(before=label(j-1), after=label(j), gap_ns=int(gaps[j-1]))

    for u in np.flatnonzero(gaps[interior-1] >= REPORT_NS):
        j = interior[u]
        i = np.searchsorted(last, j)
        # Any responder activity, including its answer phase, that intersects the gap.
        overlap = (rows["start"] < start[j]) & (rows["end"] > until[j-1])
        assert not np.any(overlap[ix])
        out["stalls"].append(dict(step=int(i+1), batch=batch[i], node=int(j-first[i]),
                                  nodes=int(lengths[i]), ordinal=int(ix[j]), offset=int(phase[u]),
                                  response=bool(overlap.any()), **sides(j)))

    # Reproduce the longest uncovered portion of each long GPU wait independently.
    long = np.flatnonzero(rows["end"][waits] - rows["start"][waits] >= k.MS)
    assert long.tolist() == [v["cid"] for v in a["long_waits"]]
    for v in a["long_waits"]:
        cid = v["cid"]
        rec = rows[waits[cid]]
        t, end = int(rec["start"]), int(rec["end"])
        assert end - t == v["rsp_wait_ns"]
        js = np.arange(max(1, np.searchsorted(start, t)), np.searchsorted(start, end)+1)
        clipped = np.minimum(start[js], end) - np.maximum(until[js-1], t)
        j = js[clipped.argmax()]
        assert clipped.max() == v["max_gap_ns"]
        assert bool(g[j] and start[j] < end) == v["gap_ends_at_graph"]
        i = np.searchsorted(last, j)
        assert i == ref["reply_steps"][cid]
        entry = j == first[i]
        if entry:
            assert v["gate"] == 804 and start[j+2] <= end <= until[j+2]
        out["waits"].append(dict(cid=cid, step=int(i+1), gate=v["gate"], entry=bool(entry),
                                 reply_ns=ref["reply_ns"][cid], wait_ns=end-t, covered_gap_ns=int(clipped.max()),
                                 before_gap_ns=int(max(until[j-1]-t, 0)), after_gap_ns=int(max(end-start[j], 0)),
                                 **sides(j)))
    return out


def reduce(root, tag, ref):
    run = root / tag
    raw = ["reply_stages.npy"]
    if "activity" in ref:
        raw += ["activity.json", "activity.bin", "names.tsv"]
    stages = np.load(run / "reply_stages.npy")
    assert stages.shape == (ref["challenges"], 12)
    assert np.array_equal(stages[:,0], np.arange(len(stages)))
    assert np.array_equal(stages[:,5]-stages[:,4], ref["commit_wait_ns"])
    mask = stages[:,2] == 804
    row = dict(job_id=ref["meta"]["job_id"], seconds=ref["seconds"], replies=len(stages),
               sources_sha256={s:digest(run/s) for s in raw},
               public_sha256=digest(BASE / f"results/commit_time/{tag}.json"))
    if mask.any():
        row["gate804_reply"] = summarize(np.array(ref["reply_ns"])[mask])
        row["gate804_host_wait"] = summarize((stages[:,6]-stages[:,5])[mask])
    if "activity" in ref:
        row.update(analyze(run, ref))
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    refs = {tag:k.load(BASE / f"results/commit_time/{tag}.json") for tag in ("d1","d2","dq2","dt1")}
    for ref in refs.values():
        for key in ("inputs_digest", "outputs_digest", "unit", "rate_hz"):
            assert ref[key] == refs["dt1"][key]
        assert ref["steps"]["forward"] == refs["dt1"]["steps"]["forward"]
    result = dict(script_sha256=digest(Path(__file__)), parser_sha256=digest(Path(k.__file__)),
                  command="python interrupt_lab/graph_gaps/reduce.py <ARCHIVE> <OUTPUT>",
                  period=PERIOD, radius=RADIUS, report_ns=REPORT_NS,
                  runs={tag:reduce(args.archive, tag, ref) for tag, ref in refs.items()})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
