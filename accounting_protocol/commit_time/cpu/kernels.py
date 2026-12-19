"""Reduce a private concurrent-kernel trace to timings, symbol counts and every >=1 ms outlier."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export import BASE, evidence, load

sys.path.insert(0, str(BASE / "live"))
from state import Step

# The raw layout in trace.cpp. Keep reduction CPU-only, independent of PyTorch and CUPTI.
DTYPE = np.dtype([(name, "<u8" if name in ("start","end","bytes") else "<u4") for name in
                  "start end bytes name stream graph x y z bx by bz kind".split()])
MS = 1_000_000
LIMITS = [1, 2, 5, 10]


def symbol(text):
    """Keep distinct instantiations using a digest. Publish no demangled source paths."""
    for part in ("FlashAttnFwdSm90", "FlashAttnFwdCombine", "StepCooperative", "PauseCooperative",
                 "cutlass_3x_gemm_sm90_fp8", "GemmUniversal"):
        if part in text:
            return part
    if text.startswith("_Z"):
        text = subprocess.run(["c++filt"], input=text+"\n", text=True, capture_output=True,
                              check=True).stdout.strip()
    text = text.removeprefix("void ")
    name = re.split("[<(]", text, 1)[0].split(" ")[-1]
    if not re.fullmatch(r"[a-zA-Z0-9_:.$]{1,140}", name):
        return "other"
    return name


def read(run):
    stats = load(run / "activity.json")
    assert not any(stats[x] for x in ("invalid", "dropped", "status")), stats
    names = dict(line.split("\t") for line in (run/"names.tsv").read_text().splitlines())
    names = [names[str(i)] for i in range(len(names))]
    rows = np.memmap(run / "activity.bin", dtype=DTYPE, mode="r")
    assert stats["entries"] == len(rows) and rows["name"].max()+1 == len(names)
    rows = rows[np.argsort(rows["start"], kind="stable")]
    assert (rows["end"] > rows["start"]).all() and (rows["start"] > 0).all()
    return rows, names, stats


def attention_counts(run, r):
    # Reconstruct the expected launch schedule independently of the trace.
    # See live/prefill_stop.py, live/cut.py and live/reply_stages.py.
    data = (run/"steps.bin").read_bytes()
    offsets = np.fromfile(run/"index.bin", dtype="<u8")
    assert len(offsets) == len(r["steps"]["step"])+1 and offsets[-1] == len(data)
    for t,(a,b) in enumerate(zip(offsets, offsets[1:]), 1):
        st = Step.decode(t, data[a:b])
        _,sizes = np.unique(st.rows[st.ni:,0], return_counts=True)
        assert st.ni == r["steps"]["incoming"][t-1] and sum(sizes) == r["steps"]["forward"][t-1]
        if r["unit"] == "prefill":
            yield 64*sum((sizes+255)//256)
        else:
            assert (sizes == 1).all()
            batch = next(n for n in [1,2,4,8,*range(16,257,8)] if n>=len(sizes))
            yield 64*((batch+3)//4)


def locate(rows, names, r, attention):
    """Use the step's last ledger reduction as an interval boundary, independent of host clocks."""
    def indices(pattern):
        mask = np.array([pattern in n for n in names])
        if not mask.any():
            return np.empty(0, dtype=np.int64)
        return np.flatnonzero(mask[rows["name"]])

    gates = indices("rsp_commit_gate")
    steps = r["steps"]
    n = len(steps["step"])
    assert len(gates) == n and len(np.unique(rows["stream"][gates])) == 1
    stream = rows["stream"][gates[0]]
    def main(pattern):
        ix = indices(pattern)
        return ix[rows["stream"][ix] == stream]

    chunks, reductions = main("_Z13chunks_kernel"), main("_Z13reduce_kernel")
    assert len(chunks) == n and len(reductions) == 2*n
    a, b = reductions[::2], reductions[1::2]
    assert (rows["x"][chunks] == 96).all() and (rows["x"][a] == 12).all() and (rows["x"][b] == 1).all()
    assert (chunks < a).all() and (a < b).all() and (b[:-1] < gates[1:]).all()
    rec = main("record_kernel")
    imports = np.array(steps["incoming"]) > 0
    assert len(rec) == n+imports.sum()
    last = np.arange(n) + np.cumsum(imports)
    first, new = rec[last - imports], rec[last]
    incoming = first[imports]
    assert (gates < first).all() and (new < chunks).all()
    assert np.array_equal(rows["x"][incoming], np.array(steps["incoming"])[imports])
    assert np.array_equal(rows["x"][new], steps["forward"])
    boundary = rows["end"][b]
    # Kernel starts before or at the last reduction's end correspond to that
    # interval. Sampling after the final ledger is labelled n+1.
    step = (np.searchsorted(boundary, rows["start"], side="left")+1).astype(np.int32)
    assert np.array_equal(step[gates], steps["step"])
    waits, chains, ends = map(indices, ("rsp_wait", "rsp_chain", "rsp_end"))
    assert len(waits) == len(ends) == len(chains) >= r["challenges"]
    assert (waits < chains).all() and (chains < ends).all() and (ends[:-1] < waits[1:]).all()
    response = np.zeros(len(rows), dtype=bool)
    overlap = response.copy()
    if len(waits):
        assert len(np.unique(rows["stream"][waits])) == 1
        rs = rows["stream"][waits[0]]
        assert rs != stream
        response = rows["stream"] == rs
        assert response[chains].all() and response[ends].all()
        # The response graph includes a wait for go. Conservatively flag
        # any overlap with that whole graph, including work before a park.
        next_index = np.searchsorted(rows["end"][ends], rows["start"], side="right")
        starts = np.append(rows["start"][waits], np.iinfo(np.uint64).max)
        overlap = ~response & (rows["end"] > starts[next_index])
    special = dict(imported=incoming, new=new, ledger_chunks=chunks, ledger_reduce12=a, ledger_reduce1=b)
    # Check every 64-slot reset and the two passes of every interruptible
    # projection and attention chunk, using the worker stream's launch order.
    fills = main("_Z4fillI")
    expected = (np.array(steps["reset_slots"]) + 63) // 64
    assert np.array_equal(step[fills], np.repeat(steps["step"], expected))
    pause = main("_Z11gate_kernel")
    flash = main("FlashAttnFwdSm90")
    ingress = (np.array(steps["incoming"]) + r["ingress_chunk"]-1)//r["ingress_chunk"]
    per_step = expected + ingress + attention + 64*(5 if r["unit"]=="prefill" else 4)
    assert np.array_equal(step[pause], np.repeat(steps["step"], per_step))
    if r["unit"] == "prefill":
        def passes(left, right):
            # One gate between the initial launch and its matching resume.
            assert len(left) == len(right) and (left < right).all() and (right[:-1] < left[1:]).all()
            gate_ix = pause[np.searchsorted(pause, left)]
            assert (gate_ix < right).all()
            # A chain executes while the gate is parked. An rsp_wait alone
            # can overlap unfinished work even when no gate is parked yet.
            pos = np.searchsorted(rows["start"][chains], rows["start"][gate_ix])
            nxt = np.append(rows["start"][chains], np.iinfo(np.uint64).max)
            return nxt[pos] < rows["end"][gate_ix]

        start, resume = main("StepCooperative"), main("PauseCooperative")
        assert np.array_equal(step[start], np.repeat(steps["step"], 64*4))
        stopped = passes(start, resume)
        for j,site in enumerate(("qkv","out","gate_up","down")):
            # See live/gemm_gates.py. Four projections per layer in this order.
            special["gemm_" + site] = start[j::4]
            for after, suffix in ((False,""), (True,"_after_pause")):
                ix = resume[j::4][stopped[j::4] == after]
                if len(ix):
                    special["resume_" + site + suffix] = ix
        assert np.array_equal(step[flash], np.repeat(steps["step"], 2*attention))
        stopped = passes(flash[::2], flash[1::2])
        special["fa3_initial"] = flash[::2]
        special["fa3_resume"] = flash[1::2][~stopped]
        if stopped.any():
            special["fa3_resume_after_pause"] = flash[1::2][stopped]
    else:
        mm = main("cutlass_3x_gemm_sm90_fp8")
        assert np.array_equal(step[mm], np.repeat(steps["step"], 64*4))
        for ix in (flash,main("FlashAttnFwdCombine")):
            assert np.array_equal(step[ix], np.repeat(steps["step"], attention))
            assert rows["graph"][ix].all()
        assert rows["graph"][mm].all()
    delta = rows["end"] - rows["start"]
    ledger_span = rows["end"][b] - rows["start"][chunks]
    duration = {label:delta[special[label]].tolist()
                for label in ("imported","new","ledger_chunks","ledger_reduce12","ledger_reduce1")}
    duration["ledger_span"] = ledger_span.tolist()
    duration["commit_span"] = (rows["end"][b] - rows["end"][gates]).tolist()
    return step, response, overlap, special, duration, waits


def summarize(rows, duration, step, ix):
    d = duration[ix]
    j = ix[d.argmax()]
    p = np.percentile(d, [50, 99, 99.99])
    return dict(n=len(ix), graph=int(np.count_nonzero(rows["graph"][ix])),
                median_ns=round(float(p[0]), 1), p99_ns=round(float(p[1]), 1),
                p9999_ns=round(float(p[2]), 1), max_ns=int(d.max()), sum_ns=int(d.sum()),
                ge=[int(np.count_nonzero(d >= ms*MS)) for ms in LIMITS],
                max_interval=int(step[j]), max_grid=[int(rows[k][j]) for k in ("x","y","z")],
                max_block=[int(rows[k][j]) for k in ("bx","by","bz")],
                max_bytes=int(rows["bytes"][j]))


def grouped(keys):
    order = np.argsort(keys, kind="stable")
    values, first = np.unique(keys[order], return_index=True)
    for code, ix in zip(values, np.split(order, first[1:])):
        yield int(code), ix


def reduce(run):
    r = evidence(run)
    rows, names, stats = read(run)
    attention = np.array(list(attention_counts(run, r)))
    step, response, overlap, special, spans, waits = locate(rows, names, r, attention)
    assert not r["meta"]["quiet"] or len(waits) == 0
    if r["unit"] == "decode":
        assert (rows["graph"][~response] != 0).any()
    durations = rows["end"] - rows["start"]
    labels = [symbol(name) for name in names]
    digests = [hashlib.sha256(name.encode()).hexdigest()[:16] for name in names]
    ids = rows["name"].copy()
    for label,ix in special.items():
        labels.append(label)
        hashes = set(digests[i] for i in np.unique(ids[ix]))
        assert len(hashes) == 1
        digests.append(hashes.pop())
        ids[ix] = len(labels)-1
    # Separate CUPTI copies/memsets, graph overlap, and the responder's own stream.
    group = (rows["kind"] != 0).astype(np.uint32)*3 + overlap + 2*response
    labels_by_group = ("worker","overlap","response","memory","memory_overlap","memory_response")
    summary = {}
    for g,ix in grouped(group):
        summary[labels_by_group[g]] = summarize(rows, durations, step, ix)
    keys = group*len(labels) + ids
    variants, rare, positions = [], [], {}
    for key,ix in grouped(keys):
        g, k = divmod(key, len(labels))
        metrics = summarize(rows, durations, step, ix)
        tag = len(variants)
        positions[key] = tag
        variants.append(dict(group=labels_by_group[g], label=labels[k], symbol=digests[k], **metrics))
        for j in ix[durations[ix] >= MS]:
            rare.append([int(j),tag,int(step[j]),int(durations[j])])
    rare.sort()
    assert len(rare) == np.count_nonzero(durations >= MS)
    assert len(rows) == sum(v["n"] for v in variants)
    # The listener answers one nonce at a time. Pair in order only when
    # every reply had exactly one graph launch (no retries or no-op launches).
    # All times in this join are from the same CUPTI clock.
    hits, long_waits = [], []
    if len(waits) == r["challenges"] and not r["responder"]["retries"]:
        simultaneous = np.flatnonzero(overlap)
        stages = np.load(run/"reply_stages.npy")
        for cid,w in enumerate(waits):
            tick = rows["start"][w]
            active = simultaneous[(rows["start"][simultaneous] <= tick) & (rows["end"][simultaneous] > tick)]
            for j in active:
                hits.append(dict(cid=cid, variant=positions[keys[j]], ordinal=int(j), interval=int(step[j]),
                                 duration_ns=int(durations[j]), remaining_ns=int(rows["end"][j]-tick),
                                 rsp_wait_ns=int(durations[w])))
            if durations[w] >= MS:
                # The interval union includes all worker streams and copies,
                # even a parked gate, and excludes the responder itself.
                end = rows["end"][w]
                ix = simultaneous[(rows["start"][simultaneous]<end) & (rows["end"][simultaneous]>tick)]
                x = np.maximum(rows["start"][ix],tick)
                y = np.minimum(rows["end"][ix],end)
                next_start = np.append(x, end)
                covered_until = np.maximum.accumulate(np.insert(y, 0, tick))
                gaps = next_start - np.minimum(next_start, covered_until)
                longest = int(gaps.argmax())
                long_waits.append(dict(cid=cid, gate=int(stages[cid,2]), rsp_wait_ns=int(durations[w]),
                                       worker_activities=len(ix), max_activity_overlap_ns=int(max(y-x,default=0)),
                                       uncovered_ns=int(gaps.sum()), max_gap_ns=int(gaps[longest]),
                                       gap_ends_at_graph=bool(longest<len(ix) and rows["graph"][ix[longest]])))
    print(run.name, r["meta"]["job_id"], r["challenges"], "replies", stats)
    for label, s in summary.items():
        print(label, s["n"], "events", s["graph"], "nodes in graphs", s["ge"], "outliers")
    print(">=1ms by variant, count and max ms")
    for v in variants:
        if v["ge"][0]:
            print(v["group"], v["label"], v["symbol"], v["ge"][0], v["max_ns"]/MS)
    r["activity"] = dict(stats=stats, graph_replies=len(waits), wait_start_overlap=hits, long_waits=long_waits, limits_ms=LIMITS, attention_calls=attention.tolist(),
                         symbol_count=len(names), summary=summary, variants=variants,
                         rare_columns=["ordinal","variant","interval","ns"], rare=rare,
                         commitments_ns=spans, reducer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for run in args.runs:
        r = reduce(run)
        with (args.out/(run.name+".json")).open("x") as f:
            print(json.dumps(r,separators=(",",":"),allow_nan=False),file=f)
