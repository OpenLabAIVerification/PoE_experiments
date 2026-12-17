"""Reconcile the two existing quiet traces with the published CUPTI summaries, on CPU.

The inputs stay private. Only aggregate counts, durations and digests leave the
reducer. A quiet run lets us account for the entire forward stream without
mistaking stalls at a deliberately parked gate for useful work.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE / "commit_time/cpu"))
import kernels

SITES = ("qkv", "out", "gate_up", "down")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(ns):
    assert len(ns) and np.min(ns) >= 0
    return dict(n=len(ns), sum_ns=int(ns.sum()), max_ns=int(ns.max()),
                median_ns=float(np.median(ns)), p99_ns=float(np.percentile(ns, 99)),
                ms=int(np.sum(ns >= 1_000_000)))


def classify(a, names, run, public):
    attention = np.array(list(kernels.attention_counts(run, public)))
    step, response, overlap, special, spans, waits = kernels.locate(a, names, public, attention)
    assert not (len(waits) or response.any() or overlap.any())
    assert public["activity"]["commitments_ns"] == spans
    assert np.unique(a["stream"]).size == 1
    pre = public["unit"] == "prefill"
    labels = [kernels.symbol(text) for text in names]
    ids = a["name"]

    def find(prefix):
        return np.flatnonzero(np.array([s.startswith(prefix) for s in labels])[ids])

    # Assign every launch once. The existing reducer has verified four
    # projection calls per layer, the paired resumes, step and ledger order.
    classes = ["other"]
    group = np.zeros(len(a), dtype=np.int16)

    def assign(key, ix):
        if key not in classes:
            classes.append(key)
        assert not group[ix].any(), key
        group[ix] = classes.index(key)

    for label, ix in special.items():
        if label.startswith("gemm_"):
            label = label.removeprefix("gemm_")
        elif label.startswith("resume_"):
            label = label.removeprefix("resume_")
        elif label.startswith("fa3_"):
            label = "attention"
        elif label.startswith("ledger_"):
            label = "ledger"
        assign(label, ix)
    if not pre:
        mm = find("cutlass_3x_gemm_sm90_fp8")
        for i, site in enumerate(SITES):
            assign(site, mm[i::4])
        assign("attention", find("FlashAttnFwd"))
    for label, prefix in (("reset","fill"), ("reset_meta","lin_entries"),
                          ("head","nvjet_"), ("kv_write","vllm::reshape_and_cache_flash"),
                          ("commit_gate","rsp_commit_gate"), ("gates","gate_kernel")):
        assign(label, find(prefix))
    for idx, label in enumerate(labels):
        if label.startswith("triton_"):
            assign("silu" if "silu_slice" in label else "fused", np.flatnonzero(ids == idx))
    # One page is 16 KV tokens. All large H2D transfers between gates
    # must sum to the announced import at EACH step, not just in total.
    incoming = np.flatnonzero((a["bytes"] >= 2**21) & (a["kind"] != 0))
    assert all(labels[j] == "memcpy_1" for j in np.unique(ids[incoming]))
    assert (a["bytes"][incoming] % (2**21) == 0).all()
    tokens = np.bincount(step[incoming], a["bytes"][incoming]/131072,
                         minlength=len(attention)+1)[1:]
    assert np.array_equal(tokens, public["steps"]["incoming"])
    assign("ingress", incoming)
    gate = find("gate_kernel")
    commit = find("rsp_commit_gate")
    head = find("nvjet_")
    embed = find("triton_red_fused__to_copy_abs_clamp_cooperative_mm_div_embedding")
    assert len(embed) == len(commit) == len(head) and (head+1 == commit).all()
    assert (embed < head).all() and (commit[:-1] < embed[1:]).all()
    # Include metadata/header copies up to the ledger and the final D2H
    # root copy. CPU commitment work is outside this classification.
    commit_end = special["ledger_reduce1"]+1
    assert (a["bytes"][commit_end] == 32).all()
    committed = np.zeros(len(a), dtype=np.int32)
    committed[commit+1] = 1
    committed[commit_end+1] = -1
    assign("commit_io", np.flatnonzero((committed.cumsum() > 0) & (group == 0)))
    assign("io", np.flatnonzero((a["kind"] != 0) & (group == 0)))
    # Treat projection / attention gates as part of the corresponding
    # block for the projection model. Keep the actual gate cost separate.
    owner = group[gate-1]
    by_owner = {classes[j]: gate[owner == j] for j in np.unique(owner)}
    assert set(by_owner) == {"attention","ingress","reset",*SITES}
    for k in SITES:
        assert len(by_owner[k]) == 64*len(embed)
    assert len(by_owner["ingress"]) == sum((tokens+255)//256)
    assert len(by_owner["attention"]) == sum(attention)+64*len(embed)*int(pre)
    return classes, group, by_owner, embed, commit, commit_end, step


def reduce_trace(root, key):
    run = root/key
    source = BASE / "results/commit_time" / (key+".json")
    public = kernels.load(source)
    assert public["meta"]["quiet"] and public["challenges"] == 0
    assert kernels.load(run/"summary.json")["protocol"]["receipt"] == public["receipt"]
    a,names,info = kernels.read(run)
    assert info == public["activity"]["stats"]
    classes,group,owners,embed,commit,commit_end,step = classify(a,names,run,public)
    start, end = a["start"].astype(np.int64), a["end"].astype(np.int64)
    assert (end[1:] >= end[:-1]).all()
    ns = end-start
    # Some graph nodes overlap slightly. Assign the overlap to the earlier
    # launch, counting the later node only after the previous node ended.
    gap = np.r_[0,start[1:]-end[:-1]]
    exclusive = ns+np.minimum(gap,0)
    assert min(exclusive) >= 0
    assert sum(v["sum_ns"] for v in public["activity"]["variants"]) == ns.sum()
    wall = round(public["seconds"]*1e9)
    edges = int(wall-(end[-1]-start[0]))
    assert edges >= 0
    data = {}
    full = np.array(public["steps"]["forward"]+[0])[step-1] == 8192
    for j,key2 in enumerate(classes):
        ix = np.flatnonzero(group == j)
        g = owners.get(key2, np.array([],dtype=int))
        data[key2] = dict(stats(ns[ix]), exclusive_ns=int(exclusive[ix].sum()),
                          gate_ns=int(exclusive[g].sum()), gates=len(g),
                          full_ns=int(exclusive[ix[full[ix]]].sum()+exclusive[g[full[g]]].sum()))
    assert data["gates"]["exclusive_ns"] == sum(d["gate_ns"] for d in data.values())
    # Find the active layer cost by actual decode batch. A whole-layer
    # comparison includes the four projection gates and grouped FA3 gates.
    # Do not apply a layer ratio solely to the attention kernel.
    batches = {}
    if key=="dq2":
        layer_keys = (*SITES,"attention","silu","fused","kv_write")
        layer = np.isin(group,[classes.index(k) for k in layer_keys])
        for k in (*SITES,"attention"):
            layer[owners[k]] = True
        sizes = np.array(public["steps"]["forward"]+[0])[step[layer]-1]
        times = np.bincount(sizes,exclusive[layer])
        assert times[0]==0 and times.sum()==sum(data[k]["exclusive_ns"]+data[k]["gate_ns"] for k in layer_keys)
        batches = {str(n):int(times[n]) for n in range(1,len(times))}
    gaps = {}
    positions = np.flatnonzero(gap > 0)
    for name,left,right in (("forward",embed,commit),("commit",commit,commit_end)):
        # Left end exclusive, right end inclusive. Test the surrounding
        # launch positions to avoid assigning a scheduler gap to a forward.
        use = np.searchsorted(left, positions, side="left") > np.searchsorted(right, positions, side="left")
        gaps[name] = stats(gap[positions[use]])
        positions = positions[~use]
    gaps["other"] = stats(gap[positions])
    assert int(exclusive.sum())+sum(t["sum_ns"] for t in gaps.values())+edges == wall
    # A span includes all intervening kernels and submission gaps. Do not
    # span step boundaries. The very first span starts at the embedding.
    # A running interruptible kernel may shorten a wait within that span.
    by_end = {k:v for k,v in owners.items() if k not in ("ingress","reset")}
    by_end["head"] = commit
    checkpoints = np.sort(np.concatenate(list(by_end.values())))
    pos = np.searchsorted(checkpoints,embed)
    begin = np.r_[0,end[checkpoints[:-1]]]
    begin[pos] = start[embed]
    assert (checkpoints[np.r_[pos[1:],len(checkpoints)]-1] == commit).all()
    spans = {}
    for site,ix in by_end.items():
        rank = np.searchsorted(checkpoints,ix)
        elapsed = start[ix]-begin[rank]
        # Separate the preceding work from the final GEMM or attention.
        prior = ix-1
        if key=="pq2" and site=="attention":
            # The extra layer gate follows the masked FA3 resume.
            prior = np.where(a["name"][prior] == a["name"][owners["attention"][0]+1],ix,prior)
        if key=="dq2" and site=="attention":
            prior -= 1  # main FA3 and combine form a single operation
        prefix = np.maximum(0,start[prior]-begin[rank])
        spans[site] = dict(total=stats(elapsed), prefix=stats(prefix))
    # For ingress count all contiguous copies up to each gate, even when
    # one group consists of multiple discontiguous pages in the pool.
    copies = np.flatnonzero(group == classes.index("ingress"))
    split = np.cumsum(np.r_[True,np.diff(copies)>1])-1
    first = copies[np.r_[True,np.diff(split)>0]]
    last = copies[np.r_[np.diff(split)>0,True]]
    assert np.array_equal(last+1,owners["ingress"])
    assert (np.add.reduceat(a["bytes"][copies],np.flatnonzero(np.r_[True,np.diff(split)>0]))<=256*131072).all()
    spans["ingress"] = dict(total=stats(start[last+1]-start[first]))
    reset = owners["reset"]
    spans["reset"] = dict(total=stats(start[reset]-start[reset-1]))
    return dict(job_id=public["meta"]["job_id"],receipt=public["receipt"],unit=public["unit"],
                layer_ns=batches,
                source_sha256=digest(source), reducer_sha256=digest(Path(__file__)),
                parser_sha256=digest(Path(kernels.__file__)), wall_ns=wall,
                overlapping_ns=int(ns.sum()-exclusive.sum()),edge_ns=edges,
                stages=data,gaps=gaps,spans=spans)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    result = {k:reduce_trace(args.trace_root,k) for k in ("pq2","dq2")}
    with args.out.open("x") as f:
        print(json.dumps(result,indent=2,allow_nan=False),file=f)
