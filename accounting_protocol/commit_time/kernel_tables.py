"""CPU checks for all serving launches including individual CUDA graph nodes."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from tables import BASE, MS, ORDER, ROOT, check_rows, load, spread

TRACES = ("pq2", "dq2", "pt1", "dt1")


def validate(r):
    a = r["activity"]
    stats, variants = a["stats"], a["variants"]
    assert a["reducer_sha256"] == hashlib.sha256(Path(__file__).with_name("cpu").joinpath("kernels.py").read_bytes()).hexdigest()
    assert not any(stats[x] for x in ("invalid","dropped","status"))
    assert stats["entries"] == sum(x["n"] for x in a["summary"].values()) == sum(v["n"] for v in variants)
    assert a["symbol_count"] == len(set(v["symbol"] for v in variants))
    assert a["graph_replies"] >= r["challenges"]
    if r["meta"]["quiet"]:
        assert not a["graph_replies"] and set(a["summary"]) == {"worker", "memory"}
    else:
        assert a["summary"]["response"]["graph"] > 0
    if r["unit"] == "decode":
        assert a["summary"]["worker"]["graph"] > 0
    assert a["limits_ms"] == [1,2,5,10]
    rare = a["rare"]
    assert len(rare) == len(set(v[0] for v in rare)) == sum(v["ge"][0] for v in variants)
    counts, maxima = Counter(), Counter()
    for seq,k,interval,ns in rare:
        assert 0 <= seq < stats["entries"] and 0 <= k < len(variants) and ns >= MS
        assert 1 <= interval <= len(r["steps"]["step"])+1
        for limit in a["limits_ms"]:
            if ns >= limit*MS:
                counts[k,limit] += 1
        maxima[k] = max(maxima[k],ns)
    for i,v in enumerate(variants):
        assert [counts[i,x] for x in a["limits_ms"]] == v["ge"]
        assert 0 < v["median_ns"] <= v["p99_ns"] <= v["p9999_ns"] <= v["max_ns"]
        assert 0 <= v["graph"] <= v["n"]
        assert maxima[i] == (v["max_ns"] if v["max_ns"] >= MS else 0)
    for group,total in a["summary"].items():
        vs = [v for v in variants if v["group"] == group]
        for k in ("n","graph","sum_ns"):
            assert sum(v[k] for v in vs) == total[k]
        assert max(v["max_ns"] for v in vs) == total["max_ns"]
        assert np.array_equal(np.sum([v["ge"] for v in vs],axis=0),total["ge"])
    s = r["steps"]
    n = len(s["step"])
    def count(*labels):
        return sum(v["n"] for v in variants if v["label"] in labels)
    prefill = r["unit"]=="prefill"
    resets = sum((x+63)//64 for x in s["reset_slots"])
    ingress = sum((x+r["ingress_chunk"]-1)//r["ingress_chunk"] for x in s["incoming"])
    attn = sum(a["attention_calls"])
    assert len(a["attention_calls"]) == n
    assert count("fill")==resets and count("rsp_commit_gate")==n
    assert count("gate_kernel") == n*64*(5 if prefill else 4) + resets + ingress + attn
    if prefill:
        for site in ("qkv","out","gate_up","down"):
            assert count("gemm_"+site) == count("resume_"+site,"resume_"+site+"_after_pause") == n*64
        assert count("fa3_initial")==count("fa3_resume","fa3_resume_after_pause")==attn
    else:
        assert count("cutlass_3x_gemm_sm90_fp8")==n*64*4
        assert count("FlashAttnFwdSm90")==count("FlashAttnFwdCombine")==attn
    for key,series in a["commitments_ns"].items():
        assert min(series)>0
        assert len(series)==(np.count_nonzero(s["incoming"]) if key=="imported" else len(s["step"]))
        if key in ("ledger_span","commit_span"):
            continue
        vs = [v for v in variants if v["label"] == key]
        assert sum(v["n"] for v in vs)==len(series)
        assert sum(v["sum_ns"] for v in vs)==sum(series)
        assert max(v["max_ns"] for v in vs)==max(series)
    return a


def summary(name,r,events):
    a = validate(r)
    vs = a["variants"]
    print("\n",name,r["meta"]["job_id"], r["unit"], "quiet" if r["meta"]["quiet"] else "4 Hz",
          r["meta"]["cupti"], a["stats"], a["symbol_count"], "distinct symbols",a["graph_replies"],"response graphs")
    print("vs median event wall (%)",round(100*(r["seconds"]/np.median(
        [x["seconds"] for x in events.values() if x["unit"]==r["unit"]])-1),3))
    kernels = [v for v in vs if not v["group"].startswith("memory")]
    memory = [v for v in vs if v["group"].startswith("memory")]
    for tag,group in [("all kernels",kernels),("all copies and memsets",memory)]:
        print(tag,sum(v["n"] for v in group),"graph nodes",sum(v["graph"] for v in group),
              ">=1/2/5/10ms",np.sum([v["ge"] for v in group],axis=0))
    for label,v in a["summary"].items():
        print(label,v["n"],"graphs",v["graph"],"tails",v["ge"],"max ms",v["max_ns"]/MS)
    print("non-overlap max, excluding import, new, GEMM first passes (ms)",
          max(v["max_ns"] for v in vs if v["group"]=="worker" and v["label"] not in ("imported","new")
              and not v["label"].startswith("gemm_"))/MS)
    print("attention calls",sum(a["attention_calls"]),"with all projections, resets and pauses checked")
    for group in ("worker","overlap","response"):
        for stem in ("gemm_", "resume_", "fa3_", "cutlass_3x", "FlashAttn", "triton_", "nvjet_"):
            subset = [v for v in vs if v["group"]==group and v["label"].startswith(stem)]
            if subset:
                print(group,stem,"count",sum(v["n"] for v in subset),">=1ms",sum(v["ge"][0] for v in subset),
                      "max ms",max(v["max_ns"] for v in subset)/MS)
    resume = [v for v in vs if v["label"].startswith("resume_") and v["label"].endswith("_after_pause")]
    if resume:
        print("GEMM resumes at parked gates",sum(v["n"] for v in resume), ">=1/2/5/10 ms",
              np.sum([v["ge"] for v in resume],axis=0), "max ms",max(v["max_ns"] for v in resume)/MS)
    for h in a["wait_start_overlap"]:
        v = vs[h["variant"]]
        assert v["group"] in ("overlap","memory_overlap") and 0<h["remaining_ns"]<=h["duration_ns"]
        if h["remaining_ns"] >= MS and v["label"] not in ("gate_kernel","rsp_commit_gate"):
            print(">=1ms left when rsp_wait started",h["cid"],v["label"],h["interval"],
                  "kernel ms",h["duration_ns"]/MS,"left ms",h["remaining_ns"]/MS,
                  "wait ms",h["rsp_wait_ns"]/MS,"reply ms",r["reply_ns"][h["cid"]]/MS)
    waits = a["long_waits"]
    if waits:
        assert len(waits) == sum(v["ge"][0] for v in vs if v["label"]=="rsp_wait")
        print("GPU waits >=1 ms",len(waits),"at gate 804",sum(w["gate"]==804 for w in waits),
              "with >=1ms gap to graph node",sum(w["gap_ends_at_graph"] and w["max_gap_ns"]>=MS for w in waits))
        for w in sorted(waits,key=lambda x:-x["rsp_wait_ns"])[:5]:
            print("  long wait",w,"witness ms",r["reply_ns"][w["cid"]]/MS)
    print("per symbol and site, count, graph nodes, >=1/2/5/10 ms, median / p99 / max (us), max interval")
    for v in sorted(vs, key=lambda x:(x["group"],-x["max_ns"])):
        print(v["group"],v["label"],v["symbol"],v["n"],v["graph"],v["ge"],
              *(round(v[k]/1000,3) for k in ("median_ns","p99_ns","max_ns")),v["max_interval"])
    print("commit, CUPTI median [min, max] (us)")
    for k,arr in a["commitments_ns"].items():
        print(k,spread(np.asarray(arr)/1000))
    return kernels, memory


def main():
    pilot = load(ROOT/"pilot04.json")
    print("replay check",pilot["meta"]["job_id"],pilot["stats"],pilot["eager_kernels"],pilot["graph_kernels"])
    assert pilot["matching_roots"] and pilot["eager_kernels"] == 3 and pilot["graph_kernels"] == 9
    events = {k:load(ROOT/(k+".json")) for k in ORDER}
    traces = {k:load(ROOT/(k+".json")) for k in TRACES}
    check_rows(traces)
    kernels, memory = [], []
    for key,r in traces.items():
        ks, mem = summary(key,r,events)
        kernels.extend(ks)
        memory.extend(mem)
    for label,vs in [("kernels",kernels),("memory",memory)]:
        print("all traces",label,"count",sum(v["n"] for v in vs),"graph nodes",sum(v["graph"] for v in vs),
              "at least 1 ms",sum(v["ge"][0] for v in vs))
    changes = {f for r in [pilot,*traces.values()] for f,h in r["meta"]["script_sha256"].items()
               if not (BASE/f).exists() or hashlib.sha256((BASE/f).read_bytes()).hexdigest()!=h}
    print("Changed measurement sources",sorted(changes))


if __name__ == "__main__":
    main()
