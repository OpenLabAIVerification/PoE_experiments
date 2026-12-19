"""Reproduce synthetic pre-attention comparisons from rows on a CPU. Keep assertions enabled."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from method import BASE, paired, read, spread, tail
sys.path.insert(0,str(HERE.parent/"activation"))
from stock import COMPILE, partition


def literal(filename, name):
    """Read pinned digests from source without importing the GPU stack."""
    for node in ast.parse((HERE/filename).read_text()).body:
        if isinstance(node,ast.Assign) and node.targets[0].id==name:
            return ast.literal_eval(node.value)
    raise ValueError(f"{name} missing from {filename}")


def trace():
    run = json.loads((BASE/"results/commit_time/pq2.json").read_bytes())
    quiet = json.loads((BASE/"results/interrupt_lab/budget/quiet.json").read_bytes())["pq2"]
    assert run["meta"]["job_id"] == quiet["job_id"] and run["receipt"] == quiet["receipt"]
    print("Quiet prefill trace",quiet["job_id"],run["meta"]["gpu"],run["meta"]["power_cap_w"],"W")
    rows = [r for r in run["activity"]["variants"]
            if r["label"].startswith(("triton_","vllm::reshape_and_cache_flash")) and "silu" not in r["label"]]
    assert sum(r["sum_ns"] for r in rows) == sum(quiet["stages"][k]["sum_ns"] for k in ("kv_write","fused"))
    print("Original operations, count, median / p99 / max us, share of elapsed time %")
    for r in rows:
        print(r["label"],r["n"]," / ".join(f"{r[f]/1000:.1f}" for f in ("median_ns","p99_ns","max_ns")),
              f'{100*r["sum_ns"]/quiet["wall_ns"]:.3f}')
    edges = [r for r in rows if "embedding" in r["label"] or r["label"].endswith("fused_add_rms_norm_3")]
    assert len(edges)==2
    print("Embedding and final norm together, elapsed time %",round(100*sum(r["sum_ns"] for r in edges)/quiet["wall_ns"],3))
    window = quiet["spans"]["attention"]["prefix"]
    print("FA3 prefix max us",round(window["max_ns"]/1e3,1))


def check_pair(pilot, timed, script, extra):
    """Match measured sources, binary digests and reduced checks before interpreting timers."""
    jobs = []
    for name,check in ((pilot,True),(timed,False)):
        row = read("fused/"+name)
        p,m = row["plan"],row["meta"]
        assert p["check"] == check and p["simulated_inputs"] and p["sms"]==132
        assert p["groups"]==[1,2,4,8] and p["hold_us"]==2000
        assert [c["rows"] for c in row["cases"]] == ([131] if check else [8192,4831])
        assert (p["rounds"],p["probe_rounds"],p["requests"]) == ((0,0,0) if check else (21,48,32))
        cmd = "compute-sanitizer --tool memcheck --error-exitcode 77 " if check else ""
        cmd += "python -u interrupt_lab/fused/" + script + (" --check" if check else "") + " <OUT>"
        assert m["command"]==cmd
        print(name,m["job_id"],m["gpu"],m["board"],m["power_cap_w"],"W",m["command"])
        print("rounds",p["rounds"],"repetitions",p["reps"],"probes",p["probe_rounds"],"hold us",p["hold_us"])
        jobs.append(row)
    ma,mb = [job["meta"] for job in jobs]
    assert ma["job_id"] != mb["job_id"]
    for field in ("script_sha256","triton","torch","vllm","cuda_runtime","kernels",*extra):
        assert ma[field] == mb[field],field
    print("Matching check and timed builds",ma["torch"],ma["triton"],ma["vllm"])
    return jobs


def metric(case, plan, jobs, choices):
    """Check all schedules and print completion cost separately from gate windows and waits."""
    assert len(case["rounds"]) == plan["rounds"]
    assert len(case["trials"]) == len(jobs)*(plan["requests"]+1)
    assert len(case["intervals"]) == len(jobs)*plan["probe_rounds"]
    key = lambda t:(t["kernel"],t["groups"])
    abba = {v:[] for v in choices}
    for batch in case["rounds"]:
        keys = [(x["base"],*key(x),x["gated"]) for x in batch]
        assert sorted(keys)==sorted(choices)
        for k,r in zip(keys,batch,strict=True):
            assert len(r["ns"])==4 and min(r["ns"])>0
            abba[k].append(r["ns"])
    if not plan["check"]:
        print("Reference, candidate, groups, gated, reference us, candidate us, paired change %")
        print("All timings and paired changes show median [p25, p75]")
        for v,samples in abba.items():
            a,b,c,d = np.asarray(samples).T / 1e3
            print(*v,spread((a+d)/2),spread((b+c)/2),spread(paired(a+d,b+c)))
    print("Schedule, parks/attempts, internal parks, hits by gate, wait us and interval us (median / p99 / max)")
    for job,gates in jobs.items():
        trials = [t for t in case["trials"] if key(t)==job]
        assert len(trials)==plan["requests"]+1
        hits = [t for t in trials if t["gate"]!=-1]
        assert hits and all(1<=t["gate"]<=gates and t["held_ns"]>=1000*plan["hold_us"]
                            and t["wait_ns"]>=0 and t["request_offset_ns"]>=0 for t in hits)
        missed = [t for t in trials if t["gate"]==-1]
        assert all(t["held_ns"] is None and t["wait_ns"] is None for t in missed)
        if plan["check"]:
            continue
        windows = np.asarray([t["ns"] for t in case["intervals"] if key(t)==job])
        assert windows.shape==(plan["probe_rounds"],gates) and np.min(windows)>0
        med = np.median(windows.sum(axis=1))
        expected = [0]+[round(med*(j+0.5)/plan["requests"]) for j in range(plan["requests"])]
        assert sorted(t["delay_ns"] for t in trials)==expected
        print(*job,len(hits),"/",len(trials),sum(t["gate"]<gates for t in hits),
              dict(sorted(Counter(t["gate"] for t in hits).items())),tail([t["wait_ns"]/1000 for t in hits],2),
              tail(windows.flatten()/1000,2),"intervals >=1 ms",np.count_nonzero(windows>=1_000_000))
        if np.max(windows)>=1_000_000:
            print("  windows >=1 ms out of",windows.size,"by trial, gate, us",
                  [(int(i)+1,int(j)+1,round(float(windows[i,j])/1000,2)) for i,j in zip(*np.where(windows>=1_000_000))])
        if gates>job[1]:
            print("  separate KV write including gate us",tail(windows[:,-1]/1000,2))
        if missed:
            print("  missed target ranks, ascending from one",sorted(expected.index(t["delay_ns"])+1 for t in missed),
                  "unissued",sum(t["request_offset_ns"] is None for t in missed))


def validate(row):
    m,p = row["meta"],row["plan"]
    assert p["scales"]==[0.03125,1.0,1.0]
    print("Q/K/V scales",p["scales"])
    assert set(m["kernels"])=={"stock1","stock4","direct","split"}
    for i,(config,h) in literal("qk.py","SELECTED").items():
        k = m["kernels"]["stock"+str(i)]
        assert (k["config"],k["cubin_sha256"],k["worker_compile"])==(config,h,COMPILE)
        assert k["original"] and k["symbol"]=="triton_red_fused_"+str(i)
    for name in ("split","direct"):
        k = m["kernels"][name]
        assert not k["original"] and k["direct"]==(name=="direct") and k["heads"]==8
    for name,k in m["kernels"].items():
        print(name,k["cubin_sha256"])
    jobs = {(name,g):g+int(name!="direct") for name in m["kernels"]
            for g in ([1] if name.startswith("stock") else p["groups"])}
    choices = [(base,name,g,True) for base in ("stock1","stock4") for name,g in jobs
               if not name.startswith("stock") or name==base]
    choices += [(base,name,1,False) for base in ("stock1","stock4") for name in ("split","direct")]
    for case in row["cases"]:
        n = case["rows"]
        assert case["blocks"]==(32 if p["check"] else 24576)
        assert all(case[k+"_exact"] for k in ("input","prefixes","q","k","kv"))
        assert all(re.fullmatch("[0-9a-f]{64}",case[k+"_sha256"]) for k in ("input","q","k","kv"))
        assert case["ends"] == {str(g):[b for _,b in partition(n,g,16)] for g in p["groups"]}
        print("Rows",n,"blocks",case["blocks"],"prefixes, Q, K, whole cache and inputs matched",case["ends"])
        metric(case,p,jobs,choices)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",default="check02")
    parser.add_argument("--timed",default="prefix01")
    args = parser.parse_args()
    trace()
    for data in check_pair(args.check,args.timed,"bench.py",("vllm_extension_sha256","vllm_wrapper_sha256")):
        validate(data)
