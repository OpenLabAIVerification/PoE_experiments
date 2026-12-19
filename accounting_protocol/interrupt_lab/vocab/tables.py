"""Audit synthetic vocabulary projection measurements without CUDA."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("POE_INTERRUPT_ROWS",str(HERE.parents[1]/"results/interrupt_lab/vocab"))
sys.path.insert(0,str(HERE.parent))
from method import BASE, ROWS, paired, read, spread, tail


def dispatch(row, source):
    batch = Counter(source["steps"]["forward"])
    kernels = {v["symbol"]:v for v in source["activity"]["variants"] if v["label"].startswith("nvjet_")}
    assert row["shape"]==[151936,5120] and row["dtype"]=="torch.bfloat16"
    assert row["source_receipt"]==source["receipt"]
    assert row["stats"]["dropped"]==row["stats"]["invalid"]==row["stats"]["status"]==0
    assert {c["rows"]:c["count"] for c in row["cases"]}==dict(batch)
    hits = Counter()
    for c in row["cases"]:
        mm = c["ops"]["mm"]
        assert mm==c["ops"]["linear"] and mm["match"]
        k = kernels[mm["symbol"]]
        assert mm["grid"]==k["max_grid"] and mm["block"]==k["max_block"]
        hits[k["label"]] += c["count"]
    assert dict(hits)=={v["label"]:v["n"] for v in kernels.values()}
    print(row["meta"]["job_id"], row["dtype"], "vocabulary × hidden", *row["shape"], "bytes",2*np.prod(row["shape"]))
    print("Serving batches",len(batch),sorted(batch.items()),"total",sum(batch.values()))
    print("Standalone dispatches matching recorded symbol, grid and block, weighted by observed batch", dict(hits))


def timing(pairs, rounds):
    ns = np.array([block["ns"] for block in pairs])
    assert ns.shape==(rounds,8) and np.min(ns)>0
    assert all(type(b["reverse_first"])==bool for b in pairs)
    # Both harnesses store indices in ABBA BAAB order.
    a = ns[:,[0,3,5,6]]
    b = ns[:,[1,2,4,7]]
    return a.mean(1)/1e3,b.mean(1)/1e3,paired(a.sum(1),b.sum(1))


def band_check(s,p):
    assert s["stops"][0]==0 and s["stops"][-1]==p["n"]
    assert all(np.diff(s["stops"])>0) and all(s["boundaries"])
    assert s["different"]==0 and s["resume_exact"]
    trials = s["trials"]
    assert len(trials)==p["trials"]+1
    issued = sum(t["request_ns"] is not None for t in trials)
    hits = []
    for t in trials:
        if t["gate"]==-1:
            assert t["wait_ns"] is None
            continue
        assert t["request_ns"]>=0 and t["wait_ns"]>=0 and t["hold_ns"]>=p["hold_us"]*1000
        assert 1<=t["gate"]<len(s["stops"])
        hits.append((t["wait_ns"]/1e3, t["gate"]<len(s["stops"])-1,False))
    return hits,issued


def replay_check(s,p):
    width = s["config"][0]
    assert s["forced_exact"] and s["tiles"]==(p["n"]+width-1)//width
    assert p["module"]=="shared" or p["n"]%width==0
    assert s["cuts"]==[0,s["tiles"]//3,2*s["tiles"]//3,s["tiles"]]
    assert s["extra_bytes"]==4*(256+s["tiles"]) and len(s["trials"])==p["trials"]
    hits = []
    issued = 0
    for t in s["trials"]:
        assert t["exact"] and len(t["events"])==len(t["delays_ns"])==3
        assert all(12000<=delay<=40000 for delay in t["delays_ns"][1:])
        seen = [e for e in t["events"] if e[1]>=0]
        issued += sum(e[0]>=0 for e in t["events"])
        assert t["events"][:len(seen)]==seen
        assert t["passes"]==1+sum(e[4] for e in seen)
        for i,event in enumerate(seen,1):
            start,wait,gate,ordinal,unfinished,hold = event[:6]
            assert len(event)==(8 if p["module"] in ("stride","sparse","shared") else 6)
            if len(event)==8:
                gap,cpu = event[6:]
                assert 0<=gap<=wait and cpu>0
            assert start>=t["delays_ns"][i-1] and wait>=0 and hold>=p["hold_us"]*1000
            assert gate==7 and ordinal==i and unfinished==int(i<t["passes"])
            hits.append((wait/1e3, bool(unfinished),i>1))
    return hits,issued


def summarize(label,row,source,seen):
    p,m = row["plan"],row["meta"]
    check = p["check"]
    assert row["source_receipt"]==source["receipt"] and row["inputs_exact"] and p["synthetic"]
    assert [c["rows"] for c in row["cases"]]==p["sizes"] and set(p["sizes"])<=set(source["steps"]["forward"])
    assert p["k"]==5120 and p["n"]==(37888 if check else 151936)
    print(label,m["job_id"],m["gpu"],m["board"],m["power_cap_w"],"W",m["command"])
    print("N K",p["n"],p["k"],"seed",p["seed"],"rounds",p["rounds"],"trials",p["trials"],
          "hold us",p["hold_us"],"variants",p.get("variants",p.get("groups")))
    if not check:
        print("rows, schedule, stock and test us and paired %, medians [quartiles],",
              "parks/issued, internal, resumed, wait us median/p99/max, count >=100 us")
    for case in row["cases"]:
        size = case["rows"]
        digests = (row["inputs_sha256"],case["ref_sha256"])
        assert seen.setdefault((p["n"],size,p["seed"]),digests)==digests
        stats = {}
        for key,s in case["schedules"].items():
            stats[key] = (replay_check if "module" in p else band_check)(s,p)
            if "module" in p:
                target = 0 if check else np.median([np.asarray(block["ns"])[[1,2,4,7]]
                                                    for block in case["pairs"][key]])
                assert sorted(t["delays_ns"][0] for t in s["trials"])==[
                    round(target*(i/p["trials"])) for i in range(p["trials"])]
        if check:
            continue
        assert set(case["pairs"])==set(stats)|{"control"}
        for key,blocks in case["pairs"].items():
            a,b,d = timing(blocks,p["rounds"])
            common = size,key,spread(a,2),spread(b,2),spread(d,3)
            if key=="control":
                print(*common)
                continue
            hits,issued = stats[key]
            assert 0<len(hits)<=issued
            waits,internal,more = np.asarray(hits).T
            print(*common,f"{len(hits)}/{issued}",int(sum(internal)),int(sum(more)),tail(waits,2),
                  int(sum(waits>=100)))
            if "module" in p:
                s = case["schedules"][key]
                print("  config",s["config"],"tiles",s["tiles"],"bytes",s["extra_bytes"],"initial",
                      tail(waits[more==0],2),"resumed",tail(waits[more==1],2),
                      "paired % first/last 10",spread(d[:10],3),spread(d[-10:],3))


def sender(row):
    """Keep long observations and distinguish missing replies from terminal parks."""
    for key in row["plan"]["variants"]:
        fired = [(c["rows"],i,e) for c in row["cases"]
                 for i,t in enumerate(c["schedules"][key]["trials"])
                 for e in t["events"] if e[0]>=0]
        hits = [(m,i,e) for m,i,e in fired if e[1]>=0]
        m,i,worst = max(hits,key=lambda h:h[2][1])
        slow = [(b,j,e) for b,j,e in hits if e[1]>=100_000]
        print("  sender",key,len(hits),"/",len(fired),"missed",len(fired)-len(hits),
              "wait us median/p99/max",tail([e[1]/1e3 for _,_,e in hits],3),
              ">=100 us",len(slow),"with unfinished tiles",sum(e[4] for _,_,e in slow),
              "by pass",dict(sorted(Counter(e[3] for _,_,e in slow).items())))
        print("    worst batch",m,"trial (zero-based)",i,"pass",worst[3],"unfinished",bool(worst[4]),
              "request after enqueue return us",worst[0]/1e3)
        if len(worst)==8:
            print("    worst wait host gap and CPU us",worst[6]/1e3,worst[7]/1e3,
                  "largest host gap us",max(e[6] for _,_,e in hits)/1e3,
                  ">=100 us with <5 us host gap",sum(e[6]<5000 for _,_,e in slow))
            if len(slow)<=4:
                for b,j,e in slow:
                    print("   >=100 us batch",b,"trial",j,"pass",e[3],"wait, gap, sender CPU us",
                          e[1]/1e3,e[6]/1e3,e[7]/1e3)


def mixture(row,source):
    """Approximate the earlier workload's time mix. Batches do not run concurrently here."""
    counts = Counter(source["steps"]["forward"])
    p = row["plan"]
    assert sorted(p["sizes"])==sorted(counts)
    for key in ["control",*p["variants"]]:
        print("Batch mix",key,"job",row["meta"]["job_id"],"shapes",len(counts),"steps",sum(counts.values()))
        for label,select in (("all",lambda m:True),("held out",lambda m:m not in (2,15,23,27)),
                             ("1-16",lambda m:m<=16),("17-27",lambda m:m>16)):
            totals = np.zeros((2,p["rounds"]))
            typical = np.zeros(2)
            by_batch = []
            parks = []
            fired = steps = 0
            for case in row["cases"]:
                n = case["rows"]
                if not select(n):
                    continue
                a,b,delta = timing(case["pairs"][key],p["rounds"])
                totals += np.asarray([a,b])*counts[n]
                typical += np.median([a,b],axis=1)*counts[n]
                steps += counts[n]
                by_batch.append(np.median(delta))
                if key!="control":
                    hits,issued = replay_check(case["schedules"][key],p)
                    fired += issued
                    parks.extend(hits)
            a,b = totals/steps
            print(" ",label,len(by_batch),"shapes",steps,"steps; weighted mean us by round,",
                  "median [quartiles]",spread(a),spread(b),"change %",spread(paired(a,b),3),
                  "per-shape medians min/max",np.round([min(by_batch),max(by_batch)],3),
                  "shapes below 1%",sum(v<1 for v in by_batch))
            print("   paired % first/last 10",spread(paired(a,b)[:10],3),spread(paired(a,b)[-10:],3))
            print("   weighted per-shape median times us",np.round(typical/steps,2),
                  "change %",round(100*(typical[1]/typical[0]-1),3))
            if not parks:
                continue
            t,inside,more = np.asarray(parks).T
            print("   unweighted parks",len(t),"/",fired,"internal",int(sum(inside)),"resume",int(sum(more)),
                  "wait us median/p99/max",tail(t,3),"at least 100 us",sum(t>=100),
                  "initial",tail(t[more==0],2),"resumed",tail(t[more==1],2))


def ablation():
    small,full = read("vacheck02"),read("va01")
    assert "compute-sanitizer" in small["meta"]["command"]
    for key in ("script_sha256","torch","cuda_runtime","driver","vllm","triton","gate_sha256"):
        assert small["meta"][key]==full["meta"][key]
    for row,other in ((small,read("vlongcheck01")),(full,read("vlong01"))):
        m,p = row["meta"],row["plan"]
        print("Ablation",m["job_id"],m["command"],"rounds",p["rounds"],"warm s",p["warm_s"])
        assert p["check"]==(row is small) and row["inputs_exact"] and p["synthetic"]
        assert row["inputs_sha256"]==other["inputs_sha256"] and row["source_receipt"]==other["source_receipt"]
        assert [c["rows"] for c in row["cases"]]==p["sizes"]==small["plan"]["sizes"]
        same = {c["rows"]:c for c in other["cases"]}
        for case,pilot in zip(row["cases"],small["cases"],strict=True):
            batch = case["rows"]
            ref = same[batch]
            assert case["exact"] and case["ref_sha256"]==ref["ref_sha256"]
            assert case["config"]==ref["schedules"]["k"]["config"]
            assert case["cubin_sha256"]==pilot["cubin_sha256"]
            assert case["cubin_sha256"][1:]==ref["schedules"]["k"]["cubin_sha256"]
            assert set(case["pairs"])=={"stock/control","stock/plain","stock/k","plain/k"}
            for key,blocks in case["pairs"].items():
                a,b,d = timing(blocks,p["rounds"])
                if row is full:
                    print(batch,key,"left / right us",spread(a),spread(b),"change %",spread(d,3))


def main():
    source = json.loads((BASE/"results/commit_time/dq2.json").read_bytes())
    dispatch(read("vid01"),source)
    seen = {}
    for pilot,timed in [("vbcheck01","vb01"),("vtcheck01","vt01"),("vrcheck02","vr01"),
                        ("vscheck01","vs01"),("vmcheck01","vm01"),("vpcheck01","vp01"),
                        ("vallcheck01","vall01"),("vwcheck01","vw01"),("vqcheck01","vq01"),
                        ("vlongcheck01","vlong01"),("vgcheck01","vg01")]:
        small,full = read(pilot),read(timed)
        assert small["plan"]["check"] and not full["plan"]["check"]
        assert "compute-sanitizer" in small["meta"]["command"]
        for key in ("script_sha256","torch","cuda_runtime","driver","vllm","cublas"):
            assert small["meta"][key]==full["meta"][key],(pilot,timed,key)
        assert small["plan"]["sizes"]==full["plan"]["sizes"]
        for c1,c2 in zip(small["cases"],full["cases"],strict=True):
            assert set(c1["schedules"])==set(c2["schedules"])
            if "module" in small["plan"]:
                assert small["meta"]["gate_sha256"]==full["meta"]["gate_sha256"]
                assert small["meta"]["triton"]==full["meta"]["triton"]
                for key in c1["schedules"]:
                    for field in ("cubin_sha256","config"):
                        assert c1["schedules"][key][field]==c2["schedules"][key][field],(timed,key,field)
        summarize(pilot,small,source,seen)
        summarize(timed,full,source,seen)
        if "module" in full["plan"]:
            sender(full)
    brief,extended = read("vall01"),read("vlong01")
    for row in (brief,extended):
        mixture(row,source)
    def kernels(row):
        return {case["rows"]:case["schedules"]["k"]["cubin_sha256"] for case in row["cases"]}
    assert kernels(brief)==kernels(extended)
    print("Both all-size jobs use identical compiled first and resume projections by size,",
          "with different seeds and size orders")
    assert brief["plan"]["seed"]!=extended["plan"]["seed"] and brief["plan"]["sizes"]!=extended["plan"]["sizes"]
    ablation()


if __name__=="__main__":
    main()
