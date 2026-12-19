"""Recheck standalone ping-pong measurements on CPU and print paired costs.

One observation for overhead combines eight CUDA-event intervals in a
round, summing four calls per arm. ABBA and BAAB summaries additionally
show the two halves separately. All percentages are relative to stock.

The timing probe measures requests observed by the gate. A request can
race the end of the graph, so also print issued and acknowledged counts.
The "span" subset samples first arrivals throughout the measured duration.
"All" additionally includes the early-arrival stress trials. Internal stops
leave unfinished work. A terminal gate parks after the output is complete.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("POE_INTERRUPT_ROWS", str(HERE.parents[1]/"results/interrupt_lab/interval"))
sys.path.insert(0,str(HERE.parent))
from method import ROWS, paired, read, spread, tail


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def arms(rounds,period):
    """Return one pair of means per round and order, indexed by ABBA or BAAB."""
    groups = {"ABBA":[], "BAAB":[]}
    all_b = []
    for group in rounds:
        block = next(b for b in group if b["period"]==period)
        order,ns = block["order"],block["ns"]
        require(order in ("ABBABAAB","BAABABBA") and len(ns)==8 and min(ns)>0,"bad timing block")
        for i in (0,4):
            tags = order[i:i+4]
            values = np.asarray(ns[i:i+4])
            a,b = (values[[j for j,t in enumerate(tags) if t==arm]] for arm in "AB")
            groups[tags].append([a.mean(),b.mean()])
            all_b.extend(b)
    abba,baab = (np.asarray(g).T for g in groups.values())
    return (abba+baab)/2, abba, baab, float(np.median(all_b))


def check_trials(trials,p):
    hits = []
    for t in trials:
        rows,delays = t["events"],t["delays_ns"]
        require(t["exact"] and len(rows)==len(delays)==5,"incomplete trial")
        observed = [r for r in rows if r[1]>=0]
        require(observed==rows[:len(observed)] and t["passes"]==1+sum(r[4] for r in observed),
                "incorrect number of parks")
        released = 0
        for i,(start,wait,gate,ordinal,unfinished,hold) in enumerate(observed,1):
            require(start>=released+delays[i-1] and gate==p["gate_id"] and hold>=p["hold_ns"],
                    "incorrect timing or gate")
            require(ordinal==i and unfinished==int(i<t["passes"]),"incorrect pass")
            released = start+wait+hold
        for offset,r in enumerate(rows[len(observed):]):
            # Only the very first miss can race the completion of the GEMM.
            require((offset==0 or r[0]==-1) and r[1:]==[-1]*5,"events after a miss")
        hits.extend(observed)
    require(p["small"] or max(t["passes"] for t in trials)>=4,"missing triple interruption")
    return hits


def check_case(c,p):
    periods = p["periods"]
    require(c["inputs_exact"] and c["dry_exact"],"byte mismatch")
    require(set(c["input_sha256"])=={"a","w","sa","sb"} and
            all(len(d)==64 for d in [*c["input_sha256"].values(),c["ref_sha256"]]),"missing hash")
    require(c["ctas"]==132 and c["progress_bytes"]==2048 and c["steps"]==40,"bad dimensions")
    require([check["period"] for check in c["checks"]]==periods,"incomplete forced checks")
    for check in c["checks"]:
        k = check["period"]
        require(check["passes"]==5 and len(check["forced"])==2,"wrong forced pass count")
        for f,cuts in zip(check["forced"],([2+k,2,2,2],[2,2+k,2,2])):
            require(f["partial_exact"] and f["exact"] and f["cuts"]==cuts and
                    np.array_equal(np.cumsum(cuts)*c["ctas"],f["written"]),"forced progress mismatch")
    require(len(c["rounds"])==p["rounds"] and len(c["trials"])==p["trials"],"missing trials")
    for group in c["rounds"]:
        require(sorted(t["period"] for t in group)==[0,*sorted(periods)],"missing timing block")
    stats = {k:arms(c["rounds"],k) for k in [0,*periods]}
    observed = []
    for group in c["trials"]:
        require(sorted(t["period"] for t in group)==sorted(periods),"unmatched intervals")
        kind,frac = group[0]["kind"],group[0]["fraction"]
        waits = group[0]["delays_ns"][1:]
        require(all(30_000<=v<=90_000 for v in waits),"invalid follow-up delay")
        observed.append((kind,frac))
        for t in group:
            scale = stats[t["period"]][3]
            require((t["kind"],t["fraction"])==(kind,frac) and
                    t["delays_ns"]==[round(scale*frac),*waits],"unmatched arrival pattern")
    ne = p["trials"]//3
    ns = p["trials"]-ne
    expected = [("span",j/ns) for j in range(ns)] + [("early",(j+.5)/(ne*6)) for j in range(ne)]
    require(sorted(observed)==sorted(expected),"arrival coverage")
    samples = {}
    for k in periods:
        trials = [t for group in c["trials"] for t in group if t["period"]==k]
        samples[k] = (trials,check_trials(trials,p))
    return stats,samples


def native(k,trials,hits):
    issued = sum(e[0]>=0 for t in trials for e in t["events"])
    hist = dict(sorted(Counter(t["passes"] for t in trials).items()))
    print("  P",k,"parks / issued",len(hits),"/",issued,"pass counts",hist,
          "series with 3+ internal parks",sum(t["passes"]>=4 for t in trials))
    span = [e for t in trials if t["kind"]=="span" for e in t["events"] if e[1]>=0]
    for label,events in (("all",hits),("span",span),
                         ("first",[e for e in hits if e[3]==1]),
                         ("resume",[e for e in hits if e[3]>1]),
                         ("internal",[e for e in hits if e[4]]),
                         ("terminal",[e for e in hits if not e[4]]),
                         ("internal first",[e for e in hits if e[3]==1 and e[4]]),
                         ("internal resume",[e for e in hits if e[3]>1 and e[4]]),
                         ("terminal first",[e for e in hits if e[3]==1 and not e[4]]),
                         ("terminal resume",[e for e in hits if e[3]>1 and not e[4]])):
        us = np.asarray([e[1] for e in events])/1e3
        counts = " / ".join(str(sum(us>=threshold)) for threshold in (200,500,1000))
        print(f"    {label:15} {len(us):4d}   {tail(us,2)}   {counts}")


def check_builds():
    for pilot,timed in (("imcheck01","im01"),("ilcheck01","il01"),("ixcheck02","ix02"),
                        ("itcheck01","it01"),("itcheck01","it02")):
        small,full = read(pilot),read(timed)
        a,b = small["meta"],full["meta"]
        require(small["plan"]["small"] and not full["plan"]["small"],"pilot flags")
        require("compute-sanitizer" in a["command"],"missing pilot")
        for key in ("torch","cuda_runtime","driver","vllm","script_sha256"):
            require(a[key]==b[key],f"changed {key} in {timed}")
        one,two = a["generated_sha256"],b["generated_sha256"]
        require(one["resume"]==two["resume"] and two["initial"].items()<=one["initial"].items(),
                "changed kernel")
        print("Reduced pilot and timing match",pilot,timed,b["command"])
    hashes = {}
    for label in ("im01","il01","it01","ix02","it02"):
        for c in read(label)["cases"]:
            key = c["name"]
            values = c["input_sha256"],c["ref_sha256"]
            require(hashes.setdefault(key,values)==values,"input or reference changed")
    trials = [t for c in read("it02")["cases"] for group in c["trials"] for t in group]
    fired = [r for t in trials for r in t["events"] if r[0]>=0]
    hits = [e for e in fired if e[1]>=0]
    print("it02 all sequences",len(trials),"parks",len(hits),"/",len(fired),
          "misses",len(fired)-len(hits),"internal",sum(e[4] for e in hits),
          "resumed",sum(e[3]>1 for e in hits),"median/p99/max us",tail([e[1]/1e3 for e in hits],3))


def show(*names):
    if not names:
        check_builds()
        names = [path.stem for path in sorted(ROWS.glob("*.json"))
                 if (r:=json.loads(path.read_bytes())).get("complete") and r.get("plan",{}).get("module")]
    require(names,"no matching complete interval rows")
    for name in names:
        row = read(name)
        m,p = row["meta"],row["plan"]
        periods = p["periods"]
        require(row["complete"] and p["synthetic"] and len(set(periods))==len(periods)
                and set(periods)<={2,4,8} and periods,"invalid plan")
        require(set(m["generated_sha256"]["initial"])==set(map(str,periods))
                and len(m["generated_sha256"]["resume"])==64,"missing kernel hashes")
        expected = ([["check",4096,10240,5120]] if p["small"] else
                    [["qkv",8192,10240,5120],["gu",8192,51200,5120]])
        require(p["shapes"]==expected and len(row["cases"])==len(expected),"shape mismatch")
        print(name,m["job_id"],m["gpu"],m["board"],m["power_cap_w"],"W",
              "reduced" if p["small"] else "full",p["module"],p["variant"],"P",periods,
              "rounds",p["rounds"],"series per P per shape",p["trials"],"hold us",p["hold_ns"]/1e3)
        for c,shape in zip(row["cases"],expected):
            require([c[k] for k in ("name","m","n","k")]==shape,"unexpected GEMM")
            stats,samples = check_case(c,p)
            print(*shape,"initial and resume cuts, 5 passes, byte checks passed,",
                  c["ctas"],"CTAs",c["progress_bytes"],"progress bytes")
            if p["small"]:
                continue
            print("  no request, stock ms | test ms | paired % median [quartiles] | ABBA % | BAAB %")
            for k,(both,abba,baab,_) in stats.items():
                label = "vLLM" if k==0 else f"P{k}"
                print(f"  {label:4} {spread(both[0]/1e6,3)} | {spread(both[1]/1e6,3)} |",
                      spread(paired(*both),3),f"| {np.median(paired(*abba)):+.3f} |",
                      f"{np.median(paired(*baab)):+.3f}")
            n = max(1,p["rounds"]//3)
            print("  drift, first vs last",n,"rounds, stock ms, stock % change, paired % change by window")
            for k,(both,*_) in stats.items():
                label = "vLLM" if k==0 else f"P{k}"
                start,end = np.median(both[0,:n])/1e6,np.median(both[0,-n:])/1e6
                changes = paired(*both)
                print(f"  {label:4} {start:.3f} to {end:.3f} ({100*(end/start-1):+.3f}%) |",
                      f"{np.median(changes[:n]):+.3f}% to {np.median(changes[-n:]):+.3f}%")
            print("  request to park us, count, median / p99 / max, counts >= 200 / 500 / 1000 us")
            for k,(trials,hits) in samples.items():
                native(k,trials,hits)
                pct = np.median(paired(*stats[k][0]))
                peak = max(e[1] for e in hits)/1e3
                print(f"    P{k} median {pct:+.3f}%, max {peak:.3f} us,",
                      "under 2%",bool(pct<2),"under 200 us",peak<200)


if __name__=="__main__":
    show(*sys.argv[1:])
