"""Reproduce the commitment measurements on CPU, verifying public rows and source hashes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
os.environ.setdefault("POE_INTERRUPT_ROWS",str(BASE/"results/interrupt_lab/commit_gate"))
from method import paired, read, spread, tail

REFS = {r:json.loads((BASE/f"results/commit_time/{f}.json").read_bytes())
        for r,f in (("prefill","p1"),("decode","d1"))}
ARMS = ("stock","staged")


def arms(c,field):
    # For every round and path, take the mean of its two interleaved calls.
    result = []
    for q in c["quiet"]:
        calls = q["calls"]
        assert len(calls)==4 and q["first"] in ARMS
        x = np.array([a["total_ns"]-a["pass_ns"] if field=="closed" else a[field] for a in calls])
        if q["first"] == "staged":
            x = x[[1,0,3,2]]
        result.append([x[[0,3]].mean(),x[[1,2]].mean()])
    return np.array(result).T


def validate(row):
    assert all(REFS[k]["receipt"]==v for k,v in row["receipts"].items())
    assert row["pages"]==16 and row["page_bytes"]==2**21
    assert row["slots"]==393216 and row["chunk"]==2112
    assert row["lanes"]==4224 and row["rounds_per_lane"]==600
    assert row["matched_outputs_and_chain"] and row["all_response_roots_distinguished"]
    assert row["extra_bytes"]==32*max(c["imports"]+c["new"] for c in row["cases"])
    placements = set()
    replies = []
    for i,c in enumerate(row["cases"]):
        r,j = c["role"],c["source_step"]-1
        assert (r,j) not in placements
        placements.add((r,j))
        for key,label in (("imports","incoming"),("new","forward"),("resets","reset_slots")):
            assert c[key] == REFS[r]["steps"][label][j]
        n = c["imports"]+c["new"]
        assert c["device_digest"] == (n >= 64 and n%32==0)
        assert c["cpu_checks"] == len({0,n-1,c["imports"],max(0,c["imports"]-1)})
        assert len(c["forced_pair"])==2 and all(r["branch"]=="pre" for r in c["forced_pair"])
        replies.extend(c["forced_pair"])
        assert len(c["quiet"])==row["rounds"]
        for k,q in enumerate(c["quiet"]):
            assert q["first"] == ARMS[(i+k)%2]
            assert all(a["total_ns"] > a["pass_ns"] > 0 for a in q["calls"])
        assert len(c["trials"])==row["trials"]+2
        pre = np.median([a["pass_ns"] for q in c["quiet"] for k,a in enumerate(q["calls"])
                         if (k in (0,3))==(q["first"]=="staged")])
        for k,p in enumerate(c["trials"]):
            assert tuple(p) == ARMS[::1 if (i+k)%2==0 else -1]
            target = p["stock"]["target_ns"]
            assert target==p["staged"]["target_ns"]
            if k<row["trials"]:
                assert round(.05*pre)<=target<=round(.90*pre)
            elif k==row["trials"]:
                assert round(.98*pre)<=target<=round(1.02*pre)
            else:
                assert target==-1
            for call in p.values():
                ans = call["reply"]
                replies.append(ans)
                assert call["trigger_ns"]>=target
                if target==-1:
                    assert call["trigger_ns"]==call["pass_ns"] and ans["branch"]=="post"
    assert len(replies)==row["stats"]["replies"]
    assert [a["cid"] for a in replies]==list(range(len(replies)))
    assert sum(a["commit_wait_ns"]>0 for a in replies)==row["stats"]["replies_after_commit"]
    for a in replies:
        assert 0<=a["commit_wait_ns"]<=a["ready_ns"]<a["reply_ns"] and a["gpu_ns"]>0
        if a["branch"]=="pre":
            assert a["pending"] and a["commit_wait_ns"]==0 and a["park_ns"]>=0
        else:
            assert a["branch"]=="post" and a["park_ns"]==-1
    if not row["pilot"]:
        for r,ref in REFS.items():
            assert all((r,j) in placements for j,n in enumerate(ref["steps"]["incoming"]) if n)
        assert all(("decode",j) in placements for j,n in enumerate(REFS["decode"]["steps"]["reset_slots"]) if n)
    print("placements",len(placements),"CPU record checks",sum(c["cpu_checks"] for c in row["cases"]),
          "paired rounds per placement",row["rounds"],"sampled targets",row["trials"],
          "forced pairs",len(placements),"post-gate arrivals",2*len(placements),"stats",row["stats"])


def report(row):
    groups = {}
    for c in row["cases"]:
        kind = "imports" if c["imports"] else "new only"
        if c["role"]=="decode" and not c["imports"] and c["resets"]:
            kind = "new with resets"
        groups.setdefault(c["role"]+" "+kind,[]).append(c)
    print("MiB per metadata array",row["slots"]*32/2**20,"MiB per challenge image",
          row["pages"]*row["page_bytes"]/2**20,"extra digest scratch MiB",row["extra_bytes"]/2**20)
    print("delay targets as % of median staged time to pass: sample 5–90, edge 98–102, post on observed pass")
    print("quiet commitment, µs across placement medians and paired change %")
    print("group | placements | stock | staged | change % | stock after gate | staged after gate | staged after gate max")
    for group,cases in sorted(groups.items()):
        costs = [arms(c,"total_ns") for c in cases]
        closed = [arms(c,"closed") for c in cases]
        after = [a["total_ns"]-a["pass_ns"] for c in cases for q in c["quiet"] for k,a in enumerate(q["calls"])
                 if (k in (0,3))==(q["first"]=="staged")]
        def widths(data):
            return [spread([np.median(x[i])/1000 for x in data],1) for i in range(2)]
        print(group,len(cases),*widths(costs),spread([np.median(paired(*cost)) for cost in costs]),
              *widths(closed),f"{max(after)/1000:.1f}",sep=" | ")
    for upper in (1,4,27):
        sample = [arms(c,"total_ns") for c in groups.get("decode new only",[]) if c["new"]<=upper]
        if sample:
            print("decode no imports or resets, at most",upper,"new rows. Change µs and %",
                  spread([np.median(b-a)/1000 for a,b in sample]),
                  spread([np.median(paired(a,b)) for a,b in sample]))
    print("sampled delays then near-gate and forced late arrivals, µs median / p99 / maximum")
    print("group | arrival | path | n | pre | post waiting | already committed | ready | reply | park | commit wait if waited")
    for group,cases in sorted(groups.items()):
        for phase,indices in (("sample",range(row["trials"])),("edge",[-2]),("post",[-1])):
            for path in ARMS:
                a = [c["trials"][k][path]["reply"] for c in cases for k in indices]
                pre = [m for m in a if m["branch"]=="pre"]
                wait = [m for m in a if m["commit_wait_ns"]]
                def show(xs,key):
                    return tail([z[key+"_ns"]/1000 for z in xs])
                print(group,phase,path,len(a),len(pre),len(wait),sum(not m["pending"] for m in a),
                      show(a,"ready"),show(a,"reply"),show(pre,"park"),show(wait,"commit_wait"),sep=" | ")
    for phase,indices in (("sample",range(row["trials"])),("edge",[-2]),("post",[-1])):
        for path in ARMS:
            a = [c["trials"][k][path]["reply"] for c in row["cases"] for k in indices]
            print(phase,path,"n",len(a),"pre",sum(m["branch"]=="pre" for m in a),
                  "post waiting",sum(m["commit_wait_ns"]>0 for m in a),"ready µs",tail([z["ready_ns"]/1000 for z in a]))
    for key,cases in sorted(groups.items()):
        normal = [c["new"] for c in cases]
        print(key,"new rows",min(normal),max(normal),"imports",min(c["imports"] for c in cases),
              max(c["imports"] for c in cases),"GPU step digests",sum(c["device_digest"] for c in cases))
    print("maximum observed after the final gate across quiet calls, µs")
    for path in ARMS:
        print(path,max((a["total_ns"]-a["pass_ns"])/1000 for c in row["cases"] for q in c["quiet"]
                       for k,a in enumerate(q["calls"]) if (k in (0,3))==(q["first"]==path)))


def weight_decode(row):
    # Replicate a single unfragmented, no-import case of each measured batch
    # size by its frequency in d1. Every reset and import has its own sample.
    ref = REFS["decode"]
    steps = ref["steps"]
    freq = Counter(n for n,imp,rs in zip(steps["forward"],steps["incoming"],steps["reset_slots"])
                   if not imp and not rs)
    cases = [c for c in row["cases"] if c["role"]=="decode"]
    regular = lambda c:not c["imports"] and not c["resets"]
    assert sorted(c["new"] for c in cases if regular(c))==sorted(freq)
    print("decode estimate d1",ref["meta"]["job_id"],ref["seconds"],"s")
    print("policy | steps | µs difference | projected change as % of d1 elapsed")
    for policy in ("all","normal only","imports and resets"):
        n,delta = 0,0.
        for c in cases:
            count = freq[c["new"]] if regular(c) else 1
            if (policy=="normal only" and not regular(c)) or (policy=="imports and resets" and regular(c)):
                continue
            n += count
            a,b = arms(c,"total_ns")
            delta += count*np.median(b-a)
        if policy=="all":
            assert n==len(steps["forward"])
        print(policy,n,f"{delta/1000:+.1f}",f"{delta/1e7/ref['seconds']:+.4f}",sep=" | ")


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",nargs="*",default=["check01","pilot03","check02","pilot04","main01"])
    for name in p.parse_args().rows:
        changed = ["interrupt_lab/commit_gate/bench.py"] if name=="check01" else []
        if name in ("check01","pilot03"):
            changed.append("interrupt_lab/commit_gate/fixture.py")
        original = name in ("check01","pilot03","check02","pilot04","main01")
        sources = ("live/combined.py","live/image.py","live/responder.py") if original else ()
        r = read(name,allow_changed=changed,live_v1=sources)
        if changed:
            assert r["meta"]["script_sha256"][changed[-1]]=="67ce40130f2c7d041fba32fce5d3a570426a5d8423bbb68a466ac64634f1dc8c"
        m = r["meta"]
        print(name,m["job_id"],m["gpu"],m["power_cap_w"],"W",m["command"])
        print("slots, chunk, extra B, lanes, steps, pages, page size B",*(r[k] for k in
              ("slots","chunk","extra_bytes","lanes","rounds_per_lane","pages","page_bytes")))
        if r["check"]:
            assert len(r["cases"])==2 and all(c["precommit_match"] and c["postcommit_match"] for c in r["cases"])
            if changed:
                assert m["script_sha256"][changed[0]]=="d8cc98d8bafe3d5f0bb57a5b5ff32358898e5770e1006d9712a7286d89ebc10d"
        else:
            validate(r)
            report(r)
            if not r["pilot"]:
                weight_decode(r)


if __name__=="__main__":
    main()
