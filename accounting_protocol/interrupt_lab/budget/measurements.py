"""Recompute the interruption comparisons from original timing rows on a CPU."""
from collections import Counter
from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
RESULTS = BASE/"results"
LAB = "interrupt_lab/"
TRACES = {"prefill":"pq2","decode":"dq2"}
JOBS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def read(name):
    row = json.loads((RESULTS/(name+".json")).read_bytes())
    m = row.get("meta",{})
    if "job_id" in m:
        JOBS[name] = (m["job_id"],m.get("board","—"))
        assert m.get("power_cap_w",400)==400
    return row


def traces():
    rows = read(LAB+"budget/quiet")
    for role,tag in TRACES.items():
        r = rows[tag]
        assert r["reducer_sha256"]==sha(HERE/"reduce.py")
        assert r["parser_sha256"]==sha(BASE/"commit_time/cpu/kernels.py")
        assert r["source_sha256"]==sha(RESULTS/"commit_time"/(tag+".json"))
        src = read("commit_time/"+tag)
        assert not src["challenges"] and src["unit"]==r["unit"]==role
        assert r["receipt"]==src["receipt"] and src["meta"]["job_id"]==r["job_id"]
        assert round(src["seconds"]*1e9)==r["wall_ns"]
        assert sum(d["n"] for d in r["stages"].values())==src["activity"]["stats"]["entries"]
        assert sum(d["sum_ns"] for d in r["stages"].values())==sum(
            v["sum_ns"] for v in src["activity"]["variants"])
        assert sum(d["exclusive_ns"] for d in r["stages"].values())+r["edge_ns"]+sum(
            d["sum_ns"] for d in r["gaps"].values())==r["wall_ns"]
    return {role:rows[tag] for role,tag in TRACES.items()}


def duration(r,k,full=False):
    d = r["stages"][k]
    return d["full_ns"] if full else d["exclusive_ns"]+d["gate_ns"]


def abba(values):
    a,b,c,d = np.asarray(values).T
    assert np.min([a,b,c,d])>0
    return (a+d)/2,(b+c)/2


def sample(a,b,waits,issued):
    # All times in microseconds, ratios expressed as multiples (1 = parity).
    assert len(a)==len(b) and len(a)>0 and 0<len(waits)<=issued
    return dict(base=np.median(a),test=np.median(b),ratio=b/a,rounds=len(a),
                waits=waits,issued=issued)


def series(trials,again=False):
    fired = [e for t in trials for e in t["events"] if e[0]>=0]
    if again:
        fired = [e for e in fired if e[3]>1]
    return [e[1]/1000 for e in fired if e[1]>=0],len(fired)


def site(name):
    return {"o":"out","gu":"gate_up"}.get(name,name)


def projections():
    old,repeat,fast = {},{},{}
    for c in read("gemm_schedules/timing01")["cases"]:
        if c["m"]!=8192:
            continue
        a,b = abba([x["ms"] for group in c["rounds"] for x in group
                    if x["base"]=="vllm" and x["test"]=="co_step"])
        trials = [t for t in c["trials"] if t["variant"]=="co_step"]
        old[site(c["name"])] = sample(a*1000,b*1000,
            [t["pause_us"] for t in trials if t["gate_id"]>=0],len(trials))
    for c in read(LAB+"g01")["cases"]:
        assert c["m"]==8192
        def pair(base):
            return abba([t["ns"] for t in c["timings"] if (t["base"],t["test"])==(base,"loop")])
        a,b = pair("vllm")
        current,new = pair("co_step")
        m = sample(a/1000,b/1000,*series(c["trials"]))
        m["relative_live"] = new/current
        m["resumed"] = series(c["trials"],True)[0]
        repeat[site(c["name"])] = m
    for c in read(LAB+"interval/it02")["cases"]:
        pairs = []
        for group in c["rounds"]:
            x, = [v for v in group if v["period"]==2]
            pairs.append([np.mean([ns for ns,arm in zip(x["ns"],x["order"]) if arm==label])
                          for label in "AB"])
        a,b = np.array(pairs).T/1000
        trials = [t for group in c["trials"] for t in group]
        assert c["m"]==8192 and all(t["period"]==2 for t in trials)
        m = sample(a,b,*series(trials))
        m["resumed"] = series(trials,True)[0]
        fast[site(c["name"])] = m
    return old,repeat,fast


def activation():
    out = {}
    for c in read(LAB+"aopt01")["cases"]:
        def chosen(t):
            return t["kernel"]=="exact" and t["groups"]==4
        a,b = abba([t["ns"] for g in c["rounds"] for t in g if chosen(t) and t["terminal"]])
        trials = [t for t in c["trials"] if chosen(t)]
        out[c["rows"]] = sample(a/1e3,b/1e3,[t["wait_ns"]/1e3 for t in trials if t["gate"]!=-1],len(trials))
    return out


def records(tag):
    r = read(LAB+tag)
    waits,changes,base,test = [],[],[],[]
    for c in r["cases"]:
        t, = c["variants"]
        assert t["chunk"]==2112 and not t["db"]
        a,b = abba(t["abba_ns"])
        assert len(a)==r["rounds"]
        changes.append(np.median(b/a))
        base.append(np.median(a)/1e3)
        test.append(np.median(b)/1e3)
        waits.extend(q["park_ns"]/1e3 for q in t["trials"] if q["park_ns"] is not None)
    return dict(ratio=np.array(changes),base=np.median(base),test=np.median(test),
                rounds=f'{len(changes)} × {r["rounds"]}',waits=waits,issued=len(changes)*r["trials"])


def attention():
    out = {}
    for c in read("fa3_stop/q32d")["cases"]:
        ratios = c["ratios"]
        ratio = np.array(ratios["combined"])/ratios["bare_uncut"]
        t = c["times_us"]
        host = [v for v in c["native"] if v["name"]=="combined"]
        waits = [v["pause_us"] for v in host if v["pause_us"] is not None]
        trials = [v for v in c["p2"] if v["threads"]==256 and v["name"]=="combined"]
        out[c["keys"]] = dict(base=np.median(t["bare_uncut"]),test=np.median(t["combined"]),
                ratio=ratio, rounds=len(ratio), waits=waits,
                issued=sum(v["trigger_us"] is not None for v in host),
                gpu=[v["park_ns"]/1000 for v in trials if v["park_ns"] is not None
                     and 0<=v["gate"]<len(c["steps"])])
    return out


def head(tag,lo=1,hi=27):
    r = read(LAB+"vocab/"+tag)
    trace = read("commit_time/dq2")
    assert r["source_receipt"]==trace["receipt"]
    freq = Counter(trace["steps"]["forward"])
    assert sorted(freq)==sorted(r["plan"]["sizes"])
    total = np.zeros((2,r["plan"]["rounds"]))
    trials = []
    count = 0
    for c in r["cases"]:
        n = c["rows"]
        if not lo<=n<=hi:
            continue
        ns = np.array([block["ns"] for block in c["pairs"]["k"]])
        total[0] += ns[:,[0,3,5,6]].mean(1)*freq[n]
        total[1] += ns[:,[1,2,4,7]].mean(1)*freq[n]
        count += freq[n]
        trials.extend(c["schedules"]["k"]["trials"])
    return sample(*(total/(count*1000)),*series(trials))


def decode_blocks(trace):
    # Use the same graph padding, dropping the unrepresented 1 and 2.
    # A model-layer result cannot identify attention-only overhead.
    out = []
    for batch,pad in [(3,4),(6,8),(12,16),(20,24),(28,32)]:
        r = read("pause_lab/sweep_decode_cut_d"+str(batch))
        assert pad==r["padded_to"]
        lower = {4:2,8:4,16:8,24:16,32:24}[pad]
        work = sum(ns for size,ns in trace["layer_ns"].items() if lower<int(size)<=pad)
        plain,grouped,both = (r["configs"][k] for k in ("layer","k4c","k4c+gemm"))
        out.append((batch,pad,work,plain,grouped,both))
    return out


def resets(role):
    def matching(prefix):
        for path in sorted((RESULTS/"reset_lab").glob(prefix+"-*.json")):
            if json.loads(path.read_bytes())["meta"]["script_sha256"]["reset_lab/fill.cu"]==sha(BASE/"reset_lab/fill.cu"):
                yield from read("reset_lab/"+path.stem)["measurements"]
    bulk = list(matching("bulk"))
    rates = {source:np.array([v["GBps"] for v in bulk if v["role"]==role and v["method"]==source])
             for source in ("pcie","bf512")}
    excess = {"pcie":[],"bf512":[]}
    for c in matching("chunk"):
        for source in excess:
            v = c["cells"][source+"/64"]
            excess[source].append(np.median(np.array(v["behind"])-v["idle"]))
    assert all(len(v)==6 for v in [*excess.values(),*rates.values()])
    return rates,excess


def challenge():
    tr = read("side_by_side/board")["trials"]
    return [np.array([v["after"]-v["before"] for v in tr
                      if v["part"] is None and v["load"]=="none" and v["variant"]==key])/1e6
            for key in ("chal","p2")]


def replies(tag):
    root = "tails/confirm/" if "f" in tag else "combined/rounds/"
    summary = read(root+tag)
    d = read(root+tag+".detail")
    e = read(root.split("/")[0]+"/endpoints/"+tag)
    assert summary["protocol"]["receipt"]==d["receipt"]==e["receipt"]
    assert d["replies"]["cid"]==e["cid"]
    times = {key:np.array(v)/1e6 for key,v in d["replies"].items()}
    times["inbound"] = np.array(e["request_min_ns"])/1e6
    times["outbound"] = np.array(e["reply_min_ns"])/1e6
    times["slack"] = np.full(len(times["witness"]),e["width_ns"]/1e6)
    assert np.allclose(times["witness"],sum(times[k] for k in
        ("inbound","lock","enqueued","gate_wait","answer","outbound","slack")),rtol=0,atol=1e-8)
    return times,summary["work"]["seconds"]
