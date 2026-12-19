"""Reproduce the commitment timings from the duration-only rows on a CPU."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("POE_COMMIT_ROWS", BASE / "results/commit_time"))
ORDER = ("p1","d1","p2","d2")
MS = 1_000_000


def load(file):
    return json.loads(file.read_bytes())


def check_rows(runs):
    ref = BASE / "results/tails/confirm"
    for name,r in runs.items():
        meta = r["meta"]
        unit = r["unit"]
        tag = "pf1" if unit=="prefill" else "df1"
        demo = load(ref / (tag+".json"))
        detail = load(ref / (tag+".detail.json"))
        assert r["reference_receipt"] == demo["protocol"]["receipt"] == detail["receipt"]
        for k in ("profile","bank","unit"):
            assert r[k] == demo[k]
        for k in ("outputs_digest","inputs_digest"):
            assert r[k] == demo["work"][k]
        for k in ("gpu","board","power_cap_w","responder_sha256","calibration_sha256"):
            assert meta[k] == demo["meta"][k]
        assert not meta["files_changed_during_run"] and meta["memory_policy"]=="bound"
        assert r["rate_hz"] == demo["protocol"]["rate_hz"]
        s = r["steps"]
        assert all(len(v)==demo["work"]["steps"] for v in s.values())
        assert s["step"] == list(range(1, len(s["forward"])+1))
        assert s["forward"] == detail["steps"]["tokens"] and s["reset_slots"] == detail["resets"]["slots"]
        ing = dict(zip(detail["ingress"]["t"],detail["ingress"]["rows"]))
        assert s["incoming"] == [ing.get(t,0) for t in s["step"]]
        for k in ("forward_ns","ledger_ns","stream_ns","host_chain_ns"):
            assert min(s[k]) > 0
        assert np.array_equal(np.array(s["incoming"])>0, np.array(s["incoming_ns"])>0)
        subtotal = sum(np.array(s[k+"_ns"]) for k in ("meta","headers","incoming","between","forward","copy","ledger"))
        assert np.max(np.abs(subtotal-s["stream_ns"])) <= 64
        assert r["warmup_requests"] == demo["warmup_requests"]
        assert len(r["reply_ns"]) == len(r["reply_steps"]) == len(r["commit_wait_ns"]) == r["challenges"]
        assert meta.get("quiet",False) == (r["challenges"]==0)
        assert meta["prime"] == "both" and not r["responder"]["released_before_start"]
        assert r["derived_by"] == hashlib.sha256(Path(__file__).with_name("export.py").read_bytes()).hexdigest()
        print(name, meta["job_id"], unit, len(s["step"]), "steps", r["challenges"], "replies",
              f'{r["seconds"]:.3f} s', "schedule and digests match")
        if r["challenges"]:
            j = int(np.argmax(r["reply_ns"]))
            t = r["reply_steps"][j]
            print("  slowest reply", j, "step", t, "ms", r["reply_ns"][j]/MS,
                  "commit wait", r["commit_wait_ns"][j]/MS, "replies >10 ms", sum(x>10*MS for x in r["reply_ns"]))
            print("  waits after gate", [(a,b/MS) for a,b in zip(r["reply_steps"],r["commit_wait_ns"]) if b])
    print("total steps",sum(len(r["steps"]["step"]) for r in runs.values()),
          "replies",sum(r["challenges"] for r in runs.values()))


def data(r, mask=None):
    s = r["steps"]
    if mask is None:
        mask = np.ones(len(s["step"]), dtype=bool)
    d = {k[:-3]:np.array(v)[mask]/MS for k,v in s.items() if k.endswith("_ns")}
    d["records"] = d["incoming"]+d["forward"]
    d["hash"] = d["records"]+d["ledger"]
    for k in ("records","ledger"):
        d[k+"_pct"] = 100*d[k]/d["stream"]
    return d


def groups(r):
    s = r["steps"]
    f, i = np.array(s["forward"]), np.array(s["incoming"])
    if r["unit"]=="prefill":
        yield "full, no import", (i==0)&(f==8192)
        yield "partial, no import", (i==0)&(f<8192)
    else:
        yield "all, no import", i==0
        yield "one, no import", (i==0)&(f==1)
        yield "peak, no import", (i==0)&(f==27)
    yield "all with import", i>0
    for v in sorted(set(i)-{0}):
        yield f"import {v}", i==v


def spread(values, digits=3):
    return f"{np.median(values):.{digits}f} [{min(values):.{digits}f}, {max(values):.{digits}f}]"


def series(runs, role):
    pair = [r for r in runs.values() if r["unit"]==role]
    a,b = pair
    for k in ("forward","incoming","reset_slots"):
        assert a["steps"][k] == b["steps"][k]
    s = a["steps"]
    print("\n", role, len(pair), "rounds, ms, medians within a run, then median [min,max] across runs")
    print("forward histogram", dict(sorted(Counter(s["forward"]).items())))
    print("incoming histogram", dict(sorted(Counter(s["incoming"]).items())))
    print("metadata reset, headers, imported records, new records, record copy, ledger, stream, CPU, record %, ledger %")
    f = np.array(s["forward"])
    for label,mask in groups(a):
        if not mask.any():
            continue
        d = [data(r,mask) for r in pair]
        print(label, "steps/run", int(mask.sum()), "new range", f[mask].min(), f[mask].max())
        print("  ", "  ".join(spread([np.median(x[k]) for x in d]) for k in
                             ("meta","headers","incoming","forward","copy","ledger","stream","host_chain",
                              "records_pct","ledger_pct")))
        print("   all record kernels",spread([np.median(x["records"]) for x in d]),
              "stream p95",spread([np.percentile(x["stream"],95) for x in d]))
    for k in ("records","ledger","stream","host_chain"):
        print(k, "sum per worker (s)", spread([data(r)[k].sum()/1000 for r in pair]))
    for k in ("records","ledger","hash"):
        print(k, "sum / wall (%)", spread([100*data(r)[k].sum()/1000/r["seconds"] for r in pair]))
    print("ledger (all steps, us)", spread([np.median(data(r)["ledger"])*1000 for r in pair],1))
    for k in ("incoming","forward","stream","ledger","host_chain"):
        print(k, "max ms", spread([data(r)[k].max() for r in pair]),
              ">=1ms", [int((data(r)[k]>=1).sum()) for r in pair])
    print("max stream steps and incoming tokens", [(int(i)+1,s["incoming"][i]) for i in
                                                      [np.argmax(data(r)["stream"]) for r in pair]])
    if role=="prefill":
        previous = load(BASE/"results/tails/confirm/pf1.detail.json")["replies"]
        slow = int(np.argmax(previous["witness"]))
        print("previous longest", previous["cid"][slow], "step", previous["t"][slow],
              "ms", {k:previous[k][slow]/MS for k in ("witness","enqueued","gpu")})
        print("step 6 across runs", {k:spread([data(r)[k][5] for r in pair]) for k in data(a)})
        for r in pair:
            print("step 6", r["steps"]["incoming"][5], r["steps"]["forward"][5],
                  {k:round(v[5],4) for k,v in data(r).items()})
    else:
        for n in (1,8,16,24,27):
            m = (np.array(s["incoming"])==0)&(f==n)
            print("new decode",n,"records, steps/run",sum(m),"us",
                  spread([1000*np.median(data(r,m)["forward"]) for r in pair],1))


def main():
    check = load(ROOT/"check01.json")
    print("Reduced CPU comparison", check["selftest"],check["meta"]["job_id"])
    runs = {name:load(ROOT/(name+".json")) for name in ORDER}
    check_rows(runs)
    r = runs["p1"]
    print(r["meta"]["gpu"],r["meta"]["power_cap_w"],"W", r["profile"]["model"],
          r["rate_hz"],"Hz",r["profile"]["max_num_batched_tokens"],"max forward",
          r["ingress_chunk"],"ingress chunk")
    slots = r["ledger_bytes"]//32
    slot_bytes = r["kv_bytes"]//slots
    print(slots, "slots,", slot_bytes/1024, "KiB KV per token,", r["ledger_bytes"]/2**20, "MiB ledger")
    for n in (1,27,4831,8192,24576,32768,36864,45056):
        print(n,"slots", n*slot_bytes/2**20, "MiB", n*slot_bytes/2**30, "GiB")
    for role in ("prefill","decode"):
        series(runs,role)
    rows = [check,*runs.values()]
    changes = {f for r in rows for f,h in r["meta"]["script_sha256"].items()
               if not (BASE/f).exists() or hashlib.sha256((BASE/f).read_bytes()).hexdigest()!=h}
    print("Changed measurement sources",sorted(changes))


if __name__ == "__main__":
    main()
