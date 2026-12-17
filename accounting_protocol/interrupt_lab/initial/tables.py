"""Reproduce the row cuts, column cuts and internal ping-pong pauses on CPU."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]/"fast_start")]
from method import paired, read, spread, tail
from tile_tables import counts


def verify_grants(case,t,period):
    encoded = [v for v in t["cluster_counts"] for _ in range(2)]
    steps = case["k"]//128
    tiles = (case["m"]//128)*(case["n"]//128)
    assert len(encoded)==132 and t["exact"]
    assert t["partial_tiles"] == 0 and not t["redone_steps"]
    assert all((~x//steps - 2)%period==0 for x in encoded if x<0)
    for k,v in counts(encoded,steps,tiles).items():
        assert t[k]==v
    if "cut" in t:
        assert t["partial_exact"] and all(x==~(t["cut"]*steps) for x in encoded)
    else:
        assert not t["stopped_ctas"] or t["gate_id"]==7


def split_timing(rounds,variant,plan):
    """Return matched pairs. Keep the two crossover positions adjacent."""
    if "cross" not in plan:
        ns = np.asarray([r[variant] for r in rounds])
        assert ns.shape==(len(rounds),4) and (ns>0).all()
        return ns[:,[0,3]], ns[:,1:3]
    stock,tested = [],[]
    for r in rounds:
        t = r[variant]
        ns = t["ns"]
        assert len(ns)==(8 if plan["cross"] else 4) and min(ns)>0
        assert plan["cross"] or not t["reverse_first"]
        if t["reverse_first"]:
            ns = ns[4:]+ns[:4]
        stock.append([ns[0],ns[3]]+ns[5:7])
        tested.append(ns[1:3]+ns[4:5]+ns[7:8])
    return np.asarray(stock), np.asarray(tested)


def compare(case,plan):
    assert case["input_exact"] and case["dry_exact"]
    if "periods" in plan:
        assert {t["period"] for t in case["forced"]}==set(plan["periods"])
        for t in case["forced"]:
            verify_grants(case,t,t["period"])
        if "variants" in plan:
            variants = plan["variants"]
            assert plan["periods"]==[8] and not set(variants)-{"dynamic",*plan["configs"]}
            assert len(case["forced"])==len(variants)*2
            assert {(t["variant"],t["cut"]) for t in case["forced"]}=={
                (v,cut) for v in variants for cut in (2,10)}
            timed = ["stock",*variants]
        else:
            variants = [f"ahead_{p}" for p in plan["periods"]]
            assert {(t["period"],t["cut"]) for t in case["forced"]}=={
                (p,cut) for p in plan["periods"] for cut in (2,2+p)}
            timed = [*variants,"forced_2"]
        memory = case["memory"]
        assert memory["progress_bytes"]==2048 and memory["mapped_control_bytes"]==16
        assert memory["allocated_bytes"]>=memory["progress_bytes"]
        assert set(memory["replay_allocated_peak_extra"])=={"vllm",*timed}
    else:
        assert case["boundaries_exact"]
        if "split_rows" in case:
            splits, dimension = case["split_rows"], case["m"]
            variants = ["co_step", *splits]
        else:
            splits, dimension = case["split_columns"], case["n"]
            variants = list(splits)
        for v,pieces in splits.items():
            assert sum(pieces)==dimension and min(pieces)>0
            assert len(pieces)==int(v.split("_")[1])
        timed = variants
    rounds = case["rounds"]
    assert len(rounds)==plan["rounds"] and all(set(r)==set(timed) for r in rounds)
    assert len(case["trials"])==len(variants)*(1+plan["requests"])
    for variant in timed:
        stock,tested = split_timing(rounds,variant,plan)
        delta = paired(stock.sum(axis=1),tested.sum(axis=1))
        if variant in ("forced_2","stock"):
            yield variant,stock.flatten()/1e6,tested.flatten()/1e6,delta,[],0
            continue
        ts = [t for t in case["trials"] if t["variant"]==variant]
        assert len(ts)==plan["requests"]+1 and all(t["exact"] for t in ts)
        assert all((t["gate_id"]==-1)==(t["pause_us"] is None) for t in ts)
        hits = [t for t in ts if t["gate_id"]>0]
        assert hits
        assert all(t["held_us"]>=plan["hold_us"] for t in hits)
        if "periods" in plan:
            for t in ts:
                verify_grants(case,t,8 if "variants" in plan else int(variant.split("_")[1]))
        if variant=="co_step" or "periods" in plan:
            assert all(t["gate_id"]==7 for t in hits)
            internal = sum(t["stopped_ctas"]>0 for t in hits)
            assert internal
        else:
            width = len(splits[variant])
            assert all(1<=t["gate_id"]<=width for t in hits)
            internal = sum(t["gate_id"]<width for t in hits)
        yield variant,stock.flatten()/1e6,tested.flatten()/1e6,delta,hits,internal


def show(label):
    r = read(label)
    p,m = r["plan"],r["meta"]
    print(label,m["job_id"],m["gpu"],m["power_cap_w"],"W",p,r["clocks"])
    print("GEMM, schedule, stock ms, gated ms, paired % (medians [quartiles]), parks, internal parks, wait us (p50/p99/max)")
    for case in r["cases"]:
        print(case["name"],"M N K",case["m"],case["n"],case["k"])
        if "memory" in case:
            print("allocation bytes",case["memory"],"forced cuts verified",len(case["forced"]))
        for v,a,b,d,hits,internal in compare(case,p):
            if p.get("cross"):
                base,test = split_timing(case["rounds"],v,p)
                print("  ABBA / BAAB paired %",*(spread(paired(x.sum(1),y.sum(1)))
                      for x,y in zip(np.split(base,2,axis=1),np.split(test,2,axis=1))))
            if not hits:
                kind = "forced continuation" if v=="forced_2" else "stock vs stock"
                print(case["name"],v,spread(a,3),spread(b,3),spread(d),kind)
                continue
            waits = [t["pause_us"] for t in hits]
            print(case["name"], v, spread(a,3),spread(b,3),spread(d),
                  f'{len(waits)}/{p["requests"]+1}',internal,tail(waits))
            if max(waits)>=1000:
                peak = max(hits,key=lambda t:t["pause_us"])
                trigger,returned = peak["trigger_us"],peak["enqueued_us"]
                late = [t["pause_us"] for t in hits if t["trigger_us"]>=t["enqueued_us"]]
                print("  slowest park, us", "wait",peak["pause_us"],"thread cpu",peak["cpu_us"],
                      "request", trigger, "enqueue returned", returned,
                      "parked", round(trigger+peak["pause_us"],3),
                      "park after return",round(trigger+peak["pause_us"]-returned,3),
                      "requests after return",len(late),"wait us",tail(late))
                if "committed_tiles" in peak:
                    inner = [t["pause_us"] for t in hits if t["stopped_ctas"]]
                    print("  slowest park, stopped CTAs",peak["stopped_ctas"],
                          "committed tiles",peak["committed_tiles"],
                          "all internal waits us",tail(inner))
    return r


if __name__=="__main__":
    seen = {}
    for key in sys.argv[1:] or ("icheck01","i01","ixcheck01","ix01","iycheck02","iy01","izcheck01","iz01"):
        row = show(key)
        for c in row["cases"]:
            shape = c["name"],c["m"],c["n"],c["k"]
            hashes = c["input_sha256"],c["output_sha256"]
            assert seen.setdefault(shape,hashes)==hashes
