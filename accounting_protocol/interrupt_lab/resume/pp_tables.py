"""Verify every PP loop replay row and summarize direct interleaved pairs on a CPU."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from method import ROWS, paired, read, spread, tail

PAIRS = (("vllm","vllm"), ("vllm","ahead_8"), ("vllm","pp_loop"), ("ahead_8","pp_loop"),
         ("matched","pp_loop"), ("matched_cut","pp_cut"), ("vllm","pp_cut"), ("vllm","pp_four"))


def check_case(c,p):
    assert c["inputs_exact"] and c["dry_exact"]
    f = c["checks"]
    assert f["partial_exact"] and f["exact"] and f["cuts"]==[2,10,2,2]
    assert np.array_equal(np.cumsum(f["cuts"])*c["ctas"],f["written"])
    assert c["ctas"]==132 and c["progress_bytes"]==2048 and c["steps"]==40
    assert len(c["trials"])==p["trials"] and len(c["timings"])==len(PAIRS)*p["rounds"]
    for i in range(0,len(c["timings"]),len(PAIRS)):
        samples = c["timings"][i:i+len(PAIRS)]
        assert set(PAIRS)=={(t["base"],t["test"]) for t in samples}
        assert np.min([t["ns"] for t in samples])>0
    hits = []
    for trial in c["trials"]:
        rows = trial["events"]
        assert trial["exact"] and len(rows)==len(trial["delays_ns"])==5
        observed = [r for r in rows if r[1]>=0]
        assert observed==rows[:len(observed)] and trial["passes"]==1+sum(r[4] for r in observed)
        for i,(start,wait,gate,ordinal,unfinished,hold) in enumerate(observed,1):
            assert start>=0 and wait>=0 and gate==p["gate_id"] and hold>=p["hold_ns"]
            assert ordinal==i and unfinished==int(i<trial["passes"])
        hits.extend(observed)
    if not p["small"]:
        assert max(t["passes"] for t in c["trials"])>=4
    return hits


def show(*names):
    if not names:
        names = ["gpcheck01","gp01"]
        if (ROWS/"gf01.json").exists():
            names.extend(["gfcheck01","gf01"])
    for name in names:
        row = read(name)
        assert row["complete"]
        m,p = row["meta"],row["plan"]
        assert p["period"]==8 and p["synthetic"]
        assert len(row["cases"])==len(p["shapes"])
        print("PP loop",name,m["job_id"],m["gpu"],m["board"],m["power_cap_w"],"W",
              "reduced" if p["small"] else "full",p["first"],"period",p["period"],"rounds",p["rounds"],
              "trials/shape",p["trials"],"held us",p["hold_ns"]/1e3)
        for case,shape in zip(row["cases"],p["shapes"]):
            assert [case[k] for k in ("name","m","n","k")]==shape
            hits = check_case(case,p)
            print(*shape, "CTA count",case["ctas"],"cuts",case["checks"]["cuts"],"cumulative tiles",
                  case["checks"]["written"],"byte checks passed")
            if p["small"]:
                continue
            print("  ABBA base and test ms, paired % change, medians [quartiles]")
            for base,test in PAIRS:
                ns = [t["ns"] for t in case["timings"] if (t["base"],t["test"])==(base,test)]
                assert np.shape(ns)==(p["rounds"],4)
                a,b,c,d = np.asarray(ns).T / 1e6
                print(f"  {base} {spread((a+d)/2,3)} {test} {spread((b+c)/2,3)}",
                      spread(paired(a+d,b+c),3))
            resumed = [r for r in hits if r[3]>1]
            fired = sum(r[0]>=0 for t in case["trials"] for r in t["events"])
            print("  pass count histogram",dict(sorted(Counter(t["passes"] for t in case["trials"]).items())),
                  "parks / requests issued",len(hits),"/",fired,"resumed parks",len(resumed))
            for label,selected in (("all",hits),("initial",[r for r in hits if r[3]==1]),("resumes",resumed)):
                print(" ",label,"request to park us, median [quartiles], median / p99 / max",
                      spread([r[1]/1e3 for r in selected]),tail([r[1]/1e3 for r in selected],2))


if __name__=="__main__":
    show(*sys.argv[1:])
