"""Reproduce the repeated-resume microbenchmark tables on a CPU."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from method import paired, read, spread, tail

PAIRS = (("vllm","loop"), ("co_step","loop"), ("old_resume","loop_resume"), ("vllm","loop_resume"))


def check_case(case, plan):
    assert case["inputs_exact"] and case["dry_exact"]
    c = case["checks"]
    assert c["partial_exact"] and c["exact"] and c["passes"] == 5
    assert 0 < c["repeated_cut"] < case["steps"]
    completed = np.cumsum(np.array(c["cuts"]) // case["steps"])
    assert np.array_equal(completed*case["ctas"], c["written"])
    assert len(case["trials"]) == plan["trials"]
    assert len(case["timings"]) == plan["rounds"]*len(PAIRS)
    for i in range(0,len(case["timings"]),len(PAIRS)):
        round_ = case["timings"][i:i+len(PAIRS)]
        assert set(PAIRS) == {(t["base"],t["test"]) for t in round_}
        assert np.min([t["ns"] for t in round_]) > 0
    hits = []
    for trial in case["trials"]:
        rows = trial["events"]
        assert trial["exact"] and len(rows) == len(trial["delays_ns"])
        seen = [r for r in rows if r[1]>=0]
        assert seen == rows[:len(seen)]
        assert trial["passes"] == 1+sum(r[4] for r in seen)
        for i,(start,wait,gate,ordinal,unfinished,hold) in enumerate(seen,1):
            assert start>=0 and wait>=0 and gate==plan["gate_id"] and hold>=plan["hold_ns"]
            assert ordinal == i and unfinished == int(i < trial["passes"])
        hits.extend(seen)
    return hits


def summarize(row):
    assert row["complete"]
    m, p = row["meta"], row["plan"]
    assert len(row["cases"]) == len(p["shapes"])
    print("GEMM resume", m["job_id"], m["board"], m["gpu"], m["power_cap_w"], "W",
          "reduced" if p["small"] else "full", "rounds", p["rounds"], "trials/shape", p["trials"],
          "hold us", p["hold_ns"]/1e3)
    hits, trials = [], []
    for case,shape in zip(row["cases"],p["shapes"]):
        assert [case[k] for k in ("name","m","n","k")] == shape
        h = check_case(case,p)
        hits.extend(h)
        trials.extend(case["trials"])
        print(*shape, "CTAs",case["ctas"], "cuts",case["checks"]["cuts"],
              "repeated forced passes",case["checks"]["passes"], "byte checks passed")
        print("  passes histogram",dict(sorted(Counter(t["passes"] for t in case["trials"]).items())),
              "parks",len(h),"wait us median/p99/max",tail([r[1]/1e3 for r in h]),
              "resume waits",tail([r[1]/1e3 for r in h if r[3]>1]))
        if p["small"]:
            continue
        for base,test in PAIRS:
            ns = [t["ns"] for t in case["timings"] if (t["base"],t["test"])==(base,test)]
            assert np.shape(ns)==(p["rounds"],4)
            a,b,c,d = np.asarray(ns).T / 1e6
            print(f"  {test} vs {base}, ms medians [quartiles]",
                  spread((b+c)/2,3), "vs",spread((a+d)/2,3), "paired %",spread(paired(a+d,b+c)))
    resumed = [r for r in hits if r[3]>1]
    fired = sum(r[0]>=0 for t in trials for r in t["events"])
    print("trials",len(trials),"trials with >=3 parks",
          sum(sum(r[1]>=0 for r in t["events"])>=3 for t in trials),
          "max passes",max(t["passes"] for t in trials), "parks / requests issued",len(hits),"/",fired,
          "resumed parks",len(resumed))
    for label,selected in (("all",hits), ("resumes",resumed)):
        print(label,"request to park us, median [quartiles] then median / p99 / max",
              spread([r[1]/1e3 for r in selected]) if selected else "—",tail([r[1]/1e3 for r in selected],2))


def show(check="gcheck01", full="g01"):
    for name in (check,full):
        summarize(read(name))


if __name__=="__main__":
    show(*sys.argv[1:])
