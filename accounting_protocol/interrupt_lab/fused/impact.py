"""Reweight the isolated, paired prefill measurements to the quiet workload mix."""
from collections import Counter
import json

import numpy as np

from tables import BASE, paired, read, spread, trace


def pair(case, base, candidate, groups):
    def select(batch):
        x, = [v for v in batch if v["base"] == base and v["kernel"] == candidate
              and v["groups"] == groups and v["gated"]]
        return x["ns"]
    a,b,c,d = np.asarray([select(batch) for batch in case["rounds"]]).T
    return np.array([a+d, b+c])/2


def project():
    trace()
    demo = json.loads((BASE/"results/commit_time/pq2.json").read_bytes())
    counts = Counter(demo["steps"]["forward"])
    wall = demo["seconds"]*1e9
    attention, others = (read("fused/"+name) for name in ("prefix01","norm01"))
    assert set(counts) == {x["rows"] for x in attention["cases"]} == {x["rows"] for x in others["cases"]}
    print("Sampled workload", sorted(counts.items()), "steps by new tokens")
    print("Jobs",demo["meta"]["job_id"],attention["meta"]["job_id"],others["meta"]["job_id"])
    variants = demo["activity"]["variants"]

    def original(match, per_step):
        v, = [v for v in variants if match in v["label"]]
        assert v["n"] == per_step*sum(counts.values()) and not v["graph"]
        return v["sum_ns"]

    costs = {}
    # Stock prefix timings include the writer. Count its traced time only once.
    prefix = original("triton_red_fused_1",1) + original("triton_red_fused_4",63)
    prefix += original("reshape_and_cache_flash",64)
    times = sum(counts[c["rows"]]*(pair(c,"stock1","direct",1)+63*pair(c,"stock4","direct",1))
                for c in attention["cases"])
    costs["Q/K + KV"] = prefix, times
    for op, label, calls, groups in [
            ("pack","reciprocal_unsqueeze_view_0",64,2),
            ("norm","reciprocal_unsqueeze_1",64,4),
            ("residual","reciprocal_unsqueeze_3",63,2)]:
        times = sum(counts[c["rows"]]*calls*pair(x,"stock","special",groups)
                    for c in others["cases"] for x in c["ops"] if x["op"] == op)
        costs[op] = original(label, calls), times

    print("Operation | live % | weighted paired change % | estimated change pp | projected share %")
    change = {op:paired(*t) for op,(_,t) in costs.items()}
    delta = {op:np.median(change[op])*s/wall for op,(s,_) in costs.items()}
    total = sum(delta.values())
    for op,(s,_) in costs.items():
        old = 100*s/wall
        print(op, f"{old:.3f}", spread(change[op]), f"{delta[op]:+.3f}",
              f"{(old+delta[op])/(1+total/100):.3f}", sep=" | ")
    print(f"Estimated prefill change with only these substitutions {total:+.3f}%")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    project()
