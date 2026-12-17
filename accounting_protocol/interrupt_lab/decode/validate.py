"""Independently verify and summarize an import/new-token sweep or a held-out run, on a CPU."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parents[2]
SIZES = dict(prefill_import={8192,24576,36864},decode_import={8192,12288,16384,24576},
             prefill_new={4831,8192})


def load(p):
    return json.loads(p.read_bytes())


def check(path):
    row = load(path)
    role = row["kind"]
    assert row["match"] and role in SIZES
    meta = row["meta"]
    assert not meta["files_changed_during_run"] and meta["job_id"]
    for name,expected in meta["script_sha256"].items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected, name
    reference = load(BASE/"results/commit_time"/(role[0]+"1.json"))
    assert reference["receipt"] == row["source_receipt"]
    assert reference["kv_bytes"] == row["capacity"]*128*1024
    for field in ("board","gpu","power_cap_w"):
        assert meta[field]==reference["meta"][field]
    sanitizer = load(path.with_name("rcheck01.json"))
    assert sanitizer["match"] and "memcheck" in sanitizer["meta"]["command"]
    for build in row["builds"]:
        assert any(c["imported"]==role.endswith("_import") and c["db"]==build["db"]
                   and c["build"]==build["build"] for c in sanitizer["checks"])
    key = "incoming" if role.endswith("_import") else "forward"
    counts = reference["steps"][key]
    first = {counts.index(size)+1 for size in SIZES[role]}
    holdout = "data_seed" in row
    target = ({i for i,n in enumerate(counts,1) if n} - first) if holdout else first
    assert len(target)==len(row["cases"]) and {c["step"] for c in row["cases"]}==target
    result = defaultdict(list)
    schedules = None
    for c in row["cases"]:
        n=c["rows"]
        assert n==counts[c["step"]-1] and c["scratch_bytes"]==32*n
        current = {(v["db"],v["chunk"]) for v in c["variants"]}
        assert current and len(current)==len(c["variants"]) and (schedules is None or schedules==current)
        schedules=current
        if holdout:
            assert len(current)==1 and 1<=c["runs"]<=n
            if path.stem in ("dh01","ph01","nh01"):
                assert current=={(False,2112)}
        for v in c["variants"]:
            assert v["gates"]==(n+v["chunk"]-1)//v["chunk"]
            assert len(v["abba_ns"])==row["rounds"] and len(v["trials"])==row["trials"]
            changes=[]
            for a,b,d,e in v["abba_ns"]:
                assert min(a,b,d,e)>0
                changes.append(100*(b+d-a-e)/(a+e))
            waits=[]
            for q in v["trials"]:
                if q["gate"]==-1:
                    assert q["park_ns"] is None and q["hold_ns"] is None
                else:
                    assert 1 <= q["gate"] <= v["gates"]
                    assert q["park_ns"]>=0 and q["hold_ns"]>=2_000_000 and q["request_offset_ns"]>=0
                    waits.append(q["park_ns"]/1000)
            result[(v["db"],v["chunk"],n)].append((statistics.median(changes),waits))
    print(path.name,meta["job_id"],role,"holdout" if holdout else "sweep",len(target),"placements",
          row["rounds"],"paired rounds per placement,",row["trials"],"requests per placement")
    print("build, chunk, rows, placements, paired % median [min, max] over placement medians, parks/issued, maximum us")
    for (db,chunk,n),samples in sorted(result.items()):
        costs=[p for p,_ in samples]
        delays=[v for _,d in samples for v in d]
        print("db" if db else "plain",chunk,n,len(samples),
              f"{statistics.median(costs):.2f} [{min(costs):.2f}, {max(costs):.2f}]",
              f"{len(delays)}/{row['trials']*len(samples)}",f"{max(delays):.3f}" if delays else "—")


if __name__=="__main__":
    names = ("di01","pi01","pn01","dh01","ph01","nh01")
    for p in sys.argv[1:] or [BASE/"results/interrupt_lab"/(name+".json") for name in names]:
        check(Path(p))
