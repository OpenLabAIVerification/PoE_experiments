"""Reproduce the cross-shape summary from published microbenchmark rows, without CUDA."""
from collections import Counter
import json
import os
import re
import subprocess
import sys

import numpy as np

from method import BASE, HERE, ROWS, paired, read, spread, tail


def fixture():
    """Derive dimensions from the source run and the hash-checked record implementations."""
    holdout = read("ph01")
    pilot = read("rcheck01")
    run = json.loads((BASE/"results/commit_time/p1.json").read_bytes())
    assert pilot["match"] and run["receipt"] == holdout["source_receipt"]
    profile = run["profile"]
    print(profile["model"], profile["quantization"], profile["kv_cache_dtype"], "KV",
          profile["max_num_batched_tokens"], "token budget")
    code = (HERE/"records/staged.cu").read_text()
    def constant(name):
        return int(re.search(rf"\b{name} = (\d+)",code)[1])
    stock = int(re.search(r"record_kernel<<<n, (\d+),", (BASE/"src/b3k.py").read_text())[1])
    assert run["kv_bytes"] == constant("KV_CHUNKS") * 1024 * holdout["capacity"]
    print("Record threads (stock, candidate)",stock,constant("THREADS"),"row KiB (KV, hidden)",
          constant("KV_CHUNKS"),constant("HIDDEN_CHUNKS"),"extra bytes per row",
          sorted({c["scratch_bytes"] // c["rows"] for c in holdout["cases"]}))
    sampler = (HERE/"records/bench.py").read_text()
    fractions = re.search(r"rng.uniform\(([\d.]+),([\d.]+)\)\*median", sampler)
    print("Record request target as % of median", [100*float(v) for v in fractions.groups()])


def record_summary():
    """Each holdout placement carries equal weight, even for variable import counts."""
    print("Record placement holdouts, changes in %, request waits in us")
    total = internal = 0
    pauses = []
    for name in ("ph01","dh01","nh01"):
        row = read(name)
        changes, waits, counts, scratch = [], [], [], []
        stock, tested, early = [], [], 0
        for c in row["cases"]:
            v, = c["variants"]
            assert not v["db"] and v["chunk"] == 2112
            a,b,d,e = np.asarray(v["abba_ns"]).T
            changes.append(np.median(paired(a+e,b+d)))
            stock.append(np.median((a+e)/2e6))
            tested.append(np.median((b+d)/2e6))
            early += sum(1 <= t["gate"] < v["gates"] for t in v["trials"])
            waits.extend(t["park_ns"]/1000 for t in v["trials"] if t["park_ns"] is not None)
            counts.append(c["rows"])
            scratch.append(c["scratch_bytes"])
        n = len(counts)*row["trials"]
        total += n
        internal += early
        pauses += waits
        print(name, row["kind"], len(counts), "placements", sorted(Counter(counts).items()),
              "median [quartiles]", spread(changes), "range", np.round([min(changes), max(changes)],2),
              "parks/attempts", len(waits), "/", n, "median/p99/max",tail(waits),
              "max scratch KiB", max(scratch)/1024, "internal parks", early)
        largest = np.array(counts)==max(counts)
        print("  largest case, rows", max(counts), "placements",sum(largest),
              "median [quartiles] of within-placement medians, milliseconds",
              "stock", spread(np.array(stock)[largest],3), "candidate", spread(np.array(tested)[largest],3))
    print("all parks/attempts",len(pauses),"/",total,"internal",internal,"median/p99/max", tail(pauses))


def sources():
    jobs = set()
    for path in sorted(ROWS.glob("*.json")):
        row = read(path.stem)
        m = row["meta"]
        assert m["job_id"] not in jobs
        jobs.add(m["job_id"])
        print(path.stem, m["job_id"], m["gpu"], m["power_cap_w"],"W", m["command"])


def compare_pilots():
    """The measured build has to match the one exercised at reduced size."""
    for pilot, timed, fields in [
        ("acheck01", "a01", ("selected",)),
        ("aoptcheck01", "aopt01", ("selected","candidates")),
        ("gcheck01", "g01", ("generated_sha256",)),
        ("icheck01", "i01", ("generated_sha256",)),
        ("ixcheck01", "ix01", ("column_sha256",)),
        ("iycheck02", "iy01", ("ahead_sha256","resume_sha256")),
        ("izcheck01", "iz01", ("fixed_sha256","resume_sha256")),
        ("gpcheck01", "gp01", ("generated_sha256",)),
        ("gfcheck01", "gf01", ("generated_sha256",)),
    ]:
        check, full = read(pilot)["meta"], read(timed)["meta"]
        assert check["command"].startswith("compute-sanitizer --tool memcheck ")
        for field in ("script_sha256", "torch", "cuda_runtime", *fields):
            assert check[field] == full[field], (pilot, timed, field)
        print("Matched reduced check and timing", pilot, timed)
    control = read("iz01")
    for label, variant in (("gp01","dynamic"), ("gf01","mma3")):
        row = read(label)
        code = row["meta"]["generated_sha256"]
        assert code["initial"] == control["meta"]["fixed_sha256"][variant]
        assert code["boundary"] == control["meta"]["resume_sha256"]
        assert len(row["cases"]) == len(control["cases"])
        for case, ref in zip(row["cases"], control["cases"]):
            assert case["input_sha256"] == ref["input_sha256"]
            assert case["ref_sha256"] == ref["output_sha256"]
        print("Matched first pass, inputs and reference output", label, variant)


def repeated_summary():
    """Keep actual request-to-park observations separate from replays without a request."""
    for label in ("g01","gp01","gf01"):
        row = read(label)
        events = [event for case in row["cases"] for trial in case["trials"]
                  for event in trial["events"] if event[0] >= 0]
        hits = [event for event in events if event[1] >= 0]
        resumed = [event for event in hits if event[3] > 1]
        print(label, "parks / requests issued",len(hits),"/",len(events),
              "resumed parks",len(resumed), "waits us median/p99/max",
              "all",tail([r[1]/1000 for r in hits],2),
              "on resumption",tail([r[1]/1000 for r in resumed],2))


def detail(script,*args):
    print("\n",script,flush=True)
    subprocess.run([sys.executable,str(HERE/script),*args],check=True,
                   env={**os.environ,"POE_INTERRUPT_ROWS":str(ROWS)})


def main():
    sources()
    fixture()
    compare_pilots()
    record_summary()
    repeated_summary()
    detail("decode/validate.py",*(str(ROWS/(s+".json")) for s in ("pi01","di01","pn01","ph01","dh01","nh01")))
    detail("new_rows/tables.py")
    detail("activation/tables.py",str(ROWS/"acheck01.json"),str(ROWS/"a01.json"))
    detail("activation/optimized_tables.py")
    detail("resume/tables.py")
    detail("initial/tables.py","icheck01","i01","ixcheck01","ix01","iycheck02","iy01","izcheck01","iz01")
    detail("resume/pp_tables.py","gpcheck01","gp01","gfcheck01","gf01")


if __name__ == "__main__":
    main()
