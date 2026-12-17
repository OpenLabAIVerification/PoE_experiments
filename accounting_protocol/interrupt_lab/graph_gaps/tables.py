"""Reproduce the CPU gap tables using only public rows."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
data = json.loads((BASE / "results/interrupt_lab/graph_gaps/decode.json").read_text())
if not __debug__:
    raise RuntimeError("run with assertions enabled")
assert hashlib.sha256(Path(__file__).with_name("reduce.py").read_bytes()).hexdigest() == data["script_sha256"]
assert hashlib.sha256((BASE / "commit_time/cpu/kernels.py").read_bytes()).hexdigest() == data["parser_sha256"]
runs = data["runs"]
print("run | job | GPU | cap W | Hz | s | replies | first QKV n | host wait p50/max ms | reply p50/max ms")
for tag, r in runs.items():
    raw = (BASE / f"results/commit_time/{tag}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == r["public_sha256"]
    ref = json.loads(raw)
    m = ref["meta"]
    assert m["job_id"] == r["job_id"] and r["seconds"] == ref["seconds"] and r["replies"] == ref["challenges"]
    if "activity" in ref:
        assert not r["dropped"] and r["regions"]["entry"]["n"] == len(ref["steps"]["step"])
        assert len(r["waits"]) == len(ref["activity"]["long_waits"])
        assert sum(x["n"] for x in r["entry_by_nodes"].values()) == r["regions"]["entry"]["n"]
        assert sum(int(n)*x["n"] for n,x in r["entry_by_nodes"].items()) == (
            r["regions"]["entry"]["n"] + r["regions"]["inside"]["n"])
    rate = ref["rate_hz"] if r["replies"] else 0
    cells = [tag, r["job_id"], m["gpu"], m["power_cap_w"], rate, round(r["seconds"], 3), r["replies"]]
    if "gate804_reply" in r:
        cells.append(r["gate804_reply"]["n"])
        for x in (r["gate804_host_wait"], r["gate804_reply"]):
            cells.append(f'{x["median_ns"]/1e6:.3f}/{x["max_ns"]/1e6:.3f}')
    print(*cells, sep=" | ")
for t in ("d1", "d2"):
    print("dt1 minus", t, "seconds", round(runs["dt1"]["seconds"]-runs[t]["seconds"], 3))
for tag in ("dq2", "dt1"):
    r = runs[tag]
    print(tag, "streams", r["streams"], "worker graphs", r["graphs"], "drops", r["dropped"])
    print("region or nodes | n | >=1 ms | p50 us | p99 us | max us | total s")
    for group, x in {**r["regions"], **r["entry_by_nodes"]}.items():
        print(group, x["n"], x["ge_ms"], *(f'{x[key+"_ns"]/1e3:.3f}' for key in ("median","p99","max")),
              f'{x["total_ns"]/1e9:.6f}', sep=" | ")
    print("within", data["radius"], "of a multiple of", data["period"], r["near_period"],
          "outside max us", r["far_max_ns"]/1e3)
    print("interior gaps >=", data["report_ns"]/1000, "us")
    print("step | batch | node | nodes | ordinal | offset | us | responder active | before | after")
    for s in r["stalls"]:
        print(s["step"], s["batch"], s["node"], s["nodes"], s["ordinal"], s["offset"],
              s["gap_ns"]/1e3, s["response"], s["before"], s["after"], sep=" | ")
r = runs["dt1"]
hits = [w for w in r["waits"] if w["entry"]]
print(len(hits), "graph entries among", len(r["waits"]), "waits >=1 ms. After entry range us",
      *(fn(w["after_gap_ns"] for w in hits)/1e3 for fn in (min,max)))
print("cid | gate | step | reply ms | wait ms | before ms | clipped gap ms | after ms | before | after")
for w in r["waits"]:
    print(w["cid"], w["gate"], w["step"],
          *(f'{w[k+"_ns"]/1e6:.3f}' for k in ("reply", "wait", "before_gap","covered_gap","after_gap")),
          w["before"], w["after"], sep=" | ")
