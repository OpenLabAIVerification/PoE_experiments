"""Reproduce ordinary and final partial new-token record comparisons on a CPU."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from method import paired, read, spread, tail


def show(sweep="pn01", experiment="pn02", pilot="rcheck01"):
    first, second = read(sweep), read(experiment)
    check = read(pilot)
    assert first["kind"] == second["kind"] == "prefill_new"
    assert first["source_receipt"] == second["source_receipt"]
    assert first["seed"] == second["seed"] and first["capacity"] == second["capacity"]
    assert first["builds"] == [dict(db=False, build=second["build"])]
    assert check["match"] and any(v["build"] == second["build"] and not v["imported"]
                                  for v in check["checks"])
    for row in (first, second):
        m = row["meta"]
        print(m["job_id"], m["board"], m["gpu"], m["power_cap_w"], "W", row["rounds"], "rounds")
    assert [c["rows"] for c in second["cases"]] == [4831, 8192]
    print(sum(c["verified"] for c in second["cases"]), "CPU-checked records")
    for a,b in zip(first["cases"], second["cases"], strict=True):
        n = b["rows"]
        assert a["step"] == b["step"] and a["rows"] == n == b["verified"]
        assert first["match"] and b["stock_exact"] and not b["premature_writes"]
        v, = [v for v in a["variants"] if v["chunk"] == second["chunk"]]
        assert v["gates"] == b["gates"] == -(-n//second["chunk"])
        print("\n", n, "rows, step", b["step"], "chunk", second["chunk"], "gates", b["gates"])
        assert len(v["trials"]) == first["trials"]
        waits = [p["park_ns"]/1000 for p in v["trials"] if p["gate"] > 0]
        print("requests parked", len(waits), "/", first["trials"], "latency µs median / p99 / max", tail(waits, 3))
        print("base → test, each in ms, followed by paired change in µs and percent. Median [quartiles]")

        def compare(left, right, samples, rounds):
            times = np.asarray(samples)
            assert times.shape == (rounds,4)
            x, y = times[:,[0,3]].mean(axis=1), times[:,1:3].mean(axis=1)
            print(left, "→", right, spread(x/1e6, 3), spread(y/1e6, 3),
                  spread((y-x)/1e3), spread(paired(x,y)))

        compare("stock", "gated (sweep)", v["abba_ns"], first["rounds"])
        pairs = (("stock", "staged"), ("staged", "pieces"), ("pieces", "gated"),
                 ("staged", "gated"), ("stock", "gated"))
        series = {pair:[] for pair in pairs}
        for batch in b["abba"]:
            assert sorted((p["base"],p["test"]) for p in batch) == sorted(pairs)
            for p in batch:
                series[p["base"],p["test"]].append(p["ns"])
        for (left,right),times in series.items():
            compare(left,right,times,second["rounds"])


if __name__ == "__main__":
    show()
