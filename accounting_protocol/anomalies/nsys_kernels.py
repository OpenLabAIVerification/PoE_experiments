"""Helpers for Nsight Systems reports of the anomaly runs: export to SQLite, then kernels per NVTX range.

    python anomalies/nsys_kernels.py REPORT.nsys-rep      (prints the tables found; used as a module by the analyses)
"""
import os
import sqlite3
import subprocess
import sys

NSYS = "/usr/local/cuda/bin/nsys"


def sqlite_of(rep):
    db = rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db):
        subprocess.run([NSYS, "export", "--type", "sqlite", "--output", db, "--force-overwrite", "true", rep], check=True,
                       stdout=subprocess.DEVNULL)
    return db


def load(rep):
    """kernels: list of dict(start, end, name, grid, block, graphNodeId); nvtx: list of (start, end, text); memcpy,
    runtime (API) rows if present. Times in ns (one time base for CPU and GPU)."""
    con = sqlite3.connect(sqlite_of(rep))
    cur = con.cursor()
    tabs = {r[0] for r in cur.execute("select name from sqlite_master where type='table'")}
    s = dict(cur.execute("select id, value from StringIds"))
    kcols = [r[1] for r in cur.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
    sel = ["start", "end", "shortName", "demangledName", "gridX", "gridY", "gridZ", "blockX", "streamId", "correlationId"]
    sel += [c for c in ("graphNodeId", "graphId") if c in kcols]
    ks = []
    for r in cur.execute(f"select {', '.join(sel)} from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
        d = dict(zip(sel, r))
        d["name"] = s.get(d.pop("shortName"), "?")
        d["full"] = s.get(d.pop("demangledName"), "?")
        d["grid"] = (d.pop("gridX"), d.pop("gridY"), d.pop("gridZ"))
        ks.append(d)
    nv = []
    if "NVTX_EVENTS" in tabs:
        ncols = [r[1] for r in cur.execute("pragma table_info(NVTX_EVENTS)")]
        tcol = "coalesce(text, (select value from StringIds where id = textId))" if "textId" in ncols else "text"
        nv = [(a, b, t) for a, b, t in cur.execute(f"select start, end, {tcol} from NVTX_EVENTS where end is not null "
                                                   f"order by start")]
    mc = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs:
        mc = [dict(start=a, end=b, bytes=c, kind=k) for a, b, c, k in
              cur.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start")]
    rt = []
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tabs:
        rt = [dict(start=a, end=b, name=s.get(n, "?"), corr=c) for a, b, n, c in
              cur.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start")]
    con.close()
    return dict(kernels=ks, nvtx=nv, memcpy=mc, runtime=rt)


def in_range(items, a, b):
    return [x for x in items if x["start"] >= a and x["end"] <= b]


if __name__ == "__main__":
    d = load(sys.argv[1])
    print({k: len(v) for k, v in d.items()})
    from collections import Counter
    print(Counter(k["name"] for k in d["kernels"]).most_common(20))
    print(d["nvtx"][:5])
