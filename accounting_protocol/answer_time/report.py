"""Build the interactive, self-contained timing report from the public rows."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tables


# Times are integer nanoseconds. No absolute host or GPU clocks.
KEYS = ("cid", "t", "gate", "witness", "gpu", "ready", "host", "pickup_min", "return_min",
        "span", "khz", "max_blocks", "delayed", "extra", "pickup", "ret", "poll_overlap", "witness_runq",
        "armed_wait", "ready_cpu", "launch_time", "launch_cpu", "park_seen")


def series(job, x, width, verifier=None, rate=4):
    columns = [k for k in KEYS if k in x]
    matrix = np.stack([x[k] for k in columns], axis=1)
    return dict(job=job, verifier=verifier, width=width, columns=columns, rows=matrix.tolist(), rate=rate)


def quartiles(x):
    return [float(v) for v in np.percentile(x, [25, 50, 75])]


def recovery(row):
    x = tables.arrays(row)
    result = []
    for cid in np.unique(x["cid"]):
        def index(label):
            i = np.flatnonzero((x["arm"] == label) & (x["cid"] == cid))
            assert np.array_equal(x["block"][i], np.arange(len(i)))
            return i

        baseline = x["gpu"][index("us0")]
        arms = []
        for label in sorted(np.unique(x["arm"]), key=lambda s: int(s[2:])):
            i = index(label)
            diff = baseline-x["gpu"][i]
            arms.append(dict(us=int(label[2:]), rest=quartiles(x["rest"][i]), gpu=quartiles(x["gpu"][i]),
                             change=quartiles(diff), reduced=int((diff > 0).sum())))
        result.append(dict(cid=int(cid), arms=arms, n=len(baseline)))
    return dict(job=row["meta"]["job_id"], cases=result)


def placement(live):
    examples = []
    for tag, row in live.items():
        records = (row["observations"] or {}).get("admission")
        if not records:
            continue
        for values in records["rows"]:
            r = dict(zip(records["columns"], values, strict=True))
            if not (r["late"] and r["first_cid"] >= 0 and r["publish_ns"] > 0):
                continue
            name = str(r["step"]) + "/" + str(r["gid"])
            t = records["examples"][name]
            assert row["ns"]["gate"][r["first_cid"]] == r["gid"]
            examples.append(dict(**r, tag=tag, init=t["init"], finish=t["finish"], position=records["relay"]))
    return examples


def post_commit(row):
    p = row["post"]
    result = []
    for window in p["long"]:
        t = window["step"]
        r = dict(step=t, ns=p["ns"][t-1], ids=window["ids"], times=window["start_ns"])
        if "calls" in p:
            calls = p["calls"]
            query = calls["sites"].index("mem_get_info")
            hit, = [e for e in calls["intervals"] if e[0] == t and e[1] == query]
            r.update(query=hit[2:5])
            r["overlap"] = [w for w in p.get("overlap", []) if w["step"] == t]
        result.append(r)
    return result


def contention(row):
    observed = row["launch_detail"]
    if not observed:
        return []
    samples = []
    for r in observed["overlaps"]:
        if r["wall"] < tables.MS:
            continue
        i = r["cid"]
        phases = []
        for j, t in r["sites"]:
            step, batch, phase, ns, cpu, *_ = observed["intervals"][j]
            phases.append(dict(name=observed["phases"][phase], start=t, wall=ns, cpu=cpu))
        runs = []
        if row.get("allocation"):
            a = row["allocation"]
            for hit in a["overlaps"]:
                if hit["cid"] != i or hit["site"] != 0:
                    continue
                entry, = [v for v in a["records"] if v[0] == hit["step"] and v[2] == 0]
                runs.append(dict(name="Output allocation", start=hit["begin_ns"], wall=entry[4], cpu=entry[5],
                                 reserved=entry[15], alloc=entry[10]))
        samples.append(dict(cid=i, start=r["start"], wall=r["wall"], cpu=row["ns"]["launch_cpu"][i],
                            phases=phases, allocations=runs))
    return samples


def data(root):
    checks, live, repeats = tables.load(root)
    d = {}
    for tag in ("pl2", "pl3", "dl2", "dl3"):
        meta, x, width = tables.original(tag)
        d[tag] = series(meta["meta"]["job_id"], x, width)
    for tag, row in live.items():
        d[tag] = series(row["meta"]["job_id"], tables.arrays(row), row["width_ns"],
                        row["replay"]["meta"]["job_id"], row["rate_hz"])
        d[tag]["post"] = post_commit(row)
        d[tag]["contention"] = contention(row)
        if row.get("allocation"):
            d[tag]["primeSmall"] = row["allocation"]["prime"]
        if "calls" in row["post"]:
            calls = row["post"]["calls"]
            d[tag]["memory"] = [r[3] for r in calls["intervals"] if r[1] == calls["sites"].index("mem_get_info")]
            d[tag]["verifiers"] = sorted({w["verifier"] for w in row["post"].get("overlap", [])})
            d[tag]["starting"] = sorted(v["verifier"] for v in row["post"].get("concurrent", [])
                                         if -5_000_000_000 < v["start_ns"] < v["step_two_ns"])
        if row.get("first_projection"):
            e = row["first_projection"]
            d[tag]["issues"] = dict(e["issues"])
            d[tag]["calls"] = dict(e.get("calls", []))
            d[tag]["hold"] = e.get("hold_us", 0)
            d[tag]["stable"] = [cid for cid, _ in e["issues"] if row["ns"]["park_seen"][cid] == -1]
            if "during_prep" in e:
                d[tag].update(open=e["open"], during=e["during_prep"])
    return dict(runs=d, placement=placement(live), recovery=recovery(repeats["r2d"]) if "r2d" in repeats else None,
                depth=tables.mean_depth(checks).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=tables.ROWS)
    parser.add_argument("--out", type=Path, default=tables.ROWS/"report.html")
    args = parser.parse_args()
    template = Path(__file__).with_name("template.html").read_text()
    assert template.count("@@DATA@@") == 1
    text = json.dumps(data(args.rows), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = template.replace("@@DATA@@", text)
    with args.out.open("x", encoding="utf-8") as out:
        out.write(html)


if __name__ == "__main__":
    main()
