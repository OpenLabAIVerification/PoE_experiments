"""Screen the earlier event-only decode steps for two necessary conditions for early answers.

The archive has no model dispatch timestamp or complete connector flags.
This measures opportunities, never counterfactual time saved.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2] / "results"
GAPS = json.loads((BASE / "interrupt_lab/graph_gaps/decode.json").read_bytes())["runs"]
HISTORY = BASE / "interrupt_lab/decode_entry/historical.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reduce(archive):
    result = dict(script_sha256=digest(Path(__file__)), runs={},
                  command="python interrupt_lab/decode_entry/history.py --extract <ARCHIVE> <OUTPUT>")
    for tag in ("d1", "d2"):
        path = archive / tag / "reply_stages.npy"
        ref = GAPS[tag]
        assert digest(path) == ref["sources_sha256"]["reply_stages.npy"]
        rows = np.load(path)
        assert rows.shape == (ref["replies"], 12)
        assert np.array_equal(rows[:, 0], np.arange(len(rows)))
        first = rows[rows[:, 2] == 804]
        assert np.all(first[:, 1] == 1) and np.all(first[:, 4] == first[:, 5])
        result["runs"][tag] = dict(job_id=ref["job_id"], cid=first[:, 0].tolist(),
                                   host_wait_ns=(first[:, 6] - first[:, 5]).tolist(),
                                   source_sha256=digest(path))
    return result


def report(data):
    assert data["script_sha256"] == digest(Path(__file__))
    print("run | job | GPU | cap W | Hz | no reset/import | steps | share % | 804 clean/all | "
          "804 >=1ms clean/all | wait p50/max ms")
    for tag in ("d1", "d2"):
        row, ref = data["runs"][tag], GAPS[tag]
        path = BASE / f"commit_time/{tag}.json"
        assert digest(path) == ref["public_sha256"]
        assert row["source_sha256"] == ref["sources_sha256"]["reply_stages.npy"]
        raw = json.loads(path.read_bytes())
        meta, steps = raw["meta"], raw["steps"]
        assert row["job_id"] == ref["job_id"] == meta["job_id"]
        clean = (np.array(steps["reset_slots"]) == 0) & (np.array(steps["incoming"]) == 0)
        # A pending reply naming T has one running step T+1, array index T.
        cid = np.array(row["cid"])
        assert np.all(np.diff(cid) > 0) and cid[0] >= 0 and cid[-1] < ref["replies"]
        ix = np.array(raw["reply_steps"])[cid]
        assert np.all(ix >= 0) and np.all(ix < len(clean))
        w, summary = np.array(row["host_wait_ns"]), ref["gate804_host_wait"]
        assert len(w) == len(cid) == summary["n"] and w.min() > 0 and w.sum() == summary["total_ns"]
        assert w.max() == summary["max_ns"] and np.median(w) == summary["median_ns"]
        assert np.array(raw["reply_ns"])[cid].sum() == ref["gate804_reply"]["total_ns"]
        long = w >= 1_000_000
        assert long.sum() == summary["ge_ms"]
        print(tag, row["job_id"], meta["gpu"], meta["power_cap_w"], raw["rate_hz"], clean.sum(), len(clean),
              f"{clean.mean()*100:.2f}", f"{clean[ix].sum()}/{len(ix)}", f"{clean[ix[long]].sum()}/{long.sum()}",
              f"{np.median(w)/1e6:.3f}/{w.max()/1e6:.3f}", sep=" | ")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", nargs=2, type=Path, metavar=("ARCHIVE", "OUTPUT"))
    args = parser.parse_args()
    if args.extract:
        root, out = args.extract
        obj = reduce(root)
        report(obj)
        with out.open("x") as f:
            print(json.dumps(obj, indent=2), file=f)
    else:
        report(json.loads(HISTORY.read_bytes()))
