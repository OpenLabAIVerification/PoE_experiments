"""Copy live runs' rows into results: the summary, and a detail file with each reply's host stages (reply_stages.py,
against the witness log), each step's resets (resets.npy), each commit interval's duration (coverage.bin) and, where
recorded, each step's host clock split at the forward's stream synchronize (step_clock.npy).
Refuses to overwrite and to copy a run whose files changed while it ran.

Usage: python live/filler_rows.py DEST RUN [RUN ...]   (DEST: a folder under results/live; rows named after the runs)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from reply_stages import stages

RESETS = ("t", "slots", "runs", "kv_gpu_ns", "meta_gpu_ns", "kv_host_ns")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        row = json.loads((run / "summary.json").read_text())
        if row["meta"]["files_changed_during_run"]:
            raise SystemExit(f"{run}: files changed during the run")
        st = stages(run)
        resets = np.load(run / "resets.npy")
        # coverage.bin, per commit interval: its duration (ns), active and inactive slots, declared bytes, tokens.
        steps = np.fromfile(run / "coverage.bin", "<i8").reshape(-1, 5)
        detail = dict(receipt=row["protocol"]["receipt"], job_id=row["meta"]["job_id"],
                      replies={k: np.asarray(v).tolist() for k, v in st.items()},
                      resets=dict(zip(RESETS, resets.T.tolist())),
                      steps=dict(interval_ns=steps[:, 0].tolist(), tokens=steps[:, 4].tolist()))
        if (run / "step_clock.npy").is_file():
            # Per step: begin's start to the forward's stream synchronize (enqueue and GPU), then to the commit's end.
            c = np.load(run / "step_clock.npy")
            detail["steps"].update(to_synced_ns=(c[:, 1] - c[:, 0]).tolist(), to_commit_ns=(c[:, 2] - c[:, 1]).tolist())
        with (a.dest / f"{run.name}.json").open("x") as f:
            f.write(json.dumps(row, indent=2) + "\n")
        with (a.dest / f"{run.name}.detail.json").open("x") as f:
            f.write(json.dumps(detail, separators=(",", ":")) + "\n")
        print(run.name, row["meta"]["job_id"], len(st["cid"]), "replies", len(resets), "steps")


if __name__ == "__main__":
    main()
