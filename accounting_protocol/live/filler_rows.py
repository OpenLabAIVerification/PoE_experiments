"""Copy live runs' rows into results: the summary, and a detail file with each reply's host stages (reply_stages.py,
against the witness log), each step's resets (resets.npy), each commit interval's duration (coverage.bin) and, where
recorded, each step's host clock split at the forward's stream synchronize (step_clock.npy).
Refuses to overwrite and to copy a run whose files changed while it ran.

Usage: python live/filler_rows.py DEST RUN [RUN ...]   (DEST: a folder under results/live; rows named after the runs)
"""
import argparse
import json
import re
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
        raw = (run / "summary.json").read_text()
        if re.search(r"/(home|data|tmp)/|GPU-[a-fA-F0-9]{8}-", raw):
            raise SystemExit(f"{run}: unexpected path or device identifier")
        row = json.loads(raw)
        if row["meta"]["files_changed_during_run"]:
            raise SystemExit(f"{run}: files changed during the run")
        if row.get("mode") in ("bare", "control"):
            with (a.dest / f"{run.name}.json").open("x") as f:
                f.write(raw)
            print(run.name, row["meta"]["job_id"], row["mode"])
            continue
        st = stages(run)
        resets = np.load(run / "resets.npy")
        # coverage.bin, per commit interval: its duration (ns), active and inactive slots, declared bytes, tokens.
        steps = np.fromfile(run / "coverage.bin", "<i8").reshape(-1, 5)
        detail = dict(receipt=row["protocol"]["receipt"], job_id=row["meta"]["job_id"],
                      replies={k: np.asarray(v).tolist() for k, v in st.items()},
                      resets=dict(zip(RESETS, resets.T.tolist())),
                      steps=dict(interval_ns=steps[:, 0].tolist(), tokens=steps[:, 4].tolist()))
        # Native listener logs two further durations from the return of the
        # last cudaGraphLaunch to observation of the running and parked flags.
        native = np.load(run / "reply_stages.npy")
        if native.shape[1] == 12:
            detail["replies"].update(started=native[:, 10].tolist(), parked=native[:, 11].tolist())
        if (run / "ingress.npy").is_file():
            ingress = np.load(run / "ingress.npy")
            detail["ingress"] = dict(zip(("t", "rows", "chunks", "gpu_ns"), ingress.T.tolist()))
        if (run / "step_clock.npy").is_file():
            # Per step: begin's start to the forward's stream synchronize (enqueue and GPU), then to the commit's end.
            c = np.load(run / "step_clock.npy")
            detail["steps"].update(to_synced_ns=(c[:, 1] - c[:, 0]).tolist(), to_commit_ns=(c[:, 2] - c[:, 1]).tolist())
        with (a.dest / f"{run.name}.json").open("x") as f:
            f.write(raw)
        with (a.dest / f"{run.name}.detail.json").open("x") as f:
            f.write(json.dumps(detail, separators=(",", ":")) + "\n")
        print(run.name, row["meta"]["job_id"], len(st["cid"]), "replies", len(resets), "steps")


if __name__ == "__main__":
    main()
