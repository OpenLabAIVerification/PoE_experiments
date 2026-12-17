"""Reproducible, scheduled isolated GPU checks."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

import rowmeta

BASE = Path(__file__).resolve().parents[1]


class Row:
    def __init__(self, script, args, extra):
        if not __debug__ or not os.getenv("POE_JOB_ID") or args.out.exists():
            raise RuntimeError("run in live/job.sh with assertions and a new output file")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("expected one SM90")
        self.out, self.script = args.out, script
        self.files = [*rowmeta.src_files(), BASE / "live/job.sh", *extra]
        self.meta = rowmeta.meta(script, ["<OUT>", *sys.argv[2:]], self.files)
        prefix = "compute-sanitizer --tool memcheck --error-exitcode 77 " if args.check else ""
        self.meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
                         command=prefix+"python -u "+self.meta["command"], vllm=version("vllm"),
                         nvcc=subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1])

    def save(self, data):
        torch.cuda.synchronize()
        data["meta"] = rowmeta.recheck(self.meta, self.script, self.files)
        with self.out.open("x") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        print("saved", self.meta["job_id"], flush=True)
