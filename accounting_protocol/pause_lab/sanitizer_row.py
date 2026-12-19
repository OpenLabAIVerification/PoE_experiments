"""Summary row of the pause lab's compute-sanitizer runs: per log, the tool, the error summary, the launcher's exit
line, and whether every option or pause trial the run checked passed. Logs stay out of the repository.

    python pause_lab/sanitizer_row.py OUT.json NAME=LOG [NAME=LOG ...]
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import rowmeta  # noqa: E402

out, runs = sys.argv[1], []
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    text = open(path, errors="replace").read()
    summ = re.findall(r"ERROR SUMMARY: (\d+) errors?$", text, re.M)
    tool = re.search(r"--tool (\w+)", text)
    ex = re.findall(r"exit (\d+) after", text)
    falses = len(re.findall(r"'(?:identical|plain_vs_vllm_identical|interruptible_no_pause_identical)': False", text))
    job = re.findall(r"^job (\S+)$", text, re.M)
    runs.append(dict(run=name, job_id=job[-1] if job else None, tool=tool.group(1) if tool else "memcheck",
                     errors=int(summ[-1]) if summ else None,
                     exit=int(ex[-1]) if ex else None, failed_checks=falses))
m = rowmeta.meta(__file__)
m["command"] = "pause_lab/sanitizer_row.py " + " ".join(f"{r['run']}=<log>" for r in runs)
m["job_id"] = "none (summary of the logs of the listed runs)"
json.dump(dict(runs=runs, meta=m), open(out, "w"), indent=1)
print(runs)
