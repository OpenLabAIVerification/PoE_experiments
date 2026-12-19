"""Record the local scheduler settings and the reference Linux source used for the timing hypothesis."""
import argparse
import json
from pathlib import Path
import platform
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rowmeta

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("fair", type=Path, help="upstream v7.0 kernel/sched/fair.c")
p.add_argument("out", type=Path)
a = p.parse_args()
release = platform.release()
cfg = Path("/boot") / ("config-" + release)
if not cfg.exists():
    cfg = Path("/usr/src") / ("linux-headers-" + release) / ".config"
hz = int(re.search(r"^CONFIG_HZ=(\d+)$", cfg.read_text(), re.M)[1])
source = a.fair.read_text()
find = lambda expr: int(re.search(expr, source)[1])
meta = rowmeta.meta(__file__, argv=["<FAIR.C>", "<OUT>"], extra_files=[rowmeta.__file__])
meta["job_id"] = "cpu-" + time.strftime("%Y%m%d-%H%M%S", time.gmtime())
row = dict(meta=meta, kernel=release.split("-")[0], hz=hz,
           numa_balancing=int(Path("/proc/sys/kernel/numa_balancing").read_text()),
           reference="https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c",
           reference_sha256=rowmeta.sha256(a.fair),
           initial_ms=find(r"sysctl_numa_balancing_scan_delay = (\d+)"),
           ticks=find(r"p->node_stamp \+= (\d+) \* TICK_NSEC"),
           multiplier=find(r"p->node_stamp \+= (\d+) \* diff"),
           min_gap_ms=5, tolerance_ms=2, shift_ms=100)
with a.out.open("x") as f:
    print(json.dumps(row, indent=2), file=f)
