"""Run the existing small CPU comparison before the live measurements."""
import json
import os
from pathlib import Path
import sys

import b3k
import rowmeta

files = rowmeta.src_files() + [Path(__file__).resolve().parents[1] / "live/job.sh"]
meta = rowmeta.meta(__file__, argv=["<OUT>"], extra_files=files)
meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
            command="compute-sanitizer --tool memcheck --error-exitcode 77 python -u " + meta["command"])
b3k.selftest()
with Path(sys.argv[1]).open("x") as f:
    print(json.dumps(dict(selftest="match", meta=rowmeta.recheck(meta, __file__, files)), indent=2), file=f)
