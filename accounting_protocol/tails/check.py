"""Small responder check with the same host tracing enabled as in the actual worker."""
import argparse
import json
import os
from pathlib import Path

import instrument
import responder
import responder_test
import rowmeta

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path)
p.add_argument("--protocol", action="store_true")
a = p.parse_args()
device_hash = instrument.install()
import responder_p2
files = rowmeta.src_files() + [instrument.HEADER, responder_p2.CHAIN, instrument.HERE.parent / "live/job.sh"]
meta = rowmeta.meta(__file__, argv=["<OUT>"] + (["--protocol"] if a.protocol else []), extra_files=files)
meta.update(board=os.environ["POE_BOARD_LABEL"], job_id=os.environ["POE_JOB_ID"],
            responder_sha256=responder.digest(p2=True), unchanged_device_sha256=device_hash)
if a.protocol:
    result = responder_test.protocol(None, responder.WAIT_MS, p2=True)
    trace = instrument.read()
    assert sum(trace[:, 1] == 3) == sum(trace[:, 1] == 18) == result["replies"]
    result["events"] = len(trace)
else:
    result = responder_test.kernels(p2=True)
result["meta"] = rowmeta.recheck(meta, __file__, files)
with a.out.open("x") as f:
    print(json.dumps(result, indent=2), file=f)
print("passed", result.get("events", "kernels"))
