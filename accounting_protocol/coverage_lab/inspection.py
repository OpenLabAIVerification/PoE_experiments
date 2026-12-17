"""CPU review of the sanitizer logs and explicit scratch allocations, with no machine identifiers."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import combined
import engine
import fa3_replay as fa
import offline
from offline import BASE
import publication
import rowmeta
import vocabulary as vocab

LOGS = ("publish/check01", "publish/check02", "publish/check03", "import/check01", "fa/check01")


def sanitizer(logdir, stem):
    p = logdir/(stem+".log")
    s = p.read_text()
    job = re.search(r"^job (local-[0-9-]+)$", s, re.M).group(1)
    errors = int(re.search(r"ERROR SUMMARY: (\d+) errors?", s).group(1))
    row = dict(job_id=job, log_sha256=rowmeta.sha256(p), errors=errors)
    if stem == "fa/check01":
        previous = json.loads((BASE/"results/coverage_lab/fa/aborted.json").read_bytes())
        assert errors == 2 and row["log_sha256"] == previous["log_sha256"] and job == previous["job_id"]
        row["status"] = "GPU error"
    elif stem == "publish/check01":
        assert "BufferError: buffer contents are not compatible with u8" in s and not errors
        row["status"] = "CPU reference failed"
    else:
        previous = json.loads((BASE/"results/coverage_lab"/(stem+".json")).read_bytes())
        assert "saved "+job in s and not errors and previous["meta"]["job_id"] == job
        row["status"] = "completed"
    return row


def buffers():
    # Additional persistent tensor storage relative to the role's parent.
    # No allocator reservations, lazy driver memory, graphs or transient arrays.
    state = fa.MAX_GROUPS*fa.STRIDE*4
    slots = engine.BLOCKS*engine.BS
    result = {
        "publication": dict(device=32, pinned=32, cpu=4*slots),
        "attention": dict(device=state-fa.WORDS*4, pinned=state, cpu=0),
        "vocabulary": dict(device=(256+vocab.WIDTH//vocab.TILE)*4, pinned=4, cpu=0),
    }
    result["total"] = {key: sum(a[key] for a in result.values()) for key in ("device", "pinned", "cpu")}
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("logs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    files = [offline.__file__, rowmeta.__file__, BASE/"SPEC.md", engine.__file__, combined.__file__]
    for role, p in combined.COVERAGE.items():
        combined.validate(p, role)
        assert p["record_chunk"] == publication.CHUNK
        files.extend(combined.sources(p))
    files += [BASE/"live"/(f+".py") for f in ("audit", "cut", "evidence", "image", "online", "prefill_stop",
                                             "serve", "transfer", "responder", "responder_p2")]
    meta = offline.start(__file__, "<LOGS> <OUT>", files)
    data = dict(sanitizer={s: sanitizer(args.logs, s) for s in LOGS}, allocation_estimate_bytes=buffers(),
                gate_config=dict(reset=combined.RESET_CHUNK, pull=combined.PULL_ROWS, first_limit=combined.INGRESS_GATES,
                                 extra_base=combined.PULL_BASE, vocabulary=combined.VOCAB_GATE,
                                 record=publication.CHUNK, max_step=engine.STEP, layers=engine.LAYERS),
                schedules=combined.COVERAGE)
    print(data["allocation_estimate_bytes"], flush=True)
    offline.save(args.out, meta, __file__, files, **data)


if __name__ == "__main__":
    main()
