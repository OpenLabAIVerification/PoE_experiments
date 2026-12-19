"""Summarize private job logs and retained allocator warnings without machine identifiers."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import engine
from evidence import window_files
import offline
import rowmeta

ALLOC = re.compile(r"CUDACachingAllocator.*?allocation failed with OOM.*?allocate (\d+) bytes \(free: (\d+), total: (\d+)\)")
FAIL = re.compile(r"CUDA error:|illegal memory access|misaligned address|Traceback \(most recent call last\)")


def inputs(rows):
    for group in ("reference", "rounds", "replay", "audits", "controls"):
        for path in sorted((rows/group).glob("*.json")):
            if not path.stem.endswith(".detail"):
                yield path


def startup(s):
    """Distinguish a compile from a direct load using vLLM's initialization messages."""
    cache = "Directly load AOT compilation from path" in s
    compiled = "saved AOT compiled function" in s
    assert not (cache and compiled)
    return "loaded" if cache else "compiled" if compiled else "other"


def rejection(rows, logs):
    path = logs/"pl1.log"
    if not path.exists():
        return []
    s = path.read_text()
    reason = "out-of-profile uncovered memory"
    assert "verify.Reject: "+reason in s and "Ready prefill" not in s and "Completed prefill" not in s
    assert "CUDA error:" not in s and "self.account = check_profile(self.public)" in s
    run = logs.parent/"pl1"
    assert not any((run/k).exists() for k in ("witness.log", "summary.json", "steps.bin", "layout.json"))
    assert not (rows/"rounds/pl1.json").exists()
    job = s.splitlines()[0].removeprefix("job ")
    assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job)
    return [dict(name="pl1", job_id=job, log_sha256=rowmeta.sha256(path), step="setup", reason=reason,
                 startup=startup(s), engine_open_seconds=float(re.search(r"Engine open ([.\d]+) s", s)[1]),
                 calibration_sha256=rowmeta.sha256(rows/"reference/pc01.json"),
                 command="numactl --membind=<NODE> python -u tails/warm.py <BANK> <OUT> --unit prefill "
                 "--requests 64 --rate 4 --mode live --combined --coverage --submission-window 2 "
                 "--account profile --calibration <CALIBRATION>")]


def capacity(logs):
    """Keep the original failed verifier attempt separate from successful launches."""
    path = logs/"verify-pl2.log"
    if not (logs/"verify-pl2-eager.log").exists():
        return []
    s = path.read_text()
    job = s.splitlines()[0].removeprefix("job ")
    assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job)
    assert "Setup accepted" in s and "All checks passed" not in s
    assert "torch.OutOfMemoryError: CUDA out of memory" in s and "empty_strided_cuda((s72, 51200)" in s
    assert not re.search("CUDA error:|illegal memory access|misaligned address", s)
    warnings = [dict(requested=int(n), free=int(f), total=int(t)) for n, f, t in ALLOC.findall(s)]
    assert len(warnings) == s.count("allocation failed with OOM") > 0
    assert warnings[-1]["free"] < warnings[-1]["requested"] == engine.STEP*51200*2
    return [dict(name="pl2", job_id=job, log_sha256=rowmeta.sha256(path), step="verifier forward",
                 startup=startup(s), reason="torch.OutOfMemoryError", allocation_warnings=warnings,
                 command="numactl --membind=<NODE> python -u coverage_lab/full_replay.py "
                 "<RUN> <RESULT> --unit prefill --receipt <RECEIPT> --bank <BANK> --calibration <CALIBRATION>")]


def invalid_argument(logs):
    """A diagnostic line preceded the receipt in the launcher's captured stdout."""
    if not (logs/"cross-pl2-receipt.log").exists():
        return []
    path = logs/"cross-pl2.log"
    s = path.read_text()
    job = s.splitlines()[0].removeprefix("job ")
    assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job)
    assert s.endswith("verify.Reject: missing witness receipt\n") and "read_witness" in s
    assert "Setup and receipt accepted" not in s and "Initializing a V1 LLM" not in s
    return [dict(name="pl2", job_id=job, log_sha256=rowmeta.sha256(path), step="window audit arguments",
                 reason="missing witness receipt", opened_engine=False)]


def inspect(s, row, group):
    job = row["meta"]["job_id"]
    assert s.splitlines()[0] == "job "+job and not FAIL.search(s), job
    assert not row["meta"]["files_changed_during_run"]
    if group == "replay":
        assert "Setup accepted" in s and "All checks passed "+job in s
        assert f'Verified {row["steps"]} of {row["steps"]} steps, {len(row["verified"])} replies' in s
    elif group == "audits":
        assert "Setup and receipt accepted" in s
        assert len(re.findall(r"^Verified \{", s, re.M)) == len(row["verified"])
    elif group == "controls":
        assert f'Matched {row["agreement"]["matched"]} of {row["work"]["requests"]} output sequences' in s
    else:
        assert group in ("rounds", "reference")
        assert f'Completed {row["unit"]} {row["mode"]} {row["work"]["seconds"]} ' in s
    assert ("Released unused vLLM graphs" in s) == ("prefill_cache" in row["meta"])
    warnings = [dict(requested=int(n), free=int(f), total=int(t)) for n, f, t in ALLOC.findall(s)]
    assert len(warnings) == s.count("allocation failed with OOM"), job
    return dict(job_id=job, completed=True, startup=startup(s), allocation_warnings=warnings)


def reproduce(rows, logs):
    """Regenerate every serving export in a new directory and compare bytes."""
    live = offline.BASE/"live"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(map(str, (live, offline.BASE/"src"))))
    exports = {}
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for group in ("reference", "rounds"):
            source = [path for path in inputs(rows) if path.parent.name == group]
            runs = [logs.parent/p.stem for p in source]
            if not runs:
                continue
            subprocess.run([sys.executable, live/"filler_rows.py", tmp/group, *runs], env=env,
                           stdout=subprocess.DEVNULL, check=True)
            active = [p for p in runs if p.name[1] != "b"]
            if active:
                subprocess.run([sys.executable, live/"combined_endpoints.py", tmp/"endpoints", *active], env=env,
                               stdout=subprocess.DEVNULL, check=True)
        for path in tmp.glob("*/*.json"):
            rel = path.relative_to(tmp)
            if path.read_bytes() != (rows/rel).read_bytes():
                raise ValueError(f"export differs from private evidence for {rel}")
            exports[str(rel)] = rowmeta.sha256(path)
    return dict(sorted(exports.items()))


def workspace(rows, logs):
    """Check all columns of the private interval table, including the activation declaration."""
    result = {}
    for path in inputs(rows):
        if path.parent.name not in ("rounds", "reference") or path.stem[1] == "b":
            continue
        r = json.loads(path.read_bytes())
        d = json.loads(path.with_suffix(".detail.json").read_bytes())
        base = logs.parent/path.stem
        p = r["protocol"]
        n = p["commitments"]
        assert (base/"coverage.bin").stat().st_size == p["interval_bytes"] == 40*n
        dt, active, inactive, declared, counts = np.fromfile(base/"coverage.bin", "<i8").reshape(n, 5).T
        assert np.array_equal(dt, d["steps"]["interval_ns"]) and dt.min() > 0
        assert np.array_equal(counts, d["steps"]["tokens"])
        assert min(active) >= 0 and min(inactive) >= 0 and max(active+inactive) <= engine.BS*engine.BLOCKS
        received = dict(zip(d["ingress"]["t"], d["ingress"]["rows"], strict=True))
        sampled = []
        for step, _ in window_files(base, 1, n, n):
            i = step.t-1
            q = step.rows[step.ni:, 0]
            assert len(q) == counts[i] and step.ni == received.get(step.t, 0)
            assert len(step.rs) == d["resets"]["slots"][i]
            sampled.append(1+np.count_nonzero(q[1:] != q[:-1]))
        # The live FP8 worker counts residual + gate/up or hidden rows + logits.
        # It gives no extra credit for fused intermediates or graph padding.
        expected = 2*np.maximum(counts*(engine.HIDDEN+2*25600), np.asarray(sampled)*(engine.HIDDEN+151936))
        assert np.array_equal(expected, declared)
        assert np.isclose(p["average_declared_bytes"], np.average(expected, weights=dt), rtol=1e-12)
        for k, values in (("active", active), ("inactive", inactive)):
            assert np.isclose(p[f"average_{k}_bytes"], engine.LAYERS*engine.SLOT*np.average(values, weights=dt),
                              rtol=1e-12)
        result[path.stem] = dict(job_id=r["meta"]["job_id"], steps=n, sampled_rows=int(sum(sampled)),
                                 min_bytes=int(declared.min()), max_bytes=int(declared.max()),
                                 declared_match=True, receipt=p["receipt"])
    return result


def report(rows, logs):
    result = {}
    for path in inputs(rows):
        group = path.parent.name
        prefix = {"replay": "verify-", "audits": "cross-", "controls": "cross-"}.get(group, "")
        row = json.loads(path.read_bytes())
        log = logs/(prefix+path.stem+".log")
        if group == "replay" and path.stem == "pl2" and (logs/"verify-pl2-eager.log").exists():
            log = logs/"verify-pl2-eager.log"
        if group == "audits" and path.stem == "pl2" and (logs/"cross-pl2-receipt.log").exists():
            log = logs/"cross-pl2-receipt.log"
        entry = inspect(log.read_text(), row, group)
        entry.update(log_sha256=rowmeta.sha256(log), row_sha256=rowmeta.sha256(path))
        result[group+"/"+path.stem] = entry
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    base = Path(__file__).parent
    files = [offline.__file__, rowmeta.__file__, *[base/f for f in ("end_to_end.sh", "check_all.sh", "cross_check.sh")]]
    files += [offline.BASE/p for p in ("live/filler_rows.py", "live/combined_endpoints.py",
                                       "live/reply_stages.py", "src/witness_log.py", "live/evidence.py",
                                       "live/engine.py", "live/online.py", "live/state.py")]
    meta = offline.start(__file__, "<ROWS> <LOGS> <OUT>", files)
    data = report(a.rows, a.logs)
    rejected = rejection(a.rows, a.logs)
    expected = 33 if rejected else 28
    if len(data) != expected:
        raise ValueError(f"expected {expected} completed worker logs, have {len(data)}")
    exports = reproduce(a.rows, a.logs)
    declared = workspace(a.rows, a.logs)
    offline.save(a.out, meta, __file__, files, workers=data, rejected=rejected, exports=exports,
                 workspace=declared, capacity=capacity(a.logs), invalid_argument=invalid_argument(a.logs))
    print(len(data), "completed jobs")
    print(len(exports), "exports identical")
    for group, row in data.items():
        if row["allocation_warnings"]:
            print(group, row["job_id"], row["allocation_warnings"])
