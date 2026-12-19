"""Publish the diagnostics of the aborted FA3 memcheck. Never starts a CUDA job."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    log = a.archive / "check01.log"
    text = log.read_text()
    src = a.archive / "failed-src"
    job = re.search(r"^job (local-[0-9-]+)$", text, re.M).group(1)
    errors = re.findall(r'Program hit (cudaErrorMisalignedAddress) \(error (716)\).*? on CUDA API call to (\w+)\.', text)
    assert [r[2] for r in errors] == ["cudaStreamSynchronize", "cudaGetLastError"]
    assert "ERROR SUMMARY: 2 errors" in text and "actual = c.exercise(hook, 0)" in text
    files = {str(f.relative_to(src)): sha(f) for f in sorted(src.rglob("*")) if f.is_file()}
    assert "coverage_lab/attention.py" in files and "live/repeat_fa3.cuh" in files
    # The process exited before saving its own metadata. Label the source
    # snapshot and the immediately preceding job's environment explicitly.
    ref = json.loads(Path("results/coverage_lab/publish/trace528b.json").read_bytes())["meta"]
    row = dict(status="aborted during first quiet graph comparison", job_id=job, log_sha256=sha(log),
               command="compute-sanitizer --tool memcheck --error-exitcode 77 python -u coverage_lab/attention.py <OUT> --check",
               errors=errors, post_failure_sha256=files, environment_reference={
                   k: ref[k] for k in ("job_id", "gpu", "power_cap_w", "board", "cuda_runtime",
                                      "driver", "torch", "nvcc", "vllm")})
    with a.out.open("x") as f:
        json.dump(row, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
