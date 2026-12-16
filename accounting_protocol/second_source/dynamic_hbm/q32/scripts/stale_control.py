"""An internally consistent, but incorrect, replacement ending directory."""

import argparse
import json
import subprocess
from pathlib import Path


def test_wrong_state(exe, folder):
    good = (folder / "joined.public").read_bytes()
    bad = (folder / "stale.public").read_bytes()
    before = (folder / "joined.private").read_bytes()
    alternate = (folder / "stale.private").read_bytes()
    if (
        len(good) != 448
        or len(bad) != 448
        or good[:-32] != bad[:-32]
        or good[-32:] == bad[-32:]
        or before[:16976] != alternate[:16976]
        or before == alternate
    ):
        raise ValueError("not a controlled stale substitution")
    r = subprocess.run(
        [exe, "solve", "joined", folder / "stale.public", folder / "stale.private"],
        capture_output=True,
    )
    if (
        r.returncode == 0
        or b"panic: unsatisfied witness" not in r.stderr
        or b"compiled map" not in r.stderr
    ):
        raise ValueError("expected an unsatisfied relation")
    return dict(
        changed_final_boundary=True,
        earlier_public_fields_unchanged=True,
        proof_inputs_before_directory_suffix_unchanged=True,
        earlier_version_rejected=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--go", type=Path, default=Path("build/q32/zk"))
    args = p.parse_args()
    args.out.write_text(json.dumps(test_wrong_state(args.go, args.folder), indent=2) + "\n")
