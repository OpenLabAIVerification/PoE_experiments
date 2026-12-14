"""Re-verify strictly from the public sample files and separately pinned inputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
CASES = {
    "proof": ("proof", "pins"),
    "pad": ("proof", "pad_pins"),
    "cached": ("cached", "cached_pins"),
    "spot": ("expanded/spot", "spot_pins"),
    "live": ("live", "live_pins"),
    "history": ("history", "history_pins"),
}


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare(source, folder, pins):
    # All rows, model files, openings, full timing receipts and diagnostics
    # are deliberately absent. Only the single bundled STARK is needed.
    paths = [Path(name) for name in ("packet.json", "roots.json", "second.json")]
    circuits = sorted(set(pins) - {"packet", "second", "W", "Wkey", "issuer"})
    for c in circuits:
        paths.extend([Path(c) / "proof.bin", Path(c) / "verifying.key"])
    proofs = list(source.glob("proofs/zk_layer0_*/0.bin"))
    if len(proofs) != 1:
        raise ValueError("ambiguous inference bundle")
    paths.append(proofs[0].relative_to(source))
    digests = {}
    for rel in paths:
        path = source / rel
        if (
            not path.is_file()
            or path.is_symlink()
            or source.resolve() not in path.resolve().parents
        ):
            raise ValueError("missing or nonlocal sample")
        (folder / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, folder / rel)
        digests[str(rel)] = sha(folder / rel)
    if digests["packet.json"] != pins["packet"] or digests["second.json"] != pins["second"]:
        raise ValueError("wrong authenticated inputs")
    for c in circuits:
        if digests[c + "/verifying.key"] != pins[c]:
            raise ValueError("wrong circuit key")
    return dict(
        circuits=circuits, files=digests, bytes=sum((folder / p).stat().st_size for p in paths)
    )


def run(case, base, negative=False):
    key, tag = CASES[case]
    pin = ROOT / "docs" / (tag + ".json")
    pins = json.loads(pin.read_bytes())
    folder = base / case
    data = prepare(ROOT / "results" / key, folder, pins)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "POE_MODEL": str(base / "absent"),
        "POC_TABLES": str(base / "absent"),
        "TMPDIR": str(base),
        "TEMP": str(base),
        "TMP": str(base),
    }
    cmd = [
        sys.executable,
        ROOT / "scripts/verify_proof.py",
        folder,
        pin,
        "--go",
        PROJECT / "build/q32/zk",
    ]
    if negative:
        cmd.append("--negative")
    start = perf_counter()
    result = subprocess.run(cmd, cwd=base, capture_output=True, env=env)
    if result.returncode:
        raise ValueError(f"{case} public verification failed\n" + result.stderr.decode()[-1500:])
    check = json.loads(result.stdout)
    if (
        check["torch_imported"]
        or check["inference_operations"] != 10
        or any(not check[c]["verified"] for c in data["circuits"])
    ):
        raise ValueError("expected every check on a CPU")
    if negative and (
        len(check["inference_rejected"]) != 9
        or any(
            check[c]["rejected_public_changes"]
            != json.loads((ROOT / "results" / key / c / "summary.json").read_bytes())[
                "public_bytes"
            ]
            for c in data["circuits"]
        )
    ):
        raise ValueError("missing negative test")
    data.update(
        verification=check, elapsed_including_process_s=perf_counter() - start, pins_sha256=sha(pin)
    )
    print(
        case, "accepted", data["bytes"], "B", check["inference_operations"], "inference operations"
    )
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument("--negative", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--export", type=Path, help="new local directory for the public inputs only")
    a = p.parse_args()
    cases = a.case or list(CASES)
    if a.export:
        a.export.mkdir()
        data = {name: run(name, a.export.resolve(), a.negative) for name in cases}
    else:
        with tempfile.TemporaryDirectory(dir=PROJECT / "scratch/q32") as d:
            data = {name: run(name, Path(d), a.negative) for name in cases}
    if a.output:
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
