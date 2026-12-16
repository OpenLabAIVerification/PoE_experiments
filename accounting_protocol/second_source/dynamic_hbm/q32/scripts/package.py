"""Build the portable Qwen3 research prototype from an explicit file list."""

import gzip
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "qwen3-hbm"
DIST = ROOT / "dist"
TEMPLATE = ROOT / "q32/standalone"


def files():
    for path in ("LICENSES.md", "docs/kvhash-APACHE-2.0.txt", "docs/kvhash-ISC.txt"):
        yield path, (ROOT / path).read_bytes()
    for path in ("README.md", "hbm", "cli.py", "requirements-demo.txt", "tested-versions.txt"):
        yield path, (TEMPLATE / path).read_bytes()
    lines = (ROOT / "env.sh").read_text().splitlines()
    env = [
        line for line in lines if not line.startswith(("export POE_MODEL=", "export POE_PYTHON="))
    ]
    yield "env.sh", ("\n".join(env) + "\n").encode()
    for prefix, names in [
        ("q32/scripts", "model_image.py provision.py serve_layers.py"),
        ("q32/results", "model.json"),
        (
            "q32/src/hbm32",
            """
            __init__.py door.py engine.py follow.py image.py kv_study.py layer_clock.py
            layer_hits.py layer_packet.py layer_service.py layer_window.py materialize.py
            memory.py online.py placement.py portable.py reference.py rows.py runner.py state.py
            witness.py kernels.cu rows.cu layer_gate.cu host.cpp
        """,
        ),
        (
            "src/kvproof",
            "__init__.py ledger.py probes.py record.py replay.py serve.py transcript.py workloads.py kvhash_core.h",
        ),
        ("src/kvproof/challenges", "answer.cu read.cu reference.cpp"),
    ]:
        for name in names.split():
            path = prefix + "/" + name
            yield path, (ROOT / path).read_bytes()
    for name in ("record.json", "replay.json", "witness.jsonl"):
        yield "example/" + name, (ROOT / "q32/results/layers_pilot" / name).read_bytes()
    yield "example/issuer.json", (ROOT / "q32/results/issuer.json").read_bytes()
    base = TEMPLATE / "vendor/blake3"
    for name in ("blake3.c", "blake3_dispatch.c", "blake3_portable.c", "blake3.h", "blake3_impl.h"):
        yield "vendor/blake3/" + name, (base / name).read_bytes()
    for name in ("LICENSE_A2", "LICENSE_CC0", "LICENSE_A2LLVM"):
        yield "vendor/blake3/" + name, (base / name).read_bytes()


def build():
    DIST.mkdir(exist_ok=True)
    target = DIST / (NAME + ".tar.gz")
    inputs = dict(files())
    local_paths = [bytes(p) + b"/" for p in (ROOT, Path.home()) if p.parent != p]
    if any(prefix in buf for buf in inputs.values() for prefix in local_paths):
        raise ValueError("machine-specific path in release")
    manifest = "".join(
        f"{hashlib.sha256(buf).hexdigest()}  {name}\n" for name, buf in sorted(inputs.items())
    )
    inputs["SHA256SUMS"] = manifest.encode()
    with (
        target.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz,
    ):
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name, buf in sorted(inputs.items()):
                entry = tarfile.TarInfo(NAME + "/" + name)
                entry.mode = 0o755 if name == "hbm" else 0o644
                entry.size = len(buf)
                archive.addfile(entry, io.BytesIO(buf))
    seal = hashlib.sha256(target.read_bytes()).hexdigest()
    (DIST / (target.name + ".sha256")).write_text(f"{seal}  {target.name}\n")
    print(target.name, len(inputs), "files", target.stat().st_size, "bytes", seal)


if __name__ == "__main__":
    build()
