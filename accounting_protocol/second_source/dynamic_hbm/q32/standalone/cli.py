"""Run, inspect and privately reproduce the Qwen3 memory experiment."""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "q32/scripts"
PUBLIC = ROOT / "q32/results"
PRIVATE = ROOT / "private/q32"
EXAMPLE = ROOT / "example"
PILOT_RECEIPT = "013dde8b5e00e290d4c98ec93d38f9776138eb48fd451e85712b366b85375cb5"


def read(path):
    return json.loads(path.read_bytes())


def emit(row):
    print(json.dumps(row, indent=2, allow_nan=False))


def inspect(path, receipt=None):
    from hbm32.layer_clock import LayerLog

    log = LayerLog(path)
    if receipt is not None and log.digest != receipt:
        raise ValueError("unexpected witness receipt")
    clocks = {k: [] for k in ("arrival_to_nonce", "nonce_to_digest", "arrival_to_digest")}
    for q in log.queries:
        a, b, c = q["scheduled_ns"], q["issued_ns"], q["done_ns"]
        for dst, interval in zip(clocks.values(), (b - a, c - b, c - a), strict=True):
            dst.append(interval / 1e6)
    return dict(
        checked="witness record format, order, gate bindings and receipt",
        expected_receipt_matched=receipt is not None,
        receipt=log.digest,
        forwards=len(log.begins),
        terminal=log.cuts[-1]["end"],
        replies=log.count,
        by_recipe=dict(Counter(q["label"] for q in log.queries)),
        mid_forward=sum(0 < q["k"] < 64 for q in log.queries),
        median_ms={k: round(statistics.median(v), 4) for k, v in clocks.items() if v},
        limitations="This check cannot establish correct computation, physical residence or clock honesty.",
    )


def demo():
    data = inspect(EXAMPLE / "witness.jsonl", PILOT_RECEIPT)
    online = read(EXAMPLE / "record.json")
    replay = read(EXAMPLE / "replay.json")
    x = online["evidence"]
    if (
        replay["evidence"] != x
        or x["receipt"] != data["receipt"]
        or x["answers"] != data["replies"]
        or x["terminal"] != data["terminal"]
        or x["steps"] != data["forwards"] + 1
    ):
        raise ValueError("supplied run summaries disagree with witness")
    data.update(
        example="Qwen3-32B short pilot on H100 NVL. Pin shipped with this example.",
        recorded_replay="evidence summaries agree. No model or replay executed by demo",
        cuda_gap_bytes=online["cuda_gap"],
        board_gap_bytes=online["nvml_gap"],
    )
    emit(data)


def init(args):
    model = args.model.resolve(strict=True)
    reference = read(PUBLIC / "model.json")
    if model.name != reference["revision"] or not (model / "model.safetensors.index.json").exists():
        raise ValueError(f"use the cached Qwen3-32B snapshot {reference['revision']}")
    if PRIVATE.exists() or (PUBLIC / "issuer.json").exists():
        raise ValueError("this installation already has private inputs. Use a fresh extraction")
    os.environ["POE_MODEL"] = str(model)
    reuse = args.reuse.resolve(strict=True) if args.reuse else None
    if reuse is not None:
        issuer = read(EXAMPLE / "issuer.json")
        for file, spec in [("weights.bin", reference), ("corpus.bin", issuer)]:
            if (reuse / file).stat().st_size != spec["bytes"]:
                raise ValueError(f"wrong length of {file}")
    elif shutil.disk_usage(ROOT).free < (96 << 30):
        raise ValueError("preparing static inputs needs at least 96 GiB of free space")
    PRIVATE.mkdir(parents=True, mode=0o700)
    if reuse:
        for name in ("weights.bin", "corpus.bin"):
            (PRIVATE / name).symlink_to(reuse / name)
        shutil.copyfile(EXAMPLE / "issuer.json", PUBLIC / "issuer.json")
    else:

        def run(script, *args):
            subprocess.run([sys.executable, SCRIPTS / script, *args], check=True)

        run("model_image.py", PRIVATE / "weights.bin", PRIVATE / "packing.json")
        if read(PRIVATE / "packing.json") != reference:
            raise ValueError("independent model manifest differs from reference")
        run("provision.py", PRIVATE / "corpus.bin", PUBLIC / "issuer.json")
    (PRIVATE / "model.path").write_text(str(model))
    print("Configured local inputs. The GPU run checks every static byte before serving.")


def packet(folder, start, receipt):
    from hbm32.layer_packet import export

    data, pin = export(folder, start, receipt=receipt)
    target = folder / f"window-{start}.json"
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("different packet already exists")
    else:
        with target.open("xb") as f:
            f.write(data)
    emit(dict(packet=str(target), sha256=pin, witness_bytes=len(data)))


def local_check(folder, path, start, pin):
    from hbm32.layer_window import verify

    source = folder / f"window-{start}.json"
    result = verify(source.read_bytes(), pin, path / f"window-{start}", PRIVATE)
    if result["start"] != start:
        raise ValueError("wrong interval")
    emit(result)


def gpu(args, folder):
    if args.gpu < 0:
        raise ValueError("supply a nonnegative PCI-ordered CUDA device index")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["POE_MODEL"] = (PRIVATE / "model.path").read_text()
    replay = args.command == "replay"
    start = getattr(args, "window_start", None)
    if replay:
        inspect(folder / "witness.jsonl", args.receipt)
        if start is not None and shutil.disk_usage(ROOT).free < 38 << 30:
            raise ValueError("reserve 38 GiB of disk for the private interval")
    elif folder.exists():
        raise ValueError("this run already exists. Use a new extraction for another recording")
    from serve_layers import execute

    execute(not args.long, replay, window_start=start)
    emit(inspect(folder / "witness.jsonl", getattr(args, "receipt", None)))


def main():
    parser = argparse.ArgumentParser(prog="hbm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "demo", help="check the included short witness log and compare recorded summaries"
    )
    i = sub.add_parser("inspect", help="check a public witness log on CPU")
    i.add_argument("log", type=Path)
    i.add_argument("--receipt", help="SHA-256 kept by the independent witness")
    setup = sub.add_parser("init", help="prepare local GPU inputs once")
    setup.add_argument("--model", type=Path, required=True, help="pinned HF snapshot directory")
    setup.add_argument(
        "--reuse", type=Path, help="reuse the study's original weights.bin and corpus.bin"
    )
    for cmd, help_text in [
        ("run", "serve synthetic inputs and pause at random times"),
        ("replay", "replay the full private run on a GPU"),
        ("export", "extract one public interval from the witness log"),
        ("window", "check a captured private interval on CPU"),
    ]:
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("--long", action="store_true", help="select the high-occupancy workload")
        if cmd in {"run", "replay"}:
            p.add_argument("--gpu", required=True, type=int, help="PCI-ordered CUDA index")
        if cmd == "replay":
            p.add_argument(
                "--window-start", type=int, help="capture 128 private forwards after this boundary"
            )
        if cmd in {"replay", "export"}:
            p.add_argument("--receipt", required=True, help="expected witness transcript digest")
        if cmd in {"export", "window"}:
            p.add_argument("--start", type=int, required=True)
        if cmd == "window":
            p.add_argument(
                "--pin", required=True, help="independently retained witness packet hash"
            )
    args = parser.parse_args()
    name = "layers" if getattr(args, "long", False) else "layers_pilot"
    folder = PUBLIC / name
    if args.command == "demo":
        demo()
    elif args.command == "inspect":
        emit(inspect(args.log, args.receipt))
    elif args.command == "init":
        init(args)
    elif args.command == "export":
        packet(folder, args.start, args.receipt)
    elif args.command == "window":
        local_check(folder, PRIVATE / name, args.start, args.pin)
    else:
        gpu(args, folder)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ImportError) as e:
        sys.exit(f"hbm stopped. {e}")
