"""Separate a trusted witness export from a private CPU-only interval replay."""

import argparse
import json
from pathlib import Path

from hbm32.layer_packet import export

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--start", type=int, required=True)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--receipt", help="on the witness, create a pinned public packet")
    arg.add_argument("--pin", help="on the private CPU, validate a previously pinned packet")
    args = parser.parse_args()
    name = "layers_pilot" if args.pilot else "layers"
    inputs = ROOT / "private/q32"
    public = ROOT / "q32/results" / name
    window = f"window-{args.start}"
    path = public / f"{window}.json"
    if args.receipt:
        data, pin = export(public, args.start, receipt=args.receipt)
        if path.exists() and path.read_bytes() != data:
            raise ValueError("refusing to replace another interval")
        path.write_bytes(data)
        print("interval", args.start, "witness bytes", len(data), "pin", pin)
    else:
        from hbm32.layer_window import verify

        result = verify(path.read_bytes(), args.pin, inputs / name / window, inputs)
        if result["start"] != args.start:
            raise ValueError("unexpected interval start")
        output = json.dumps(result, indent=2, allow_nan=False)
        with (public / f"{window}-cpu.json").open("x") as f:
            f.write(output + "\n")
        print(output)


if __name__ == "__main__":
    main()
