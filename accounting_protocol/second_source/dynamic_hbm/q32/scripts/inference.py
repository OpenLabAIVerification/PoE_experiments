import argparse
import json
from pathlib import Path

from hbm32.inference import ProofInput
from hbm32.window import Pinned, PrivateWindow

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("commit", "check", "prove"))
    parser.add_argument("public", type=Path)
    parser.add_argument("sha")
    parser.add_argument("private", type=Path)
    parser.add_argument("--second")
    args = parser.parse_args()
    p = Pinned(args.public / "packet.json", args.sha)
    case = PrivateWindow(p, args.private)
    approved = json.loads((args.public.parent / "decode_weights.json").read_bytes())
    proof = ProofInput(case, approved, args.mode == "commit")
    if args.mode == "commit":
        proof.publish(args.public)
        (args.public / "emulation.json").write_text(json.dumps(proof.stats, indent=2) + "\n")
    else:
        if not args.second:
            parser.error("pin the second witness receipt")
        print(proof.prove(args.public, args.second, args.mode))
