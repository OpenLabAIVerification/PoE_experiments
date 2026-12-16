"""Tie the first challenged physical row to layer-zero inference checks."""

import argparse
import json
from pathlib import Path

import numpy as np
from hbm32.decode_weights import DIMS, checkpoint
from hbm32.inference import ProofInput
from hbm32.spot import Fresh, History, Live, Spot, spot_statement
from hbm32.state import ENTRY
from poc import emu
from poc.slices import Token


class RowInput(ProofInput):
    def __init__(self, packet, folder, approved):
        self.packet = packet
        self.folder = folder
        self.approved = approved
        self.prefix = (folder / "edge.bin").read_bytes()
        blind = self.prefix[:32]
        raw = (folder / "row.bin").read_bytes()
        (entry,) = np.fromfile(folder / "entry.bin", ENTRY)
        self.id = int(entry["token"])
        self.ck = checkpoint()
        _, _, t, _ = packet.selection()
        self.token = Token(DIMS, 16, t, [], [], layer0=True)
        if not 0 < entry["step"] <= packet.end or not 0 <= self.id < DIMS.vocab:
            raise ValueError("invalid origin")
        # A check of one context-independent row in the library's 16-lane
        # format. No synthetic tokens are served. Unused positions are zero.
        value = np.frombuffer(raw, "<u2").reshape(64, 8, 2, 128)
        a = dict(
            tokens=np.zeros(16, "<u4"),
            hidden=np.zeros((16, 5120), "<u2"),
            k=np.zeros((64, 16, 8, 128), "<u2"),
            v=np.zeros((64, 16, 8, 128), "<u2"),
        )
        a["tokens"][t] = self.id
        a["k"][:, t] = value[:, :, 0]
        a["v"][:, t] = value[:, :, 1]
        self.build(a, entry, raw, blind, emu.Emulator())
        if isinstance(packet, History):
            self.bridge += (folder / "origin.bin").read_bytes()
        if isinstance(packet, Fresh):
            self.bridge += (folder / "destinations.bin").read_bytes()

    def publish(self, public):
        self.publish_roots(public)
        name = {Live: "live", History: "history", Spot: "spot", Fresh: "fresh"}[type(self.packet)]
        (self.folder / (name + ".private")).write_bytes(self.bridge)
        (self.folder / (name + ".public")).write_bytes(spot_statement(self.packet, self.roots))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("commit", "check", "prove"))
    parser.add_argument("public", type=Path)
    parser.add_argument("sha")
    parser.add_argument("private", type=Path)
    parser.add_argument("--second")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--history", action="store_true")
    group.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    cls = Fresh if args.fresh else History if args.history else Live if args.live else Spot
    p = cls(args.public / "packet.json", args.sha)
    approved = json.loads(
        (Path(__file__).resolve().parents[1] / "results/decode_weights.json").read_bytes()
    )
    proof = RowInput(p, args.private, approved)
    if args.mode == "commit":
        proof.publish(args.public)
    else:
        if not args.second:
            parser.error("pin the second witness receipt")
        print(proof.prove(args.public, args.second, args.mode))
