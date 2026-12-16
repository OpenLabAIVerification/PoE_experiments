"""Private preparation of the linked proof, plus a coherent stale-leaf negative control."""

import argparse
import json
from pathlib import Path

import numpy as np
from blake3 import blake3
from hbm32.proving import opening, prepare_edge
from hbm32.second_draw import bridge_statement, challenge
from hbm32.state import fixed
from hbm32.window import Pinned, PrivateWindow

from kvproof.challenges.paths import Tree
from kvproof.ledger import derive


def prepare(packet, path, authority):
    window = PrivateWindow(packet, path)
    key = derive("q32/v1/directory", window.blind)
    previous = Tree(window.initial.tobytes(), key, window.state.directory)
    statement, edge, locations = prepare_edge(window)
    state = window.state
    bridge = bridge_statement(packet, authority)
    other = (path / "bridge.private").read_bytes()
    if (
        bridge != (path / "bridge.public").read_bytes()
        or statement != bridge[:352]
        or edge[:4320] != other[:4320]
        or len(edge) != 12784
        or len(other) != 8512
    ):
        raise ValueError("the two witnesses do not share the same journal")
    core = edge + other[4320:]
    chosen = packet.selection()[2]
    selected = int(window.updates[-1][2]["slot"][chosen])
    if not all(state.table[x]["step"] != 0 for _, x, _ in locations):
        raise ValueError("joint experiment specifically requires two written-origin hits")
    q = packet.query()
    rand = derive(
        "q32/v1/audit",
        bytes.fromhex(q["nonce"]),
        bytes.fromhex(q["digest"]),
        bytes.fromhex(q["draw"]),
    )
    control = int.from_bytes(rand[24:32], "little") * 7168 >> 64

    def final(table, name):
        directory = blake3(table.view(np.uint8), key=key).digest()
        after = Tree(table.tobytes(), key, directory)
        end = fixed("boundary", state.setup, state.previous, directory, state.state, state.blind)
        real = bytes.fromhex(packet.cuts[packet.end]["end"])
        if (end == real) != (name == "joined"):
            raise ValueError("incorrect terminal root")
        parts = [core, directory, state.state]
        for _, slot, _ in locations:
            parts.append(after.branch(slot // 16, 13))
        for index in (selected // 16, control):
            parts.extend((opening(previous, index, 13), after.branch(index, 13)))
        (path / f"{name}.public").write_bytes(bridge + end)
        (path / f"{name}.private").write_bytes(b"".join(parts))

    final(state.table, "joined")
    # Keep every nonce, step, write, answer, draw and prior tree. Restore one
    # genuinely older row at the end, regenerating even the new checkpoint
    # and every new authentication path. Public anchoring alone must not be
    # the reason that the circuit rejects this hypothetical alternative log.
    bad = state.table.copy()
    bad[selected] = window.initial[selected]
    if bad[selected]["step"] == 0 or bad[selected]["kv"] == state.table[selected]["kv"]:
        raise ValueError("expected a genuine, different predecessor")
    final(bad, "stale")
    active = {
        int(16 * req.blocks[j // 16] + j % 16)
        for req in state.active.values()
        for j in range(req.computed)
    }
    return dict(
        predecessor_untouched=int(np.count_nonzero(window.initial["step"] == 0)),
        reads=len(locations),
        inherited=sum(int(state.table[s]["step"] <= packet.start) for _, s, _ in locations),
        live=sum(int(s in active) for _, s, _ in locations),
        prior_existing=True,
        sample=packet.selection(),
        directory_checks=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("public", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("sha")
    p.add_argument("second")
    args = p.parse_args()
    packet = Pinned(args.public / "packet.json", args.sha)
    _, roots, _ = challenge(
        packet, args.public / "roots.json", args.public / "second.json", args.second
    )
    out = prepare(packet, args.private, roots)
    print(out)
    (args.public / "sources.json").write_text(json.dumps(out, indent=2) + "\n")
