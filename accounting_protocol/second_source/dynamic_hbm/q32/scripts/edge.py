import argparse
from pathlib import Path
from time import perf_counter

from hbm32.proving import prepare_edge
from hbm32.window import Pinned, PrivateWindow

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packet", type=Path)
    p.add_argument("sha")
    p.add_argument("private", type=Path)
    args = p.parse_args()
    start = perf_counter()
    packet = Pinned(args.packet, args.sha)
    window = PrivateWindow(packet, args.private)
    public, private, where = prepare_edge(window)
    print(
        "selection",
        packet.selection(),
        "statement B",
        len(public),
        "private B",
        len(private),
        "preparation s",
        perf_counter() - start,
    )
    (args.private / "edge.public").write_bytes(public)
    (args.private / "edge.private").write_bytes(private)
