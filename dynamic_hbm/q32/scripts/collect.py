"""Private development replay once to the first qualifying observation.

Save two branch openings and the first row. No 31 GiB snapshot is required.
The verifier never uses this program. This simulates the information needed
if the witness were to reveal its audit draw immediately after the answer.
"""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage, read
from hbm32.online import Service, initialize, prewarm, request_stream
from hbm32.proving import build_edge
from hbm32.runner import Profile
from hbm32.spot import Spot, select

from kvproof.challenges.paths import Tree
from kvproof.ledger import derive
from kvproof.serve import close_llm, run_stream


class Captured(Exception):
    pass


class Collector(Service):
    def __init__(self, img, writer, state, *, packet, destination, **kw):
        self.target = packet
        self.destination = destination
        self.payload = None
        super().__init__(img, writer, state, replay=True, **kw)

    def respond(self, i, root, label, nonce):
        digest = super().respond(i, root, label, nonce)
        if nonce.hex() == self.target.query()["nonce"]:
            if (
                i != self.target.end
                or digest != self.target.fields[5]
                or root != self.target.fields[2]
                or label != AUDIT.label
            ):
                raise ValueError("unmatched target")
            self.payload = self.image.engine.records[: AUDIT.records * 16].cpu().numpy().tobytes()
        return digest

    def settle(self, event, accepted):
        super().settle(event, accepted)
        p = self.target
        if self.state.step != p.end:
            return
        s = self.state
        if self.payload is None or s.root != p.fields[3] or s.setup != p.setup:
            raise ValueError("changed boundary")
        if not np.array_equal(self.writer.all(), s.table["kv"]):
            raise ValueError("directory mismatch")
        t0 = perf_counter()
        tree = Tree(s.table.tobytes(), derive("q32/v1/directory", s.blind), s.directory)
        rows = []

        def fetch(slot):
            raw = b"".join(
                layer.view(-1, 2048)[slot].view(torch.uint8).cpu().numpy().tobytes()
                for layer in self.image.native
            )
            rows.append(raw)
            return raw

        head = s.blind + s.directory + s.state
        _, edge, locations = build_edge(p, head, self.payload, tree, s, s.previous, fetch)
        private = self.destination
        first = locations[0][1]
        entry = s.table[first]
        if not entry["step"]:
            raise ValueError("first read hit an initial pad row")
        private.mkdir(mode=0o700)
        (private / "edge.bin").write_bytes(edge)
        (private / "row.bin").write_bytes(rows[0])
        (private / "entry.bin").write_bytes(entry.tobytes())
        live = {
            block * 16 + j
            for request in s.active.values()
            for pos, block in enumerate(request.blocks)
            for j in range(min(16, request.computed - 16 * pos))
        }
        self.stats = dict(
            step=p.end,
            receipt_id=p.query()["id"],
            prior_and_including_replies=self.answers,
            actual_slots_verified=len(s.table),
            extraction_s=perf_counter() - t0,
            retained_bytes=len(edge) + len(rows[0]) + entry.nbytes,
            observed_written=sum(int(s.table[slot]["step"] != 0) for _, slot, _ in locations),
            observed_active=sum(int(slot in live) for _, slot, _ in locations),
            reads=2,
            authenticated_row=1,
        )
        raise Captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    a = parser.parse_args()
    public = RESULTS / "expanded"
    private = PRIVATE / "expanded"
    sub = public / "spot"
    receipt = Spot(sub / "packet.json", a.sha)
    if select(public) != receipt.obj:
        raise ValueError("receipt does not follow the public rule")
    blind = (private / "blind.bin").read_bytes()
    req = request_stream(**read(private / "plan.json"))
    profile = Profile(**receipt.meta["profile"])
    start = perf_counter()
    llm = profile.open()
    try:
        torch.cuda.empty_cache()
        img = ServingImage(llm, blind, 48, max_records=AUDIT.records)
        prewarm(img)
        writer, state = initialize(img, req, profile, 128, blind)
        sink = Collector(
            img,
            writer,
            state,
            packet=receipt,
            destination=private / "spot",
            public=public,
            private=private,
            verbose=True,
        )
        try:
            run_stream(llm, req, sink)
        except Captured:
            sink.stats["development_s"] = perf_counter() - start
            print(sink.stats)
            (sub / "extraction.json").write_text(json.dumps(sink.stats, indent=2) + "\n")
        else:
            raise ValueError("target not found")
    finally:
        close_llm(llm)


if __name__ == "__main__":
    main()
