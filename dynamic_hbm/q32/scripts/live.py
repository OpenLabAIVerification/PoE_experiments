"""Preserve one zero-knowledge sample immediately after the timed reply."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from hbm32.engine import AUDIT
from hbm32.history import Recent
from hbm32.image import PRIVATE, RESULTS, ServingImage
from hbm32.memory import Meter
from hbm32.online import Service, initialize, prewarm, request_stream
from hbm32.proving import build_edge
from hbm32.runner import Profile
from hbm32.spot import History, Live, first_targets, pin

from kvproof.challenges.paths import Tree
from kvproof.ledger import derive, encode
from kvproof.serve import close_llm, run_stream


class Observation:
    """Only fields revealed at the actual cut. No future log or later state."""

    target = Live.target
    selection = Live.selection

    def __init__(self, state, root, nonce, digest, draw):
        self.meta = state.meta
        self.fields = [None, None, root, None, nonce, digest, draw]

    def query(self):
        return dict(nonce=self.fields[4].hex(), digest=self.fields[5].hex())

    def statement(self):
        # The public statement is constructed independently by the witness
        # after service. This extractor only needs the private openings.
        return None


class Retain:
    warmup = Live.warmup

    def __init__(self, image, state, dest, history=False):
        self.image = image
        self.state = state
        self.dest = dest
        self.stats = None
        self.queries = 0
        self.recent = Recent() if history else None
        if self.recent is not None:
            state.on_commit = self.recent.append

    def __call__(self, i, root, label, nonce, digest, scheduled, draw):
        self.queries += 1
        if (
            self.stats is not None
            or not self.warmup * 10**9 <= scheduled < 1800 * 10**9
            or i % Live.window
            or label != "chunk_c2"
        ):
            return
        start = perf_counter()
        s = self.state
        if i != s.step or s.previous != root:
            raise ValueError("not a settled directory boundary")
        p = Observation(s, root, nonce, digest, draw)
        _, expected, pair, _ = p.target()
        rec = self.image.engine.records[: AUDIT.records * 16].cpu().numpy().tobytes()
        tree = Tree(s.table.tobytes(), derive("q32/v1/directory", s.blind), s.directory)
        rows = []

        def fetch(slot):
            b = b"".join(
                layer.view(-1, 2048)[slot].view(torch.uint8).cpu().numpy().tobytes()
                for layer in self.image.native
            )
            rows.append(b)
            return b

        _, edge, where = build_edge(p, s.blind + s.directory + s.state, rec, tree, s, root, fetch)
        entry = s.table[expected]
        if where[0] != (0, expected, pair) or not entry["step"]:
            raise ValueError("first read does not target a written layer-zero row")
        materials = [("edge", edge), ("row", rows[0]), ("entry", entry.tobytes())]
        if self.recent is not None:
            self.history, opening = self.recent.witness(s, where)
            materials.append(("origin", opening))
        materials.extend(self.additional(i))
        for name, value in materials:
            with (self.dest / (name + ".bin")).open("xb") as f:
                f.write(value)
        self.fields = p.fields[2], *p.fields[-3:]
        self.stats = dict(
            step=i,
            receipt_id=self.queries - 1,
            candidates=len(first_targets(root, nonce)),
            retained_bytes=sum(len(v) for _, v in materials),
            witnessed_input_bytes=1024,
            checked_v_bytes=16,
            extraction_s=perf_counter() - start,
        )
        print("retained", self.stats)

    def additional(self, i):
        return []

    def expected_files(self, packet):
        return []

    def verify(self, packet):
        if (
            self.stats is None
            or self.stats["receipt_id"] != packet.query()["id"]
            or self.stats["step"] != packet.end
            or self.fields != (packet.fields[2], *packet.fields[-3:])
        ):
            raise ValueError("retention and independent selection disagree")
        files = [x.name for x in self.dest.iterdir()]
        expected = ["edge.bin", "entry.bin", "row.bin"]
        if self.recent is not None:
            if packet.history != self.history:
                raise ValueError("witness and prover have different historical commitments")
            expected.append("origin.bin")
            self.stats["max_ring_payload_B"] = self.recent.max_bytes
        expected.extend(self.expected_files(packet))
        if sorted(files) != sorted(expected):
            raise ValueError("unexpected retained data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--history", action="store_true")
    a = parser.parse_args()
    if Path(a.name).name != a.name or a.name in ("", ".", ".."):
        parser.error("use an unused directory name")
    public = RESULTS / a.name
    private = PRIVATE / a.name
    public.mkdir()
    private.mkdir(mode=0o700)
    m = Meter()
    m.sample("context")
    profile = Profile(7968, 16, 128, 4096, False, True)
    req = request_stream("compact", seed=8270, reps=16)
    llm = profile.open()
    sink = None
    try:
        m.sample("new_llm", detail=True)
        torch.cuda.empty_cache()
        blind = os.urandom(32)
        img = ServingImage(
            llm,
            blind,
            48,
            max_records=AUDIT.records,
            verify_weights=True,
            challenge_order=Live.order,
        )
        prewarm(img)
        writer, state = initialize(img, req, profile, Live.window, blind)
        m.sample("prepared", detail=True)
        torch.cuda.reset_peak_memory_stats()
        keep = Retain(img, state, private, a.history)
        sink = Service(
            img,
            writer,
            state,
            public=public,
            private=private,
            mode="random",
            save_journal=False,
            observe=keep,
            verbose=True,
        )
        stats, _ = run_stream(llm, req, sink)
        row = m.sample("served", detail=True)
        evidence = sink.verify_final()
        if keep.queries != evidence["answers"]:
            raise ValueError("observation count")
        (public / "service_times.json").write_bytes(encode(sink.times) + b"\n")
        report = dict(
            info=m.info,
            evidence=evidence,
            run=stats,
            setup_s=img.costs,
            series=m.series,
            cuda_gap=row["capacity"] - img.profile["total"],
            nvml_gap=row["nvml_total"] - img.profile["total"],
            retention=keep.stats,
        )
        sha = pin(public, public / "packet.json", live=True, history=a.history)
        case = History if a.history else Live
        keep.verify(case(public / "packet.json", sha))
        (public / "record.json").write_text(json.dumps(report, indent=2) + "\n")
        print("verified first receipt", sha)
    finally:
        if sink:
            sink.abort()
        close_llm(llm)


if __name__ == "__main__":
    main()
