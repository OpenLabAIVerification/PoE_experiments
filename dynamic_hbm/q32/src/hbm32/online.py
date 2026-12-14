"""Serving, private replay and extraction of a finite witness window."""

import os
import struct
from pathlib import Path
from random import Random
from time import perf_counter

import msgspec
import numpy as np
import torch

from kvproof.ledger import encode
from kvproof.record import header_for
from kvproof.serve import runner_of
from kvproof.transcript import Transcript
from kvproof.workloads import Request, workload

from .engine import AUDIT, BULK, RECIPES, SCATTER
from .image import read
from .rows import OUT, Rows
from .runner import demand
from .state import Session, init_table, setup
from .witness import Endpoint, Record

LEN = struct.Struct("<I")


def request_stream(name, seed=8123, reps=1):
    if name == "proof":
        # Issue more writes than the pool holds. With caching disabled,
        # LIFO reuse can still leave most positions at their initial value.
        rng = Random(seed)

        def ids(n):
            return tuple(rng.randrange(1000, 100000) for _ in range(n))

        req = [Request(i + 1, 0, ids(1024), 1) for i in range(128)]
        req.extend(Request(129 + i, 1025, ids(256), 144) for i in range(16))
        return req
    if name == "stream":
        return workload("sustained", seed, reps)[1]
    if name == "extended":
        # 16 initial requests and sustained replacements. Even the longest
        # allowed prompt plus generation fits in 7,904 positions. The pool
        # can therefore accommodate all 16 without sharing or preemption.
        rng = Random(seed)
        out = []
        for i in range(16 * reps):
            ids = tuple(rng.randrange(1000, 100000) for _ in range(rng.randint(5824, 6208)))
            out.append(Request(i + 1, 50 * max(0, i - 15), ids, rng.randint(1416, 1696)))
        return out
    if name == "compact":
        # Sustained demand with no prefix sharing. Never exceeds the 4096-token
        # context and cap working-set pressure by the number of active sequences.
        rng = Random(seed)
        out = []
        for i in range(64 * reps):
            lo, hi = ((64, 255), (256, 511), (512, 1535), (1536, 3455))[rng.randrange(4)]
            n = rng.randint(lo, hi)
            ids = tuple(rng.randrange(1000, 100000) for _ in range(n))
            out.append(Request(i + 1, i * 5, ids, rng.randint(80, 264)))
        return out
    if reps != 1:
        raise ValueError("use compact or stream for repetitions")
    return demand(name, seed)


def append_log(f, event, accepted, batch):
    data = msgspec.msgpack.encode([event, accepted, batch.tobytes()])
    f.write(LEN.pack(len(data)))
    f.write(data)


def load_log(path):
    with Path(path).open("rb") as f:
        while header := f.read(4):
            if len(header) != 4:
                raise ValueError("truncated log length")
            (n,) = LEN.unpack(header)
            if not 0 < n <= 32 << 20:
                raise ValueError("invalid log frame")
            buf = f.read(n)
            if len(buf) != n:
                raise ValueError("truncated log frame")
            event, accepted, raw = msgspec.msgpack.decode(buf)
            if not isinstance(raw, bytes) or len(raw) % OUT.itemsize:
                raise ValueError("invalid worker row payload")
            yield event, accepted, np.frombuffer(raw, OUT)


def initialize(img, requests, profile, window, blind, limit=None):
    if any(
        not (0 < r.rid < 2**32 - 1 and len(r.prompt) + r.limit <= profile.context) for r in requests
    ):
        raise ValueError("request outside the declared profile")
    if img.engine.blind != blind:
        raise ValueError("wrong engine key")
    meta, root = setup(profile.json(), img.profile, blind, requests, window)
    writer = Rows(img.layers, blind, limit or max(1024, profile.tokens))
    table = init_table(writer.all())
    state = Session(meta, blind, requests, table)
    if state.setup != root:
        raise ValueError("incorrect setup")
    return writer, state


class Window:
    """Only invoked after the original timed responses, on a private replay."""

    def __init__(self, path, start, size):
        if start % size:
            raise ValueError("expected an authenticated boundary")
        self.path = path
        self.start = start
        self.end = start + size
        self.saved = False
        path.mkdir(mode=0o700)

    def anchor(self, state, img):
        d = dict(
            meta=state.meta,
            previous=state.previous.hex(),
            blind=state.blind.hex(),
            start=state.step,
            root=state.root.hex(),
            state=state.context(),
            end=self.end,
        )
        (self.path / "anchor.json").write_bytes(encode(d))
        (self.path / "directory.bin").write_bytes(state.table.tobytes())
        img.snapshot(self.path / "kv.bin")
        self.saved = True

    def trace(self, step, img, slots, tokens, hidden):
        if not self.start < step <= self.end:
            return
        if not self.saved:
            raise ValueError("missing window anchor")
        # No GPU material here goes to the verifier.
        path = self.path / f"{step}.npz"
        slot = slots.cpu().numpy().copy()
        kv = np.stack(
            [
                t.view(-1, 2048).index_select(0, slots).view(torch.uint8).cpu().numpy()
                for t in img.native
            ],
            axis=1,
        )
        np.savez(
            path,
            slots=slot,
            tokens=tokens.cpu().numpy(),
            kv=kv,
            hidden=hidden.view(torch.uint8).cpu().numpy(),
        )

    def packet(self, i, event, accepted, batch):
        if self.start < i <= self.end:
            with (self.path / "updates.bin").open("ab") as f:
                append_log(f, event, accepted, batch)

    def records(self, i, label, nonce, img):
        if self.start < i <= self.end and label == "chunk_c2":
            n = AUDIT.records * 16
            data = img.engine.records[:n].cpu().numpy()
            (self.path / f"records_{nonce.hex()}.bin").write_bytes(data.tobytes())


class Service:
    def __init__(
        self,
        img,
        writer,
        state,
        *,
        public,
        private,
        mode="random",
        forced=None,
        replay=False,
        window=None,
        verbose=False,
        save_journal=True,
        observe=None,
        follow=False,
    ):
        if replay and (not save_journal or observe is not None):
            raise ValueError("private replay needs the original log and completed receipts")
        self.runner = runner_of(img.llm)
        self.image = img
        self.writer = writer
        self.state = state
        self.public = public
        self.private = private
        self.replay = replay
        self.capture = window
        self.verbose = verbose
        self.answers = self.writes = self.batches = 0
        self.times = []
        self.pubfile = public / "witness.jsonl"
        self.steps = private / "updates.bin"
        self.done = False
        self.start = perf_counter()
        if replay:
            if read(public / "metadata.json") != state.meta:
                raise ValueError("profile or request plan mismatch")
            if follow:
                from .follow import Follower

                self.rx = Follower(self.pubfile, self.steps)
                self.log = self.rx.updates()
            else:
                self.rx = Record(self.pubfile)
                self.log = load_log(self.steps)
            self.transcript = Transcript(
                header_for(img.layers), [r.public() for r in state.requests.values()]
            )
            self.rx.check(0, state.setup, state.root)
            if self.capture and self.capture.start == 0:
                self.capture.anchor(state, img)
        else:
            (public / "metadata.json").write_bytes(encode(state.meta) + b"\n")
            if save_journal:
                (private / "blind.bin").write_bytes(state.blind)
            self.log = self.steps.open("xb") if save_journal else None
            self.tx = Endpoint(self.pubfile, mode, forced or {}, observe=observe)
            self.tx.send(0, state.setup, state.root, self.respond)

    def after_forward(self, event, slots):
        n = slots.numel()
        h = self.runner.execute_model_state.hidden_states[:n]
        ids = self.runner.input_ids.gpu[:n]
        self.writer.launch(slots, ids, h)
        if self.capture:
            self.capture.trace(event["step"], self.image, slots, ids, h)

    def respond(self, i, root, label, nonce):
        rec = RECIPES[label]
        result = self.image.engine.run(rec, root, nonce)
        self.answers += 1
        self.times.append(
            dict(i=i, label=label, **{k: v for k, v in result.items() if k != "answer"})
        )
        if self.capture:
            self.capture.records(i, label, nonce, self.image)
        return bytes.fromhex(result["answer"])

    def settle(self, event, accepted):
        batch = self.writer.read() if self.writer.n else np.empty(0, dtype=OUT)
        i = event["step"]
        last = not event["write"]
        if self.replay:
            wanted, out, rows = next(self.log)
            event["us"] = wanted["us"]
            if event != wanted or accepted != out:
                raise ValueError(f"changed placement or token at {i}")
            if not np.array_equal(rows, batch):
                diff = {name: int((rows[name] != batch[name]).sum()) for name in OUT.names}
                raise ValueError(f"changed write at {i}: {diff}")
            self.transcript.apply(event, accepted)
        root, boundary = self.state.advance(event, accepted, batch, final=last)
        if self.replay:
            self.rx.check(i, root, boundary)
            if self.capture:
                self.capture.packet(i, event, accepted, batch)
                if i == self.capture.start:
                    self.capture.anchor(self.state, self.image)
            for q in self.rx.receipts.get(i, []):
                answer = self.respond(i, root, q["label"], bytes.fromhex(q["nonce"]))
                if answer.hex() != q["digest"]:
                    raise ValueError(f"changed answer at {i}")
        else:
            if self.log is not None:
                append_log(self.log, event, accepted, batch)
            self.tx.send(i, root, boundary, self.respond, last=last)
        self.writes += len(batch)
        self.batches += 1
        if self.verbose and (i == 1 or i % 500 == 0 or last):
            print(
                "step",
                i,
                "answers",
                self.answers,
                "seconds",
                round(perf_counter() - self.start, 2),
                "free",
                torch.cuda.mem_get_info()[0],
            )

    def finalize(self):
        if self.replay:
            self.transcript.finish()
            if (
                next(self.log, None) is not None
                or len(self.rx.cuts) != self.batches + 1
                or self.answers != self.rx.count
            ):
                raise ValueError("incomplete replay")
        else:
            if self.log is not None:
                self.log.close()
            self.tx.close()
        if self.state.active or self.writer.n:
            raise ValueError("unclosed worker state")
        self.done = True

    def verify_final(self):
        if not self.done:
            raise ValueError("missing terminal release")
        self.image.check_layout()
        if not np.array_equal(self.writer.all(), self.state.table["kv"]):
            raise ValueError("directory disagrees with final GPU bytes")
        self.image.verify_pad()
        r = Record(self.pubfile)
        r.check(self.batches, self.state.previous, self.state.root)
        if self.answers != r.count:
            raise ValueError("reply count")
        return dict(
            answers=self.answers,
            steps=self.batches,
            writes=self.writes,
            terminal=self.state.root.hex(),
            receipt=r.digest,
        )

    def abort(self):
        if hasattr(self, "tx") and not self.done:
            self.tx.socket.close()
            self.tx.child.wait(timeout=15)


def prewarm(img):
    for recipe in (AUDIT, SCATTER, BULK):
        img.engine.run(recipe, bytes(32), os.urandom(32))
