"""An advance slot commitment and real KV snapshots at Qwen3 layer boundaries."""

import copy
from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from blake3 import blake3

from kvproof.ledger import derive, encode
from kvproof.record import Recorder, header_for
from kvproof.serve import runner_of
from kvproof.transcript import Transcript

from .door import Gate
from .engine import RECIPES
from .image import read
from .layer_clock import LAW, NS, SPACING, LayerLog, token
from .online import Service, append_log, load_log
from .rows import OUT
from .state import SER

PIECE = 4096
DEPTH = 64
ROW = PIECE * DEPTH


def announcement(state, event):
    """Predict destinations before the model runs, independently of slot_mapping."""
    if (
        event["step"] != state.step + 1
        or event["us"] != 0
        or event["clear"]
        or event["restore"]
        or not event["write"]
    ):
        raise ValueError("unexpected pre-forward event")
    blocks = {r: a.blocks for r, a in state.active.items()}
    for r in event["release"]:
        del blocks[r]
    for r, logical, block in event["bind"]:
        before = blocks.get(r, [])
        if logical != len(before) or not 0 <= block < len(state.table) // 16:
            raise ValueError("misplaced block")
        # Never modify the settled state in the announcement.
        blocks[r] = before + [block]
    slots = []
    for r, p, n in event["write"]:
        if p < 0 or n < 1 or p + n > 16 * len(blocks[r]):
            raise ValueError("invalid row range")
        owner = blocks[r]
        slots.extend(16 * owner[x // 16] + x % 16 for x in range(p, p + n))
    if len(set(slots)) != len(slots):
        raise ValueError("aliased write")
    payload = SER([event["step"], event["release"], event["bind"], event["write"], slots])
    key = derive("q32/live-layers/1/announce", state.blind)
    digest = blake3(state.root + payload, key=key).digest()
    return digest, slots


def gather(native, slots):
    """Private replay only. Keep the transient GPU buffer small."""
    if len(native) != DEPTH or not 0 < len(slots) <= 128:
        raise ValueError("unexpected diagnostic geometry")
    indices = torch.tensor(slots, dtype=torch.long, device=native[0].device)
    out = np.empty((len(slots), DEPTH, PIECE), np.uint8)
    for start in range(0, DEPTH, 8):
        tensors = native[start : start + 8]
        gpu = torch.stack([x.view(-1, PIECE // 2).index_select(0, indices) for x in tensors], dim=1)
        out[:, start : start + 8] = gpu.view(torch.uint8).cpu().numpy()
        del gpu
    return out


def check_rows(rows, expected, key):
    if (
        rows.dtype != np.uint8
        or rows.shape != (len(expected), DEPTH, PIECE)
        or expected.dtype != np.dtype("V32")
    ):
        raise ValueError("invalid native rows")
    for row, digest in zip(rows, expected, strict=True):
        if blake3(row, key=key).digest() != bytes(digest):
            raise ValueError("a complete physical row differs from its logged hash")


def split_check(old, new, gate, k):
    """Check all bytes, including indistinguishable old and new pieces."""
    token(1, k)
    if any(x.dtype != np.uint8 or x.shape != (len(old), DEPTH, PIECE) for x in (old, new, gate)):
        raise ValueError("invalid native pieces")
    if not np.array_equal(gate[:, :k], new[:, :k]):
        raise ValueError("missing a completed layer")
    if not np.array_equal(gate[:, k:], old[:, k:]):
        raise ValueError("overwrote a future layer")
    equal = np.all(old == new, axis=2)
    return dict(
        pieces=int(equal.size),
        same=int(equal.sum()),
        old=len(old) * (DEPTH - k),
        new=len(old) * k,
        distinct_new=int((~equal[:, :k]).sum()),
        distinct_old=int((~equal[:, k:]).sum()),
    )


class LayerRecorder(Recorder):
    """Intercept the eager worker after input preparation, before any decoder writes."""

    @contextmanager
    def installed(self):
        runner = self.runner
        layers = runner.get_model().model.layers
        if len(layers) != DEPTH or self.padding or self.placement.offload:
            raise ValueError("unexpected runner")
        prepare, forward = self.placement.begin, runner._model_forward
        pending = None

        def begin(so):
            nonlocal pending
            if pending is not None:
                raise RuntimeError("unconsumed scheduler output")
            delta = prepare(so)
            pending = so, delta
            return delta

        def model_forward(*args, **kwargs):
            nonlocal pending
            if pending is None:
                raise RuntimeError("forward without schedule")
            so, delta = pending
            pending = None
            event = copy.copy(self.placement).end(so, runner.input_batch, delta)
            self.sink.begin(event)
            self.sink.layer(0)
            return forward(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(self.placement, "begin", begin))
            stack.enter_context(patch.object(runner, "_model_forward", model_forward))
            for k in range(SPACING, DEPTH + 1, SPACING):

                def point(module, args, output, k=k):
                    self.sink.layer(k)

                stack.callback(layers[k - 1].register_forward_hook(point).remove)
            stack.enter_context(super().installed())
            yield self
            if pending is not None:
                raise ValueError("forward skipped")


class LayerService:
    def __init__(self, img, writer, state, *, public, private, replay=False):
        self.runner = runner_of(img.llm)
        self.image = img
        self.writer = writer
        self.state = state
        self.capture = None
        self.replay = replay
        self.diagnostics = None
        self.answers = self.writes = self.batches = 0
        self.pubfile = public / "witness.jsonl"
        self.steps = private / "updates.bin"
        self.done = False
        self.event = self.gate = self.log = None
        self.start = perf_counter()
        if img.profile["layer_law"] != LAW or state.meta["window"] != 128:
            raise ValueError("unsupported experiment")
        if replay:
            if read(public / "metadata.json") != state.meta:
                raise ValueError("profile or request plan mismatch")
            self.rx = LayerLog(self.pubfile)
            self.log = load_log(self.steps)
            self.transcript = Transcript(
                header_for(img.layers), [r.public() for r in state.requests.values()]
            )
            self.rx.check(0, state.setup, state.root)
            self.splits = []
            self.stop = min(self.rx.cuts[-1]["received_ns"], 1800 * NS)
            self.active_ns = self.writer_ns = 0
        else:
            (public / "metadata.json").write_bytes(encode(state.meta) + b"\n")
            (private / "blind.bin").write_bytes(state.blind)
            self.log = self.steps.open("xb")
            self.gate = Gate(img.engine)
            try:
                self.gate.start(self.pubfile)
                self.gate.publish(0, state.setup, state.root)
            except BaseException:
                self.abort()
                raise

    def begin(self, event):
        if self.event is not None or self.writer.n:
            raise RuntimeError("step still in progress")
        self.event = event
        self.k = -SPACING
        digest, self.slots = announcement(self.state, event)
        i = event["step"]
        if self.replay:
            if self.rx.begins[i]["schedule"] != digest.hex():
                raise ValueError(f"unmatched pre-forward announcement at {i}")
            self.questions = {q["k"]: q for q in self.rx.receipts.get(i, [])}
            if self.questions:
                self.observed = {}
                self.old = gather(self.image.native, self.slots)
                check_rows(self.old, self.state.table["kv"][self.slots], self.writer.kvkey)
        else:
            self.gate.announce(i, digest)

    def verify_answer(self, q):
        result = self.image.engine.run(
            RECIPES[q["label"]], bytes.fromhex(q["target"]), bytes.fromhex(q["nonce"])
        )
        if result["answer"] != q["digest"]:
            raise ValueError(f"changed response at step {q['i']}, layer {q['k']}")
        self.answers += 1

    def layer(self, k):
        if (
            self.event is None
            or k != self.k + SPACING
            or torch.cuda.current_stream() != self.writer.stream
        ):
            raise ValueError("unexpected gate order or stream")
        self.k = k
        if self.replay:
            if k in self.questions:
                self.verify_answer(self.questions[k])
                self.observed[k] = gather(self.image.native, self.slots)
                if self.diagnostics is not None:
                    self.diagnostics.observe(self.questions[k], self.slots, self.old)
        else:
            self.gate.layer(self.event["step"], k)

    def after_forward(self, event, slots):
        if self.event != event or self.k != DEPTH:
            raise ValueError("changed schedule or skipped a layer")
        Service.after_forward(self, event, slots)

    def _verify_split(self, batch):
        new = gather(self.image.native, self.slots)
        check_rows(new, batch["kv"], self.writer.kvkey)
        if self.observed.keys() != self.questions.keys():
            raise ValueError("missing paused state")
        for k, paused in self.observed.items():
            row = split_check(self.old, new, paused, k)
            self.splits.append(dict(id=self.questions[k]["id"], **row))
            if self.diagnostics is not None:
                self.diagnostics.compare(self.questions[k], self.old, new)
        self.old = self.observed = None

    def settle(self, event, accepted):
        batch = self.writer.read() if self.writer.n else np.empty(0, dtype=OUT)
        i = event["step"]
        last = not event["write"]
        if last != (self.event is None) or (not last and batch["slot"].tolist() != self.slots):
            raise ValueError("worker disagrees with advance schedule")
        if self.replay:
            wanted, tokens, rows = next(self.log)
            event["us"] = wanted["us"]
            if event != wanted or tokens != accepted or not np.array_equal(rows, batch):
                raise ValueError(f"changed placement, token or row at {i}")
            if not last and self.questions:
                self._verify_split(batch)
            cuts = self.rx.cuts
            duration = min(cuts[i]["received_ns"], self.stop) - min(
                cuts[i - 1]["received_ns"], self.stop
            )
            self.active_ns += duration * sum(r.computed for r in self.state.active.values())
            self.writer_ns += duration * len(batch)
            self.transcript.apply(event, accepted)
        root, boundary = self.state.advance(event, accepted, batch, final=last)
        if self.replay:
            self.rx.check(i, root, boundary)
            if self.capture is not None:
                self.capture.packet(i, event, accepted, batch)
                if i == self.capture.start:
                    self.capture.anchor(self.state, self.image)
            if sum(r.computed for r in self.state.active.values()) != np.count_nonzero(
                self.transcript.replay.active
            ):
                raise ValueError("shared prefixes or inconsistent active KV")
            if last:
                for q in self.rx.receipts.get(i, []):
                    self.verify_answer(q)
        else:
            append_log(self.log, event, accepted, batch)
            self.gate.publish(i, root, boundary, last)
        self.event = None
        self.writes += len(batch)
        self.batches += 1
        if i == 1 or i % 500 == 0 or last:
            print(
                "step",
                i,
                "answers" if self.replay else "announcements",
                self.answers if self.replay else i - int(last),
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
                or len(self.splits) + len(self.rx.receipts.get(self.batches, [])) != self.answers
            ):
                raise ValueError("incomplete replay")
        else:
            self.log.close()
            self.gate.finish()
        if self.state.active or self.writer.n or self.event:
            raise ValueError("unclosed worker state")
        self.done = True

    def verify_final(self):
        if not self.done:
            raise ValueError("missing terminal release")
        self.image.check_layout()
        if not np.array_equal(self.writer.all(), self.state.table["kv"]):
            raise ValueError("directory disagrees with final GPU bytes")
        self.image.verify_pad()
        r = self.rx if self.replay else LayerLog(self.pubfile)
        r.check(self.batches, self.state.previous, self.state.root)
        if len(r.begins) != self.batches - 1 or len(r.cuts) != self.batches + 1:
            raise ValueError("incomplete public transcript")
        return dict(
            answers=r.count,
            steps=self.batches,
            writes=self.writes,
            terminal=self.state.root.hex(),
            receipt=r.digest,
        )

    def diagnostic(self):
        if not self.done or not self.replay:
            raise ValueError("need a closed replay")
        return dict(
            stop_ns=self.stop,
            active_slot_ns=self.active_ns,
            scheduled_slot_ns=self.writer_ns,
            splits=self.splits,
        )

    def abort(self):
        if self.log is not None:
            self.log.close()
        if self.gate is not None:
            self.gate.close()
