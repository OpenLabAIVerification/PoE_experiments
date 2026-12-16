"""An ordinary temporary allocation for gaps between large prefill batches.

No storage is borrowed from live activations. Release before a multi-token
forward, reacquire after two consecutive one-token-per-sequence forwards.
The transition predicate uses the committed row counts, never the challenge.
"""

from contextlib import contextmanager
from time import perf_counter_ns

import torch

from .engine import AUDIT, BIG, Engine
from .image import blit, compare, ring_weights
from .online import Service
from .runner import MiB, validate_ranges
from .state import fixed, tag


def single(counts):
    return bool(counts) and all(n == 1 for n in counts)


class Policy:
    def __init__(self, state):
        self.state = state
        self.streak = 0
        self.extended = False

    def __getattr__(self, k):
        return getattr(self.state, k)

    def advance(self, event, accepted, batch, *, final=False):
        root, boundary = self.state.advance(event, accepted, batch, final=final)
        self.streak = self.streak + 1 if single([n for _, _, n in event["write"]]) else 0
        self.extended = bool(self.meta["image"]["elastic_bytes"] and self.streak >= 2)
        if self.extended:
            # Include the extended layout in the actual timed challenge seed.
            # Session setup binds the extra byte count and deterministic rule.
            root = fixed("extended", root, tag("after-two-v1"))
        return root, boundary


class ElasticService(Service):
    def __init__(self, img, writer, state, **kw):
        self.size = img.profile["elastic_bytes"]
        self.offset = img.profile["kv"] + img.profile["pad"]
        if self.size < 0 or self.size % (2 * MiB) or self.offset + self.size > img.corpus.size:
            raise ValueError("unavailable pad range")
        self.base = img.engine
        self.extra = None
        self.intervals = []
        self.predicted = None
        self.streak = 0
        self.extended_answers = 0
        super().__init__(img, writer, Policy(state), **kw)

    @property
    def held(self):
        return self.extra is not None

    @property
    def expected(self):
        return self.image.corpus[self.offset : self.offset + self.size]

    def enter(self, i):
        if self.held or not self.size:
            raise ValueError("double allocation")
        start = perf_counter_ns()
        torch.cuda.empty_cache()
        extra = torch.empty(self.size, device="cuda", dtype=torch.uint8)
        image = self.image
        sizes = validate_ranges(image.weights, image.layers, (*image.pads, extra))
        total = image.profile["total"] + self.size
        if sum(sizes.values()) != total:
            raise ValueError("incorrect extended image")
        blit(self.expected, (extra,))
        names = ring_weights(image.weights)
        big = [image.weights[k] for k in names if image.weights[k].nbytes >= BIG]
        small = [image.weights[k] for k in names if image.weights[k].nbytes < BIG]
        image.engine = Engine(
            total,
            self.base.blind,
            large=(*big, *image.native, *image.pads, extra),
            small=small,
            max_records=AUDIT.records,
        )
        torch.cuda.synchronize()
        self.extra = extra
        ready = perf_counter_ns()
        self.intervals.append(
            dict(first=i, fill_start=start - self.origin, ready=ready - self.origin)
        )

    def leave(self):
        now = perf_counter_ns()
        if self.replay:
            # Private diagnostic readback only, before any allocator reuse.
            compare(self.extra, self.expected)
        self.image.engine = self.base
        self.extra = None
        torch.cuda.empty_cache()
        self.intervals[-1].update(
            last=self.state.step,
            release=now - self.origin,
            released=perf_counter_ns() - self.origin,
        )

    @contextmanager
    def installed(self):
        original = self.runner.execute_model

        def forward(*args, **kwargs):
            so = args[0] if args else kwargs["scheduler_output"]
            self.predicted = single(list(so.num_scheduled_tokens.values()))
            if self.held and not self.predicted:
                self.leave()
            return original(*args, **kwargs)

        self.origin = perf_counter_ns()
        self.runner.execute_model = forward
        try:
            yield
        finally:
            self.runner.execute_model = original
            self.duration = perf_counter_ns() - self.origin

    def settle(self, event, accepted):
        one = single([count for _, _, count in event["write"]])
        if event["write"] and self.predicted != one:
            raise ValueError("scheduler and worker disagree on the row counts")
        self.streak = self.streak + 1 if one else 0
        if self.held and not one:
            if event["write"]:
                raise ValueError("unexpected prefill before releasing the temporary allocation")
            self.leave()
        if self.size and self.streak >= 2 and not self.held:
            self.enter(event["step"])
        super().settle(event, accepted)
        if self.state.extended != self.held:
            raise ValueError("policy mismatch")

    def respond(self, i, root, label, nonce):
        if self.state.extended != self.held:
            raise ValueError("uncommitted occupancy")
        self.extended_answers += int(self.held)
        return super().respond(i, root, label, nonce)

    def report(self):
        if self.held:
            raise ValueError("missing terminal release")
        duration = sum(r["release"] - r["ready"] for r in self.intervals)
        fill = sum(r["ready"] - r["fill_start"] for r in self.intervals)
        release = sum(r["released"] - r["release"] for r in self.intervals)
        return dict(
            extra=self.size,
            intervals=self.intervals,
            reloads=len(self.intervals),
            held_ns=duration,
            load_ns=fill,
            release_ns=release,
            elapsed_ns=self.duration,
            held_fraction=duration / self.duration,
            extra_mean_B=duration * self.size / self.duration,
            extended_answers=self.extended_answers,
        )
