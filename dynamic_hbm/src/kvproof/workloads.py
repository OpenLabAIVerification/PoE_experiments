"""Reproducible, synthetic request streams. Arrival times are serving iterations."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Request:
    rid: int
    arrival: int
    prompt: tuple[int, ...]
    limit: int

    def public(self):
        return [self.rid, self.arrival, list(self.prompt), self.limit]


def workload(name, seed=5015, repetitions=1):
    """Return config dict and list of Request. Each repeat has new prompts."""
    rng = Random(seed)
    requests = []

    def ids(n):
        return tuple(rng.randrange(1000, 100000) for _ in range(n))

    def submit(t, length, limit, prefix=()):
        if length <= len(prefix):
            raise ValueError("need a suffix")
        requests.append(
            Request(len(requests) + 1, t + offset, prefix + ids(length - len(prefix)), limit)
        )

    def configure(blocks, batch, tokens, context, prefix=True):
        return dict(blocks=blocks, batch=batch, tokens=tokens, context=context, prefix=prefix)

    if repetitions < 1:
        raise ValueError("invalid repeat count")
    offset = 0
    for _ in range(repetitions):
        if name == "tiny":
            cfg = configure(16, 4, 48, 192)
            shared = ids(48)
            submit(0, 75, 12, shared)
            submit(2, 55, 6, shared)
            submit(3, 92, 3)
            submit(8, 41, 5)
            submit(13, 61, 6, shared)
            submit(15, 35, 7)
            offset += 22
        elif name == "offload":
            cfg = configure(24, 4, 96, 320)
            cfg["offload_gib"] = 0.25
            families = [ids(128) for _ in range(4)]
            for i in range(13):
                submit(i * 6, 141, 4, families[i % 4])
            offset += 78
        elif name == "pressure":
            cfg = configure(24, 8, 96, 320, False)
            for i in range(14):
                submit(i // 2, rng.randint(55, 137), rng.randint(10, 25))
            offset += 60
        elif name in ("churn", "noprefix"):
            cfg = configure(56, 12, 128, 512, name == "churn")
            families = [ids(96) for _ in range(3)]
            for i in range(32):
                submit(i * 2, rng.randint(99, 215), rng.randint(4, 20), families[i % 3])
            offset += 64
        elif name == "wide":
            cfg = configure(32768, 96, 2048, 8192)
            families = [ids(n) for n in (256, 512, 768, 1024)]
            for i in range(144):
                p = families[i % 4] if i % 5 else ()
                submit(i // 4, len(p) + rng.randint(4097, 6200), rng.randint(288, 480), p)
            offset += 750
        elif name == "sustained":
            cfg = configure(8192, 64, 1024, 8192)
            families = [ids(n) for n in (256, 512, 1024, 1536, 2048, 1024, 768, 384)]
            for i in range(128):
                p = families[i % 8] if i % 5 else ()
                lo, hi = [(32, 384), (128, 896), (896, 2304), (2560, 4608)][rng.randrange(4)]
                submit(i * 4, len(p) + rng.randint(lo, hi), rng.randint(40, 344), p)
            offset += 608
        elif name == "mixed":
            cfg = configure(512, 32, 512, 1536)
            families = [ids(n) for n in (64, 128, 256, 320)]
            for i in range(96):
                p = families[i % 4] if i % 5 else ()
                submit(i * 2, len(p) + rng.randint(17, 459), rng.randint(8, 96), p)
            offset += 192
        elif name in ("decode", "full"):
            n = 32 if name == "decode" else 128
            cfg = configure(n * 16, n, 512, 256, False)
            for _row in range(n):
                submit(0, 63, 128)
            offset += 128 + (n * 63 + 511) // 512 - 1
        else:
            raise ValueError(f"unknown workload {name!r}")
    return cfg, requests
