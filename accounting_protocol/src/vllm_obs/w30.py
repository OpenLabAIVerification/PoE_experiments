"""The 30-minute workloads of REQUIREMENTS rows M and T, in scripts/vllm_memory.py's request format.

Each workload is a list of (arrival_s, prompt_len, gen_len, prefix_id): scripts/vllm_memory.py's run_workload sends
each request when its arrival time has passed (wall time), with random prompt tokens (seeded by the workload's name)
and, for prefix_id 0-3, one of its four shared 1,500-token prefixes (random.Random(7)) at the start of the prompt;
greedy decoding of exactly gen_len tokens. The request lists are seeded by the workload's name (zlib.crc32), so every
process and configuration sends the same requests.

- mixed: Poisson arrivals at RATE requests per second for `duration` seconds. User text lognormal (median 800 tokens,
  sigma 0.8, clipped to 100-6,000); output lognormal (median 200, sigma 0.8, clipped to 16-1,500). Half of the
  requests start with one of the four shared prefixes (a system prompt, uniform), followed by the user text; the
  others are the user text alone. At this rate the KV pool is partly filled and prefix-cache hits occur (at 3 per
  second the pool filled within a minute and requests were preempted: development run).
- saturating: N_SAT long requests, all sent at time 0 (everything queued, the engine runs as many
  as fit). Prompt lognormal (median 2,000, sigma 0.5, clipped to 500-8,000), output
  lognormal (median 1,500, sigma 0.5, clipped to 256-4,000), no shared prefix. The pool stays full, with
  preemptions, until the queue drains. N_SAT is sized from development runs at the 120-s scale (36 and 43
  requests): while the pool was full the tracing configuration generated about 670 output tokens per second, so 640
  requests' 1.07 M output tokens take roughly 27 minutes, and the drain at the end a little more.

quick: the same definitions over 120 s (N_SAT scaled by 120/1,800), for development runs.
"""
import math
import random
import zlib

RATE = 2.0
N_SAT = 640
DURATION = 1800.0
PREFIX_LEN = 1500        # scripts/vllm_memory.py: prefixes = [rand_tokens(Random(7), 1500) for _ in range(4)]


def _seed(name):
    return zlib.crc32(name.encode()) & 0xffffffff


def lognorm(rng, median, sigma, lo, hi):
    return int(min(hi, max(lo, rng.lognormvariate(math.log(median), sigma))))


def mixed(duration):
    rng = random.Random(_seed("w30_mixed"))
    reqs, t = [], 0.0
    while True:
        t += rng.expovariate(RATE)
        if t >= duration:
            return reqs
        user = lognorm(rng, 800, 0.8, 100, 6000)
        gen = lognorm(rng, 200, 0.8, 16, 1500)
        pref = rng.randrange(4) if rng.random() < 0.5 else None
        reqs.append((t, user + (PREFIX_LEN if pref is not None else 0), gen, pref))


def saturating(n):
    rng = random.Random(_seed("w30_saturating"))
    return [(0.0, lognorm(rng, 2000, 0.5, 500, 8000), lognorm(rng, 1500, 0.5, 256, 4000), None) for _ in range(n)]


def workloads(quick=False):
    d = 120.0 if quick else DURATION
    return [("mixed", mixed(d)), ("saturating", saturating(max(8, round(N_SAT * d / DURATION))))]


UNITS = ("colocated", "prefill", "decode")


def unit_workloads(unit, quick=False):
    """The two workloads as one unit of disaggregated serving sees them (an emulation on one GPU), all requests queued
    at time 0 so that the unit stays busy until the queue drains; the same names and therefore the same prompt tokens.
    - colocated: as workloads() (arrival times kept).
    - prefill: each request's prompt with one output token (the prefill unit computes the prompt's KV and the first
      token; its blocks are released once the request finishes, without a hold for a transfer).
    - decode: each request as listed; the tracing run injects the prompt's KV (but its last token) with vLLM's
      DecodeBenchConnector, as if transferred from a prefill unit, and the unit decodes gen_len tokens."""
    if unit not in UNITS:
        raise ValueError(f"unknown unit {unit}")
    if unit == "colocated":
        return workloads(quick)
    return [(name, [(0.0, pl, 1 if unit == "prefill" else gl, pref) for _, pl, gl, pref in reqs])
            for name, reqs in workloads(quick)]


def describe():
    """Counts and token totals of the two workloads (for the rows)."""
    out = {}
    for name, reqs in workloads():
        out[name] = dict(requests=len(reqs), prompt_tokens=sum(r[1] for r in reqs), output_tokens=sum(r[2] for r in reqs),
                         with_prefix=sum(r[3] is not None for r in reqs), last_arrival_s=round(max(r[0] for r in reqs), 3))
    return out
