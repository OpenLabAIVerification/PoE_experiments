"""Independent, continuously replenished prefill and decode arrival queues."""
from collections import Counter
from dataclasses import dataclass
import time

import blake3
import numpy as np
import torch

from engine import BLOCKS, BS, CONTEXT, LAYERS, SLOT


@dataclass
class Session:
    source: int | None
    prompt: np.ndarray
    prior: int
    output: int

    @property
    def need(self):
        return (len(self.prompt) + self.output + BS - 1) // BS


def workload(unit, count, entries, tokens, quick=False):
    """Fixed amount of work per A/B comparison. Inputs do not depend on engine speed."""
    rng = np.random.default_rng(42)
    sessions = []
    for i in range(count):
        source = i % len(entries)
        ent = entries[source]
        prior, off = ent["n"], ent["offset"]
        if unit == "decode":
            # The first sampled token comes with prompt KV. The unit processes it and
            # every subsequent generated token except the last one it returns.
            p = np.append(tokens[off:off+prior], np.int32(ent["first"]))
            output = int(rng.integers(96, 193) if quick else rng.integers(512, 1537))
        elif unit == "prefill":
            output = 1
            if i % 3 == 0:
                prior, source = 0, None
                n = int(rng.choice([8192, 12288, 16384, 24576, 30720]))
                start = int(rng.integers(len(tokens) // 2, len(tokens) - n))
                p = tokens[start:start+n]
            else:
                extra = int(rng.integers(512, 4097))
                p = tokens[off:off+prior+extra]
        else:
            raise ValueError(unit)
        if len(p) + output > CONTEXT or len(p) <= prior:
            raise ValueError("invalid context")
        sessions.append(Session(source, p, prior, output))
    return sessions


def quantiles(xs):
    return {f"p{p}": float(np.percentile(xs, p)) for p in (50, 95, 99)} if len(xs) else {}


def run(llm, sessions, observer=None, *, stagger=False):
    """Closed loop clients. Reserve for eventual context to avoid preemption on a decode unit."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    import transfer
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise ValueError("busy engine at workload start")
    n = len(sessions)
    args = [SamplingParams(max_tokens=s.output, ignore_eos=True, temperature=0, detokenize=False,
                           output_kind=RequestOutputKind.DELTA, extra_args={"kv_transfer_params":
                           {} if s.source is None else {"source": s.source}}) for s in sessions]
    outputs = [[] for _ in sessions]
    issued, last = {}, {}
    ttft, intervals, latency = [], [], []
    issued_at, active, finished, load, peak, step = 0, 0, 0, 0, 0, 0
    sizes = Counter()
    limit = sum(s.output + 8 for s in sessions)
    transfer.transfers.clear()
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    while finished != n:
        while issued_at < n:
            q = issued_at
            s = sessions[q]
            if load + s.need > BLOCKS - 128 or active >= 32:
                break
            issued[q] = time.perf_counter_ns()
            internal = engine.add_request(str(q), {"prompt_token_ids": s.prompt.tolist()}, args[q])
            if observer is not None:
                observer.ids[internal] = q
            issued_at += 1
            active += 1
            load += s.need
            if stagger:
                # A stream of incoming contexts, bounded to one new transfer
                # per decode iteration. Includes ramp, steady state and drain.
                break
        if not active or step > limit:
            raise RuntimeError("no serving progress")
        peak = max(active, peak)
        sizes[active] += 1
        step += 1
        result = engine.step()
        now = time.perf_counter_ns()
        for item in result:
            q = int(item.request_id)
            new = item.outputs[0].token_ids
            if len(new):
                if q not in last:
                    ttft.append((now - issued[q]) / 1e6)
                else:
                    intervals.append((now - last[q]) / 1e6)
                last[q] = now
                outputs[q].extend(new)
            if item.finished:
                latency.append((now - issued[q]) / 1e6)
                active -= 1
                load -= sessions[q].need
                finished += 1
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1e9
    if any(len(o) != s.output for s, o in zip(sessions, outputs)):
        raise ValueError("unfinished output")
    supplied = Counter(transfer.transfers)
    if supplied != Counter((s.source, s.prior) for s in sessions if s.prior):
        raise ValueError("unexpected external KV transfers")
    new = sum(len(s.prompt) - s.prior + s.output - 1 for s in sessions)
    inputs = blake3.blake3()
    for s in sessions:
        inputs.update(np.asarray([s.prior, len(s.prompt), s.output], "<i4").tobytes())
        inputs.update(s.prompt.tobytes())
    return dict(inputs_digest=inputs.hexdigest(), stagger=stagger, seconds=elapsed, requests=n, steps=step, max_concurrent=peak, active_clients=dict(sizes),
                input_tokens=sum(len(s.prompt) for s in sessions), generated_tokens=sum(map(len, outputs)),
                max_context=max(len(s.prompt) + s.output for s in sessions),
                input_lengths=quantiles([len(s.prompt) for s in sessions]),
                injected_tokens=sum(s.prior for s in sessions), transfers=sum(supplied.values()),
                pcie_bytes=sum(s.prior for s in sessions) * LAYERS * SLOT,
                forward_tokens=new, tokens_per_second=new / elapsed,
                output_hashes=[blake3.blake3(np.asarray(row, "<i4").tobytes()).hexdigest() for row in outputs],
                outputs_digest=blake3.blake3(np.asarray([x for row in outputs for x in row], dtype="<i4").tobytes()).hexdigest(),
                first_token_ms=quantiles(ttft), token_gap_ms=quantiles(intervals),
                request_latency_ms=quantiles(latency))
