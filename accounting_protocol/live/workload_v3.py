"""Accounting Protocol v3 — Deterministic prefill/decode workload runner & handoff sessions (zero V2 imports)."""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import blake3
import numpy as np
import torch

from accounting_protocol.core import crypto_v3 as c3
from . import engine_v3 as e
from . import transfer_v3 as transfer


@dataclass
class Session:
    source: int | None
    prompt: np.ndarray
    prior: int
    output: int
    req_id: int = 0
    source_is_generated: bool = False  # True if prompt[prior] is producer's emitted token

    @property
    def need(self) -> int:
        return (len(self.prompt) + self.output + e.BS - 1) // e.BS


def assign_private_req_ids(sessions: list[Session], *, ensure_high_bit: bool = True) -> list[Session]:
    """Assign unique secretly allocated 64-bit private request IDs where not inherited from a producer."""
    used: set[int] = {s.req_id for s in sessions if s.req_id != 0}
    has_high = any(rid >= (1 << 63) for rid in used)
    for s in sessions:
        if s.req_id == 0:
            rid = c3.alloc_private_req_id(used)
            if ensure_high_bit and not has_high:
                used.discard(rid)
                rid |= (1 << 63)
                while rid in used:
                    rid = c3.alloc_private_req_id(used) | (1 << 63)
                used.add(rid)
                has_high = True
            s.req_id = rid
    return sessions


def workload(unit: str, count: int, entries, tokens: np.ndarray, quick: bool = False) -> list[Session]:
    """Fixed deterministic workload identical to V2's paired A/B workload for direct comparison."""
    rng = np.random.default_rng(42)
    sessions: list[Session] = []
    for i in range(count):
        source = i % len(entries)
        ent = entries[source]
        prior, off = ent["n"], ent["offset"]
        if unit == "decode":
            p = np.append(tokens[off:off + prior], np.int32(ent["first"]))
            output = int(rng.integers(96, 193) if quick else rng.integers(512, 1537))
            src_gen = True
        elif unit == "prefill":
            output = 1
            src_gen = False
            if i % 3 == 0:
                prior, source = 0, None
                n = int(rng.choice([8192, 12288, 16384, 24576, 30720]))
                start = int(rng.integers(len(tokens) // 2, len(tokens) - n))
                p = tokens[start:start + n]
            else:
                extra = int(rng.integers(512, 4097))
                p = tokens[off:off + prior + extra]
        else:
            raise ValueError(unit)
        if len(p) + output > e.CONTEXT or len(p) <= prior:
            raise ValueError("invalid context")
        req_id = int(ent["req_id"]) if (source is not None and "req_id" in ent and unit == "decode") else 0
        sessions.append(Session(source, p, prior, output, req_id=req_id, source_is_generated=src_gen))
    return assign_private_req_ids(sessions)


def split_handoff_prefill_sessions(tokenizer) -> list[Session]:
    """Round 08 fresh-process split-prompt producer workload:
    - Request 0 (4,096 tok) finishes in step 1 and is released+reset (shifting physical blocks so later slots != pos!).
    - Request 1 (12,288 tok) is a multi-step split prompt (> 8,192 step cap -> spans steps 2 and 3, with physical
      slots != token positions!) that stays resident for export.
    - Requests 2..5 (1,024, 1,536, 2,048, 2,048 tok) pack into step 3/4 and stay resident so the consumer gets
      both multi-step split prompts and distinct engine-local indices (producer q=1..5 -> consumer q=0..4).
    """
    text = "".join(
        f"Observation {i}. At dawn the tide was {((37 * i) % 209) / 100:.2f} metres. "
        f"The next vessel is due at pier {i % 17 + 1}.\n"
        for i in range(2400)
    )
    data = np.asarray(tokenizer.encode(text, add_special_tokens=False), "<i4")
    sizes = [4096, 14336, 1024, 1536, 2048, 1536]
    sessions = [
        Session(None, data[131 * i:131 * i + n].copy(), 0, 1)
        for i, n in enumerate(sizes)
    ]
    sessions = assign_private_req_ids(sessions, ensure_high_bit=True)
    # Guarantee the exported multi-step split prompt (q=1) also carries a high-bit u64 req_id across handoff
    if len(sessions) > 1 and sessions[1].req_id < (1 << 63):
        used = {s.req_id for s in sessions}
        rid = sessions[1].req_id | (1 << 63)
        while rid in used:
            rid = c3.alloc_private_req_id(used) | (1 << 63)
        sessions[1].req_id = rid
    return sessions


def producer_handoff_sessions(
    producer_dir: str | Path,
    *,
    max_requests: int | None = None,
    decode_tokens: int = 32,
    include_continuation: bool = True,
    tokenizer=None,
) -> list[Session]:
    """Build consumer sessions from a real V3 producer export directory.

    When include_continuation=True and len(entries) >= 2:
      - Entry 0 (the multi-step split prompt!) runs as a generated-token decode handoff (inherits producer req_id,
        first input token == producer's emitted first token, source_is_generated=True).
      - Entry 1 runs as a prompt-continuation handoff (fresh prompt tokens appended after imported KV,
        distinct fresh private req_id, source_is_generated=False, then generates decode_tokens).
      - Remaining entries run as generated-token decode handoffs.
    All requests get distinct engine-local indices from the producer!
    """
    pdir = Path(producer_dir)
    entries = transfer.read_manifest(pdir)
    tokens = np.fromfile(pdir / "prompts.i32", dtype="<i4")
    use_n = len(entries) if max_requests is None else min(max_requests, len(entries))
    if use_n < 1:
        raise ValueError("producer manifest has no exported prompts")
    transfer.load_bank(pdir, range(use_n), tokens)

    cont_suffix = np.asarray([100, 200, 300, 400, 500, 600, 700, 800], dtype="<i4")
    if tokenizer is not None:
        cont_suffix = np.asarray(
            tokenizer.encode(" Continue with a brief weather summary for the harbor.", add_special_tokens=False),
            dtype="<i4",
        )

    sessions: list[Session] = []
    # Deliberately reverse/rotate order relative to producer local q so engine-local indices differ!
    order = list(range(use_n))
    for idx, src in enumerate(order):
        ent = entries[src]
        n, off = int(ent["n"]), int(ent["offset"])
        base = tokens[off:off + n].copy()
        if include_continuation and idx == 1:
            # Prompt continuation with fresh prompt tokens: does NOT inherit producer's generated-token history
            prompt = np.concatenate([base, cont_suffix])
            sessions.append(
                Session(source=src, prompt=prompt, prior=n, output=decode_tokens, req_id=0, source_is_generated=False)
            )
        else:
            # Generated-token handoff: inherits producer's private u64 req_id and starts from producer's emitted token
            prompt = np.append(base, np.int32(ent["first"]))
            sessions.append(
                Session(
                    source=src,
                    prompt=prompt,
                    prior=n,
                    output=decode_tokens,
                    req_id=int(ent["req_id"]),
                    source_is_generated=True,
                )
            )
    return assign_private_req_ids(sessions, ensure_high_bit=True)


def quantiles(xs) -> dict:
    return {f"p{p}": float(np.percentile(xs, p)) for p in (50, 95, 99)} if len(xs) else {}


def run(
    llm,
    sessions: list[Session],
    observer=None,
    *,
    stagger: bool = False,
    return_tokens: bool = False,
) -> dict:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise ValueError("busy engine at workload start")
    n = len(sessions)
    args = [
        SamplingParams(
            max_tokens=s.output, ignore_eos=True, temperature=0, detokenize=False,
            output_kind=RequestOutputKind.DELTA,
            extra_args={"kv_transfer_params": {} if s.source is None else {"source": s.source}},
        )
        for s in sessions
    ]
    outputs = [[] for _ in sessions]
    issued, last = {}, {}
    ttft, intervals, latency, step_ms = [], [], [], []
    issued_at = active = finished = load = peak = step = 0
    sizes = Counter()
    limit = sum(s.output + 16 for s in sessions)
    transfer.transfers.clear()
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    while finished != n:
        while issued_at < n:
            q = issued_at
            s = sessions[q]
            if load + s.need > e.BLOCKS - 128 or active >= 32:
                break
            issued[q] = time.perf_counter_ns()
            internal = engine.add_request(str(q), {"prompt_token_ids": s.prompt.tolist()}, args[q])
            if observer is not None:
                observer.ids[internal] = q
            issued_at += 1
            active += 1
            load += s.need
            if stagger:
                break
        if not active or step > limit:
            raise RuntimeError("no serving progress")
        peak = max(active, peak)
        sizes[active] += 1
        step += 1
        t_step0 = time.perf_counter_ns()
        result = engine.step()
        now = time.perf_counter_ns()
        step_ms.append((now - t_step0) / 1e6)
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
    res = dict(
        inputs_digest=inputs.hexdigest(), stagger=stagger, seconds=elapsed, requests=n, steps=step,
        max_concurrent=peak, active_clients=dict(sizes),
        input_tokens=sum(len(s.prompt) for s in sessions), generated_tokens=sum(map(len, outputs)),
        max_context=max(len(s.prompt) + s.output for s in sessions),
        input_lengths=quantiles([len(s.prompt) for s in sessions]),
        injected_tokens=sum(s.prior for s in sessions), transfers=sum(supplied.values()),
        pcie_bytes=sum(s.prior for s in sessions) * e.LAYERS * e.SLOT,
        forward_tokens=new, tokens_per_second=new / elapsed,
        output_hashes=[blake3.blake3(np.asarray(row, "<i4").tobytes()).hexdigest() for row in outputs],
        outputs_digest=blake3.blake3(np.asarray([x for row in outputs for x in row], dtype="<i4").tobytes()).hexdigest(),
        first_token_ms=quantiles(ttft), token_gap_ms=quantiles(intervals), request_latency_ms=quantiles(latency),
        step_ms=quantiles(step_ms),
        step_ms_max=float(max(step_ms)) if step_ms else 0.0,
        step_ms_top5=[
            [int(idx + 1), round(float(val), 3)]
            for idx, val in sorted(enumerate(step_ms), key=lambda kv: -kv[1])[:5]
        ],
    )
    if return_tokens:
        res["outputs"] = outputs
    return res
