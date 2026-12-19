"""Accounting-disabled V1 output check. Compare the same batch stream with or without grouped FA3.

Inputs from the private live evidence let us locate the first differing token
without exporting any prompts or generated text. Only aggregate agreement and
the usual per-request digests leave the worker. Use through live/job.sh.
"""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import blake3
import numpy as np

import cut
import engine
import rowmeta
from state import Step
from vllm_obs.serve import close_llm, runner_of
import workload


def prefixes(run, sessions):
    # Step inputs are the token supplied with the bank, then all generated
    # tokens except the final one. The complete sequence hash checks that one.
    offsets = np.fromfile(run / "index.bin", "<u8").tolist()
    seq = [[] for _ in sessions]
    with (run / "steps.bin").open("rb") as f:
        for i, (start, end) in enumerate(zip(offsets, offsets[1:]), 1):
            step = Step.decode(i, f.read(end-start))
            for q, pos, tok, _ in step.rows[step.ni:]:
                if pos != sessions[q].prior + len(seq[q]):
                    raise ValueError("unexpected live token position")
                seq[q].append(int(tok))
    for tokens, s in zip(seq, sessions, strict=True):
        if len(tokens) != s.output or tokens[0] != s.prompt[-1]:
            raise ValueError("wrong prefix or output budget")
    return [t[1:] for t in seq]


def assess(tokens, ref, expected, actual):
    shared = []
    for a, b, h, digest in zip(tokens, ref, expected, actual, strict=True):
        if len(a) != len(b)+1 or blake3.blake3(np.asarray(a, "<i4").tobytes()).hexdigest() != digest:
            raise ValueError("control token stream differs from the collected digest")
        common = next((i for i, x in enumerate(b) if a[i] != x), len(b))
        if h == digest:
            if common != len(b):
                raise ValueError("inconsistent evidence")
            common += 1
        shared.append(common)
    matched = sum(x == y for x, y in zip(expected, actual, strict=True))
    return dict(matched=matched, first_token_matches=sum(n > 0 for n in shared),
                shared_prefix_tokens=shared, tokens_before_first_difference=sum(shared))


def run(a):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    original = json.loads((a.live / "summary.json").read_text())
    if (original["unit"] != "decode" or original["mode"] != "live" or original["quick"]
            or original["bank"] != rowmeta.sha256(a.bank / "manifest.json")):
        raise ValueError("expected a full decode run on this input bank")
    plan = cut.parse("requests:4+cap") if a.grouped else None
    if plan and not plan.items() <= original["decode_attention_cut"].items():
        raise ValueError("live attention schedule differs")
    grouping = cut.Cut(plan).install() if plan else None
    llm = engine.open_engine()
    import transfer
    files = rowmeta.src_files() + [Path(__file__).parent / "job.sh"]
    meta = rowmeta.meta(__file__, argv=["<BANK>", "<LIVE>", "<OUT>"] + (["--grouped"] if plan else []),
                        extra_files=files)
    meta.update(board=os.environ.get("POE_BOARD_LABEL"), job_id=os.environ["POE_JOB_ID"])
    work = original["work"]
    corpus = engine.corpus(llm)
    entries = transfer.read_manifest(a.bank)
    sessions = workload.workload("decode", work["requests"], entries, corpus)
    live = prefixes(a.live, sessions)
    warm = workload.workload("decode", original["warmup_requests"], entries, corpus, True)
    transfer.load_bank(a.bank, {s.source for s in sessions + warm}, corpus)
    workload.run(llm, warm, stagger=True)
    if grouping:
        grouping.validate()
    outputs = [[] for _ in sessions]
    step = llm.llm_engine.step

    def observe():
        batch = step()
        for item in batch:
            outputs[int(item.request_id)].extend(item.outputs[0].token_ids)
        return batch

    print("Serving decode control", plan, flush=True)
    with patch.object(llm.llm_engine, "step", observe):
        result = workload.run(llm, sessions, stagger=True)
    if (any(result[k] != work[k] for k in ("inputs_digest", "forward_tokens", "steps"))
            or {str(k): v for k, v in result["active_clients"].items()} != work["active_clients"]):
        raise ValueError("different work or batch sizes")
    comparison = assess(outputs, live, work["output_hashes"], result["output_hashes"])
    row = dict(profile=engine.PROFILE, unit="decode", mode="control", bank=original["bank"],
               live_receipt=original["protocol"]["receipt"], decode_attention_cut=plan,
               runner=type(runner_of(llm)).__module__, async_scheduling=llm.llm_engine.vllm_config.scheduler_config.async_scheduling,
               work=result, agreement=comparison, meta=rowmeta.recheck(meta, __file__, files))
    with a.out.open("x") as f:
        print(json.dumps(row, indent=2), file=f)
    print("Matched", comparison["matched"], "of", len(sessions), "output sequences", flush=True)
    close_llm(llm)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--grouped", action="store_true")
    run(parser.parse_args())
