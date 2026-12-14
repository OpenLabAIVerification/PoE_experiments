"""Prover-side control. Authenticate a bounded anchor, then execute just the selected forwards."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hbm32.engine import AUDIT, RECIPES
from hbm32.image import ServingImage
from hbm32.rows import Rows
from hbm32.runner import Profile
from hbm32.window import Pinned, PrivateWindow

from kvproof.serve import close_llm, runner_of


def decode_step(runner, state, event, writer):
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    s = SchedulerOutput.make_empty()
    s.num_common_prefix_blocks = [0]
    s.finished_req_ids = set(runner.requests)
    new = {}
    for rid, k, block in event["bind"]:
        table = new.setdefault(rid, list(state.active[rid].blocks))
        if k != len(table):
            raise ValueError("misordered block binding")
        table.append(block)
    for rid, p, n in event["write"]:
        old = state.active[rid]
        if n != 1 or old.computed != p or p + 1 != len(old.tokens):
            raise ValueError("expected one new token per sequence")
        name = str(rid)
        parms = SamplingParams(temperature=0, ignore_eos=True, detokenize=False, max_tokens=1)
        s.scheduled_new_reqs.append(
            NewRequestData(
                name,
                old.tokens.copy(),
                [],
                parms,
                None,
                (new.get(rid, old.blocks).copy(),),
                p,
                None,
            )
        )
        s.num_scheduled_tokens[name] = n
        s.total_num_scheduled_tokens += n
    result = runner.execute_model(s)
    if result is not None:
        raise ValueError("unexpected combined result")
    n = s.total_num_scheduled_tokens
    if list(runner.input_batch.req_ids) != [str(r) for r, _, _ in event["write"]]:
        raise ValueError("changed row order")
    slots = runner.input_batch.block_table[0].slot_mapping.gpu[:n]
    writer.launch(slots, runner.input_ids.gpu[:n], runner.execute_model_state.hidden_states[:n])
    tokens = runner.sample_tokens(None)
    answers = {
        int(r): int(tok[0]) for r, tok in zip(tokens.req_ids, tokens.sampled_token_ids, strict=True)
    }
    return writer.read(), answers


def check(args):
    packet = Pinned(args.packet, args.sha)
    window = PrivateWindow(packet, args.private)
    PrivateWindow(packet, args.private).validate()
    cfg = Profile(**packet.meta["profile"])
    start = perf_counter()
    llm = cfg.open()
    try:
        runner = runner_of(llm)
        torch.cuda.empty_cache()
        n = packet.meta["image"]["pad"] >> 20
        image = ServingImage(llm, window.blind, n, max_records=AUDIT.records, verify_weights=True)
        if image.profile != packet.meta["image"]:
            raise ValueError("changed static image")
        writer = Rows(image.layers, window.blind, 1024)
        ready = perf_counter()
        image.restore(args.private / "kv.bin")
        if not np.array_equal(writer.all(), window.initial["kv"]):
            raise ValueError("forged initial KV")
        begin = perf_counter()
        print("initial state verified", begin - ready)
        answers = 0
        count = 0
        for event, accepted, writes in window.updates:
            i = event["step"]
            batch, observed = decode_step(runner, window.state, event, writer)
            if not np.array_equal(batch, writes) or observed != dict(accepted):
                diff = {
                    name: int((batch[name] != writes[name]).sum()) for name in batch.dtype.names
                }
                raise ValueError(
                    f"changed forward at {i}: {diff} outputs={observed == dict(accepted)}"
                )
            root, end = window.state.advance(event, accepted, batch)
            packet.check(i, root, end)
            count += len(batch)
            for q in packet.receipts[i]:
                reply = image.engine.run(RECIPES[q["label"]], root, bytes.fromhex(q["nonce"]))
                if reply["answer"] != q["digest"]:
                    raise ValueError("different challenge response")
                answers += 1
            print("replayed", i, count, answers)
        finish = perf_counter()
        if not np.array_equal(writer.all(), window.state.table["kv"]):
            raise ValueError("forged terminal KV")
        image.verify_pad()
        return dict(
            start=packet.start,
            end=packet.end,
            receipt=args.sha,
            checked_forwards=len(window.updates),
            checked_rows=count,
            checked_replies=answers,
            restored_slots=len(window.initial),
            load_and_authenticate_s=ready - start,
            restore_s=begin - ready,
            replay_s=finish - begin,
            final_audit_s=perf_counter() - finish,
        )
    finally:
        close_llm(llm)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("packet", type=Path)
    p.add_argument("sha")
    p.add_argument("private", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = check(args)
    print(result)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
