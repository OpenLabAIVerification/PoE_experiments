"""Recompute tests. For real Qwen3-32B W8A8/KV8 replay on one free H100 NVL:
    bash live/job.sh GPU python live/recompute_test.py --gpu
Use the vLLM environment and set POE_MODEL_CACHE, POE_SCRATCH as in job.sh.

This is a numerical cross-check, not a serving benchmark. The test captures
vLLM's hidden and KV rows and recomputes only selected requests after erasing
the cache. The reference copies are only used for bitwise comparison.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import recompute
import rowmeta


def cpu():
    limits = dict(max_tokens=16, max_reqs=4, max_context=32768, vocab=128,
                  blocks=10000, block_size=16)
    tables = {0: [1, 21], 2: [5, 6, 9]}
    rows = np.array([[0, 15, 123, 31], [0, 16, 11, 336], [1, 8192, 1, 16], [2, 32, 34, 144]])
    out = recompute._inputs(rows, tables, {0, 2}, **limits)
    ids, pos, slots, pages, offsets, initial, final = out
    assert ids.tolist() == [123, 11, 0, 34]
    assert slots.tolist() == [31, 336, -1, 144]
    assert pos.tolist() == [15, 16, 8192, 32]
    assert offsets.tolist() == [0, 2, 3, 4]
    assert initial.tolist() == [15, 8192, 32] and final.tolist() == [17, 8193, 33]
    assert pages.shape == (3, 513) and not pages[1].any()
    assert pages[2, :3].tolist() == tables[2]
    bad = []
    for i, j, v in [(1, 1, 18), (2, 1, 32768), (0, 2, 128), (3, 3, 150), (3, 0, 0)]:
        other = rows.copy()
        other[i, j] = v
        bad.append((other, tables, {0, 2}))
    bad += [(rows, tables, None), (rows, {0: [1, 10000]}, {0}),
            (rows, {0: [1, 0]}, {0}), (rows, tables, set())]
    for row, table, keep in bad:
        try:
            recompute._inputs(row, table, keep, **limits)
        except ValueError:
            continue
        raise AssertionError("malformed evidence accepted")
    return {"cpu": True, "rejected": len(bad)}


@torch.inference_mode()
def check(llm):
    from vllm import SamplingParams
    from vllm_obs.serve import runner_of
    r = runner_of(llm)
    replay = recompute.Recompute(r)
    e = llm.llm_engine
    assert not e.has_unfinished_requests() and e.reset_prefix_cache()
    q = r.get_model().model.layers[0].self_attn.qkv_proj.quant_method
    info = dict(activation=str(q.activation_quant_key), kernel=type(q.fp8_linear).__name__,
                weight=str(q.weight_quant_key), replay=[], compact_control=[])
    # [physical block, head, token, (K,V)*dimension] stored token-major.
    kv = r.kv_caches
    assert len(kv) == 64 and kv[0].dtype == torch.uint8
    for layer in kv:
        assert layer.stride() == (32768, 256, 2048, 1)
    view = [k.permute(0, 2, 1, 3).view(-1, 2048) for k in kv]

    def read(slots):
        ix = torch.as_tensor(slots, device="cuda", dtype=torch.long)
        return torch.stack([x.index_select(0, ix) for x in view]).cpu()

    recorded, codes = [], {}
    old = r._model_forward

    def capture(*args, **kwargs):
        out = old(*args, **kwargs)
        batch = r.input_batch
        b = batch.num_reqs
        offsets = r.query_start_loc.np[:b + 1]
        n = int(offsets[-1])
        ids = np.array([codes.setdefault(x, len(codes)) for x in batch.req_ids])
        tab = batch.block_table[0]
        tables = {rid: tab.block_table.np[i, :tab.num_blocks_per_row[i]].tolist()
                  for i, rid in enumerate(ids.tolist()) if rid % 2 == 0}
        rows = np.column_stack((np.repeat(ids, np.diff(offsets)), r.positions[:n].cpu().numpy(),
                                r.input_ids.gpu[:n].cpu().numpy(), tab.slot_mapping.gpu[:n].cpu().numpy()))
        mask = (rows[:, 0] % 2 == 0)
        recorded.append((rows, tables, out[:n].cpu()[mask].view(torch.uint8), read(rows[mask, 3])))
        return out

    r._model_forward = capture
    try:
        # Step two extends a context of 8192 tokens. The short tail exercises
        # PIECEWISE capture and non-power-of-two decode batches use FULL graphs.
        rng = np.random.default_rng(42)
        lengths = [12288, 4096, 283] + [15] * 8
        for i, length in enumerate(lengths):
            e.add_request(str(i), {"prompt_token_ids": rng.integers(10, 5000, length).tolist()},
                          SamplingParams(temperature=0, max_tokens=6, ignore_eos=True))
        while e.has_unfinished_requests():
            e.step()
    finally:
        r._model_forward = old
    # Do both trials from a clean slate. Populate the reserved null block
    # with all possible FP8 bit patterns (including NaNs), as a stress test
    # of noninterference when the inactive pool contains arbitrary filler.
    null = torch.arange(kv[0][0].numel(), device="cuda").to(torch.uint8).view_as(kv[0][0])
    for key in ("replay", "compact_control"):
        for layer in kv:
            layer.zero_()
            layer[0].copy_(null)
        for rows, tables, hidden, expected in recorded:
            mask = (rows[:, 0] % 2 == 0)
            if not mask.any():
                continue
            # Control: delete unrelated rows altogether and run the smaller
            # batch. Its mismatches can propagate to later steps via context.
            if key == "compact_control":
                out = replay.forward(rows[mask], tables).cpu()
            else:
                out = replay.forward(rows, tables, keep=set(tables)).cpu()[mask]
                if torch.count_nonzero(read(rows[~mask, 3])):
                    raise AssertionError("an omitted slot was written")
            actual = read(rows[mask, 3])
            diff = dict(n=len(rows), retained=int(mask.sum()), max_position=int(rows[mask, 1].max()),
                        hidden_mismatch=int((out.view(torch.uint8) != hidden).sum()),
                        kv_mismatch=sum(int((a != b).sum()) for a, b in zip(actual, expected)),
                        **replay.last_dispatch)
            info[key].append(diff)
        if any(not torch.equal(layer[0], null) for layer in kv):
            raise AssertionError("null block modified")
    info["null_block_unchanged"] = True
    checked = info["replay"]
    if not any(row["retained"] < row["n"] for row in checked):
        raise AssertionError("no mixed replay set")
    if any(row["kv_mismatch"] or row["hidden_mismatch"] for row in checked):
        raise AssertionError(json.dumps(info))
    if not {"NONE", "FULL", "PIECEWISE"}.issubset({row["mode"] for row in checked}):
        raise AssertionError("expected uncaptured, full and piecewise graph paths")
    return info


if __name__ == "__main__":
    if not sys.argv[1:]:
        print(json.dumps(cpu()))
    elif sys.argv[1:] == ["--gpu"]:
        os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                          DO_NOT_TRACK="1", VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1")
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
            raise SystemExit("select one free GPU")
        from vllm import LLM
        from vllm_obs.runner import MODEL, REVISION
        from vllm_obs.serve import close_llm
        files = [recompute.__file__, rowmeta.__file__, sys.modules["vllm_obs.runner"].__file__,
                 sys.modules["vllm_obs.serve"].__file__]
        start = rowmeta.meta(__file__, extra_files=files)
        start["job_id"] = os.environ.get("POE_JOB_ID", start["job_id"])
        settings = dict(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype="bfloat16",
                        quantization="fp8_per_tensor", kv_cache_dtype="fp8", max_model_len=32768,
                        max_num_batched_tokens=8192, max_num_seqs=256, async_scheduling=False,
                        disable_cascade_attn=True, attention_backend="FLASH_ATTN",
                        block_size=16, seed=0, gpu_memory_utilization=0.92)
        model = LLM(**settings)
        try:
            result = check(model)
            meta = rowmeta.recheck(start, __file__, files)
            print(json.dumps(dict(profile=settings, meta=meta, **result)))
        finally:
            close_llm(model)
    else:
        raise SystemExit("usage: python live/recompute_test.py [--gpu]")
