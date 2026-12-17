"""CPU planning checks, or a reduced live-layout FA3 test under memcheck."""
import argparse
from itertools import accumulate
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import torch

import prefill_stop as p
import rowmeta


def planning():
    for q in (1, 8, 9, 15, 16, 17, 191, 192, 193, 248, 255, 256, 257, 513, 8192):
        parts = p.partition([0, q], [32768])
        assert len(parts) == (q + 255) // 256
        covered = 0
        for i, start, n, k in parts:
            assert i == 0 and start == covered and 1 <= n <= 256
            assert k - n == 32768 - q + start and start % 16 == 0
            assert p._schedule(n, k)[9:] == (0, n, k)
            covered += n
        assert covered == q
    assert p.partition([0, 1, 258, 258], [701, 501, 0]) == [
        (0, 0, 1, 701), (1, 1, 256, 500), (1, 257, 1, 501)]
    for offsets, lengths in (([0], []), ([0, 2], [1]), ([1, 2], [8]),
                             ([0, 2, 1], [4, 5]), ([0, 16], [32769])):
        try:
            p.partition(offsets, lengths)
        except ValueError:
            continue
        raise AssertionError((offsets, lengths))
    for b in (1, 4, 5, 128, 256):
        width = (b + 3) // 4 * 4
        md = NS(max_num_splits=0, scheduler_metadata=NS(shape=(2 * width + 1,)))
        assert p._single_split(md, b)
        md.scheduler_metadata.shape = (3 * width + 1,)
        assert not p._single_split(md, b)
        md.scheduler_metadata = None
        assert not p._single_split(md, b)
        md.max_num_splits = 1
        assert p._single_split(md, b)
    if os.getenv("FA3_SOURCE"):
        _, _, files = p.sources()
        assert "pages > 24576" in files["launch.cu"]


def small():
    from vllm.v1.attention.backends import flash_attn as fa

    seed = 471
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # One single-token decode, two multi-chunk requests, one empty
    # request. Last chunk sizes exercise one KV step and an uneven tail.
    queries, keys = [1, 257, 503, 0], [2051, 257, 1031, 0]
    b = len(keys)
    cu = torch.tensor(list(accumulate(queries, initial=0)), dtype=torch.int32)
    seq = torch.tensor(keys, dtype=torch.int32)
    rows = sum(queries) + 7
    width = (max(keys) + 15) // 16 + 4
    pages = b * width
    table = torch.randperm(pages, generator=gen, dtype=torch.int32, device="cuda").reshape(b, width)

    def fp8(*shape):
        return torch.randn(shape, generator=gen, device="cuda").to(torch.float8_e4m3fn)

    cache = fp8(pages, 16, 8, 256).view(torch.uint8).transpose(1, 2)
    query = fp8(rows, 64, 128)
    scale = lambda v: torch.tensor(v, device="cuda", dtype=torch.float32)
    layer = NS(layer_name="model.layers.3.self_attn.attn", _q_scale=scale(0.83),
               _k_scale=scale(1.27), _v_scale=scale(0.61))
    impl = NS(num_heads=64, head_size=128, num_kv_heads=8, scale=128**-0.5,
              sliding_window=(-1, -1), alibi_slopes=None, logits_soft_cap=0,
              attn_type=fa.AttentionType.DECODER, dcp_world_size=1, kv_cache_dtype="fp8",
              supports_quant_query_input=True, vllm_flash_attn_version=3, sinks=None, fa4_hd256=False)
    md = NS(num_actual_tokens=rows, max_query_len=max(queries), max_seq_len=max(keys),
            query_start_loc=cu.cuda(), seq_lens=seq.cuda(), block_table=table,
            max_num_splits=0, causal=True, use_cascade=False,
            mm_prefix_query_range_tensor=None, rswa_prefix_lens=None)
    md.scheduler_metadata = fa.get_scheduler_metadata(
        batch_size=b, max_seqlen_q=max(queries), max_seqlen_k=max(keys),
        num_heads_q=64, num_heads_kv=8, headdim=128, cache_seqlens=md.seq_lens,
        qkv_dtype=query.dtype, cu_seqlens_q=md.query_start_loc, page_size=16, causal=True)
    cm = NS(num_reqs=b, query_start_loc_cpu=cu, _seq_lens_cpu=seq)
    flag = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    gates, snapshots = [], []

    def gate(ptr, gid):
        # Snapshot the first pass before the test lets replay proceed.
        assert ptr == flag.data_ptr()
        gates.append(gid)
        snapshots.append(hook._work.clone())

    hook = p.PrefillStop(gate, flag.data_ptr())
    hook.prepare(NS(dcp_world_size=1), md, cm)
    assert md._prefill_parts and len(md._prefill_parts) == 5, hook.report()
    parts = p.partition(cu.tolist(), keys)
    inputs = (impl, layer, query, None, None, cache, md)
    expected = torch.full_like(query, -777, dtype=torch.bfloat16)
    fa.FlashAttentionImpl.forward(*inputs, expected)
    assert expected[sum(queries):].eq(-777).all().item()
    assert expected[:sum(queries)].ne(-777).all().item()
    ext = hook._ext

    def force_first(a, stream, q, k, pages, kind, interval, force):
        ext.launch(a, stream, q, k, pages, kind, interval, int(kind == 1))

    trials = []
    for mode in ("quiet", "forced", "mapped"):
        flag[0] = int(mode == "mapped")
        hook._ext = NS(launch=force_first) if mode == "forced" else ext
        gates.clear()
        snapshots.clear()
        out = torch.full_like(expected, -777)
        result = hook.forward(*inputs, out, output_scale=None, output_block_scale=None)
        assert result is out and gates == list(range(4001, 4006)), hook.report()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), mode
        progress = torch.stack(snapshots).cpu().tolist()
        stopped = 0
        for (_, _, q, k), words in zip(parts, progress, strict=True):
            tiles = 8 * ((q + 15) // 16)
            done, relay, timeout = words[128:]
            assert done == tiles and not timeout and relay in (0, 1)
            aborted = sum(x < 0 for x in words[:tiles])
            if mode == "forced":
                assert aborted == 8 * sum(k - q + min(q, m + 16) > 192 for m in range(0, q, 16))
            if mode == "quiet":
                assert aborted == relay == 0
            stopped += aborted
        trials.append(dict(mode=mode, gates=gates.copy(), stopped=stopped, bitwise=True,
                           relay=sum(w[129] for w in progress)))
    assert trials[1]["stopped"] > 0 and not hook.report()["fallback"]
    return dict(seed=seed, queries=queries, keys=keys, pages=pages, trials=trials, hook=hook.report())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--small", action="store_true")
    mode.add_argument("--build", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    planning()
    if args.small or args.build:
        if not os.getenv("POE_JOB_ID") or not os.getenv("CUDA_VISIBLE_DEVICES"):
            ap.error("run GPU checks with live/job.sh")
        if args.build:
            print(json.dumps(p.compile_live()[1]))
        else:
            import vllm
            files = [p.__file__, p.engine.__file__, rowmeta.__file__, *p.SOURCES]
            start = rowmeta.meta(__file__, extra_files=files)
            start["job_id"] = os.environ["POE_JOB_ID"]
            row = small()
            row["meta"] = rowmeta.recheck(start, __file__, files)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x") as f:
                    print(json.dumps(row), file=f)
            print(json.dumps(row))
    else:
        print("prefill planning checks passed")
