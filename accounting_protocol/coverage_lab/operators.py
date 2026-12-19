"""Pending isolated worker checks. No engine, no conditional FA3 graph and no end-to-end run.

Select a single operator family. Use the reduced size under memcheck first.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import accumulate
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import b3k
from checks import Row
import combined
import fa3_replay
import prefill_fused as ff
import prefill_stop as p
import sites
import timing
import vocabulary as vocab

SEED = 41955


def exercise(args, ctl, stock, replacement, exact, allowed, clear=None):
    """The host probe must arm before synchronous wrappers return."""
    for fn in (stock, replacement):
        if clear:
            clear()
        fn()
        exact()
    if args.check:
        return dict(exact=True)
    quiet = timing.paired({"stock": stock, "replacement": replacement}, args.rounds)
    exact()
    trials = []
    for i in range(args.trials):
        if clear:
            clear()
        r = timing.burst(replacement, ctl, gap=(9000, 23000, 54000)[i%3], early=True)
        exact()
        ids = [g for _, parked, g, *_ in r["events"] if parked >= 0]
        assert ids == sorted(ids) and all(g in allowed for g in ids)
        trials.append(r)
    return dict(exact=True, quiet=quiet, trials=trials)


def attention(args, ctl, gen):
    from vllm.v1.attention.backends import flash_attn as fa

    hook = p.PrefillStop(b3k.ext().gate, ctl.data_ptr(), repeat=True)
    cases = []
    shapes = [([1, 257, 503, 0], [2051, 257, 1031, 0]), ([256], [1025])]
    if not args.check:
        shapes.extend([([9], [4096]), ([256], [32768]), ([4831], [32768]), ([8192], [8192]), ([8192], [32768])])

    def fp8(*shape):
        return torch.randn(shape, generator=gen, device="cuda").to(torch.float8_e4m3fn)

    for i, (q, k) in enumerate(shapes):
        b = len(k)
        cu = torch.tensor(list(accumulate(q, initial=0)), dtype=torch.int32)
        seq = torch.tensor(k, dtype=torch.int32)
        rows = sum(q)+7
        width = (max(k)+15)//16 + 4
        pages = b*width
        table = torch.randperm(pages, generator=gen, dtype=torch.int32, device="cuda").reshape(b, width)
        cache = fp8(pages, 16, 8, 256).view(torch.uint8).transpose(1, 2)
        query = fp8(rows, 64, 128)
        sq, sk, sv = (torch.tensor(v, device="cuda") for v in (.83, 1.27, .61))
        layer = NS(layer_name=f"model.layers.{i}.self_attn.attn", _q_scale=sq, _k_scale=sk, _v_scale=sv)
        impl = NS(num_heads=64, head_size=128, num_kv_heads=8, scale=128**-.5,
                  sliding_window=(-1, -1), alibi_slopes=None, logits_soft_cap=0,
                  attn_type=fa.AttentionType.DECODER, dcp_world_size=1, kv_cache_dtype="fp8",
                  supports_quant_query_input=True, vllm_flash_attn_version=3, sinks=None, fa4_hd256=False)
        md = NS(num_actual_tokens=rows, max_query_len=max(q), max_seq_len=max(k),
                query_start_loc=cu.cuda(), seq_lens=seq.cuda(), block_table=table,
                max_num_splits=1, causal=True, use_cascade=False,
                mm_prefix_query_range_tensor=None, rswa_prefix_lens=None)
        md.scheduler_metadata = fa.get_scheduler_metadata(
            batch_size=b, max_seqlen_q=max(q), max_seqlen_k=max(k),
            num_heads_q=64, num_heads_kv=8, headdim=128, cache_seqlens=md.seq_lens, num_splits=1,
            qkv_dtype=query.dtype, cu_seqlens_q=md.query_start_loc, page_size=16, causal=True)
        cm = NS(num_reqs=b, query_start_loc_cpu=cu, _seq_lens_cpu=seq)
        hook.prepare(NS(dcp_world_size=1), md, cm)
        assert md._prefill_parts and len(md._prefill_parts) == len(p.partition(cu.tolist(), k))
        inputs = (impl, layer, query, None, None, cache, md)
        ref = torch.full_like(query, -777, dtype=torch.bfloat16)
        fa.FlashAttentionImpl.forward(*inputs, ref)
        assert ref[sum(q):].eq(-777).all().item() and ref[:sum(q)].ne(-777).all().item()
        out = torch.full_like(ref, -777)

        def stock():
            fa.FlashAttentionImpl.forward(*inputs, out)

        def live():
            assert hook.forward(*inputs, out) is out

        def exact():
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

        # Deterministic cutoffs on the existing one-wave entry point.
        # Each work address belongs to one query group. Stop that group
        # on three successive passes, then let its output finish.
        ext, counts = hook._ext, Counter()

        def force(a, stream, queries, keys, pages, stage, interval, zero):
            assert (stage, interval, zero) == (1, 1, 0)
            counts[a[11]] += 1
            ext.launch(a, stream, queries, keys, pages, stage, interval, int(counts[a[11]] <= 3))

        with patch.object(hook, "_ext", NS(launch=force)):
            live()
        exact()
        assert list(counts.values()) == [4 if keys > 192 else 1 for _, _, keys, _, _ in md._prefill_parts]
        base = (i+1)*1000
        record = exercise(args, ctl, stock, live, exact, range(base+1, base+len(counts)+1),
                          lambda: out.fill_(-777))
        cases.append(dict(q=q, k=k, forced_passes=list(counts.values()), **record))
        assert not hook.report()["fallback"]
    return dict(cases=cases, hook=hook.report())


def vocabulary(args, ctl, gen):
    v = vocab.Vocabulary(b3k.ext().gate, ctl.data_ptr())
    v.install()
    try:
        assert v.tma
        kwargs = dict(device="cuda", generator=gen, dtype=torch.bfloat16)
        w = torch.randn((vocab.WIDTH, vocab.HIDDEN), **kwargs)
        cases = []
        batches = [1, 2, 16, 17, 32, 33] if args.check else [*range(1, 33), 33, 64, 128, 256]
        for n in batches:
            x = torch.randn((n, vocab.HIDDEN), **kwargs)
            ref = torch.nn.functional.linear(x, w)
            out = None

            def stock():
                nonlocal out
                out = torch.nn.functional.linear(x, w)

            def live():
                nonlocal out
                out = v.run(x, w)

            def exact():
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

            forced = []
            if n <= 32:
                def checkpoint(ptr, gid):
                    assert ptr == ctl.data_ptr() and gid == combined.VOCAB_GATE
                    forced.append(int(v.state[0].item()))
                    if len(forced) >= 3:
                        ctl[0] = 0

                ctl[0] = 1
                try:
                    with patch.object(v, "gate", checkpoint):
                        live()
                finally:
                    ctl[0] = 0
                assert len(forced) == 4 and min(forced[:-1]) > 0 and forced[-1] == 0
                exact()
            record = exercise(args, ctl, stock, live, exact, (combined.VOCAB_GATE,))
            cases.append(dict(rows=n, forced_remaining=forced, **record))
        return dict(cases=cases, hook=v.report())
    finally:
        v.uninstall()


def fused_args(op, n, gen):
    layout, dims = ff.shapes(op, n)
    output = {"qk": 6, "pack": 1, "norm": 3, "residual": 4, "activation": 1}[op]
    values = []
    for i, (shape, dtype) in enumerate(layout):
        if i >= output:
            value = torch.empty(shape, dtype=dtype, device="cuda")
        elif dtype == torch.int64:
            value = torch.arange(n, device="cuda")
        elif not shape:
            value = torch.tensor(.83, device="cuda")
        else:
            value = torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
        values.append(value)
    return (*values, *dims), [t.view(torch.uint8) for t in values[output:]]


def fused(args, ctl, gen):
    qk, packing, _, _ = ff.kernels()
    cache = Path(os.environ["XDG_CACHE_HOME"])/"vllm/poe_gemm_stop/torch_compile_cache/torch_aot_compile"
    root = cache/qk.stock.COMPILE/"inductor_cache"
    observed = sites.wrappers(root)
    runners = {}
    for path in sorted(root.glob("*/*.py")):
        data = path.read_bytes()
        if b"poe_live.cooperative_mm" not in data:
            continue
        code, = sites.functions(compile(data, str(path), "exec"))
        for name in set(code.co_names) & ff.SITES.keys():
            gid = ff.site(code, name)
            if gid is not None:
                runners.setdefault(name, (code, gid))
    assert runners.keys() == ff.SITES.keys()
    originals = {op: packing.Kernel(*pair) for op, pair in packing.selected().items()}
    originals["activation"] = qk.stock.Activation(qk.stock.selected()[0])
    for symbol in qk.SELECTED:
        originals[f"qk_{symbol}"] = qk.Kernel(*qk.selected(symbol))
    hook = ff.Fused(b3k.ext().gate, ctl.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream
    cases = []
    hook.install()
    try:
        for name, (code, gid) in sorted(runners.items()):
            op = ff.SITES[name][0]
            binary = "qk_"+name[-1] if op == "qk" else op
            for n in ([257] if args.check else [257, 4831, 8192]):
                tensors, outputs = fused_args(op, n, gen)
                ts = ff.operands(op, tensors)
                assert ts is not None
                stock = originals[binary].bind(ts, 0, n, stream)
                stock()
                expected = [v.clone() for v in outputs]
                tuner = NS()

                def live():
                    assert hook.issue(tuner, name, code, tensors, stream)

                def exact():
                    assert all(torch.equal(a, b) for a, b in zip(outputs, expected, strict=True))

                ends = iter(hi for _, hi in ff.cuts(op, n))

                def checkpoint(ptr, pos):
                    assert (ptr, pos) == (ctl.data_ptr(), gid)
                    end = next(ends)
                    for a, b in zip(outputs, expected, strict=True):
                        assert torch.equal(a[:end], b[:end]) and a[end:].eq(255).all().item()

                def clear():
                    for output in outputs:
                        output.fill_(255)

                clear()
                with patch.object(hook, "gate", checkpoint):
                    live()
                assert next(ends, None) is None
                exact()
                cases.append(dict(op=op, original=binary, rows=n, gate=gid, cuts=ff.cuts(op, n),
                                  **exercise(args, ctl, stock, live, exact, (gid,), clear)))
        return dict(cases=cases, hook=hook.report(), worker=observed)
    finally:
        hook.uninstall()


def main():
    parser = ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--operator", choices=("attention", "vocabulary", "fused"), required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--trials", type=int, default=24)
    args = parser.parse_args()
    assert min(args.rounds, args.trials) > 0
    run = dict(attention=attention, vocabulary=vocabulary, fused=fused)[args.operator]
    row = Row(__file__, args, [timing.PROBE, timing.__file__, sites.__file__, combined.__file__, p.__file__,
                               fa3_replay.__file__, *p.SOURCES, *ff.SOURCES, *vocab.SOURCES])
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    ctl = timing.control()
    b3k.ext().gate(ctl.data_ptr(), 804)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args, ctl, gen)
    assert ctl.tolist() == [0, 0, *timing.SENTINELS]
    row.save(dict(operator=args.operator, check=args.check, seed=SEED, rounds=args.rounds, trials=args.trials, **result))


if __name__ == "__main__":
    main()
