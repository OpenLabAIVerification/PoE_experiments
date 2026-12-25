"""Verify four-row sliced decode groups against unsliced AlwaysBuild: metadata, FA3 output, sentinels, and CUDA graph replay."""
from __future__ import annotations

from types import SimpleNamespace as NS

import torch

from accounting_protocol.kernels import cut_v3, gate_v3, schedule_v3 as s3


class AlwaysBuild(cut_v3.Cut):
    def _can_reuse(self, *args):
        return False


def _make_builder():
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    class Builder:
        device = torch.device("cuda:0")
        vllm_config = NS(scheduler_config=NS(max_num_seqs=64))
        max_cudagraph_size = 64
        cache_config = NS(cache_dtype="fp8")
        num_heads_q, num_heads_kv, headdim = 64, 8, 128
        dcp_world_size, block_size = 1, 16
        aot_sliding_window = (-1, -1)
        builds = 0

        def _get_scheduler_metadata(self, **kw):
            self.builds += 1
            return FlashAttentionMetadataBuilder._get_scheduler_metadata(self, **kw)

    return Builder()


def test_decode_groups_metadata_v3() -> None:
    ref, new = (cls(s3.COVERAGE["decode"]) for cls in (AlwaysBuild, cut_v3.Cut))
    a, b = _make_builder(), _make_builder()
    buffers = new._buffers(b)
    bt_pool = torch.arange(64 * 16, dtype=torch.int32, device=b.device).view(64, 16).contiguous()
    s_dev_ptr = s_md_ptr = None

    def compare(lengths, active, *, splits=32, schedule=True, bt=True, num_actual=None, custom_qsl=None, expect_sliced=True):
        nonlocal s_dev_ptr, s_md_ptr
        B = len(lengths)
        qsl_cpu = (
            custom_qsl
            if custom_qsl is not None
            else torch.arange(B + 1, dtype=torch.int32).clamp_max_(active)
        )
        bt_t = bt_pool[:B] if bt else None
        md = NS(
            causal=True,
            max_num_splits=splits,
            max_seq_len=max(int(lengths.max()), 1),
            scheduler_metadata=True if schedule else None,
            block_table=bt_t,
            num_actual_tokens=B if num_actual is None else num_actual,
        )
        cm = NS(num_reqs=B, seq_lens_cpu_upper_bound=lengths, query_start_loc_cpu=qsl_cpu)
        expected = ref._groups(a, md, cm)
        before = b.builds
        actual = new._groups(b, md, cm)
        assert len(expected) == len(actual)

        if not expect_sliced:
            for g, (x, y) in enumerate(zip(expected, actual, strict=True)):
                assert y._decode_slice is None
                assert torch.equal(x.query_start_loc, y.query_start_loc)
                assert torch.equal(x.seq_lens, y.seq_lens)
                if not schedule:
                    assert x.scheduler_metadata is y.scheduler_metadata is None
                else:
                    assert torch.equal(x.scheduler_metadata, y.scheduler_metadata)
            return b.builds - before

        if s_dev_ptr is None:
            s_dev_ptr = buffers["s_dev"].data_ptr()
            s_md_ptr = buffers["s_md"].data_ptr()
        assert buffers["s_dev"].data_ptr() == s_dev_ptr
        assert buffers["s_md"].data_ptr() == s_md_ptr

        bnds = cut_v3.static_bounds(B, 4)
        width_full = (B + 3) // 4 * 4
        for g, ((lo, hi), x, y) in enumerate(zip(zip(bnds, bnds[1:]), expected, actual, strict=True)):
            k = hi - lo
            assert y._decode_slice == (lo, hi)
            assert y.num_actual_tokens == k
            assert y.block_table.shape == (k, bt_pool.size(1))
            assert y.block_table.data_ptr() == bt_t.data_ptr() + lo * bt_t.stride(0) * 4
            exp_cu = (qsl_cpu[lo:hi + 1] - qsl_cpu[lo]).to(b.device)
            exp_seq = lengths[lo:hi].to(b.device)
            assert torch.equal(y.query_start_loc, exp_cu)
            assert torch.equal(y.seq_lens, exp_seq)
            assert y.query_start_loc.data_ptr() == buffers["s_dev"][g].data_ptr()
            assert y.seq_lens.data_ptr() == buffers["s_dev"][g, 5:].data_ptr()
            assert y.scheduler_metadata.data_ptr() == buffers["s_md"][g].data_ptr()

            old_sm, new_sm = x.scheduler_metadata, y.scheduler_metadata
            assert old_sm.shape == (3 * width_full + 1,)
            assert new_sm.shape == (3 * 4 + 1,)
            # Every prepared vector (prepare_seqlen_q, num_splits_dynamic, num_nheads_in_l2)
            # must match AlwaysBuild's full-batch schedule entry-for-entry on [lo:hi]!
            old_v = old_sm[:-1].view(3, width_full)[:, lo:hi]
            new_v = new_sm[:-1].view(3, 4)[:, :k]
            assert torch.equal(old_v, new_v), f"B={B} g={g}: old={old_v.tolist()} new={new_v.tolist()}"
            assert old_sm[-1].item() == new_sm[-1].item() == 0
            assert not buffers["s_md"][g, len(new_sm):].any().item()

        # Simulate a launch mutating the semaphore and scratch space.
        buffers["s_md"].fill_(-1)
        return b.builds - before

    for B in (64, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64):
        lengths = torch.arange(1, B + 1, dtype=torch.int32) * 96 - 1
        groups = (B + 3) // 4
        compare(lengths, B)
        assert compare(lengths + 1, B) == 0  # exact lengths change inside a tile -> 0 rebuilds
        lengths[0] += 2
        assert compare(lengths, B) == 1  # only group 0 crosses tile boundary
        assert compare(lengths, B, splits=16) == groups
        # Fallback checks: schedule=False, splits=1, missing block_table, num_actual < B, non-clamped qsl
        compare(lengths, B, schedule=False, expect_sliced=False)
        compare(lengths, B, splits=1, expect_sliced=False)
        compare(lengths, B, bt=False, expect_sliced=False)
        if B > 1:
            compare(lengths, B, num_actual=B - 1, expect_sliced=False)
            bad_qsl = torch.arange(B + 1, dtype=torch.int32)
            bad_qsl[1] = 0
            compare(lengths, B, custom_qsl=bad_qsl, expect_sliced=False)
        # Returning from general fallback reuses intact sliced s_clean cache!
        assert compare(lengths, B, splits=16) == 0
        if B >= 8:
            lengths[-5:] = 0
            compare(lengths, B - 5, splits=32)
            assert compare(lengths, B - 5, splits=32) == 0  # includes an empty trailing group
            lengths[-5] = 1
            # Changing active from B-5 -> B-4 only rebuilds the 1 group containing row B-5!
            assert compare(lengths, B - 4, splits=32) == 1
            lengths[-5:] = torch.arange(32764, 32769, dtype=torch.int32)
            compare(lengths, B, splits=32)

    print(
        f"[PASS] Metadata & pointer stability verified (s_clean={buffers['s_clean'].nbytes} B vs "
        f"unsliced {buffers['md'].nbytes} B)"
    )


def test_decode_groups_fa3_and_cudagraph_v3() -> None:
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    num_heads, num_heads_kv, dv, page_size, max_splits = 64, 8, 128, 16, 32
    max_seq = 25600
    blocks_per_req = max_seq // page_size
    num_pages = 32 * blocks_per_req

    k_cache = torch.randn((num_pages, page_size, num_heads_kv, dv), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    v_cache = torch.randn((num_pages, page_size, num_heads_kv, dv), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    q_pool = torch.randn((64, num_heads, dv), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    q_s = torch.tensor([0.875], dtype=torch.float32, device=dev)
    k_s = torch.tensor([1.125], dtype=torch.float32, device=dev)
    v_s = torch.tensor([0.9375], dtype=torch.float32, device=dev)
    perm = torch.randperm(num_pages, dtype=torch.int32, device=dev).view(32, blocks_per_req)
    bt_pool = torch.cat([perm, perm], dim=0).contiguous()

    ref, new = (cls(s3.COVERAGE["decode"]) for cls in (AlwaysBuild, cut_v3.Cut))
    ba, bb = _make_builder(), _make_builder()
    sentinel = torch.tensor(13.375, dtype=torch.bfloat16, device=dev)

    def run_groups(groups, q, out, *, check_sentinels=False, n_act=None, is_sliced=True):
        written_hi = 0
        for gi, m in enumerate(groups):
            sl = getattr(m, "_decode_slice", None)
            lo, hi = (0, q.size(0)) if sl is None else sl
            dshape = (m.query_start_loc.shape[0] - 1, num_heads_kv)
            before = out.clone() if check_sentinels else None
            flash_attn_varlen_func(
                q[lo:hi][:m.num_actual_tokens], k_cache, v_cache,
                max_seqlen_q=1, cu_seqlens_q=m.query_start_loc,
                max_seqlen_k=m.max_seq_len, seqused_k=m.seq_lens,
                causal=True, window_size=(-1, -1), block_table=m.block_table,
                scheduler_metadata=m.scheduler_metadata, num_splits=m.max_num_splits,
                q_descale=q_s.expand(dshape), k_descale=k_s.expand(dshape), v_descale=v_s.expand(dshape),
                out=out[lo:hi][:m.num_actual_tokens], fa_version=3,
            )
            if check_sentinels:
                torch.cuda.synchronize()
                g_lo = lo if is_sliced else gi * 4
                g_hi = min(hi, n_act) if is_sliced else min((gi + 1) * 4, n_act)
                if g_lo >= n_act:
                    assert torch.equal(out, before), f"all-padding group g{gi} modified output!"
                else:
                    if g_lo > 0:
                        assert torch.equal(out[:g_lo], before[:g_lo]), f"group g{gi} clobbered prior rows!"
                    if g_hi < out.size(0):
                        assert torch.equal(out[g_hi:], before[g_hi:]), f"group g{gi} clobbered trailing rows!"
                written_hi = max(written_hi, g_hi)
                if written_hi < out.size(0):
                    assert torch.all(out[written_hi:] == sentinel), f"group g{gi} damaged sentinel!"

    # Realistic heterogeneous contexts (8k..24.6k) across diverse padded batch sizes
    base_ctx = [8219, 12314, 16409, 8216, 24599, 12310, 8213, 16404] * 8
    for B, active in ((1, 1), (4, 3), (8, 5), (16, 11), (24, 18), (28, 27), (32, 25), (32, 27), (64, 55)):
        lens = torch.tensor(base_ctx[:active] + [0] * (B - active), dtype=torch.int32)
        qsl = torch.arange(B + 1, dtype=torch.int32).clamp_max_(active)
        md = NS(
            causal=True, max_num_splits=max_splits, max_seq_len=max_seq,
            scheduler_metadata=True, block_table=bt_pool[:B], num_actual_tokens=B,
        )
        cm = NS(num_reqs=B, seq_lens_cpu_upper_bound=lens, query_start_loc_cpu=qsl)
        g_ref = ref._groups(ba, md, cm)
        g_new = new._groups(bb, md, cm)
        o_ref = torch.full((B, num_heads, dv), 13.375, dtype=torch.bfloat16, device=dev)
        o_new = torch.full((B, num_heads, dv), 13.375, dtype=torch.bfloat16, device=dev)
        run_groups(g_ref, q_pool[:B], o_ref, check_sentinels=True, n_act=active, is_sliced=False)
        run_groups(g_new, q_pool[:B], o_new, check_sentinels=True, n_act=active, is_sliced=True)
        assert torch.equal(o_new[:active], o_ref[:active]), f"B={B} active={active}: sliced != AlwaysBuild!"
        assert torch.equal(o_new[active:], o_ref[active:]), f"B={B} active={active}: padded sentinel mismatch!"

    print("[PASS] Real FA3 execution + per-group sentinels 100% BIT-EXACT across B=1..64!")

    # Full CUDA graph capture at B=32 (with real gate_v3 inter-group & 800 gates) + multi-step replay!
    B = 32
    ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    ctl_ptr = ctl.data_ptr()
    gate_v3.gate(ctl_ptr, 800)  # warm gate kernel
    q_cg = q_pool[:B].clone()
    o_cg = torch.full((B, num_heads, dv), 13.375, dtype=torch.bfloat16, device=dev)
    bt_cg = bt_pool[:B].clone()

    cap_lens = torch.tensor(base_ctx[:B], dtype=torch.int32)
    cap_qsl = torch.arange(B + 1, dtype=torch.int32)
    md_cg = NS(
        causal=True, max_num_splits=max_splits, max_seq_len=max_seq,
        scheduler_metadata=True, block_table=bt_cg, num_actual_tokens=B,
    )

    def emit_layer(groups):
        for p, m in enumerate(groups):
            if p:
                gate_v3.gate(ctl_ptr, 1000 + p)
            lo, hi = m._decode_slice
            dshape = (m.query_start_loc.shape[0] - 1, num_heads_kv)
            flash_attn_varlen_func(
                q_cg[lo:hi], k_cache, v_cache,
                max_seqlen_q=1, cu_seqlens_q=m.query_start_loc,
                max_seqlen_k=m.max_seq_len, seqused_k=m.seq_lens,
                causal=True, window_size=(-1, -1), block_table=m.block_table,
                scheduler_metadata=m.scheduler_metadata, num_splits=m.max_num_splits,
                q_descale=q_s.expand(dshape), k_descale=k_s.expand(dshape), v_descale=v_s.expand(dshape),
                out=o_cg[lo:hi], fa_version=3,
            )
        gate_v3.gate(ctl_ptr, 1800)

    # Warmup on side stream before CUDA graph capture (isolated builder for clean stream ownership)
    bcg = _make_builder()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        cap_groups = new._groups(bcg, md_cg, NS(num_reqs=B, seq_lens_cpu_upper_bound=cap_lens, query_start_loc_cpu=cap_qsl))
        emit_layer(cap_groups)
    s.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        emit_layer(cap_groups)
    s.synchronize()

    # Multi-step replay across changing active counts (25->26->27->27+1->27+96->32) and new block table rows!
    replay_steps = [
        (25, [c for c in base_ctx[:25]], 0),
        (26, [c for c in base_ctx[:26]], 1),
        (27, [c for c in base_ctx[:27]], 2),
        (27, [c + 1 for c in base_ctx[:27]], 3),     # inside 96-token tile (0 schedule rebuilds!)
        (27, [c + 96 for c in base_ctx[:27]], 4),    # crosses 96-token tile boundary!
        (32, [c for c in base_ctx[:32]], 5),
    ]
    for step_idx, (active, act_lens, rot) in enumerate(replay_steps):
        lens = torch.tensor(act_lens + [0] * (B - active), dtype=torch.int32)
        qsl = torch.arange(B + 1, dtype=torch.int32).clamp_max_(active)
        cm_step = NS(num_reqs=B, seq_lens_cpu_upper_bound=lens, query_start_loc_cpu=qsl)
        before_builds = bcg.builds
        with torch.cuda.stream(s):
            # Rotate block table & queries in-place inside persistent CG buffers on the replay stream!
            bt_cg.copy_(torch.roll(bt_pool[:B], shifts=rot, dims=0))
            q_cg.copy_(torch.roll(q_pool[:B].view(torch.uint8), shifts=rot, dims=0).view(torch.float8_e4m3fn))
            o_cg.fill_(13.375)
            new._groups(bcg, md_cg, cm_step)
            g.replay()
        s.synchronize()
        rebuilds = bcg.builds - before_builds
        if step_idx in (1, 2):
            assert rebuilds == 1, f"step {step_idx}: expected only group 6 rebuild, got {rebuilds}"
        elif step_idx == 3:
            assert rebuilds == 0, f"expected 0 rebuilds within 96-token tile, got {rebuilds}"
        elif step_idx == 4:
            assert rebuilds == 7, f"expected 7 active group rebuilds (empty group 7 cached), got {rebuilds}"

        # Compare against fresh unsliced AlwaysBuild eager reference!
        o_ref = torch.full((B, num_heads, dv), 13.375, dtype=torch.bfloat16, device=dev)
        g_ref = ref._groups(ba, md_cg, cm_step)
        run_groups(g_ref, q_cg, o_ref)
        torch.cuda.synchronize()
        assert torch.equal(o_cg[:active], o_ref[:active]), f"CG replay step {step_idx} (active={active}) diverged!"
        if active < B:
            assert torch.all(o_cg[active:] == sentinel), f"CG replay step {step_idx} clobbered padded sentinel!"

    print("[PASS] Captured B=32 CUDA graph multi-step replay (25->26->27->27+1->27+96->32) 100% BIT-EXACT!")


def test_clamped_qsl_and_grouped_forward_v3() -> None:
    assert cut_v3._clamped_decode_qsl([0, 1, 2, 3, 4], 4)
    assert cut_v3._clamped_decode_qsl([0, 1, 2, 2, 2], 4)
    assert cut_v3._clamped_decode_qsl([0, 0, 0, 0, 0], 4)
    assert not cut_v3._clamped_decode_qsl([0, 0, 1, 2, 2], 4)
    assert not cut_v3._clamped_decode_qsl([0, 2, 3, 4, 4], 4)
    assert not cut_v3._clamped_decode_qsl([1, 2, 3, 4, 5], 4)
    assert not cut_v3._clamped_decode_qsl([0, 1, 2], 4)

    # Verify grouped_forward slices query[lo:hi]/output[lo:hi], fires every inter-group gate,
    # and fails closed if query/output has fewer than hi rows.
    from vllm.v1.attention.backends import flash_attn as fa

    seen_calls = []
    seen_gates = []
    orig_build, orig_fwd = fa.FlashAttentionMetadataBuilder.build, fa.FlashAttentionImpl.forward
    try:
        def fake_fwd(impl, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
            seen_calls.append((query.data_ptr(), query.shape, output.data_ptr(), output.shape, attn_metadata._decode_slice))
            output.fill_(float(attn_metadata._decode_slice[0] + 1))
            return output

        fa.FlashAttentionImpl.forward = fake_fwd
        cut = cut_v3.Cut(s3.PLAN)  # no gemm_gates/prefill side-effects
        cut.plan = dict(s3.PLAN, gemm_gates=False, prefill=None)
        cut.install(gate=lambda ptr, gid: seen_gates.append((ptr, gid)), ptr=12345)
        try:
            q = torch.zeros((8, 4, 4), dtype=torch.bfloat16)
            o = torch.zeros((8, 4, 4), dtype=torch.bfloat16)
            md = NS(_decode_groups=[NS(_decode_slice=(0, 4)), NS(_decode_slice=(4, 8))])
            layer = NS(layer_name="model.layers.3.self_attn.attn")
            res = fa.FlashAttentionImpl.forward(None, layer, q, None, None, None, md, o)
            assert res is o
            assert seen_gates == [(12345, 4001)]
            assert len(seen_calls) == 2
            assert seen_calls[0][0] == q[0:4].data_ptr() and seen_calls[0][1] == (4, 4, 4)
            assert seen_calls[1][0] == q[4:8].data_ptr() and seen_calls[1][1] == (4, 4, 4)
            assert torch.all(o[0:4] == 1.0) and torch.all(o[4:8] == 5.0)

            try:
                fa.FlashAttentionImpl.forward(None, layer, q[:6], None, None, None, md, o[:6])
                raise AssertionError("expected RuntimeError when query/output rows < hi")
            except RuntimeError as exc:
                assert "slice exceeds" in str(exc)
        finally:
            cut.uninstall()
    finally:
        fa.FlashAttentionMetadataBuilder.build, fa.FlashAttentionImpl.forward = orig_build, orig_fwd
    print("[PASS] _clamped_decode_qsl & grouped_forward slice/gate/fail-closed checks passed!")


def test_decode_groups_v3() -> None:
    test_clamped_qsl_and_grouped_forward_v3()
    test_decode_groups_metadata_v3()
    test_decode_groups_fa3_and_cudagraph_v3()


if __name__ == "__main__":
    test_decode_groups_v3()
