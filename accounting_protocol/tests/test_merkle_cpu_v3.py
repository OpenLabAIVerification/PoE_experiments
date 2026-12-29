"""CPU-only correctness & edge-case tests for AVX-512/SSE4.1 merkle_cpu.c + incremental CPU ledger."""
from __future__ import annotations

import ast
import inspect
import struct
import textwrap

import blake3
import numpy as np

from accounting_protocol.core import crypto_v3 as c3


def test_prefix_chain_and_batch() -> None:
    rng = np.random.default_rng(101)
    init_p = c3.prefix_root_empty()
    for n in (0, 1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 513):
        toks = rng.integers(0, 151936, n, dtype=np.int32)
        arr, fin = c3.prefix_chain_fast(init_p, toks)
        cur = init_p
        for k in range(n):
            cur = c3.prefix_extend(cur, int(toks[k]))
            assert arr[k].tobytes() == cur, f"prefix_chain mismatch n={n} k={k}"
        assert fin == cur
    for nw in (0, 1, 2, 3, 4, 15, 16, 17, 27, 32, 33, 64):
        cur_p = rng.integers(0, 256, (nw, 32), dtype=np.uint8)
        toks = rng.integers(0, 151936, nw, dtype=np.int32)
        out = c3.prefix_extend_batch_fast(cur_p, toks)
        for k in range(nw):
            assert out[k].tobytes() == c3.prefix_extend(cur_p[k].tobytes(), int(toks[k]))
    print("[PASS] prefix_chain_fast & prefix_extend_batch_fast bit-exact")


def test_import_prod_refs() -> None:
    rng = np.random.default_rng(102)
    p_sid = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    w_root = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    init_p = c3.prefix_root_empty()
    for n in (0, 1, 3, 4, 15, 16, 17, 100, 520):
        toks = rng.integers(0, 151936, n, dtype=np.int32)
        psteps = rng.integers(1, 500, n, dtype=np.uint32)
        pslots = rng.integers(16, 393216, n, dtype=np.uint32)
        refs, fin = c3.import_prod_refs_fast(toks, p_sid, psteps, pslots, w_root, 7)
        cur = init_p
        for k in range(n):
            cur = c3.prefix_extend(cur, int(toks[k]))
            ref_k = c3.prod_rec_ref(p_sid, int(psteps[k]), int(pslots[k]), w_root, cur, k, 7)
            assert refs[k].tobytes() == ref_k, f"import_prod_refs mismatch n={n} k={k}"
        assert fin == cur
    print("[PASS] import_prod_refs_fast bit-exact")


def test_announce_commitment() -> None:
    rng = np.random.default_rng(103)
    for nr, ni, nw in ((0, 0, 0), (0, 0, 1), (0, 0, 27), (0, 0, 249), (0, 0, 250), (10, 20, 30), (500, 0, 27), (0, 1000, 1)):
        rs = rng.integers(16, 393216, nr, dtype=np.int32)
        imp = rng.integers(16, 393216, ni, dtype=np.int32)
        w = rng.integers(16, 393216, nw, dtype=np.int32)
        ref = blake3.blake3(
            c3.DOM_ANNOUNCE
            + struct.pack("<I", nr) + rs.astype("<u4").tobytes()
            + struct.pack("<I", ni) + imp.astype("<u4").tobytes()
            + struct.pack("<I", nw) + w.astype("<u4").tobytes()
        ).digest()
        assert c3.announce_commitment(rs, imp, w) == ref
        assert c3.announce_commitment(rs.tolist(), imp.tolist(), w.tolist()) == ref
    print("[PASS] announce_commitment (short C + zero-copy blake3) bit-exact")


def test_step_commit_all() -> None:
    rng = np.random.default_rng(104)
    sid = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    prof = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    sid_arr = np.frombuffer(sid, dtype=np.uint8)
    prof_arr = np.frombuffer(prof, dtype=np.uint8)
    for ni, nw, no in (
        (0, 0, 0), (0, 1, 1), (0, 3, 3), (0, 4, 4), (0, 15, 15), (0, 16, 16), (0, 17, 17),
        (0, 32, 27), (17, 1, 1), (300, 1, 1), (0, 1100, 32), (1050, 20, 10),
    ):
        rows_i = rng.integers(0, 10000, (ni, 4), dtype=np.int32)
        rids_i = rng.integers(0, 2**63, ni, dtype=np.uint64) | np.uint64(1 << 63)
        prefs_i = rng.integers(0, 256, (ni, 32), dtype=np.uint8)
        recs_i = rng.integers(0, 256, (ni, 32), dtype=np.uint8)
        rows_w = rng.integers(0, 10000, (nw, 4), dtype=np.int32)
        rids_w = rng.integers(0, 2**63, nw, dtype=np.uint64) | np.uint64(1 << 63)
        w_pr = rng.integers(0, 256, (nw, 32), dtype=np.uint8)
        w_pl = rng.integers(1, 20000, nw, dtype=np.uint32)
        w_pgs = rng.integers(0, 256, (nw, 32), dtype=np.uint8)
        w_pgst = rng.integers(0, 1000, nw, dtype=np.uint32)
        w_pgo = rng.integers(0, 32, nw, dtype=np.uint32)
        recs_w = rng.integers(0, 256, (nw, 32), dtype=np.uint8)
        hids = rng.integers(0, 256, (max(nw, 1), 32), dtype=np.uint8)
        pords = rng.integers(0, max(nw, 1), no, dtype=np.uint32)
        orids = rng.integers(0, 2**63, no, dtype=np.uint64) | np.uint64(1 << 63)
        pposs = rng.integers(1, 20000, no, dtype=np.uint32)
        etoks = rng.integers(0, 151936, no, dtype=np.uint32)
        ifins = rng.integers(0, 2, no, dtype=np.uint32)
        s_t = bytes(rng.integers(0, 256, 32, dtype=np.uint8))

        got = c3.step_commit_all_fast(
            sid_arr, 99, prof_arr, s_t, 0x123456789ABCDEF, 123,
            rows_i, rids_i, prefs_i, recs_i,
            rows_w, rids_w, w_pr, w_pl, w_pgs, w_pgst, w_pgo, recs_w,
            pords, orids, pposs, etoks, 42, ifins, hids, no,
        )
        meta = c3.StepCompletionMeta(
            session_id=sid, step=99, profile_hash=prof, s_t=s_t, batch_tag=0x123456789ABCDEF,
            n_reset=123, n_import=ni, n_write=nw,
            local_rows=tuple(
                c3.StepLocalRow(
                    j, int(rids_w[j]), int(rows_w[j, 1]), int(rows_w[j, 2]),
                    w_pr[j].tobytes(), int(w_pl[j]), int(rows_w[j, 3]), recs_w[j].tobytes(),
                    w_pgs[j].tobytes(), int(w_pgst[j]), int(w_pgo[j]),
                )
                for j in range(nw)
            ),
            import_rows=tuple(
                c3.StepImportRow(j, int(rows_i[j, 3]), int(rids_i[j]), prefs_i[j].tobytes(), recs_i[j].tobytes())
                for j in range(ni)
            ),
            outputs=tuple(
                c3.StepOutputRow(
                    j, int(pords[j]), int(orids[j]), int(pposs[j]), int(etoks[j]), 42, int(ifins[j]),
                    hids[int(pords[j])].tobytes(),
                )
                for j in range(no)
            ),
        )
        assert got == meta.commitment(), f"M_t mismatch for {(ni, nw, no)}"
    print("[PASS] step_commit_all_fast bit-exact across all edge sizes (including high-bit uint64 req_ids)")


def test_step_rec_and_inc_merkle() -> None:
    """Verify AVX-512/scalar step_rec_and_ledger_cpu + persistent incremental Merkle across odd/even sizes."""
    lib = c3._merkle_cpu_lib()
    assert lib is not None
    rng = np.random.default_rng(105)
    k_rec = bytes(rng.integers(0, 256, 32, dtype=np.uint8))
    k_rec_u32 = np.frombuffer(k_rec, dtype=np.uint32).copy()

    for n_slots in (1, 2, 3, 17, 1024, 1537):
        tree = lib.inc_merkle_create_cpu(n_slots)
        assert tree
        try:
            ref_leaves = [c3.ZERO32] * n_slots
            lam = np.empty(32, dtype=np.uint8)
            lib.inc_merkle_get_root_cpu(tree, lam.ctypes.data)
            assert lam.tobytes() == c3.merkle_root_from_leaves(ref_leaves), f"Λ_0 mismatch n_slots={n_slots}"

            cases = [(0, 1, 0), (1, 0, 0), (0, min(n_slots, 33), 0), (min(n_slots, 5), min(n_slots, 19), min(n_slots, 7))]
            if n_slots >= 512:
                cases.append((17, 300, 140))
            for step_t, (ni, nw, nr) in enumerate(cases, start=1):
                if ni + nw > n_slots:
                    continue
                n = ni + nw
                slots = rng.choice(n_slots, size=n, replace=False).astype(np.int32)
                rows = np.zeros((n, 4), dtype=np.int32)
                rows[:, 1] = rng.integers(0, 10000, n, dtype=np.int32)
                rows[:, 2] = rng.integers(0, 151936, n, dtype=np.int32)
                rows[:, 3] = slots
                reqs = rng.integers(0, 2**63, n, dtype=np.uint64) | np.uint64(1 << 63)
                kvds = rng.integers(0, 256, (n, 32), dtype=np.uint8)
                imps = rng.integers(0, 256, (max(ni, 1), 32), dtype=np.uint8)
                hids = rng.integers(0, 256, (max(nw, 1), 32), dtype=np.uint8)
                rs = rng.choice(n_slots, size=nr, replace=False).astype(np.int32) if nr else np.empty(0, dtype=np.int32)
                out_recs = np.empty((n, 32), dtype=np.uint8)
                scratch = np.empty(max(n, 1), dtype=np.uint32)
                btag = (0xCAFEBABE00000000 | step_t)

                rc = lib.step_rec_and_ledger_cpu(
                    tree, rows.ctypes.data, reqs.ctypes.data, kvds.ctypes.data,
                    imps.ctypes.data if ni else 0, hids.ctypes.data if nw else 0,
                    ni, nw, step_t, btag, k_rec_u32.ctypes.data,
                    rs.ctypes.data if nr else 0, nr,
                    out_recs.ctypes.data, scratch.ctypes.data, lam.ctypes.data,
                    4 if (n + nr) >= 256 else 1,
                )
                assert rc == 0

                for s in rs:
                    ref_leaves[int(s)] = c3.ZERO32
                for j in range(n):
                    is_imp = j < ni
                    aux = imps[j].tobytes() if is_imp else hids[j - ni].tobytes()
                    hdr = c3.pack_kv_header(
                        c3.ORIGIN_IMPORT if is_imp else c3.ORIGIN_LOCAL_FWD,
                        step_t, int(rows[j, 3]), j if is_imp else (j - ni),
                        int(reqs[j]), int(rows[j, 1]), int(rows[j, 2]), btag,
                    )
                    exp_rec = c3.kv_record(k_rec, kvds[j].tobytes(), aux, hdr)
                    assert out_recs[j].tobytes() == exp_rec, f"rec mismatch n_slots={n_slots} step={step_t} j={j}"
                    ref_leaves[int(rows[j, 3])] = exp_rec

                exp_lam = c3.merkle_root_from_leaves(ref_leaves)
                assert lam.tobytes() == exp_lam, f"Λ_t mismatch n_slots={n_slots} step={step_t}"
        finally:
            lib.inc_merkle_destroy_cpu(tree)
    print("[PASS] step_rec_and_ledger_cpu + incremental CPU Merkle bit-exact across odd/even sizes & reset+write")


def test_publication_lazy_profile_hash() -> None:
    """Verify PublicationV3 does not read image.profile_hash or session_id during __init__ (matches ImageV3 order)."""
    from accounting_protocol.live.publication_v3 import PublicationV3

    tree = ast.parse(textwrap.dedent(inspect.getsource(PublicationV3.__init__)))
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "profile_hash" not in attrs, "PublicationV3.__init__ must not access .profile_hash before ImageV3 sets it"
    assert "session_id" not in attrs, "PublicationV3.__init__ should cache .session_id lazily as well"
    assert c3._native_isa_key(), "_native_isa_key() returned empty fingerprint"
    print("[PASS] PublicationV3 lazy profile_hash/session_id + ISA-keyed merkle_cpu cache verified")


def main() -> None:
    test_prefix_chain_and_batch()
    test_import_prod_refs()
    test_announce_commitment()
    test_step_commit_all()
    test_step_rec_and_inc_merkle()
    test_publication_lazy_profile_hash()


if __name__ == "__main__":
    main()
