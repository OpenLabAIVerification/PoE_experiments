"""Accounting Protocol v3 — Single-hash BLAKE3 cryptographic reference (CPU).

Frozen V3 cutoff (SPEC.md §3 & §5):
  - Single hash function everywhere: BLAKE3 (level-by-level odd-carry Merkle over 1-KiB chunks)
    with selective leaf-only hiding (K5: keyed leaves for private data, unkeyed IV internal parents).
  - Compatible V3 workers share model commitment (W, K_w) and canonical unkeyed kv_dig, while keeping
    independent per-unit K_rec (outer 104 B KV record) and K_resp (challenge checkpoints).
  - Typed 104-byte (2-compression) KV record: BLAKE3_K_rec(kv_dig || aux_dig || hdr[40 B])
      * LOCAL_FWD (0): aux_dig = hid_dig (unkeyed BLAKE3 Merkle digest of pre-lm_head hidden row)
      * IMPORT    (1): aux_dig = prod_rec_ref (producer session/step/slot/W/prefix/pos/encoding binding)
      * hdr (40 B LE): (origin_kind, write_step, slot, batch_row_ord, req_id, pos, tok, batch_tag)
  - Selectively openable M_t (including cross-session generated-token feedback and final outputs),
    running chain R_t, canonical S_t (reset, import, write), and read-position draw coupling C_draw.
  - Sole V3 reference challenge: aligned lane128_v3 (8 x 1-KiB chunks, 128-bit state, Toeplitz Goldilocks fold).
"""
from __future__ import annotations

import ctypes as _ct
import hashlib as _hashlib
import os as _os
import struct
import subprocess as _subprocess
from dataclasses import dataclass
from functools import cache as _cache
from pathlib import Path as _Path
from typing import Callable, List, Sequence, Tuple

import blake3
import numpy as np

from . import paths as _paths

# ---------------------------------------------------------------------------
# BLAKE3 compression & level-by-level odd-carry Merkle tree
# ---------------------------------------------------------------------------

IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
CHUNK_START = 1 << 0
CHUNK_END = 1 << 1
PARENT = 1 << 2
ROOT = 1 << 3
KEYED_HASH = 1 << 4
M32 = 0xFFFFFFFF
M64 = 0xFFFFFFFFFFFFFFFF
ZERO32 = bytes(32)

CHUNK_BYTES = 1024
BLOCK_BYTES = 64

GL_P = 0xFFFFFFFF00000001  # Goldilocks prime 2^64 - 2^32 + 1

ORIGIN_LOCAL_FWD = 0
ORIGIN_IMPORT = 1

ALIGNED_VARIANT_TAG = 0  # Fixed V3 reference challenge tag derived into eff_nonce

BRANCH_NON_KV_OR_FILLER = 0
BRANCH_LOCAL_FWD = 1
BRANCH_IMPORT = 2

IDLE_LAYER_SENTINEL = -1
NO_PREV_GEN = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & M32)) & M32


def _g(s: List[int], a: int, b: int, c: int, d: int, x: int, y: int) -> None:
    s[a] = (s[a] + s[b] + x) & M32
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & M32
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + y) & M32
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & M32
    s[b] = _rotr32(s[b] ^ s[c], 7)


def b3_compress_full(cv: Sequence[int], block: Sequence[int], counter: int, block_len: int, flags: int) -> List[int]:
    s = list(cv[:8]) + list(IV[:4]) + [counter & M32, (counter >> 32) & M32, block_len & M32, flags & M32]
    m = list(block[:16])
    for r in range(7):
        if r > 0:
            m = [m[i] for i in MSG_PERM]
        _g(s, 0, 4, 8, 12, m[0], m[1])
        _g(s, 1, 5, 9, 13, m[2], m[3])
        _g(s, 2, 6, 10, 14, m[4], m[5])
        _g(s, 3, 7, 11, 15, m[6], m[7])
        _g(s, 0, 5, 10, 15, m[8], m[9])
        _g(s, 1, 6, 11, 12, m[10], m[11])
        _g(s, 2, 7, 8, 13, m[12], m[13])
        _g(s, 3, 4, 9, 14, m[14], m[15])
    return [((s[i] ^ s[i + 8]) if i < 8 else (s[i] ^ cv[i - 8])) & M32 for i in range(16)]


def b3_compress(cv: Sequence[int], block: Sequence[int], counter: int, block_len: int, flags: int) -> List[int]:
    return b3_compress_full(cv, block, counter, block_len, flags)[:8]


def bytes_to_cv(b: bytes) -> Tuple[int, ...]:
    assert len(b) == 32
    return struct.unpack("<8I", b)


def cv_to_bytes(cv: Sequence[int]) -> bytes:
    return struct.pack("<8I", *cv[:8])


def chunk_cv(chunk: bytes, index: int, key: bytes | None = None, root: bool = False) -> bytes:
    """CV of one <=1024-byte chunk. Unkeyed (IV) if key is None; keyed (KEYED_HASH) if key is 32 B."""
    assert len(chunk) <= CHUNK_BYTES
    cv = bytes_to_cv(key) if key is not None else IV
    base_flag = KEYED_HASH if key is not None else 0
    nblk = max(1, (len(chunk) + BLOCK_BYTES - 1) // BLOCK_BYTES)
    for j in range(nblk):
        blk = chunk[j * BLOCK_BYTES:(j + 1) * BLOCK_BYTES]
        blen = len(blk)
        padded = blk + bytes(BLOCK_BYTES - blen)
        words = struct.unpack("<16I", padded)
        fl = base_flag
        if j == 0:
            fl |= CHUNK_START
        if j == nblk - 1:
            fl |= CHUNK_END | (ROOT if root else 0)
        cv = b3_compress(cv, words, index, blen, fl)
    return cv_to_bytes(cv)


def parent_cv_unkeyed(left: bytes, right: bytes, root: bool = False) -> bytes:
    """Unkeyed BLAKE3 internal Merkle node (cv = IV, flags = PARENT [| ROOT])."""
    assert len(left) == 32 and len(right) == 32
    words = struct.unpack("<16I", left + right)
    fl = PARENT | (ROOT if root else 0)
    return cv_to_bytes(b3_compress(IV, words, 0, BLOCK_BYTES, fl))


def merkle_levels_from_leaves(leaves: Sequence[bytes]) -> List[List[bytes]]:
    assert len(leaves) >= 1
    levels: List[List[bytes]] = [list(leaves)]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt: List[bytes] = []
        is_root_level = len(cur) == 2
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(parent_cv_unkeyed(cur[i], cur[i + 1], root=is_root_level))
            else:
                nxt.append(cur[i])
        levels.append(nxt)
    return levels


def _native_isa_key() -> bytes:
    """Stable host-ISA fingerprint so -march=native builds never collide across heterogeneous CPUs."""
    try:
        res = _subprocess.run(
            ["gcc", "-march=native", "-dM", "-E", "-"],
            input="", capture_output=True, text=True, timeout=5.0,
        )
        if res.returncode == 0:
            wanted = (
                "__x86_64__", "__aarch64__", "__SSE4_1__", "__AVX2__",
                "__AVX512F__", "__AVX512VL__", "__AVX512BW__", "__AVX512DQ__",
            )
            lines = sorted(
                ln.strip() for ln in res.stdout.splitlines()
                if any(tok in ln for tok in wanted)
            )
            return "\n".join(lines).encode()
    except Exception:
        pass
    return _os.uname().machine.encode()


@_cache
def _merkle_cpu_lib():
    c_path = _Path(__file__).resolve().parent / "merkle_cpu.c"
    if not c_path.exists():
        return None
    src = c_path.read_bytes()
    isa = _native_isa_key()
    tag = _hashlib.sha256(src + b"\0" + isa).hexdigest()[:16]
    bdir = _paths.build_dir("merkle_cpu")
    so_path = bdir / f"merkle_cpu_{tag}.so"
    if not so_path.exists():
        tmp_so = bdir / f"merkle_cpu_{tag}.{_os.getpid()}.tmp.so"
        compiled = False
        for flags in (
            ["-O3", "-march=native", "-fopenmp"],
            ["-O3", "-fopenmp"],
            ["-O3"],
        ):
            res = _subprocess.run(
                ["gcc", *flags, "-shared", "-fPIC", str(c_path), "-o", str(tmp_so)],
                capture_output=True, text=True,
            )
            if res.returncode == 0:
                compiled = True
                break
        if not compiled:
            return None
        _os.replace(tmp_so, so_path)
    lib = _ct.CDLL(str(so_path))
    p, sz, u32, u64 = _ct.c_void_p, _ct.c_size_t, _ct.c_uint32, _ct.c_uint64
    lib.merkle_root_leaves_cpu.argtypes = [p, sz, p]
    lib.merkle_root_leaves_cpu.restype = _ct.c_int
    lib.step_imps_root_cpu.argtypes = [p, p, p, p, sz, p]
    lib.step_imps_root_cpu.restype = _ct.c_int
    lib.step_rows_root_cpu.argtypes = [p, p, p, p, p, p, p, p, sz, p]
    lib.step_rows_root_cpu.restype = _ct.c_int
    lib.step_outs_root_cpu.argtypes = [p, p, p, p, u64, p, p, sz, p]
    lib.step_outs_root_cpu.restype = _ct.c_int
    lib.step_commit_all_cpu.argtypes = [
        p, u32, p, p, u64, u32,
        p, p, p, p, sz,
        p, p, p, p, p, p, p, p, sz,
        p, p, p, p, u64, p, p, sz,
        p,
    ]
    lib.step_commit_all_cpu.restype = _ct.c_int
    lib.prefix_chain_cpu.argtypes = [p, p, sz, p, p]
    lib.prefix_chain_cpu.restype = _ct.c_int
    lib.prefix_extend_batch_cpu.argtypes = [p, p, sz, p]
    lib.prefix_extend_batch_cpu.restype = _ct.c_int
    lib.announce_commitment_short_cpu.argtypes = [p, sz, p, sz, p, sz, p]
    lib.announce_commitment_short_cpu.restype = _ct.c_int
    lib.import_prod_refs_cpu.argtypes = [p, p, sz, p, p, p, p, u32, p, p]
    lib.import_prod_refs_cpu.restype = _ct.c_int
    lib.inc_merkle_create_cpu.argtypes = [sz]
    lib.inc_merkle_create_cpu.restype = p
    lib.inc_merkle_destroy_cpu.argtypes = [p]
    lib.inc_merkle_destroy_cpu.restype = None
    lib.inc_merkle_get_root_cpu.argtypes = [p, p]
    lib.inc_merkle_get_root_cpu.restype = None
    lib.step_rec_and_ledger_cpu.argtypes = [
        p, p, p, p, p, p,
        sz, sz, u32, u64, p,
        p, sz, p, p, p, _ct.c_int,
    ]
    lib.step_rec_and_ledger_cpu.restype = _ct.c_int
    return lib


def alloc_private_req_id(used: set[int]) -> int:
    """Allocate a fresh, secretly generated unique 64-bit private request ID (Round 08)."""
    import secrets as _secrets
    while True:
        rid = _secrets.randbits(64)
        if rid not in used:
            used.add(rid)
            return rid


def step_imps_root_fast(
    rows_i: np.ndarray,
    req_ids_i: np.ndarray,
    prod_refs: np.ndarray,
    recs_i: np.ndarray,
) -> bytes:
    """Fast C OpenMP computation of M_t.imps_root with full 64-bit private req_ids."""
    ni = len(rows_i)
    if ni == 0:
        return ZERO32
    lib = _merkle_cpu_lib()
    assert lib is not None
    r_i = np.ascontiguousarray(rows_i, dtype=np.int32)
    q_i = np.ascontiguousarray(req_ids_i, dtype=np.uint64)
    p_r = np.ascontiguousarray(prod_refs, dtype=np.uint8)
    rc_i = np.ascontiguousarray(recs_i, dtype=np.uint8)
    assert len(q_i) == ni
    out = np.empty(32, dtype=np.uint8)
    rc = lib.step_imps_root_cpu(r_i.ctypes.data, q_i.ctypes.data, p_r.ctypes.data, rc_i.ctypes.data, ni, out.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"step_imps_root_cpu failed ({rc})")
    return out.tobytes()


def step_rows_root_fast(
    rows_w: np.ndarray,
    req_ids_w: np.ndarray,
    prefix_refs: np.ndarray,
    prefix_lens: np.ndarray,
    prev_gen_sids: np.ndarray,
    prev_gen_steps: np.ndarray,
    prev_gen_ords: np.ndarray,
    recs_w: np.ndarray,
) -> bytes:
    """Fast C OpenMP computation of M_t.rows_root with full 64-bit private req_ids."""
    nw = len(rows_w)
    if nw == 0:
        return ZERO32
    lib = _merkle_cpu_lib()
    assert lib is not None
    r_w = np.ascontiguousarray(rows_w, dtype=np.int32)
    q_w = np.ascontiguousarray(req_ids_w, dtype=np.uint64)
    pr = np.ascontiguousarray(prefix_refs, dtype=np.uint8)
    pl = np.ascontiguousarray(prefix_lens, dtype=np.uint32)
    pgs = np.ascontiguousarray(prev_gen_sids, dtype=np.uint8)
    pgst = np.ascontiguousarray(prev_gen_steps, dtype=np.uint32)
    pgo = np.ascontiguousarray(prev_gen_ords, dtype=np.uint32)
    rc_w = np.ascontiguousarray(recs_w, dtype=np.uint8)
    assert len(q_w) == nw
    out = np.empty(32, dtype=np.uint8)
    rc = lib.step_rows_root_cpu(
        r_w.ctypes.data, q_w.ctypes.data, pr.ctypes.data, pl.ctypes.data,
        pgs.ctypes.data, pgst.ctypes.data, pgo.ctypes.data,
        rc_w.ctypes.data, nw, out.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"step_rows_root_cpu failed ({rc})")
    return out.tobytes()


def prefix_extend_batch_fast(
    cur_prefs: np.ndarray,
    tokens_i32: np.ndarray,
    out_prefs: np.ndarray | None = None,
) -> np.ndarray:
    """Fast C/AVX-512 batch single-token prefix_extend for `nw` independent requests."""
    nw = len(tokens_i32)
    out = np.empty((nw, 32), dtype=np.uint8) if out_prefs is None else out_prefs
    if nw == 0:
        return out
    cp = np.ascontiguousarray(cur_prefs, dtype=np.uint8)
    toks = np.ascontiguousarray(tokens_i32, dtype=np.int32)
    lib = _merkle_cpu_lib()
    if lib is not None:
        rc = lib.prefix_extend_batch_cpu(cp.ctypes.data, toks.ctypes.data, nw, out.ctypes.data)
        if rc == 0:
            return out
    for k in range(nw):
        out[k] = np.frombuffer(prefix_extend(cp[k].tobytes(), int(toks[k])), dtype=np.uint8)
    return out


def step_commit_all_fast(
    session_id_arr: np.ndarray,
    step_t: int,
    profile_hash_arr: np.ndarray,
    s_t: bytes,
    batch_tag: int,
    n_reset: int,
    rows_i: np.ndarray,
    req_ids_i: np.ndarray,
    prod_refs: np.ndarray,
    recs_i: np.ndarray,
    rows_w: np.ndarray,
    req_ids_w: np.ndarray,
    prefix_refs: np.ndarray,
    prefix_lens: np.ndarray,
    prev_gen_sids: np.ndarray,
    prev_gen_steps: np.ndarray,
    prev_gen_ords: np.ndarray,
    recs_w: np.ndarray,
    prod_ords: np.ndarray,
    out_req_ids: np.ndarray,
    pred_pos: np.ndarray,
    emitted_tok: np.ndarray,
    gen_settings_tag: int,
    is_final: np.ndarray,
    hid_digs: np.ndarray,
    n_out: int,
    out_buf: np.ndarray | None = None,
) -> bytes:
    """Single-call C/AVX-512 computation of M_t (rows_root + imps_root + outs_root + hdr_dig -> M_t)."""
    lib = _merkle_cpu_lib()
    assert lib is not None
    ni = len(rows_i)
    nw = len(rows_w)
    r_i = rows_i if (rows_i.dtype == np.int32 and rows_i.flags.c_contiguous) else np.ascontiguousarray(rows_i, dtype=np.int32)
    q_i = req_ids_i if (req_ids_i.dtype == np.uint64 and req_ids_i.flags.c_contiguous) else np.ascontiguousarray(req_ids_i, dtype=np.uint64)
    p_r = prod_refs if (prod_refs.dtype == np.uint8 and prod_refs.flags.c_contiguous) else np.ascontiguousarray(prod_refs, dtype=np.uint8)
    rc_i = recs_i if (recs_i.dtype == np.uint8 and recs_i.flags.c_contiguous) else np.ascontiguousarray(recs_i, dtype=np.uint8)
    r_w = rows_w if (rows_w.dtype == np.int32 and rows_w.flags.c_contiguous) else np.ascontiguousarray(rows_w, dtype=np.int32)
    q_w = req_ids_w if (req_ids_w.dtype == np.uint64 and req_ids_w.flags.c_contiguous) else np.ascontiguousarray(req_ids_w, dtype=np.uint64)
    pr = prefix_refs if (prefix_refs.dtype == np.uint8 and prefix_refs.flags.c_contiguous) else np.ascontiguousarray(prefix_refs, dtype=np.uint8)
    pl = prefix_lens if (prefix_lens.dtype == np.uint32 and prefix_lens.flags.c_contiguous) else np.ascontiguousarray(prefix_lens, dtype=np.uint32)
    pgs = prev_gen_sids if (prev_gen_sids.dtype == np.uint8 and prev_gen_sids.flags.c_contiguous) else np.ascontiguousarray(prev_gen_sids, dtype=np.uint8)
    pgst = prev_gen_steps if (prev_gen_steps.dtype == np.uint32 and prev_gen_steps.flags.c_contiguous) else np.ascontiguousarray(prev_gen_steps, dtype=np.uint32)
    pgo = prev_gen_ords if (prev_gen_ords.dtype == np.uint32 and prev_gen_ords.flags.c_contiguous) else np.ascontiguousarray(prev_gen_ords, dtype=np.uint32)
    rc_w = recs_w if (recs_w.dtype == np.uint8 and recs_w.flags.c_contiguous) else np.ascontiguousarray(recs_w, dtype=np.uint8)
    hids = hid_digs if (hid_digs.dtype == np.uint8 and hid_digs.flags.c_contiguous) else np.ascontiguousarray(hid_digs, dtype=np.uint8)
    s_t_arr = np.frombuffer(s_t, dtype=np.uint8)
    out = np.empty(32, dtype=np.uint8) if out_buf is None else out_buf
    rc = lib.step_commit_all_cpu(
        session_id_arr.ctypes.data, int(step_t), profile_hash_arr.ctypes.data,
        s_t_arr.ctypes.data, int(batch_tag), int(n_reset),
        r_i.ctypes.data if ni else 0, q_i.ctypes.data if ni else 0,
        p_r.ctypes.data if ni else 0, rc_i.ctypes.data if ni else 0, ni,
        r_w.ctypes.data if nw else 0, q_w.ctypes.data if nw else 0,
        pr.ctypes.data if nw else 0, pl.ctypes.data if nw else 0,
        pgs.ctypes.data if nw else 0, pgst.ctypes.data if nw else 0,
        pgo.ctypes.data if nw else 0, rc_w.ctypes.data if nw else 0, nw,
        prod_ords.ctypes.data if n_out else 0, out_req_ids.ctypes.data if n_out else 0,
        pred_pos.ctypes.data if n_out else 0, emitted_tok.ctypes.data if n_out else 0,
        int(gen_settings_tag), is_final.ctypes.data if n_out else 0,
        hids.ctypes.data if n_out else 0, n_out,
        out.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"step_commit_all_cpu failed ({rc})")
    return out.tobytes()


def prefix_chain_fast(init_pref: bytes, tokens_i32: np.ndarray) -> Tuple[np.ndarray, bytes]:
    """Fast C computation of incremental prefix_ref[0..n-1] and final prefix_ref."""
    assert len(init_pref) == 32
    toks = np.ascontiguousarray(tokens_i32, dtype=np.int32)
    n = len(toks)
    out = np.empty((n, 32), dtype=np.uint8)
    final = np.empty(32, dtype=np.uint8)
    lib = _merkle_cpu_lib()
    if lib is not None:
        init_arr = np.frombuffer(init_pref, dtype=np.uint8)
        rc = lib.prefix_chain_cpu(init_arr.ctypes.data, toks.ctypes.data, n, out.ctypes.data if n else 0, final.ctypes.data)
        if rc == 0:
            return out, final.tobytes()
    cur = init_pref
    for k in range(n):
        cur = prefix_extend(cur, int(toks[k]))
        out[k] = np.frombuffer(cur, dtype=np.uint8)
    return out, cur


def import_prod_refs_fast(
    tokens_i32: np.ndarray,
    prod_sid: bytes,
    prod_steps: np.ndarray,
    prod_slots: np.ndarray,
    w_root: bytes,
    kv_encoding_tag: int = 0,
) -> Tuple[np.ndarray, bytes]:
    """Fast C + OpenMP computation of all `n` IMPORT prod_rec_ref bindings (per-row producer step & physical slot) + final prefix_ref."""
    assert len(prod_sid) == 32 and len(w_root) == 32
    toks = np.ascontiguousarray(tokens_i32, dtype=np.int32)
    psteps = np.ascontiguousarray(prod_steps, dtype=np.uint32)
    pslots = np.ascontiguousarray(prod_slots, dtype=np.uint32)
    n = len(toks)
    assert len(psteps) == n and len(pslots) == n
    init_pref = prefix_root_empty()
    out = np.empty((n, 32), dtype=np.uint8)
    final = np.empty(32, dtype=np.uint8)
    lib = _merkle_cpu_lib()
    if lib is not None:
        init_arr = np.frombuffer(init_pref, dtype=np.uint8)
        ps_arr = np.frombuffer(prod_sid, dtype=np.uint8)
        wr_arr = np.frombuffer(w_root, dtype=np.uint8)
        rc = lib.import_prod_refs_cpu(
            init_arr.ctypes.data, toks.ctypes.data, n,
            ps_arr.ctypes.data, psteps.ctypes.data if n else 0, pslots.ctypes.data if n else 0,
            wr_arr.ctypes.data, int(kv_encoding_tag),
            out.ctypes.data if n else 0, final.ctypes.data,
        )
        if rc == 0:
            return out, final.tobytes()
    cur = init_pref
    for k in range(n):
        cur = prefix_extend(cur, int(toks[k]))
        out[k] = np.frombuffer(
            prod_rec_ref(prod_sid, int(psteps[k]), int(pslots[k]), w_root, cur, k, kv_encoding_tag),
            dtype=np.uint8,
        )
    return out, cur


def merkle_root_leaves_bytes(leaves_bytes: bytes, n: int) -> bytes:
    """Fast C K5 odd-carry Merkle root over `n` concatenated 32-byte leaves (fallback to pure Python)."""
    if n == 0:
        return ZERO32
    if n == 1:
        assert len(leaves_bytes) == 32
        return leaves_bytes
    lib = _merkle_cpu_lib()
    if lib is not None:
        buf = np.frombuffer(leaves_bytes, dtype=np.uint8)
        out = np.empty(32, dtype=np.uint8)
        rc = lib.merkle_root_leaves_cpu(buf.ctypes.data, int(n), out.ctypes.data)
        if rc == 0:
            return out.tobytes()
    return merkle_levels_from_leaves([leaves_bytes[i * 32:(i + 1) * 32] for i in range(n)])[-1][0]


def merkle_root_from_leaves(leaves: Sequence[bytes]) -> bytes:
    if len(leaves) == 0:
        return ZERO32
    if len(leaves) == 1:
        return leaves[0]
    if len(leaves) >= 16 and _merkle_cpu_lib() is not None:
        return merkle_root_leaves_bytes(b"".join(leaves), len(leaves))
    return merkle_levels_from_leaves(leaves)[-1][0]


def merkle_levels_bytes(data: bytes, leaf_key: bytes | None = None) -> List[List[bytes]]:
    nchunks = max(1, (len(data) + CHUNK_BYTES - 1) // CHUNK_BYTES)
    leaves = [
        chunk_cv(data[c * CHUNK_BYTES:(c + 1) * CHUNK_BYTES], c, key=leaf_key, root=(nchunks == 1))
        for c in range(nchunks)
    ]
    return merkle_levels_from_leaves(leaves)


def merkle_root_bytes(data: bytes, leaf_key: bytes | None = None) -> bytes:
    return merkle_levels_bytes(data, leaf_key=leaf_key)[-1][0]


def merkle_path(levels: Sequence[Sequence[bytes]], chunk_idx: int) -> List[bytes]:
    path: List[bytes] = []
    idx = chunk_idx
    for lvl in levels[:-1]:
        sib = idx ^ 1
        if sib < len(lvl):
            path.append(lvl[sib])
        idx >>= 1
    return path


def verify_merkle_path(leaf_cv: bytes, chunk_idx: int, nchunks: int, path: Sequence[bytes], expected_root: bytes) -> bool:
    if nchunks <= 0 or chunk_idx < 0 or chunk_idx >= nchunks:
        return False
    if nchunks == 1:
        return len(path) == 0 and leaf_cv == expected_root
    cur = leaf_cv
    idx = chunk_idx
    n = nchunks
    pi = 0
    while n > 1:
        sib = idx ^ 1
        is_root_level = n == 2
        if sib < n:
            if pi >= len(path):
                return False
            s = path[pi]
            pi += 1
            cur = parent_cv_unkeyed(s, cur, root=is_root_level) if (idx & 1) else parent_cv_unkeyed(cur, s, root=is_root_level)
        idx >>= 1
        n = (n + 1) // 2
    return pi == len(path) and cur == expected_root


# ---------------------------------------------------------------------------
# v3 Protocol Commitments (Keys, Typed KV Record, S_t, M_t, R_t, C_draw)
# ---------------------------------------------------------------------------

DOM_KEYS = b"PoE/v3/keys\0"
DOM_EFF_NONCE = b"PoE/v3/eff_nonce\0"
DOM_ANNOUNCE = b"PoE/v3/announce\0"
DOM_CHAIN0 = b"PoE/v3/chain0\0"
DOM_CHAIN = b"PoE/v3/chain\0"
DOM_IMPORT = b"PoE/v3/import\0"
DOM_DRAW = b"PoE/v3/draw\0"
DOM_STEP_META = b"PoE/v3/step_meta\0"
DOM_STEP_HDR = b"PoE/v3/step_hdr\0"
DOM_STEP_ROW = b"PoE/v3/step_row\0"
DOM_STEP_IMP = b"PoE/v3/step_imp\0"
DOM_STEP_OUT = b"PoE/v3/step_out\0"
DOM_LOG_LINE = b"PoE/v3/log_line\0"
DOM_PREFIX0 = b"PoE/v3/prefix0\0"
DOM_PREFIX_EXT = b"PoE/v3/prefix_ext\0"
DOM_FOLD_KEYS = b"PoE/v3/fold_keys\0"   # 17 bytes
DOM_LANE_X0 = b"PoE/v3/lane_x0\0\0"     # 16 bytes (word-aligned before u32 lane)

# 40-byte fixed LE KV record header:
#   origin_kind: u32 (0=LOCAL_FWD, 1=IMPORT)
#   write_step: u32
#   slot: u32
#   batch_row_ord: u32
#   req_id: u64
#   pos: u32
#   tok: u32
#   batch_tag: u64
HDR_STRUCT = struct.Struct("<IIIIQIIQ")
assert HDR_STRUCT.size == 40


@dataclass(frozen=True)
class KvHeader:
    origin_kind: int
    write_step: int
    slot: int
    batch_row_ord: int
    req_id: int
    pos: int
    tok: int
    batch_tag: int = 0

    def pack(self) -> bytes:
        return pack_kv_header(
            self.origin_kind, self.write_step, self.slot, self.batch_row_ord,
            self.req_id, self.pos, self.tok, self.batch_tag,
        )

    @classmethod
    def unpack(cls, b: bytes) -> "KvHeader":
        return cls(*unpack_kv_header(b))


def key_commitment(k_w: bytes, k_rec: bytes, k_resp: bytes) -> bytes:
    """Unkeyed BLAKE3("PoE/v3/keys\\0" || K_w || K_rec || K_resp)."""
    assert len(k_w) == 32 and len(k_rec) == 32 and len(k_resp) == 32
    return blake3.blake3(DOM_KEYS + k_w + k_rec + k_resp).digest()


def pack_kv_header(
    origin_kind: int,
    write_step: int,
    slot: int,
    batch_row_ord: int,
    req_id: int,
    pos: int,
    tok: int,
    batch_tag: int = 0,
) -> bytes:
    return HDR_STRUCT.pack(origin_kind, write_step, slot, batch_row_ord, req_id, pos, tok, batch_tag)


def unpack_kv_header(b: bytes) -> Tuple[int, int, int, int, int, int, int, int]:
    return HDR_STRUCT.unpack(b)


def kv_slot_digest(slot_bytes_all_layers: bytes) -> bytes:
    """Canonical unkeyed BLAKE3 Merkle root over a single KV slot's [L, slot_bytes] bytes.

    Canonical unkeyed kv_dig lets compatible prefill and decode workers keep independent
    per-unit K_rec / K_resp keys while still matching kv_dig identically on IMPORT.
    """
    return merkle_root_bytes(slot_bytes_all_layers, leaf_key=None)


def hidden_row_digest(hidden_row_bytes: bytes) -> bytes:
    """Canonical unkeyed BLAKE3 Merkle digest of a single pre-lm_head hidden row."""
    return merkle_root_bytes(hidden_row_bytes, leaf_key=None)


def kv_record(k_rec: bytes, kv_dig: bytes, aux_dig: bytes, hdr: bytes) -> bytes:
    """Typed 104-byte (2-compression) keyed BLAKE3 KV record: BLAKE3_K_rec(kv_dig || aux_dig || hdr[40 B])."""
    assert len(k_rec) == 32 and len(kv_dig) == 32 and len(aux_dig) == 32 and len(hdr) == 40
    return chunk_cv(kv_dig + aux_dig + hdr, 0, key=k_rec, root=True)


def prod_rec_ref(
    producer_session_id: bytes,
    producer_step: int,
    producer_slot: int,
    w_root: bytes,
    prefix_ref: bytes,
    pos: int,
    kv_encoding_tag: int = 0,
) -> bytes:
    """32-byte producer record reference stored in IMPORT record's aux_dig."""
    assert len(producer_session_id) == 32 and len(w_root) == 32 and len(prefix_ref) == 32
    msg = (
        DOM_IMPORT
        + producer_session_id
        + struct.pack("<II", producer_step & M32, producer_slot & M32)
        + w_root
        + prefix_ref
        + struct.pack("<II", pos & M32, kv_encoding_tag & M32)
    )
    return blake3.blake3(msg).digest()


def effective_nonce(nonce: bytes, T: int, l: int, r_done: int, i_done: int) -> bytes:
    """Single-hash BLAKE3 effective nonce binding witness nonce, aligned tag 0, and progress (T, l, r_done, i_done)."""
    assert len(nonce) == 32
    msg = DOM_EFF_NONCE + nonce + struct.pack("<IQiii", ALIGNED_VARIANT_TAG, T, l, r_done, i_done)
    return blake3.blake3(msg).digest()


def announce_commitment(
    reset_slots: Sequence[int],
    incoming_slots: Sequence[int],
    written_slots: Sequence[int],
) -> bytes:
    """Canonical compact pre-step announcement commitment S_t (reset, import, write order)."""
    if (
        isinstance(reset_slots, np.ndarray)
        and isinstance(incoming_slots, np.ndarray)
        and isinstance(written_slots, np.ndarray)
        and reset_slots.ndim == 1
        and incoming_slots.ndim == 1
        and written_slots.ndim == 1
        and reset_slots.dtype in (np.int32, np.uint32)
        and incoming_slots.dtype in (np.int32, np.uint32)
        and written_slots.dtype in (np.int32, np.uint32)
        and reset_slots.flags.c_contiguous
        and incoming_slots.flags.c_contiguous
        and written_slots.flags.c_contiguous
    ):
        nr, ni, nw = len(reset_slots), len(incoming_slots), len(written_slots)
        if nr + ni + nw <= 249:
            lib = _merkle_cpu_lib()
            if lib is not None:
                out = np.empty(32, dtype=np.uint8)
                rc = lib.announce_commitment_short_cpu(
                    reset_slots.ctypes.data if nr else 0, nr,
                    incoming_slots.ctypes.data if ni else 0, ni,
                    written_slots.ctypes.data if nw else 0, nw,
                    out.ctypes.data,
                )
                if rc == 0:
                    return out.tobytes()
        h = blake3.blake3(DOM_ANNOUNCE)
        h.update(struct.pack("<I", nr))
        if nr:
            h.update(memoryview(reset_slots).cast("B"))
        h.update(struct.pack("<I", ni))
        if ni:
            h.update(memoryview(incoming_slots).cast("B"))
        h.update(struct.pack("<I", nw))
        if nw:
            h.update(memoryview(written_slots).cast("B"))
        return h.digest()

    h = blake3.blake3(DOM_ANNOUNCE)
    for xs in (reset_slots, incoming_slots, written_slots):
        arr = np.asarray(xs, dtype="<u4").reshape(-1)
        h.update(struct.pack("<I", len(arr)))
        if len(arr):
            h.update(memoryview(arr).cast("B"))
    return h.digest()


def chain_init(setup_hash: bytes, lam0: bytes) -> bytes:
    assert len(setup_hash) == 32 and len(lam0) == 32
    return blake3.blake3(DOM_CHAIN0 + setup_hash + lam0).digest()


def chain_step(
    prev_r: bytes,
    t: int,
    n_t: int,
    lam_t: bytes,
    m_t: bytes,
    s_t: bytes | None = None,
) -> bytes:
    s_bytes = ZERO32 if s_t is None else s_t
    assert len(prev_r) == 32 and len(lam_t) == 32 and len(m_t) == 32 and len(s_bytes) == 32
    msg = DOM_CHAIN + prev_r + struct.pack("<II", t & M32, n_t & M32) + lam_t + m_t + s_bytes
    return blake3.blake3(msg).digest()


def prefix_root_empty() -> bytes:
    return blake3.blake3(DOM_PREFIX0).digest()


def prefix_extend(prev_ref: bytes, tok: int) -> bytes:
    assert len(prev_ref) == 32
    return blake3.blake3(DOM_PREFIX_EXT + prev_ref + struct.pack("<I", tok & M32)).digest()


def prefix_hash(tokens: Sequence[int]) -> bytes:
    cur = prefix_root_empty()
    for t in tokens:
        cur = prefix_extend(cur, int(t))
    return cur


def draw_commitment(
    blind: bytes,
    obs_id: int,
    draw_id: int,
    branch_kind: int,
    slot: int = 0,
    layer: int = 0,
    chunk_in_layer: int = 0,
    ledger_ver: int = 0,
    rec: bytes = ZERO32,
    kv_dig: bytes = ZERO32,
    aux_dig: bytes = ZERO32,
    hdr: bytes = bytes(40),
) -> bytes:
    """Uniform blinded commitment C_draw(d) emitted by Check 1 for EVERY selected read position.

    Covers all three branches uniformly:
      - BRANCH_NON_KV_OR_FILLER (0): zeroed KV payload, authenticated at Check 1.
      - BRANCH_LOCAL_FWD        (1): binds exact local KV occurrence for Check 2.
      - BRANCH_IMPORT           (2): binds exact imported KV occurrence for Check 2 + producer closure.
    """
    assert len(blind) == 32 and len(rec) == 32 and len(kv_dig) == 32 and len(aux_dig) == 32 and len(hdr) == 40
    assert branch_kind in (BRANCH_NON_KV_OR_FILLER, BRANCH_LOCAL_FWD, BRANCH_IMPORT)
    meta = struct.pack(
        "<QQIIIII",
        obs_id & M64, draw_id & M64, branch_kind & M32,
        slot & M32, layer & M32, chunk_in_layer & M32, ledger_ver & M32,
    )
    return blake3.blake3(DOM_DRAW + blind + meta + rec + kv_dig + aux_dig + hdr).digest()


# ---------------------------------------------------------------------------
# Private Selectively Openable Completion & Output Commitment M_t
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepLocalRow:
    batch_row_ord: int
    req_id: int
    pos: int
    tok: int
    prefix_ref: bytes
    prefix_len: int
    slot: int
    rec: bytes
    prev_gen_session_id: bytes = ZERO32
    prev_gen_step: int = NO_PREV_GEN
    prev_gen_out_ord: int = NO_PREV_GEN

    def leaf_digest(self) -> bytes:
        assert len(self.prefix_ref) == 32 and len(self.rec) == 32 and len(self.prev_gen_session_id) == 32
        msg = (
            DOM_STEP_ROW
            + struct.pack("<IQII", self.batch_row_ord, self.req_id, self.pos, self.tok)
            + self.prefix_ref
            + struct.pack("<II", self.prefix_len, self.slot)
            + self.prev_gen_session_id
            + struct.pack("<II", self.prev_gen_step, self.prev_gen_out_ord)
            + self.rec
        )
        return blake3.blake3(msg).digest()


@dataclass(frozen=True)
class StepImportRow:
    import_ord: int
    slot: int
    req_id: int
    prod_ref: bytes
    rec: bytes

    def leaf_digest(self) -> bytes:
        assert len(self.prod_ref) == 32 and len(self.rec) == 32
        msg = DOM_STEP_IMP + struct.pack("<IIQ", self.import_ord, self.slot, self.req_id) + self.prod_ref + self.rec
        return blake3.blake3(msg).digest()


@dataclass(frozen=True)
class StepOutputRow:
    out_ord: int
    producing_row_ord: int
    req_id: int
    pred_pos: int
    emitted_tok: int
    gen_settings_tag: int
    is_final: int
    hid_dig: bytes

    def leaf_digest(self) -> bytes:
        assert len(self.hid_dig) == 32
        msg = (
            DOM_STEP_OUT
            + struct.pack(
                "<IIQIIQI",
                self.out_ord, self.producing_row_ord, self.req_id,
                self.pred_pos, self.emitted_tok, self.gen_settings_tag, self.is_final,
            )
            + self.hid_dig
        )
        return blake3.blake3(msg).digest()


@dataclass(frozen=True)
class StepCompletionMeta:
    session_id: bytes
    step: int
    profile_hash: bytes
    s_t: bytes
    batch_tag: int
    n_reset: int
    n_import: int
    n_write: int
    local_rows: Tuple[StepLocalRow, ...]
    import_rows: Tuple[StepImportRow, ...]
    outputs: Tuple[StepOutputRow, ...]

    def hdr_digest(self) -> bytes:
        assert len(self.session_id) == 32 and len(self.profile_hash) == 32 and len(self.s_t) == 32
        assert len(self.local_rows) == self.n_write and len(self.import_rows) == self.n_import
        msg = (
            DOM_STEP_HDR
            + self.session_id
            + struct.pack("<I", self.step)
            + self.profile_hash
            + self.s_t
            + struct.pack("<QIIII", self.batch_tag, self.n_reset, self.n_import, self.n_write, len(self.outputs))
        )
        return blake3.blake3(msg).digest()

    def build_trees(self) -> Tuple[bytes, bytes, bytes, bytes, List[List[bytes]], List[List[bytes]], List[List[bytes]]]:
        row_lvls = merkle_levels_from_leaves([r.leaf_digest() for r in self.local_rows]) if self.local_rows else []
        imp_lvls = merkle_levels_from_leaves([r.leaf_digest() for r in self.import_rows]) if self.import_rows else []
        out_lvls = merkle_levels_from_leaves([r.leaf_digest() for r in self.outputs]) if self.outputs else []
        rows_root = row_lvls[-1][0] if row_lvls else ZERO32
        imps_root = imp_lvls[-1][0] if imp_lvls else ZERO32
        outs_root = out_lvls[-1][0] if out_lvls else ZERO32
        hdr_dig = self.hdr_digest()
        m_t = step_completion_root(hdr_dig, rows_root, imps_root, outs_root)
        return m_t, rows_root, imps_root, outs_root, row_lvls, imp_lvls, out_lvls

    def commitment(self) -> bytes:
        return self.build_trees()[0]


def step_completion_root(hdr_digest: bytes, rows_root: bytes, imps_root: bytes, outs_root: bytes) -> bytes:
    assert len(hdr_digest) == 32 and len(rows_root) == 32 and len(imps_root) == 32 and len(outs_root) == 32
    return blake3.blake3(DOM_STEP_META + hdr_digest + rows_root + imps_root + outs_root).digest()


# ---------------------------------------------------------------------------
# Sole V3 Reference Challenge: aligned lane128_v3 (8 x 1-KiB, Toeplitz GL u30)
# ---------------------------------------------------------------------------

PAGE_BYTES = 2 << 20
PAGE_CHUNKS = PAGE_BYTES // CHUNK_BYTES  # 2048 chunks of 1024 B per 2-MiB page
READS_PER_ROUND = 8                      # 8 full 1-KiB Merkle chunks = 8,192 B/round
WORDS_PER_ROUND = READS_PER_ROUND * 256  # 2,048 u32 words per round
TOEPLITZ_SHIFT = 128                     # 512 B = 128 u32 words shift between h0 and h1
FOLD_KEY_COUNT = WORDS_PER_ROUND + TOEPLITZ_SHIFT  # 2,176 u32 keys = 8,704 bytes
KEY_MASK_30 = 0x3FFFFFFF                 # uniform 30-bit keys (< 2^30) -> <= 2^-60 PRIME collision prob

GOLD = 0x9E3779B97F4A7C15   # floor(2^64 / phi) | 1
GOLD2 = 0xB504F333F9DE6485  # floor(2^64 / sqrt(2)) | 1
MIX_C1 = 0xBF58476D1CE4E5B9
MIX_C2 = 0x94D049BB133111EB


def mix64(z: int) -> int:
    z &= M64
    z = ((z ^ (z >> 30)) * MIX_C1) & M64
    z = ((z ^ (z >> 27)) * MIX_C2) & M64
    return (z ^ (z >> 31)) & M64


def rotl32(x: int) -> int:
    x &= M64
    return ((x << 32) | (x >> 32)) & M64


def fold_keys_v3(eff_nonce: bytes) -> List[int]:
    """Derive 2,176 independent uniform 30-bit Goldilocks Toeplitz keys K[0..2175] via BLAKE3 XOF."""
    assert len(eff_nonce) == 32
    raw = blake3.blake3(DOM_FOLD_KEYS, key=eff_nonce).digest(length=FOLD_KEY_COUNT * 4)
    words = struct.unpack(f"<{FOLD_KEY_COUNT}I", raw)
    return [w & KEY_MASK_30 for w in words]


def lane_x0_v3(eff_nonce: bytes, lane: int) -> Tuple[int, int]:
    """128-bit initial lane state (x0, x1) in (u64, u64) from standard keyed BLAKE3."""
    assert len(eff_nonce) == 32
    d = blake3.blake3(DOM_LANE_X0 + struct.pack("<I", lane & M32), key=eff_nonce).digest(length=16)
    return struct.unpack("<QQ", d)


def round_addrs_v3(x0: int, x1: int, g: int, G: int, npages: int) -> List[Tuple[int, int]]:
    """8 full 1-KiB chunk addresses (page, chunk_in_page in 0..2047) from 128-bit state (x0, x1)."""
    assert npages % G == 0
    npg = npages // G
    nchunks_slice = npg * PAGE_CHUNKS
    padd = g * npg
    out: List[Tuple[int, int]] = []
    for b in range(READS_PER_ROUND):
        a0 = mix64((x0 + (b + 1) * GOLD) & M64)
        a1 = mix64((x1 + (b + 1) * GOLD2) & M64)
        m = a0 ^ a1
        idx = (m * nchunks_slice) >> 64
        out.append(((idx >> 11) + padd, idx & 2047))
    return out


def round_fold_gl(chunks: Sequence[bytes], keys: Sequence[int]) -> Tuple[int, int]:
    """Toeplitz Native Goldilocks fold (h0, h1) in F_p x F_p over 8 full 1-KiB chunks."""
    assert len(chunks) == READS_PER_ROUND and len(keys) == FOLD_KEY_COUNT
    h0 = 0
    h1 = 0
    for b in range(READS_PER_ROUND):
        assert len(chunks[b]) == CHUNK_BYTES
        words = struct.unpack("<256I", chunks[b])
        base = b * 256
        for u in range(256):
            w = words[u]
            h0 += w * keys[base + u]
            h1 += w * keys[base + u + TOEPLITZ_SHIFT]
    return h0 % GL_P, h1 % GL_P


def round_upd_v3(x0: int, x1: int, h0: int, h1: int) -> Tuple[int, int]:
    """128-bit exact PHT + parallel Davies-Meyer mix64 bijection."""
    u0 = (x0 ^ h0) & M64
    u1r = rotl32(x1 ^ h1)
    a = (u0 + u1r) & M64
    b_val = (a + u1r) & M64
    t0 = (mix64(a) ^ h0) & M64
    t1 = (mix64(b_val) ^ h1) & M64
    nx0 = (t0 + t1) & M64
    nx1 = (nx0 + t1) & M64
    return nx0, nx1


def round_fold_v3(x0: int, x1: int, chunks: Sequence[bytes], keys: Sequence[int]) -> Tuple[int, int]:
    h0, h1 = round_fold_gl(chunks, keys)
    return round_upd_v3(x0, x1, h0, h1)


def replay_lane_v3(
    read_chunk: Callable[[int, int], bytes],
    npages: int,
    G: int,
    lane: int,
    eff_nonce: bytes,
    S: int,
    C: int = 1,
    keys: Sequence[int] | None = None,
) -> List[Tuple[int, int]]:
    assert S % C == 0
    if keys is None:
        keys = fold_keys_v3(eff_nonce)
    x0, x1 = lane_x0_v3(eff_nonce, lane)
    g = lane % G
    cks: List[Tuple[int, int]] = []
    for r in range(S):
        addrs = round_addrs_v3(x0, x1, g, G, npages)
        chunks = [read_chunk(p, ch) for p, ch in addrs]
        x0, x1 = round_fold_v3(x0, x1, chunks, keys)
        if ((r + 1) % C) == 0:
            cks.append((x0, x1))
    return cks
