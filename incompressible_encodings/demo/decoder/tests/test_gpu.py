"""GPU kernels against the CPU reference (README.md, tests 1, 2 and the graph-capture check).

1. CPU reference self-check (reference.selfcheck: field facts, pi/sigma bijections, edge words, pi output >= p).
2. GPU encode == CPU encode and GPU decode == CPU decode:
   a. random BF16 matrix [1024, 4096] (1,048,576 words): encode_ vs CPU, decode_rows (whole, partial ranges) vs plain;
   b. random encoded words [1024, 4096] (uniform 64-bit, so ~1e-17 of them >= p): decode_rows vs CPU decode;
   c. edge rows: plaintexts with x ^ K_j = every edge value (0, 1, p-1, p .. 2^64-1, ...), plaintexts whose pi output is
      >= p, encoded words equal to the edge values, and encoded words that take the decoder's rare path (input
      >= 2^64 - 2^32, a squaring limb H0 >= 2^32 - 2^11 in the first or second squaring, pi_inv output >= 2^64 - 2^32);
   d. odd shapes: K = 4, 12, 516, 1028, 4100, 5120 (W odd and even, < 1 step, not a multiple of a step), partial row
      ranges, nrows = 1, the last row, int64 views and an 8-byte-aligned output (the 8-byte kernel);
   e. copy_rows == the encoded bytes.
3. CUDA graph capture: decode_rows + torch.mm captured, replayed, compared with eager; replay after new input data.
Usage: python tests/test_gpu.py   (CPU reference work runs in a spawn pool on NUMA node 0)
"""
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import reference as ref  # noqa: E402

SK = ref.SESSION_KEY
M64 = ref.M64


def _enc_chunk(a):
    data, K, mid, row0 = a
    return ref.encode_rows(data, K, mid, row0, SK)


def _dec_chunk(a):
    data, K, mid, row0 = a
    return ref.decode_rows(data, K, mid, row0, SK)


def par_rows(pool, fn, data, K, mid, rows_per=8):
    rb = 2 * K
    n = len(data) // rb
    jobs = [(data[i * rb:min(n, i + rows_per) * rb], K, mid, i) for i in range(0, n, rows_per)]
    return b"".join(pool.map(fn, jobs, chunksize=1))


def h0_of(a):
    """numpy: the fast path's middle limb H0 of the squaring of 64-bit values a (uint64 array)."""
    a = a.astype(np.uint64)
    r0, r1 = a & np.uint64(0xFFFFFFFF), a >> np.uint64(32)
    A1 = (r0 * r0) >> np.uint64(32)
    B0 = (r0 * r1) & np.uint64(0xFFFFFFFF)
    C1 = (r1 * r1) >> np.uint64(32)
    H = A1 + np.uint64(2) * B0 + np.uint64(189) * C1
    return H & np.uint64(0xFFFFFFFF)


def rare_words(rng, n_each=6):
    """Encoded words y that take the decoder's rare path, by cause."""
    out = {"y_hi_all_ones": [], "h0_first": [], "h0_second": [], "piinv_hi_all_ones": []}
    out["y_hi_all_ones"] = [(0xFFFFFFFF << 32) | rng.getrandbits(32) for _ in range(n_each)] + [ref.P - 1, ref.P - 2]
    nprng = np.random.default_rng(rng.getrandbits(32))
    while len(out["h0_first"]) < n_each or len(out["h0_second"]) < n_each:
        cand = nprng.integers(0, 2 ** 63, size=1 << 22, dtype=np.uint64) * np.uint64(2) + \
            nprng.integers(0, 2, size=1 << 22, dtype=np.uint64)
        hit = cand[h0_of(cand) >= np.uint64(0xFFFFF800)]
        for v in hit.tolist():
            if v >= ref.P:
                continue
            if len(out["h0_first"]) < n_each:
                out["h0_first"].append(v)                       # y itself has a large H0
            elif len(out["h0_second"]) < n_each:
                u = ref.pi(v)                                   # v = pi_inv(sigma(y)) has a large H0
                if u < ref.P:
                    out["h0_second"].append(ref.sigma_inv(u))
    for _ in range(n_each):
        v = (0xFFFFFFFF << 32) | rng.getrandbits(32)
        u = ref.pi(v)
        if u < ref.P:
            out["piinv_hi_all_ones"].append(ref.sigma_inv(u))
    return out


def main():
    import common
    torch = common.start(__file__)
    import s2w
    rng = random.Random(20261215)
    dev = "cuda"
    fails, log = [], []

    def check(name, ok, extra=""):
        line = f"{'ok  ' if ok else 'FAIL'} {name} {extra}"
        print(line, flush=True)
        log.append(line)
        if not ok:
            fails.append(name)

    def tbytes(t):
        return t.cpu().contiguous().view(torch.uint8).numpy().tobytes()

    def to_gpu(b, n, k):
        return torch.frombuffer(bytearray(b), dtype=torch.int16).view(n, k).to(dev)

    t0 = time.time()
    check("1. CPU reference selfcheck", True, str(ref.selfcheck()))
    pool = mp.get_context("spawn").Pool(48)

    # 2a. random plaintext, 1,048,576 words
    N, K = 1024, 4096
    mid = 0x1234567
    plain = np.random.default_rng(1).integers(0, 256, size=N * K * 2, dtype=np.uint8).tobytes()
    w = to_gpu(plain, N, K)
    enc = w.clone()
    s2w.encode_(enc, mid, SK)
    torch.cuda.synchronize()
    cpu_enc = par_rows(pool, _enc_chunk, plain, K, mid)
    check("2a. encode_ == CPU encode, 1,048,576 words", tbytes(enc) == cpu_enc)
    out = torch.empty_like(w)
    s2w.decode_rows(enc, out, 0, N, mid, SK)
    torch.cuda.synchronize()
    check("2a. decode_rows(encode_(W)) == W (CPU decode of CPU encode is W by 1.)", tbytes(out) == plain)
    for (r0, nr) in [(0, 1), (N - 1, 1), (17, 300), (513, 511), (1, N - 2)]:
        o = torch.zeros(nr * K + 64, dtype=torch.int16, device=dev)
        s2w.decode_rows(enc, o, r0, nr, mid, SK)
        torch.cuda.synchronize()
        b = tbytes(o)
        check(f"2a. decode_rows rows [{r0},{r0 + nr})", b[:nr * 2 * K] == plain[r0 * 2 * K:(r0 + nr) * 2 * K]
              and b[nr * 2 * K:] == bytes(128))
    # 2b. random encoded words
    ybytes = np.random.default_rng(2).integers(0, 256, size=N * K * 2, dtype=np.uint8).tobytes()
    y = to_gpu(ybytes, N, K)
    out = torch.empty_like(y)
    s2w.decode_rows(y, out, 0, N, mid, SK)
    torch.cuda.synchronize()
    cpu_dec = par_rows(pool, _dec_chunk, ybytes, K, mid)
    check("2b. decode_rows == CPU decode, 1,048,576 random encoded words", tbytes(out) == cpu_dec)

    # 2c. edge rows
    K2, mid2 = 512, 99
    W2 = K2 // 4
    edges = ref.edge_words()
    pis = ref.find_pi_ge_p(40)
    nrow = (len(edges) + W2 - 1) // W2 + 2
    # plaintext rows: x = z ^ K_j for every edge z (so x ^ K_j = z), then x = sigma(u) ^ K_j with pi(u) >= p
    xs = []
    for r in range(nrow):
        S, T = ref.row_key(mid2, r, SK)
        for j in range(W2):
            i = r * W2 + j
            if i < len(edges):
                xs.append(edges[i] ^ ref.word_key(S, T, j))
            elif i - len(edges) < len(pis):
                xs.append(ref.sigma(pis[i - len(edges)]) ^ ref.word_key(S, T, j))
            else:
                xs.append(rng.getrandbits(64))
    pb = ref._bytes(xs)
    w = to_gpu(pb, nrow, K2)
    enc = w.clone()
    s2w.encode_(enc, mid2, SK)
    torch.cuda.synchronize()
    cpu = ref.encode_rows(pb, K2, mid2, 0, SK)
    check(f"2c. encode_ == CPU, x ^ K_j = each of {len(edges)} edge values and {len(pis)} words with pi output >= p",
          tbytes(enc) == cpu)
    out = torch.empty_like(w)
    s2w.decode_rows(enc, out, 0, nrow, mid2, SK)
    torch.cuda.synchronize()
    check("2c. decode_rows round trip of the edge rows", tbytes(out) == pb)
    # encoded-side edges and rare-path words
    rw = rare_words(rng)
    ys = list(edges)
    for k, v in rw.items():
        ys += v
    ny = len(ys)
    nrow = (ny + W2 - 1) // W2
    ys += [rng.getrandbits(64) for _ in range(nrow * W2 - ny)]
    yb = ref._bytes(ys)
    y = to_gpu(yb, nrow, K2)
    out = torch.empty_like(y)
    s2w.decode_rows(y, out, 0, nrow, mid2, SK)
    torch.cuda.synchronize()
    cpu = ref.decode_rows(yb, K2, mid2, 0, SK)
    check(f"2c. decode_rows == CPU on encoded edge words ({len(edges)}) and rare-path words "
          f"({', '.join(f'{k} {len(v)}' for k, v in rw.items())})", tbytes(out) == cpu)
    # the word kernel's production path on the same words with random keys, counting the rare fallbacks
    keys = [rng.getrandbits(64) for _ in ys]
    sgn = lambda v: v - (1 << 64) if v >= 1 << 63 else v
    ti = torch.tensor([sgn(v) for v in ys], dtype=torch.int64, device=dev)
    tk = torch.tensor([sgn(v) for v in keys], dtype=torch.int64, device=dev)
    to = torch.empty_like(ti)
    rc = torch.zeros(1, dtype=torch.int32, device=dev)
    s2w._words(ti, tk, to, 0, rc)
    torch.cuda.synchronize()
    got = [v & M64 for v in to.cpu().tolist()]
    nrare_expected = sum(len(v) for v in rw.values())
    check("2c. word kernel (fast path + fallback) == CPU decode", got == [ref.decode_word(a, b) for a, b in zip(ys, keys)],
          f"(rare fallbacks taken: {int(rc.item())}; rare-path words planted: {nrare_expected})")

    # 2d. odd shapes, partial ranges, views, 8-byte path
    for (N3, K3) in [(5, 4), (33, 12), (17, 516), (9, 1028), (6, 4100), (40, 5120)]:
        mid3 = rng.getrandbits(30)
        pb = np.random.default_rng(N3 * K3).integers(0, 256, size=N3 * K3 * 2, dtype=np.uint8).tobytes()
        w = to_gpu(pb, N3, K3)
        enc = w.clone()
        s2w.encode_(enc.view(torch.int64), mid3, SK)                   # int64 view of the same bytes
        torch.cuda.synchronize()
        cpu = par_rows(pool, _enc_chunk, pb, K3, mid3, rows_per=1)
        ok = tbytes(enc) == cpu
        for (r0, nr) in [(0, N3), (N3 - 1, 1), (2, N3 - 3), (N3 // 3, 1)]:
            o = torch.zeros(nr * K3 + 4, dtype=torch.int16, device=dev)
            s2w.decode_rows(enc, o, r0, nr, mid3, SK)
            o8 = torch.zeros(nr * K3 // 4 + 1, dtype=torch.int64, device=dev)[1:]   # 8-byte aligned output
            s2w.decode_rows(enc, o8, r0, nr, mid3, SK)
            oc = torch.zeros(nr * K3, dtype=torch.int16, device=dev)
            s2w.copy_rows(enc, oc, r0, nr, mid3, SK)
            torch.cuda.synchronize()
            want = pb[r0 * 2 * K3:(r0 + nr) * 2 * K3]
            ok = ok and tbytes(o)[:nr * 2 * K3] == want and tbytes(o)[nr * 2 * K3:] == bytes(8) \
                and tbytes(o8) == want and tbytes(oc) == cpu[r0 * 2 * K3:(r0 + nr) * 2 * K3]
        check(f"2d/2e. N={N3} K={K3}: encode_ (int64 view) == CPU; decode_rows / 8-byte path / copy_rows on 4 ranges", ok)
    pool.close()

    # 3. graph capture: decode_rows + torch.mm
    K4, N4, M4 = 5120, 1600, 64
    wt = (torch.randn(N4, K4, device=dev) * 0.02).to(torch.bfloat16)
    enc = wt.clone()
    s2w.encode_(enc, 7, SK)
    scratch = torch.empty(N4 * K4, dtype=torch.bfloat16, device=dev)
    x = torch.randn(M4, K4, device=dev).to(torch.bfloat16)
    yout = torch.empty(M4, N4, dtype=torch.bfloat16, device=dev)
    s2w.load()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):                                      # warm-up (cuBLAS workspace) outside capture
        s2w.decode_rows(enc, scratch, 0, N4, 7, SK)
        torch.mm(x, scratch.view(N4, K4).t(), out=yout)
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s2w.decode_rows(enc, scratch, 0, N4, 7, SK)
        torch.mm(x, scratch.view(N4, K4).t(), out=yout)
    scratch.zero_()
    yout.zero_()
    g.replay()
    torch.cuda.synchronize()
    ref_y = torch.mm(x, wt.t())
    check("3. graph replay: decoded panel == W bit for bit", torch.equal(scratch.view(N4, K4), wt))
    check("3. graph replay: mm on the decoded panel == mm on W bit for bit", torch.equal(yout, ref_y))
    x.copy_(torch.randn(M4, K4, device=dev).to(torch.bfloat16))
    enc2 = (torch.randn(N4, K4, device=dev) * 0.02).to(torch.bfloat16)
    w2 = enc2.clone()
    s2w.encode_(enc2, 7, SK)
    enc.copy_(enc2)                                                   # new weights into the captured buffer
    g.replay()
    torch.cuda.synchronize()
    check("3. graph replay after new input and new encoded weights", torch.equal(yout, torch.mm(x, w2.t())))

    print(f"FAILURES: {fails if fails else 'none'}  ({time.time() - t0:.0f} s)", flush=True)
    common.write("test_gpu.json", dict(meta=common.meta(__file__), checks=log, failures=fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
