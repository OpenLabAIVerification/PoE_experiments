"""Correctness of every custom kernel (kernels.cu) against a bit-exact Python replay.

  python check.py small   tiny grids and regions (run under compute-sanitizer memcheck, racecheck, synccheck)
  python check.py big     full grids, a 4.5 GiB region (byte offsets past 2^32), bulk XOR of the whole region

Also checks the three modular multiplications (Python emulation of the device code) against exact arithmetic.
"""
import ctypes
import random
import sys

import numpy as np

import nvc

M32, M64 = (1 << 32) - 1, (1 << 64) - 1


def mix64(x):
    x &= M64
    x ^= x >> 30; x = (x * 0xBF58476D1CE4E5B9) & M64
    x ^= x >> 27; x = (x * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def fmix32(h):
    h &= M32
    h ^= h >> 16; h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13; h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


# ---------------------------------------------------------------- bit-exact emulation of the device ops
def mont_mul(a, b, p=nvc.P_MONT, pinv=nvc.PINV_MONT):
    tlo, thi = (a * b) & M64, (a * b) >> 64
    m = (tlo * pinv) & M64
    mhi = (m * p) >> 64
    u = (thi + mhi) & M64
    ov = u < thi
    u2 = (u + (1 if tlo != 0 else 0)) & M64
    ov = ov or u2 < u
    return (u2 - p) & M64 if (ov or u2 >= p) else u2


def gold_mul(a, b):
    E = M32
    lo, hi = (a * b) & M64, (a * b) >> 64
    hh, hl = hi >> 32, hi & E
    t0 = (lo - hh) & M64
    if lo < hh:
        t0 = (t0 - E) & M64
    t1 = (hl * E) & M64
    t2 = (t0 + t1) & M64
    if t2 < t1:
        t2 = (t2 + E) & M64
    return t2


def m61_mul(a, b):
    M = (1 << 61) - 1
    lo, hi = (a * b) & M64, (a * b) >> 64
    r = (lo & M) + (((lo >> 61) | (hi << 3)) & M64)
    r &= M64
    return (r & M) + (r >> 61)


def maj(a, b, c):
    return (a & b) | (a & c) | (b & c)


def shf(a, b, c):
    return ((((b << 32) | a) << (c & 31)) >> 32) & M32


def prmt(a, b, c):
    by = [(a >> (8 * i)) & 0xFF for i in range(4)] + [(b >> (8 * i)) & 0xFF for i in range(4)]
    d = 0
    for i in range(4):
        sel = (c >> (4 * i)) & 0xF
        v = by[sel & 7]
        if sel & 8:
            v = 0xFF if v & 0x80 else 0
        d |= v << (8 * i)
    return d


def _full(s, t, ua, ub):
    return (s * t + ua) & M64, (((s * t) >> 64) + ub) & M64


OPDEF = {   # name: (bits, init, inv, step(s, t, u0, u1) -> (s, t), unroll in k_tput)
    "IMAD": (32, lambda x: x & M32, lambda x: x & M32,
             lambda s, t, u0, u1: (lambda s2: (s2, (t * s2 + u1) & M32))((s * t + u0) & M32), 8),
    "IMAD.WIDE": (64, lambda x: x, lambda x: x,
                  lambda s, t, u0, u1: (lambda s2: (s2, ((t & M32) * (s2 >> 32) + u1) & M64))(((s & M32) * (t >> 32) + u0) & M64), 8),
    "MUL64.LO": (64, lambda x: x, lambda x: x,
                 lambda s, t, u0, u1: (lambda s2: (s2, (t * s2 + u1) & M64))((s * t + u0) & M64), 8),
    "MUL64.HI": (64, lambda x: x, lambda x: x,
                 lambda s, t, u0, u1: (lambda s2: (s2, (((t * s2) >> 64) + u1) & M64))((((s * t) >> 64) + u0) & M64), 8),
    "MUL64.FULL": (64, lambda x: x, lambda x: x,
                   lambda s, t, u0, u1: _full(*_full(s, t, u0, u1), u1, u0), 4),
    "LOP3": (32, lambda x: x & M32, lambda x: x & M32,
             lambda s, t, u0, u1: (lambda s2: (s2, maj(t, s2, u1)))(maj(s, t, u0)), 8),
    "IADD3": (32, lambda x: x & M32, lambda x: x & M32,
              lambda s, t, u0, u1: (lambda s2: (s2, (t + s2 + u1) & M32))((s + t + u0) & M32), 8),
    "SHF": (32, lambda x: x & M32, lambda x: x & M32,
            lambda s, t, u0, u1: (lambda s2: (s2, shf(t, s2, u1)))(shf(s, t, u0)), 8),
    "PRMT": (32, lambda x: x & M32, lambda x: x & 0x7777,
             lambda s, t, u0, u1: (lambda s2: (s2, prmt(t, s2, u1)))(prmt(s, t, u0)), 8),
    "MODMUL.MONT": (64, lambda x: x >> 1, lambda x: x,
                    lambda s, t, u0, u1: (lambda s2: (s2, mont_mul(t, s2)))(mont_mul(s, t)), 2),
    "MODMUL.GOLD": (64, lambda x: x, lambda x: x,
                    lambda s, t, u0, u1: (lambda s2: (s2, gold_mul(t, s2)))(gold_mul(s, t)), 2),
    "IMAD+LOP3": (32, lambda x: x & M32, lambda x: x & M32,
                  lambda s, t, u0, u1: (lambda s2: (s2, maj(t, s2, u1)))((s * t + u0) & M32), 8),
    "MODMUL.M61": (64, lambda x: x >> 2, lambda x: x,
                   lambda s, t, u0, u1: (lambda s2: (s2, m61_mul(t, s2)))(m61_mul(s, t)), 2),
}


def replay_tput(name, seed, gid, iters, CH=4):
    bits, init, inv, step, unr = OPDEF[name]
    s = [init(mix64(seed ^ ((gid * 64 + 2 * c + 1) & M64))) for c in range(CH)]
    t = [init(mix64(seed ^ ((gid * 64 + 2 * c + 2) & M64))) for c in range(CH)]
    u = [inv(mix64(seed + 0x1000 + j + gid * 16)) for j in range(8)]
    for _ in range(iters):
        for r in range(unr):
            for c in range(CH):
                s[c], t[c] = step(s[c], t[c], u[(r + c) & 7], u[(r + c + 3) & 7])
    acc = 0
    for c in range(CH):
        acc ^= ((s[c] << 1) & M64) ^ t[c]
    return acc


def replay_lat(name, seed, iters):
    bits, init, inv, step, _ = OPDEF[name]
    s, t = init(mix64(seed ^ 1)), init(mix64(seed ^ 2))
    u = [inv(mix64(seed + 0x1000 + j)) for j in range(8)]
    for _ in range(iters):
        for r in range(32):
            s, t = step(s, t, u[r & 7], u[(r + 3) & 7])
    return ((s << 1) & M64) ^ t


def rand_addrs(U, nunits, iters, seed, gid):
    """Byte addresses of thread gid's 16-byte loads: [it][k]."""
    t, wid = gid & 31, gid >> 5
    upw = 2048 // U
    out = []
    for it in range(iters):
        row = []
        for k in range(4):
            b = k * 512 + t * 16
            j, o = b // U, b % U
            g = ((wid * iters + it) * upw + j) & M32
            unit = (fmix32(g ^ seed) * nunits) >> 32
            row.append(unit * U + o)
        out.append(row)
    return out


def stream_addrs(nth, iters, gid, off):
    """Byte addresses (relative to the region) of thread gid's 16-byte loads in the streaming kernel: [it][k]."""
    return [[off + ((it * 4 + k) * nth + gid) * 16 for k in range(4)] for it in range(iters)]


def replay_rand(U, opk, M, iters, seed, gid, words):
    """words[it][k] = (x, y, z, w) of the 16 bytes thread gid loaded."""
    a = [gid & M32, (gid * 3 + 1) & M32, (gid * 5 + 2) & M32, (gid * 7 + 3) & M32]
    b = [mix64(gid + 11 + i) >> 1 for i in range(4)]
    f = 0
    q, rem = M >> 2, M & 3
    mad = lambda x, y, z: (x * y + z) & M32
    mul = mont_mul if opk == 2 else gold_mul
    for it in range(iters):
        x = [0, 0, 0, 0]
        for k in range(4):
            for c in range(4):
                x[c] ^= words[it][k][c]
        if opk in (0, 1, 4):
            a = [a[c] ^ x[c] for c in range(4)]
        if opk == 4:
            for _ in range(q):
                a[0] = mad(a[0], a[3], x[0]); a[1] = maj(a[1], a[0], x[1])
                a[2] = shf(a[2], a[1], x[2]); a[3] = a[3] ^ a[2]
            if rem > 0: a[0] = mad(a[0], a[3], x[0])
            if rem > 1: a[1] = maj(a[1], a[0], x[1])
            if rem > 2: a[2] = shf(a[2], a[1], x[2])
        if opk == 1:
            for _ in range(q):
                a[0] = mad(a[0], a[1], x[0]); a[1] = mad(a[1], a[2], x[1])
                a[2] = mad(a[2], a[3], x[2]); a[3] = mad(a[3], a[0], x[3])
            if rem > 0: a[0] = mad(a[0], a[1], x[0])
            if rem > 1: a[1] = mad(a[1], a[2], x[1])
            if rem > 2: a[2] = mad(a[2], a[3], x[2])
        if opk in (2, 3):
            X = [(x[1] << 32) | x[0], (x[3] << 32) | x[2], (x[3] << 32) | x[0], (x[1] << 32) | x[2]]
            if M == 0:
                b = [b[c] ^ (X[c] >> 1) for c in range(4)]
            f ^= x[0] ^ x[1] ^ x[2] ^ x[3]
            for _ in range(q):
                b = [mul(b[c], X[c]) for c in range(4)]
            for c in range(rem):
                b[c] = mul(b[c], X[c])
    if opk in (0, 1, 4):
        return ((((a[0] ^ a[2]) << 32) | (a[1] ^ a[3])) ^ ((a[0] * 0x9E3779B97F4A7C15) & M64)) & M64
    return (b[0] ^ (b[1] << 1) ^ (b[2] << 2) ^ (b[3] << 3) ^ (f << 17)) & M64


def check_modmul_math():
    rng = random.Random(1)
    R = 2 ** 64
    Rinv = pow(R, -1, nvc.P_MONT)
    edge = [0, 1, 2, nvc.P_MONT - 1, 2 ** 63, 2 ** 63 - 1]
    for i in range(20000):
        a = rng.randrange(nvc.P_MONT) if i >= 36 else edge[i % 6]
        bb = rng.randrange(2 ** 64) if i >= 36 else [0, 1, M64, nvc.P_MONT, 2 ** 63, 12345][i // 6 % 6]
        r = mont_mul(a, bb)
        assert r < nvc.P_MONT and r == a * bb * Rinv % nvc.P_MONT, ("mont", a, bb)
        a2, b2 = rng.randrange(2 ** 64), rng.randrange(2 ** 64)
        if i < 20:
            a2, b2 = [M64, nvc.P_GOLD, nvc.P_GOLD - 1, 0, 2 ** 32, 2 ** 63][i % 6], [M64, M64, 2 ** 64 - 2 ** 32, 5, M32, 3][i % 6]
        assert gold_mul(a2, b2) % nvc.P_GOLD == a2 * b2 % nvc.P_GOLD, ("gold", a2, b2)
        a3, b3 = rng.randrange(2 ** 62), rng.randrange(2 ** 62)
        if i < 4:
            a3, b3 = [2 ** 62 - 1, 2 ** 61, nvc.P_M61, 0][i], [2 ** 62 - 1, 2 ** 62 - 1, 2 ** 61 - 1, 1][i]
        r3 = m61_mul(a3, b3)
        assert r3 < 2 ** 62 and r3 % nvc.P_M61 == a3 * b3 % nvc.P_M61, ("m61", a3, b3)
    print("modmul math: Montgomery (fully reduced), Goldilocks, M61 equal exact arithmetic on 20,000 pairs each", flush=True)


def main(mode):
    torch = nvc.start(__file__)
    E = nvc.ext()
    dev = "cuda"
    check_modmul_math()
    n_ok = 0
    # ---- item 1 kernels
    blocks = 2 if mode == "small" else 0
    for op, name in enumerate(nvc.OPS):
        per_it = E.tput(op, 1, 0, nvc.P_MONT - 2 ** 64, 0, 0, 0, blocks, 1)
        nthreads = per_it // (4 * OPDEF[name][4] * 2)
        out = torch.zeros(nthreads, dtype=torch.int64, device=dev)
        clk = torch.zeros(nthreads // 256 * 4, dtype=torch.int64, device=dev)
        seed, iters = 0x5EED + op, 3
        p, pinv = nvc.P_MONT - 2 ** 64, nvc.PINV_MONT - 2 ** 64          # as signed int64
        E.tput(op, iters, seed, p, pinv, out.data_ptr(), clk.data_ptr(), blocks, 0)
        torch.cuda.synchronize()
        got = out.cpu().numpy().view(np.uint64)
        for gid in sorted({0, 1, 31, 255, 256, nthreads - 1}):
            assert int(got[gid]) == replay_tput(name, seed, gid, iters), ("tput", name, gid)
            n_ok += 1
        f = nvc.clock_mhz(clk.cpu().numpy())
        o2 = torch.zeros(4, dtype=torch.int64, device=dev)
        E.lat(op, 5, seed, p, pinv, o2.data_ptr(), o2[2:].data_ptr(), 0)
        torch.cuda.synchronize()
        g2 = o2.cpu().numpy().view(np.uint64)
        assert int(g2[0]) == replay_lat(name, seed, 5), ("lat", name)
        n_ok += 1
        print(f"{name:12s} tput ({nthreads} threads) and lat equal the replay; clock record {f} MHz", flush=True)
    # ---- random reads
    region_bytes = 8 * nvc.MiB if mode == "small" else 4 * nvc.GiB + 512 * nvc.MiB
    region = torch.empty(region_bytes, dtype=torch.uint8, device=dev)
    E.fill(region.data_ptr(), region_bytes // 8, 77)
    torch.cuda.synchronize()
    r64 = region.view(torch.int64)
    for i in (0, 1, region_bytes // 8 - 1):
        assert int(r64[i].item()) & M64 == mix64(77 + i), "fill"
    host = region.cpu().numpy() if mode == "small" else None
    cases = [(128, 0, 0), (1024, 0, 0)] + [(128, opk, M) for opk in (1, 2, 3) for M in (0, 1, 2, 3, 5, 9, 17)]
    for U, opk, M in cases:
        nunits = region_bytes // U - (3 if mode == "small" else 0)
        iters, seed = 3, 0xABC + U + 16 * opk + M
        nthreads = (2 * 256) if mode == "small" else E.grid_threads(0, U, opk)
        out = torch.zeros(nthreads, dtype=torch.int64, device=dev)
        clk = torch.zeros(nthreads // 256 * 4, dtype=torch.int64, device=dev)
        E.rand_read(U, opk, region.data_ptr(), nunits, iters, M, seed, nvc.P_MONT - 2 ** 64, nvc.PINV_MONT - 2 ** 64,
                    out.data_ptr(), clk.data_ptr(), blocks)
        torch.cuda.synchronize()
        got = out.cpu().numpy().view(np.uint64)
        gids = sorted({0, 1, 7, 8, 31, 32, 255, 256, nthreads // 2 + 13, nthreads - 1})
        addrs = {g: rand_addrs(U, nunits, iters, seed, g) for g in gids}
        flat = sorted({a for g in gids for row in addrs[g] for a in row})
        if host is not None:
            wmap = {a: tuple(int(v) for v in host[a:a + 16].view(np.uint32)) for a in flat}
        else:
            idx = torch.tensor(flat, dtype=torch.int64, device=dev)
            w = region.view(torch.int32)[(idx // 4)[:, None] + torch.arange(4, device=dev)[None, :]]
            wn = w.cpu().numpy().view(np.uint32)
            wmap = {a: tuple(int(v) for v in wn[i]) for i, a in enumerate(flat)}
        for g in gids:
            words = [[wmap[a] for a in row] for row in addrs[g]]
            assert int(got[g]) == replay_rand(U, opk, M, iters, seed, g, words), ("rand", U, opk, M, g)
            n_ok += 1
        print(f"rand U={U} opk={opk} M={M}: {len(gids)} threads equal the replay ({nthreads} threads, "
              f"max byte offset {max(flat)})", flush=True)
    # ---- streaming reads (OPK 0 and the mixed OPK 4)
    for opk, M in [(0, 0)] + [(4, M) for M in (0, 1, 2, 3, 5, 9, 17, 64)]:
        iters = 3
        nthreads = (2 * 256) if mode == "small" else E.grid_threads(2, 128, opk)
        need = nthreads * iters * 64
        off = 4096 if mode == "small" else ((region_bytes - need) // 4096) * 4096
        out = torch.zeros(nthreads, dtype=torch.int64, device=dev)
        clk = torch.zeros(nthreads // 256 * 4, dtype=torch.int64, device=dev)
        E.stream_read(opk, region.data_ptr() + off, region_bytes - off, iters, M, out.data_ptr(), clk.data_ptr(), blocks)
        torch.cuda.synchronize()
        got = out.cpu().numpy().view(np.uint64)
        gids = sorted({0, 1, 7, 8, 31, 32, 255, 256, nthreads // 2 + 13, nthreads - 1})
        addrs = {g: stream_addrs(nthreads, iters, g, off) for g in gids}
        flat = sorted({a for g in gids for row in addrs[g] for a in row})
        if host is not None:
            wmap = {a: tuple(int(v) for v in host[a:a + 16].view(np.uint32)) for a in flat}
        else:
            idx = torch.tensor(flat, dtype=torch.int64, device=dev)
            w = region.view(torch.int32)[(idx // 4)[:, None] + torch.arange(4, device=dev)[None, :]]
            wn = w.cpu().numpy().view(np.uint32)
            wmap = {a: tuple(int(v) for v in wn[i]) for i, a in enumerate(flat)}
        for g in gids:
            words = [[wmap[a] for a in row] for row in addrs[g]]
            assert int(got[g]) == replay_rand(128, opk, M, iters, 0, g, words), ("stream", opk, M, g)
            n_ok += 1
        print(f"stream opk={opk} M={M}: {len(gids)} threads equal the replay ({nthreads} threads, byte offsets "
              f"{min(flat)}..{max(flat)})", flush=True)
    # ---- bulk
    for nbytes in ([region_bytes, region_bytes - 16 * 37] if mode == "small" else [region_bytes]):
        n16 = nbytes // 16
        nth = (2 * 256) if mode == "small" else E.grid_threads(1, 0, 0)
        out = torch.zeros(2 * nth, dtype=torch.int64, device=dev)
        clk = torch.zeros(nth // 256 * 4, dtype=torch.int64, device=dev)
        E.bulk(region.data_ptr(), n16, out.data_ptr(), clk.data_ptr(), blocks)
        torch.cuda.synchronize()
        o = out.cpu().numpy().view(np.uint64)
        hv = (host if host is not None else region.cpu().numpy())[:n16 * 16].view(np.uint64)
        assert np.bitwise_xor.reduce(o[0::2]) == np.bitwise_xor.reduce(hv[0::2]), "bulk lo"
        assert np.bitwise_xor.reduce(o[1::2]) == np.bitwise_xor.reduce(hv[1::2]), "bulk hi"
        n_ok += 2
        print(f"bulk over {nbytes} bytes: XOR of all thread results equals the host XOR", flush=True)
    del region
    # ---- pointer chase: device and mapped host memory
    nodes, stride = (1000, 16) if mode == "small" else (100000, 1024)
    perm = list(range(1, nodes))
    random.Random(3).shuffle(perm)
    order = [0] + perm                                 # one cycle through all nodes
    nxt = np.zeros(nodes, dtype=np.int64)
    for i in range(nodes):
        nxt[order[i]] = order[(i + 1) % nodes] * stride
    steps = nodes + 5
    expect = order[steps % nodes] * stride
    darr = torch.zeros(nodes * stride, dtype=torch.int64, device=dev)
    darr[torch.arange(nodes, device=dev) * stride] = torch.from_numpy(nxt).to(dev)
    out = torch.zeros(3, dtype=torch.int64, device=dev)
    E.chase(0, darr.data_ptr(), 0, steps, out.data_ptr())
    torch.cuda.synchronize()
    assert int(out[0].item()) == expect, "chase device"
    hbytes = max(nodes * stride * 8, 4 * nvc.MiB)
    hptr, dptr = E.host_alloc(hbytes)
    print(f"mapped host buffer: host {hptr:#x}, device {dptr:#x}", flush=True)
    harr = np.ctypeslib.as_array((ctypes.c_int64 * (hbytes // 8)).from_address(hptr))
    harr[:] = 0
    harr[np.arange(nodes) * stride] = nxt
    E.chase(1, dptr, 0, steps, out.data_ptr())
    torch.cuda.synchronize()
    assert int(out[0].item()) == expect, "chase host"
    n_ok += 2
    print(f"chase: device and mapped host memory reach the expected node after {steps} steps", flush=True)
    # ---- mapped host memory under the random-read kernel (U = 128, 1 KiB)
    hu8 = np.ctypeslib.as_array((ctypes.c_uint8 * hbytes).from_address(hptr))
    hu8[:] = np.random.default_rng(5).integers(0, 256, hbytes, dtype=np.uint8)
    for U in (128, 1024):
        nunits = hbytes // U
        nthreads = 2 * 256 if mode == "small" else E.grid_threads(0, U, 0)
        out = torch.zeros(nthreads, dtype=torch.int64, device=dev)
        E.rand_read(U, 0, dptr, nunits, 2, 0, 99, 0, 0, out.data_ptr(), 0, blocks)
        torch.cuda.synchronize()
        got = out.cpu().numpy().view(np.uint64)
        for g in (0, 33, nthreads - 1):
            words = [[tuple(int(v) for v in hu8[a:a + 16].view(np.uint32)) for a in row]
                     for row in rand_addrs(U, nunits, 2, 99, g)]
            assert int(got[g]) == replay_rand(U, 0, 0, 2, 99, g, words), ("host rand", U, g)
            n_ok += 1
    print("random reads of mapped host memory equal the replay", flush=True)
    # ---- copies
    nb = 1 * nvc.MiB + 48
    src = np.random.default_rng(9).integers(0, 256, nb, dtype=np.uint8)
    hu8[:nb] = src
    dbuf = torch.empty(nb, dtype=torch.uint8, device=dev)
    t1 = E.copy_times(dbuf.data_ptr(), hptr, nb, 2, 1)
    t2 = E.copy_times(dbuf.data_ptr(), hptr, nb, 2, 0)
    assert np.array_equal(dbuf.cpu().numpy(), src), "copy H2D"
    hu8[:nb] = 0
    E.copy_times(hptr, dbuf.data_ptr(), nb, 1, 1)
    assert np.array_equal(hu8[:nb], src), "copy D2H"
    n_ok += 2
    print(f"copies H2D / D2H equal the source ({t1[0] / 1e3:.1f} us, {t2[0] / 1e3:.1f} us)", flush=True)
    del harr, hu8
    E.host_free(hptr)
    nvc.assert_alone()
    print(f"CHECK PASS ({mode}, {n_ok} comparisons)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
