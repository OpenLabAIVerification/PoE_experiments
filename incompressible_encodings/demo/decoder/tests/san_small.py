"""Small-size run of every kernel (for compute-sanitizer memcheck / racecheck / synccheck / initcheck), with results
checked against the CPU reference. Usage: python tests/san_small.py"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

torch = common.start(__file__)
import reference as ref  # noqa: E402
import s2w  # noqa: E402

rng = random.Random(7)
dev = "cuda"
SK = ref.SESSION_KEY
fails = []


def check(name, ok):
    print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
    if not ok:
        fails.append(name)


def rand_bf16(n, k):
    b = bytes(rng.getrandbits(8) for _ in range(n * k * 2))
    return b, torch.frombuffer(bytearray(b), dtype=torch.int16).view(n, k).to(dev)


def tbytes(t):
    return t.cpu().contiguous().view(torch.uint8).numpy().tobytes()


# shapes: K (BF16 per row) gives W = K/4 words; odd W (v1 path), W < one step, W not a multiple of the step,
# and one with several segments
for (N, K) in [(3, 4), (5, 12), (4, 256), (7, 516), (9, 1028), (3, 4096 + 4), (40, 512)]:
    plain, w = rand_bf16(N, K)
    mid = rng.getrandbits(20)
    enc = w.clone()
    s2w.encode_(enc, mid, SK)
    torch.cuda.synchronize()
    eb = tbytes(enc)
    check(f"encode N={N} K={K}", eb == ref.encode_rows(plain, K, mid, 0, SK))
    for (r0, nr) in [(0, N), (N - 1, 1), (1, max(1, N - 2)), (N // 2, N - N // 2)]:
        out = torch.zeros(nr * K + 8, dtype=torch.int16, device=dev)
        s2w.decode_rows(enc, out, r0, nr, mid, SK)
        torch.cuda.synchronize()
        got = tbytes(out)[: nr * K * 2]
        check(f"decode N={N} K={K} rows [{r0},{r0 + nr})", got == plain[r0 * 2 * K:(r0 + nr) * 2 * K]
              and tbytes(out)[nr * K * 2:] == bytes(16))
        out.zero_()
        s2w.copy_rows(enc, out, r0, nr, mid, SK)
        torch.cuda.synchronize()
        check(f"copy   N={N} K={K} rows [{r0},{r0 + nr})", tbytes(out)[: nr * K * 2] == eb[r0 * 2 * K:(r0 + nr) * 2 * K])
    # forced 8-byte path (out at an 8-byte, not 16-byte, aligned address) and an int64 view of the same bytes
    big = torch.zeros(N * K // 4 + 1, dtype=torch.int64, device=dev)
    out = big[1:]
    s2w.decode_rows(enc.view(torch.int64), out, 0, N, mid, SK)
    torch.cuda.synchronize()
    check(f"decode v1/int64 view N={N} K={K}", tbytes(out) == plain)
    # forced segmentation (several tasks per row)
    for nseg in (2, 3):
        out = torch.zeros(N * K, dtype=torch.int16, device=dev)
        src = enc.data_ptr()
        s2w._launch("decode", src, out.data_ptr(), 0, N, K // 4, s2w._base0(mid, SK), 0, nseg=nseg)
        torch.cuda.synchronize()
        check(f"decode nseg={nseg} N={N} K={K}", tbytes(out) == plain)
    # read and clk kernels (v2 only for clk)
    if (K // 4) % 2 == 0:
        rec = torch.tensor([-1, 0, 0, 0], dtype=torch.int64, device=dev)
        out = torch.zeros(N * K, dtype=torch.int16, device=dev)
        s2w._launch("decode", enc.data_ptr(), out.data_ptr(), 0, N, K // 4, s2w._base0(mid, SK), 0,
                    rec=rec.data_ptr(), clk=True)
        s2w._launch("read", enc.data_ptr(), out.data_ptr(), 0, N, K // 4, 0, 0)
        s2w._launch("read", enc.data_ptr(), out.data_ptr(), 0, N, K // 4, 0, 0, rec=rec.data_ptr(), clk=True)
        s2w._launch("copy", enc.data_ptr(), out.data_ptr(), 0, N, K // 4, 0, 0, rec=rec.data_ptr(), clk=True)
        e2 = w.clone()
        s2w._launch("encode", e2.data_ptr(), e2.data_ptr(), 0, N, K // 4, s2w._base0(mid, SK), 0,
                    rec=rec.data_ptr(), clk=True)
        torch.cuda.synchronize()
        check(f"clk kernels N={N} K={K}", tbytes(e2) == eb)

# word kernel: edge words through the production decode path and the exact paths
edges = ref.edge_words()
keys = [0, ref.M64, rng.getrandbits(64)]
ys, ks = [], []
for y in edges:
    for k in keys:
        ys.append(y)
        ks.append(k)
n = len(ys)
tin = torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in ys], dtype=torch.int64, device=dev)
tk = torch.tensor([v - (1 << 64) if v >= 1 << 63 else v for v in ks], dtype=torch.int64, device=dev)
for mode, f in [(0, ref.decode_word), (1, ref.decode_word), (2, ref.encode_word)]:
    out = torch.empty(n, dtype=torch.int64, device=dev)
    rc = torch.zeros(1, dtype=torch.int32, device=dev)
    s2w._words(tin, tk, out, mode, rc)
    torch.cuda.synchronize()
    got = [v & ref.M64 for v in out.cpu().tolist()]
    check(f"words mode {mode} ({n} edge words, rare fallbacks {int(rc.item())})",
          got == [f(y, k) for y, k in zip(ys, ks)])

print("FAILURES:", fails if fails else "none", flush=True)
sys.exit(1 if fails else 0)
