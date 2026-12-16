"""CPU checks for the Sloth KV cards (S2-64, S2-64-D4K, S1-64-D4K), KV round 2, written from the cards' text.

No code from record/ is used or run. Plain Python integers; run with CUDA_VISIBLE_DEVICES="" python3 -I sloth_checks.py.

Sections
 1. Field facts: p = 2^64 - 189 prime, p = 3 mod 4, the root exponent and its addition-chain length.
 2. S2 word encoding (card S2-64): lossless round trip, including inputs >= p and 0.
 3. Hint on one Sloth layer (d = 2): keep 34 of 64 bits, rebuild by rational reconstruction (S1-64-D4K's priced attack).
 4. Two layers without the mix (d = 4): keep 50 bits (22% saved).
 5. Two layers with the mix pi (S2): the degree-4 hint fails (negative control).
 6. S2 partial route: compute the inner root, hint the outer layer (34 bits): 47% saved for 1 root per word.
 7. D (the cards' 4 KiB butterfly): invertible, and every 128-B probe depends on all 512 Sloth words of its block.
 8. Work per probe for each card and probe size (128 B, 1 KiB).
 9. Pair-sum rebuild (Amodo Design, 8 Dec 2026; see REPORT.md, addendum): a cheater that knows the plaintext keeps
    c1 + c2 per pair of roots and rebuilds both with about 2 modular products per word.
"""
import math
import random

P = (1 << 64) - 189
M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
E = (P + 1) // 4
rng = random.Random(20261214)


def is_probable_prime(n, rounds=40):
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def chain_cost_window(e, k):
    """Squarings and multiplies of a left-to-right fixed k-bit window exponentiation (table of odd powers)."""
    bits = bin(e)[2:]
    sq = len(bits) - 1
    # sliding window: count windows
    i, mults = 0, 0
    while i < len(bits):
        if bits[i] == '0':
            i += 1
            continue
        j = min(i + k, len(bits))
        while bits[j - 1] == '0':
            j -= 1
        mults += 1
        i = j
    table = (1 << (k - 1)) if k > 1 else 0      # x^2 and odd powers x^3 .. x^(2^k - 1)
    return sq, mults - 1 + table


def root_chain(x):
    """x^((p+1)/4) by a structured chain: (p+1)/4 = (2^56 - 1) * 2^6 + 17. Returns (value, squarings, multiplies)."""
    cnt = {"s": 0, "m": 0}

    def sq(a, n=1):
        for _ in range(n):
            a = a * a % P
            cnt["s"] += 1
        return a

    def mul(a, b):
        cnt["m"] += 1
        return a * b % P

    x2 = sq(x)
    a2 = mul(x2, x)                    # x^3 = x^(2^2 - 1)
    a4 = mul(sq(a2, 2), a2)            # 2^4 - 1
    a8 = mul(sq(a4, 4), a4)
    a16 = mul(sq(a8, 8), a8)
    a32 = mul(sq(a16, 16), a16)
    a48 = mul(sq(a32, 16), a16)
    a56 = mul(sq(a48, 8), a8)
    x17 = mul(a4, x2)                  # x^15 * x^2
    r = mul(sq(a56, 6), x17)
    return r, cnt["s"], cnt["m"]


def sigma(r):
    if r >= P:
        return r
    s = r * r % P
    return s if r % 2 == 0 else (P - s) % P


def sigma_inv(x):
    if x >= P:
        return x
    r = pow(x, E, P)
    if r * r % P == x:
        return r if r % 2 == 0 else P - r
    r = pow((P - x) % P, E, P)
    return r if r % 2 == 1 else P - r


def rotl32(v, n):
    return ((v << n) | (v >> (32 - n))) & M32


def rotr32(v, n):
    return ((v >> n) | (v << (32 - n))) & M32


C_PI = (0x9E3779B9, 0x7F4A7C15)


def pi(w):
    x, y = w >> 32, w & M32
    for c in C_PI:
        x = ((rotr32(x, 8) + y) & M32) ^ c
        y = rotl32(y, 3) ^ x
    return (x << 32) | y


def pi_inv(v):
    x, y = v >> 32, v & M32
    for c in reversed(C_PI):
        y = rotr32(y ^ x, 3)
        x = rotl32(((x ^ c) - y) & M32, 8)
    return (x << 32) | y


def s2_encode(x, k):
    z = x ^ k
    return sigma_inv(pi(sigma_inv(z)))


def s2_decode(y, k):
    return sigma(pi_inv(sigma(y))) ^ k


def rat_recon(y, bound):
    """(a, b) with a = y*b mod p, |a| < bound, |b| <= p/bound (extended Euclid on (p, y))."""
    r0, r1 = P, y % P
    t0, t1 = 0, 1
    while r1 >= bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    return r1, t1


def hint_d2(y):
    """Cheater's kept hint for a one-layer stored word y in [0, p): b (signed), parity of y, sign of a."""
    a, b = rat_recon(y, 1 << 32)
    if b < 0:
        a, b = -a, -b
    return b, y & 1, a < 0


def hint_d2_bits(h):
    b, _, _ = h
    return b.bit_length() + 2      # b is positive after normalisation; + parity + sign(a)


def recover_d2(z, h):
    b, par, neg = h
    y2 = z if par == 0 else (P - z) % P          # y^2 mod p from sigma's parity rule
    c = y2 * b % P * b % P
    a = math.isqrt(c)
    if a * a != c:
        return None
    if neg:
        a = -a
    return a * pow(b, -1, P) % P


def hint_d4(y):
    a, b = rat_recon(y, 1 << 16)
    if b < 0:
        a, b = -a, -b
    v = sigma(y)
    return b, v & 1, a < 0


def recover_d4(z, h):
    """Two squaring layers with nothing between them: z = sigma(sigma(y)) = +-y^4."""
    b, parv, neg = h
    y4 = z if parv == 0 else (P - z) % P
    c = y4 * pow(b, 4, P) % P
    a = math.isqrt(math.isqrt(c))
    for cand in (a - 1, a, a + 1):
        if cand >= 0 and cand ** 4 == c:
            a = cand
            break
    else:
        return None
    if neg:
        a = -a
    return a * pow(b, -1, P) % P


def _h32(x):
    x &= M32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & M32
    x ^= x >> 16
    return x


LD = 8                                     # 256 units of 16 B = 4 KiB
KA = [[_h32(0x1000 + 4 * l + w) | 1 for w in range(4)] for l in range(LD)]
KAI = [[pow(k, -1, 1 << 32) for k in row] for row in KA]
CX = [[_h32(0x3000 + 4 * l + w) for w in range(4)] for l in range(LD)]
RHO = [[1 + _h32(0x4000 + 4 * l + w) % 31 for w in range(4)] for l in range(LD)]
RWORD = [((l >> 1) + 2 * (l & 1)) & 3 for l in range(LD)]


def _f(a, l, w):
    return rotl32(a, RHO[l][w]) if RWORD[l] == w else a


def d_forward(units):
    """The cards' D: 8 butterfly stages of SASH's ALT1 pair mix over 256 units of 4 x u32, no leaves, no feed-forward
    (written from SASH's bfly_ref.py stage code, L = 8)."""
    x = [list(u) for u in units]
    for l in range(LD):
        for i in range(256):
            if (i >> l) & 1:
                continue
            j = i | (1 << l)
            a, b = x[i], x[j]
            if l & 1:
                b = [b[w] ^ _f(a[w], l, w) ^ CX[l][w] for w in range(4)]
                a = [(a[w] * KA[l][w] + b[(w + 1) & 3]) & M32 for w in range(4)]
            else:
                a = [(a[w] * KA[l][w] + b[(w + 1) & 3]) & M32 for w in range(4)]
                b = [b[w] ^ _f(a[w], l, w) ^ CX[l][w] for w in range(4)]
            x[i], x[j] = a, b
    return x


def d_inverse(units):
    x = [list(u) for u in units]
    for l in reversed(range(LD)):
        for i in range(256):
            if (i >> l) & 1:
                continue
            j = i | (1 << l)
            a, b = x[i], x[j]
            if l & 1:
                a = [((a[w] - b[(w + 1) & 3]) * KAI[l][w]) & M32 for w in range(4)]
                b = [b[w] ^ _f(a[w], l, w) ^ CX[l][w] for w in range(4)]
            else:
                b = [b[w] ^ _f(a[w], l, w) ^ CX[l][w] for w in range(4)]
                a = [((a[w] - b[(w + 1) & 3]) * KAI[l][w]) & M32 for w in range(4)]
            x[i], x[j] = a, b
    return x


def d_word_dependency(trials_words=512):
    """For each 64-bit Sloth word of the block's input (2 per unit), change it and record which 128-B probes
    (8 consecutive units) of the output change. Returns (words checked, words whose change reached every probe,
    minimum number of probes reached by any word)."""
    base = [[rng.getrandbits(32) for _ in range(4)] for _ in range(256)]
    out0 = d_forward(base)
    full, mn = 0, 32
    words = list(range(512))[:trials_words]
    for wd in words:
        u, half = wd // 2, wd % 2
        mod = [list(v) for v in base]
        mod[u][2 * half] ^= rng.getrandbits(32) | 1
        out = d_forward(mod)
        probes = sum(any(out[8 * q + k] != out0[8 * q + k] for k in range(8)) for q in range(32))
        full += probes == 32
        mn = min(mn, probes)
    return len(words), full, mn


def main():
    print("== 1. Field facts")
    print("p = 2^64 - 189 prime:", is_probable_prime(P), "; p mod 4 =", P % 4)
    print("(p+1)/4 = 2^62 - %d" % ((1 << 62) - E), "; bits", E.bit_length(), "; popcount", bin(E).count("1"))
    for k in (1, 2, 3, 4, 5):
        sq, mu = chain_cost_window(E, k)
        print("  window k = %d: %d squarings + %d multiplies = %d modular products" % (k, sq, mu, sq + mu))
    ok, s_, m_ = 0, 0, 0
    for _ in range(200):
        x = rng.randrange(P)
        r, s_, m_ = root_chain(x)
        ok += (r == pow(x, E, P))
    print("  structured chain (2^56 - 1) * 2^6 + 17: %d squarings + %d multiplies = %d products; matches pow %d/200"
          % (s_, m_, s_ + m_, ok))
    print("  card: 66 squarings + 10 multiplies = 76. Any chain needs >= 61 squarings (bit length - 1).")

    print("\n== 2. S2 word encoding round trip")
    edge = [0, 1, 2, P - 1, P - 2, P, P + 1, M64, 1 << 63, (1 << 63) - 1]
    ok = 0
    n = 0
    for x in edge + [rng.getrandbits(64) for _ in range(3000)]:
        for k in (0, rng.getrandbits(64)):
            y = s2_encode(x, k)
            n += 1
            ok += (s2_decode(y, k) == x)
    print("round trips %d / %d" % (ok, n))
    assert ok == n
    pi_ok = sum(pi_inv(pi(w)) == w for w in [rng.getrandbits(64) for _ in range(2000)])
    print("pi inverse %d / 2000" % pi_ok)
    zero_row = [s2_encode(0, (rng.getrandbits(64) + j * (rng.getrandbits(64) | 1)) & M64) for j in range(16)]
    print("all-zero plaintext, 16 words of one row: %d distinct, mean popcount %.1f"
          % (len(set(zero_row)), sum(bin(v).count('1') for v in zero_row) / 16))

    print("\n== 3. One Sloth layer (d = 2): rational-reconstruction hint")
    trials, rec, bits = 400, 0, []
    for _ in range(trials):
        y = rng.randrange(P)
        z = sigma(y)
        h = hint_d2(y)
        bits.append(hint_d2_bits(h))
        rec += (recover_d2(z, h) == y)
    print("recovered %d / %d; hint bits: max %d, mean %.1f -> saved %.1f%% of each 64-bit word"
          % (rec, trials, max(bits), sum(bits) / trials, 100 * (64 - max(bits)) / 64))
    print("  rebuild per word: 2 mulmods (b^2), 1 mulmod (* y^2), an integer square root, one inversion "
          "(batched: about 3 mulmods), 1 mulmod: about 6-7 mulmods + isqrt, against 70-76 for a root")

    print("\n== 4. Two layers, no mix (d = 4)")
    rec, bits = 0, []
    for _ in range(trials):
        y = rng.randrange(P)
        z = sigma(sigma(y))
        h = hint_d4(y)
        bits.append(h[0].bit_length() + 2)
        rec += (recover_d4(z, h) == y)
    print("recovered %d / %d; hint bits max %d -> saved %.1f%%" % (rec, trials, max(bits), 100 * (64 - max(bits)) / 64))

    print("\n== 5. Two layers with pi between them (S2): the d = 4 hint on the stored word")
    rec = 0
    for _ in range(200):
        x, k = rng.getrandbits(64), rng.getrandbits(64)
        y = s2_encode(x, k)
        if y >= P:
            continue
        z = x ^ k            # what the cheater can compute from its compact plaintext
        h = hint_d4(y)
        rec += (recover_d4(z, h) == y)
    print("recovered %d / 200 (expected 0: pi breaks the polynomial relation)" % rec)

    print("\n== 6. S2 partial route: inner root computed, outer layer hinted (34 bits)")
    rec, bits = 0, []
    for _ in range(trials):
        x, k = rng.getrandbits(64), rng.getrandbits(64)
        y = s2_encode(x, k)
        if y >= P:
            continue
        h = hint_d2(y)
        bits.append(hint_d2_bits(h))
        v = pi(sigma_inv(x ^ k))          # one root
        rec += (recover_d2(v, h) == y)
    print("recovered %d / %d; kept %d bits -> saves %.1f%% for 1 root per word"
          % (rec, trials, max(bits), 100 * (64 - max(bits)) / 64))
    print("  work per byte saved: full drop 2 roots / 8 B = %.3f roots/B; this route 1 root / %.2f B = %.3f roots/B"
          % (2 / 8, (64 - max(bits)) / 8, 1 / ((64 - max(bits)) / 8)))

    print("\n== 7. D (8 ALT1 butterfly stages over a 4 KiB block): invertible, and word-level dependency of each probe")
    blk = [[rng.getrandbits(32) for _ in range(4)] for _ in range(256)]
    print("D^-1(D(x)) == x:", d_inverse(d_forward(blk)) == blk)
    zero = [[0, 0, 0, 0] for _ in range(256)]
    print("D^-1(D(0)) == 0:", d_inverse(d_forward(zero)) == zero)
    n, full, mn = d_word_dependency()
    print("changing one 64-bit input word (low 32-bit half): %d / %d words reach all 32 probes of 128 B; "
          "fewest probes reached by any word: %d" % (full, n, mn))
    print("  (so a probe of 128 B needs every one of the block's 512 Sloth words: 512 roots or hint rebuilds)")

    print("\n== 8. Work per probe (roots or hint rebuilds), by card and probe size")
    print("  S2-64     : 128 B probe = 16 words x 2 roots = 32 roots; 1 KiB = 256 roots (per byte the same)")
    print("  S2-64-D4K : 128 B probe = whole 4 KiB block = 512 words x 2 = 1,024 roots; 1 KiB read in vLLM's")
    print("              token-major layout spans 4 heads of one token = 4 blocks = 4,096 roots")
    print("  S1-64-D4K : 128 B probe = 512 roots (full drop) or 512 hint rebuilds (45% saved); 1 KiB: x4 blocks")


# 9. Pair-sum rebuild. Credit: "Sloth-encoded data compresses 2x when the plaintext is known", Amodo Design Team,
#    Amodo Design Notes, 8 Dec 2026 (https://amododesign.com/notes/memory-accounting-encoding-attack/), an update to
#    their note "Memory Accounting" (24 Nov 2026); the attack was found by a reader of that note. Written here for
#    p = 2^64 - 189 and sigma's sign rule: sigma(c) = q means c^2 = q (c even) or -q (c odd), so a cheater that knows
#    q (the plaintext and the key) and s = c1 + c2 gets c1 - c2 = (c1^2 - c2^2) / s without any square root.
INV2 = (P + 1) // 2
PRODUCTS = [0]


def mulp(a, b):
    PRODUCTS[0] += 1
    return a * b % P


def inv_cost():
    return min(sum(chain_cost_window(P - 2, k)) for k in (1, 2, 3, 4, 5))


def batch_inverse(vals):
    """Montgomery's trick: n inverses for 3(n - 1) products and one inversion."""
    pre = [vals[0]]
    for v in vals[1:]:
        pre.append(mulp(pre[-1], v))
    inv = pow(pre[-1], P - 2, P)
    PRODUCTS[0] += inv_cost()
    out = [0] * len(vals)
    for i in range(len(vals) - 1, 0, -1):
        out[i] = mulp(inv, pre[i - 1])
        inv = mulp(inv, vals[i])
    out[0] = inv
    return out


def pair_rebuild(q1, q2, s, g1, g2, s_inv=None):
    a1 = q1 if g1 == 0 else (P - q1) % P
    a2 = q2 if g2 == 0 else (P - q2) % P
    d = mulp((a1 - a2) % P, s_inv if s_inv is not None else pow(s, P - 2, P))   # c1 - c2
    c1 = (s + d) * INV2 % P                                                      # halving: a shift, not a product
    return c1, (s - c1) % P


def pair_section():
    print("\n== 9. Pair-sum rebuild (Amodo Design, 8 Dec 2026): keep c1 + c2 per pair of roots")
    trials, ok, unique = 20000, 0, 0
    for _ in range(trials):
        q1, q2 = rng.getrandbits(64), rng.getrandbits(64)     # q = x XOR k: known to a cheater holding x and k
        if q1 >= P or q2 >= P:
            continue
        c1, c2 = sigma_inv(q1), sigma_inv(q2)
        s = (c1 + c2) % P
        if s == 0:
            continue
        ok += pair_rebuild(q1, q2, s, c1 & 1, c2 & 1) == (c1, c2)
        sols = set()
        for g1 in (0, 1):
            for g2 in (0, 1):
                r1, r2 = pair_rebuild(q1, q2, s, g1, g2)
                if r1 & 1 == g1 and r2 & 1 == g2 and sigma(r1) == q1 and sigma(r2) == q2:
                    sols.add((r1, r2))
        unique += sols == {(c1, c2)}
    print("one Sloth layer: rebuilt %d / %d with both parity bits kept; without them, exactly one parity guess "
          "checks out in %d / %d" % (ok, trials, unique, trials))
    print("  kept per pair: 64 bits + 2 parity bits of 128 -> saves %.1f%%; parity guessed (up to 4 tries, "
          "checked by squaring) -> saves %.1f%%" % (100 * 62 / 128, 100 * 64 / 128))
    # a whole 4 KiB block (S1-64-D4K's unit): 512 words, 256 pairs, one batched inversion
    qs = [rng.randrange(P) for _ in range(512)]
    cs = [sigma_inv(q) for q in qs]
    sums = [(cs[2 * i] + cs[2 * i + 1]) % P for i in range(256)]
    PRODUCTS[0] = 0
    invs = batch_inverse(sums)
    rebuilt = []
    for i in range(256):
        rebuilt += pair_rebuild(qs[2 * i], qs[2 * i + 1], sums[i], cs[2 * i] & 1, cs[2 * i + 1] & 1, invs[i])
    print("4 KiB block, 512 words: rebuilt %s with %d modular products (one inversion = %d) -> %.3f per word; "
          "one root = 70" % (rebuilt == cs, PRODUCTS[0], inv_cost(), PRODUCTS[0] / 512))
    per_word = PRODUCTS[0] / 512
    # S2-64: the outer layer's square is pi(inner root), not the plaintext
    trials, ok, neg = 2000, 0, 0
    for _ in range(trials):
        x1, x2, k1, k2 = (rng.getrandbits(64) for _ in range(4))
        v1, v2 = pi(sigma_inv(x1 ^ k1)), pi(sigma_inv(x2 ^ k2))     # one root each
        if v1 >= P or v2 >= P or (x1 ^ k1) >= P or (x2 ^ k2) >= P:
            continue
        y1, y2 = sigma_inv(v1), sigma_inv(v2)
        s = (y1 + y2) % P
        ok += pair_rebuild(v1, v2, s, y1 & 1, y2 & 1) == (y1, y2)
        neg += pair_rebuild(x1 ^ k1, x2 ^ k2, s, y1 & 1, y2 & 1) == (y1, y2)
    print("S2-64: with the inner roots computed (1 root per word), rebuilt %d / %d; with q = x XOR k instead, %d / %d"
          % (ok, trials, neg, trials))
    per_b = (1 + per_word / 70) / (8 * 62 / 128)
    print("  work per byte saved: full drop 2 roots / 8 B = %.3f roots/B; inner root + pair-sum (parity kept) "
          "%.3f roots/B: no gain" % (2 / 8, per_b))


if __name__ == "__main__":
    main()
    pair_section()
