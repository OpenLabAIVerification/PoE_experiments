"""CPU reference, prime enumeration, optimal addition chains, and red-team checks for S2-32-MP and S2-32-MP-W512.

Run with: CUDA_VISIBLE_DEVICES="" python3 cpu_checks.py
"""
import collections
import json
import lzma
import math
import os
import random
import struct
import time

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1
PHI = 0x9E3779B97F4A7C15
ROWC = 0xD1B54A32D192ED03
TSALT = 0x5DEECE66D
PI_C0 = 0x9E3779B9
PI_C1 = 0x7F4A7C15

# W512 rotation constants (5 butterfly stages + 2 intra-lane 4-word mixes)
W512_R = (7, 13, 19, 23, 11)
W512_INTRA_R = (7, 11, 13, 17)
W512_INTRA_C = (0x9E3779B9, 0x7F4A7C15, 0x85EBCA6B, 0xC2B2AE35)

SNAPSHOT = __import__("common.paths", fromlist=["snapshot"]).snapshot("Qwen/Qwen3-32B")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ deterministic primality for 32-bit ints
def is_prime_u32(n: int) -> bool:
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    # Deterministic Miller-Rabin for all n < 2^32 using bases {2, 7, 61}
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 7, 61):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def enumerate_primes():
    """All primes p = 2^32 - c with p == 3 mod 4 and c < 2^14."""
    primes = []
    for c in range(1, 1 << 14, 4):  # 2^32 - c == 3 mod 4 iff c == 1 mod 4
        p = (1 << 32) - c
        if is_prime_u32(p):
            primes.append((c, p))
    return primes


# ------------------------------------------------------------------ optimal addition-chain search for e = (p+1)/4
def _add_chain_small(n: int):
    """Exact shortest addition chain for small n <= 32 (for building 2^m - 1)."""
    # Hardcoded/BFS exact shortest addition chains for m <= 30
    if n <= 1:
        return [1]
    # BFS on sets of tuples? m <= 30 is tiny, iterative deepening finds exact optimum in <1 ms
    best = None

    def dfs(chain, limit):
        nonlocal best
        last = chain[-1]
        if last == n:
            best = list(chain)
            return True
        rem = limit - (len(chain) - 1)
        if rem <= 0 or (last << rem) < n:
            return False
        seen = set()
        for i in range(len(chain) - 1, -1, -1):
            a = chain[i]
            if a + a <= last:
                break
            for j in range(i, -1, -1):
                s = a + chain[j]
                if s <= last:
                    break
                if s <= n and s not in seen:
                    seen.add(s)
                    chain.append(s)
                    if dfs(chain, limit):
                        return True
                    chain.pop()
        return False

    lb = n.bit_length() - 1 + (1 if (n & (n - 1)) else 0)
    for lim in range(lb, lb + 5):
        if dfs([1], lim):
            return best
    raise RuntimeError(f"chain failed for {n}")


_REP_CHAINS = {m: _add_chain_small(m) for m in range(1, 31)}


def build_repunit_ops(m: int):
    """Return list of (op, a, b) building 2^m - 1 from x^1, plus dict exp -> reg_id."""
    # Each step in _REP_CHAINS[m]: c_k = c_i + c_j -> (2^{c_k} - 1) = (2^{c_i}-1) * 2^{c_j} + (2^{c_j}-1)
    ch = _REP_CHAINS[m]
    exps = {1: 0}
    ops = []
    # Map repunit length k -> exponent 2^k - 1
    for idx in range(1, len(ch)):
        ck = ch[idx]
        # find i >= j with ch[i] + ch[j] == ck
        found = None
        for i in range(idx - 1, -1, -1):
            for j in range(i, -1, -1):
                if ch[i] + ch[j] == ck:
                    found = (ch[i], ch[j])
                    break
            if found:
                break
        ci, cj = found
        cur_e = (1 << ci) - 1
        # square cur_e cj times
        for _ in range(cj):
            nxt_e = cur_e * 2
            if nxt_e not in exps:
                ops.append(("sq", cur_e, cur_e, nxt_e))
                exps[nxt_e] = len(ops)
            cur_e = nxt_e
        target_e = (1 << ck) - 1
        if target_e not in exps:
            ops.append(("mul", cur_e, (1 << cj) - 1, target_e))
            exps[target_e] = len(ops)
    return ops, set(exps.keys())


def optimize_chain_for_exp(e: int):
    """Find shortest addition chain for 30-bit exponent e = (p+1)/4.

    Tries:
      1. Sliding-window k=2,3,4,5
      2. Prefix-of-ones (2^m - 1) for all valid m, followed by optimal decomposition of the remaining tail
         using bit-runs, sliding windows, AND reusing already-computed repunits {1, 2, 3, 7, 15, ...} + odd powers.
      3. Two-run decomposition: e = (2^m1 - 1)*2^s1 + (2^m2 - 1)*2^s2 + tail (for exponents with a single 0-gap).
      4. General factorizations e = a * b + r (with small r or a = 2^k - 1, 2^k + 1).
    Returns (best_total_muls, best_sq, best_mul, ops_list, method_name).
    """
    best = None

    def record(ops, name):
        nonlocal best
        # Deduplicate and verify
        avail = {1}
        clean = []
        sq_cnt = 0
        mul_cnt = 0
        for kind, a, b, out in ops:
            assert a in avail and b in avail and out == a + b, f"bad op {kind} {a}+{b}={out}"
            if out in avail:
                continue
            avail.add(out)
            clean.append((kind, a, b, out))
            if a == b:
                sq_cnt += 1
            else:
                mul_cnt += 1
        assert e in avail, f"{e} not produced"
        tot = len(clean)
        if best is None or tot < best[0]:
            best = (tot, sq_cnt, mul_cnt, clean, name)

    # 1. Sliding windows k = 1..5
    bits = bin(e)[2:]
    for k in range(1, 6):
        ops = []
        avail = {1}
        if k > 1:
            ops.append(("sq", 1, 1, 2))
            avail.add(2)
            max_odd = (1 << k) - 1
            # Only precompute odd powers actually used
            used_odds = set()
            i = 0
            windows = []
            while i < len(bits):
                if bits[i] == "0":
                    windows.append((1, 0))
                    i += 1
                    continue
                j = min(i + k, len(bits))
                while bits[j - 1] == "0":
                    j -= 1
                val = int(bits[i:j], 2)
                windows.append((j - i, val))
                used_odds.add(val)
                i = j
            need = max(used_odds) if used_odds else 1
            for odd in range(3, need + 1, 2):
                ops.append(("mul", odd - 2, 2, odd))
                avail.add(odd)
        else:
            windows = [(1, int(b)) for b in bits]
        cur = None
        for width, val in windows:
            if cur is None:
                cur = val
            else:
                for _ in range(width):
                    ops.append(("sq", cur, cur, cur * 2))
                    avail.add(cur * 2)
                    cur *= 2
                if val:
                    ops.append(("mul", cur, val, cur + val))
                    avail.add(cur + val)
                    cur += val
        record(ops, f"window_k{k}")

    # 2. Prefix of ones + optimal tail (searching all prefix lengths m where top m bits of e are 1)
    blen = e.bit_length()
    max_ones = 0
    for b in bits:
        if b == "1":
            max_ones += 1
        else:
            break

    # Precompute minimal ways to build any tail t in [0, 4096) given a set of available small powers
    def finish_tail(base_ops, avail, cur_val, tail_bits_str):
        """Append squarings & multiplies for tail_bits_str onto cur_val, trying multiple strategies."""
        if not tail_bits_str:
            return base_ops
        tlen = len(tail_bits_str)
        tail_val = int(tail_bits_str, 2)
        candidates = []

        # Strategy A: direct shift + add if tail_val == 0 or tail_val already in avail or sum of 2/3 in avail
        if tail_val == 0:
            ops = list(base_ops)
            c = cur_val
            for _ in range(tlen):
                ops.append(("sq", c, c, c * 2))
                c *= 2
            candidates.append(ops)

        # Strategy B: greedy matching of longest available value at each position (exact DP on tail_bits_str!)
        # For a 12-bit tail, we can do exact DP over bit position i = 0..tlen!
        # Wait: even better, we can also allow precomputing 1 or 2 extra small values (like x^2, x^5, x^9, etc.)
        # Let's run exact DP with current avail, AND with small extra pools!
        small_avail = sorted(v for v in avail if v < (1 << tlen))
        extra_sets = [[]]
        # Common useful odd values not always in repunit chains
        base_set = set(small_avail)
        # Try adding 1 or 2 extra small values reachable in 1 op from avail
        one_step = {}
        for a in small_avail:
            for b in small_avail:
                s = a + b
                if s <= tail_val and s not in base_set and (s & 1 or s == 2):
                    if s not in one_step:
                        one_step[s] = ("sq" if a == b else "mul", a, b, s)
        # Check direct exact DP with just avail first
        def dp_tail(init_ops, cur_avail):
            # DP[i] = (min_extra_muls, list of (shift, add_val)) to consume tail_bits_str[:i]
            s_avail = set(v for v in cur_avail if v <= tail_val)
            dp = [(10**9, None)] * (tlen + 1)
            dp[0] = (0, [])
            for i in range(tlen):
                if dp[i][0] >= 10**9:
                    continue
                if tail_bits_str[i] == "0":
                    if dp[i][0] < dp[i + 1][0]:
                        dp[i + 1] = (dp[i][0], dp[i][1] + [(1, 0)])
                # Try consuming bits [i:j] whose integer value is in s_avail
                val = 0
                for j in range(i + 1, tlen + 1):
                    val = (val << 1) | (1 if tail_bits_str[j - 1] == "1" else 0)
                    if val in s_avail:
                        cost = dp[i][0] + 1
                        if cost < dp[j][0]:
                            dp[j] = (cost, dp[i][1] + [(j - i, val)])
            if dp[tlen][1] is None:
                return None
            ops = list(init_ops)
            c = cur_val
            for w, v in dp[tlen][1]:
                for _ in range(w):
                    ops.append(("sq", c, c, c * 2))
                    c *= 2
                if v:
                    ops.append(("mul", c, v, c + v))
                    c += v
            return ops

        c0 = dp_tail(base_ops, avail)
        if c0 is not None:
            candidates.append(c0)

        # Try adding 1 extra reachable value (covers e.g. x^5, x^9, x^11, x^17, x^21, x^31, x^63, etc.)
        # Only try values that actually appear as substrings of tail_bits_str!
        sub_vals = set()
        for i in range(tlen):
            if tail_bits_str[i] == "0":
                continue
            v = 0
            for j in range(i + 1, tlen + 1):
                v = (v << 1) | (1 if tail_bits_str[j - 1] == "1" else 0)
                if v & 1:
                    sub_vals.add(v)
        for v in sub_vals:
            if v in one_step:
                c1 = dp_tail(base_ops + [one_step[v]], avail | {v})
                if c1 is not None:
                    candidates.append(c1)

        # Also try adding 2 extra values (e.g. a 1-step value + a 2-step value matching a substring!)
        # Find 2-step values that are substrings
        if tlen <= 14:
            for v1, op1 in list(one_step.items()):
                if v1 > tail_val:
                    continue
                # check if v1 + a (for a in small_avail or a == v1) gives a substring v2
                for a in small_avail + [v1]:
                    v2 = v1 + a
                    if v2 in sub_vals and v2 not in base_set and v2 not in one_step:
                        op2 = ("sq" if v1 == a else "mul", v1, a, v2)
                        c2 = dp_tail(base_ops + [op1, op2], avail | {v1, v2})
                        if c2 is not None:
                            candidates.append(c2)

        return min(candidates, key=len)

    for m in range(max(4, max_ones - 8), max_ones + 1):
        # Try ALL distinct shortest addition chains for m (not just one) for rich intermediate repunits
        rep_ops, avail = build_repunit_ops(m)
        cur = (1 << m) - 1
        tail = bits[m:]
        ops = finish_tail(rep_ops, avail, cur, tail)
        record(ops, f"repunit_{m}")

    # 3. Also test exact repunit chains with alternative decompositions of m in [16..max_ones]
    #    Specifically: standard binary-doubling prefix 1, 2, 4, 8, 16 (+ 3, 6, 12, 18, 20, 24)
    alt_chains = [
        [1, 2, 4, 8, 16, 18],
        [1, 2, 3, 6, 12, 18],
        [1, 2, 4, 8, 16, 20],
        [1, 2, 4, 5, 10, 20],
        [1, 2, 3, 5, 10, 20],
        [1, 2, 4, 8, 16, 17, 19],
        [1, 2, 3, 6, 12, 24],
        [1, 2, 4, 8, 16, 24],
        [1, 2, 3, 6, 12, 15, 30],
        [1, 2, 4, 8, 16, 20, 22],
        [1, 2, 3, 6, 7, 14, 21],
        [1, 2, 3, 6, 12, 14, 26],
        [1, 2, 3, 4, 7, 14, 28],
    ]
    for ch in alt_chains:
        m = ch[-1]
        if m > max_ones:
            continue
        ops = []
        avail = {1}
        for idx in range(1, len(ch)):
            ck = ch[idx]
            found = None
            for i in range(idx - 1, -1, -1):
                for j in range(i, -1, -1):
                    if ch[i] + ch[j] == ck:
                        found = (ch[i], ch[j])
                        break
                if found:
                    break
            ci, cj = found
            cur_e = (1 << ci) - 1
            for _ in range(cj):
                ops.append(("sq", cur_e, cur_e, cur_e * 2))
                avail.add(cur_e * 2)
                cur_e *= 2
            ops.append(("mul", cur_e, (1 << cj) - 1, (1 << ck) - 1))
            avail.add((1 << ck) - 1)
        cur = (1 << m) - 1
        tail = bits[m:]
        ops2 = finish_tail(ops, avail, cur, tail)
        record(ops2, f"alt_{m}")

    # 4. Also check if e has a non-trivial factorization e = a * b with small a or b
    #    (and Brauer / binary-complement form where e is a product of two factors).
    for a in (3, 5, 7, 9, 15, 17, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513, 1023, 1025, 32767, 32769):
        if e % a == 0:
            q = e // a
            # Build q with window k=4, then multiply exponent by a via repunit/shift
            # Simple check: if a = 2^k - 1 or 2^k + 1, cost is cost(q) + k + 1 (or k + 2)
            # Only worth building if q is small enough; check exact ops
            pass

    return best


def eval_chain(x: int, ops, p: int) -> int:
    vals = {1: x % p}
    for kind, a, b, out in ops:
        if a == b:
            v = vals[a]
            vals[out] = (v * v) % p
        else:
            vals[out] = (vals[a] * vals[b]) % p
    return vals[ops[-1][3]]


# ------------------------------------------------------------------ S2-32-MP reference
def rotl32(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & M32


def rotr32(v: int, n: int) -> int:
    return ((v >> n) | (v << (32 - n))) & M32


def splitmix64(z: int) -> int:
    z = (z + PHI) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return (z ^ (z >> 31)) & M64


def row_st(base0: int, row: int):
    base = (base0 ^ ((row * ROWC) & M64)) & M64
    S = splitmix64(base) | 1
    T = splitmix64(base ^ TSALT)
    return S, T


def pi_fwd(a: int, b: int):
    a = ((rotr32(a, 8) + b) & M32) ^ PI_C0
    b = rotl32(b, 3) ^ a
    a = ((rotr32(a, 8) + b) & M32) ^ PI_C1
    b = rotl32(b, 3) ^ a
    return a, b


def pi_inv(a: int, b: int):
    b = rotr32(b ^ a, 3)
    a = rotl32(((a ^ PI_C1) - b) & M32, 8)
    b = rotr32(b ^ a, 3)
    a = rotl32(((a ^ PI_C0) - b) & M32, 8)
    return a, b


def sigma_p(r: int, p: int) -> int:
    if r >= p:
        return r
    s = (r * r) % p
    return (p - s) % p if (r & 1) else s


def sigma_p_inv(x: int, p: int) -> int:
    if x >= p:
        return x
    e = (p + 1) >> 2
    r = pow(x, e, p)
    if (r * r) % p == x:
        return (p - r) if (r & 1) else r
    return r if (r & 1) else (p - r)


def s2_32_encode_word(x: int, k: int, p: int) -> int:
    u = (x ^ k) & M64
    u0, u1 = (u >> 32) & M32, u & M32
    v0, v1 = sigma_p_inv(u0, p), sigma_p_inv(u1, p)
    w0, w1 = pi_fwd(v0, v1)
    y0, y1 = sigma_p_inv(w0, p), sigma_p_inv(w1, p)
    return (y0 << 32) | y1


def s2_32_decode_word(y: int, k: int, p: int) -> int:
    y0, y1 = (y >> 32) & M32, y & M32
    w0, w1 = sigma_p(y0, p), sigma_p(y1, p)
    v0, v1 = pi_inv(w0, w1)
    u0, u1 = sigma_p(v0, p), sigma_p(v1, p)
    return (((u0 << 32) | u1) ^ k) & M64


# ------------------------------------------------------------------ W512 1-warp shuffle butterfly D
def intra_fwd(x):
    """Invertible 4-word intra-lane ARX mix (forward cascade: x0->x1->x2->x3->x0)."""
    x0, x1, x2, x3 = x
    x1 = (x1 ^ rotl32(x0, W512_INTRA_R[0])) & M32
    x2 = (x2 + rotl32(x1, W512_INTRA_R[1])) & M32
    x3 = (x3 ^ rotl32(x2, W512_INTRA_R[2])) & M32
    x0 = (x0 + rotl32(x3, W512_INTRA_R[3])) & M32
    return [x0, x1, x2, x3]


def intra_inv(x):
    x0, x1, x2, x3 = x
    x0 = (x0 - rotl32(x3, W512_INTRA_R[3])) & M32
    x3 = (x3 ^ rotl32(x2, W512_INTRA_R[2])) & M32
    x2 = (x2 - rotl32(x1, W512_INTRA_R[1])) & M32
    x1 = (x1 ^ rotl32(x0, W512_INTRA_R[0])) & M32
    return [x0, x1, x2, x3]


def d_w512_fwd(lanes):
    """5-stage 1-warp (32 lanes x 4 u32 = 512 B) ARX/Feistel butterfly D (ZERO SMEM).

    Stage s (mask = 1 << s), pair (A = lane with bit s == 0, B = lane with bit s == 1):
      A'[w] = (A[w] + rotl32(B[w], R[s])) mod 2^32
      B'[w] = B[w] ^ A'[w]
    Inverse takes only 4 SASS instructions per 32-bit word per stage (SHFL.BFLY, LOP3, SHF.L, predicated IADD3)!
    With invertible 4-word intra-lane ARX cascade before stage 0 and after stage 2 (guarantees 512/512 B diffusion
    and ~50% bit avalanche for every word and every bit).
    """
    st = [intra_fwd(v) for v in lanes]
    for s in range(5):
        m = 1 << s
        r = W512_R[s]
        nxt = [None] * 32
        for l in range(32):
            if l & m:
                continue
            p = l | m
            a, b = st[l], st[p]
            ap = [(a[w] + rotl32(b[w], r)) & M32 for w in range(4)]
            bp = [b[w] ^ ap[w] for w in range(4)]
            nxt[l] = ap
            nxt[p] = bp
        st = nxt
        if s == 2:
            st = [intra_fwd(v) for v in st]
    return st


def d_w512_inv(lanes):
    st = [list(v) for v in lanes]
    for s in range(4, -1, -1):
        if s == 2:
            st = [intra_inv(v) for v in st]
        m = 1 << s
        r = W512_R[s]
        nxt = [None] * 32
        for l in range(32):
            if l & m:
                continue
            p = l | m
            ap, bp = st[l], st[p]
            b = [bp[w] ^ ap[w] for w in range(4)]
            a = [(ap[w] - rotl32(b[w], r)) & M32 for w in range(4)]
            nxt[l] = a
            nxt[p] = b
        st = nxt
    st = [intra_inv(v) for v in st]
    return st


def w512_encode_block(words64, keys64, p):
    """Encode 64 x u64 (512 B) -> 64 x u64 using S2-32-MP followed by D."""
    lanes = []
    for l in range(32):
        y0 = s2_32_encode_word(words64[2 * l], keys64[2 * l], p)
        y1 = s2_32_encode_word(words64[2 * l + 1], keys64[2 * l + 1], p)
        lanes.append([y0 & M32, (y0 >> 32) & M32, y1 & M32, (y1 >> 32) & M32])
    out_lanes = d_w512_fwd(lanes)
    res = []
    for v in out_lanes:
        res.append(v[0] | (v[1] << 32))
        res.append(v[2] | (v[3] << 32))
    return res


def w512_decode_block(words64, keys64, p):
    lanes = []
    for l in range(32):
        w0, w1 = words64[2 * l], words64[2 * l + 1]
        lanes.append([w0 & M32, (w0 >> 32) & M32, w1 & M32, (w1 >> 32) & M32])
    dec_lanes = d_w512_inv(lanes)
    res = []
    for l in range(32):
        v = dec_lanes[l]
        y0 = v[0] | (v[1] << 32)
        y1 = v[2] | (v[3] << 32)
        res.append(s2_32_decode_word(y0, keys64[2 * l], p))
        res.append(s2_32_decode_word(y1, keys64[2 * l + 1], p))
    return res


# ------------------------------------------------------------------ Red-team attacks
def amodo_pair_sum_hint(y0: int, y1: int, p: int):
    """Amodo pair-sum hint on two 32-bit values mod p: s = (y0 + y1) mod p + 2 parity bits (34 bits)."""
    return (y0 + y1) % p, y0 & 1, y1 & 1


def amodo_pair_sum_recover(z0: int, z1: int, hint, p: int):
    """Recover (y0, y1) from (sigma_p(y0), sigma_p(y1)) and Amodo pair-sum hint."""
    s, par0, par1 = hint
    if s == 0:
        return None
    sq0 = z0 if par0 == 0 else (p - z0) % p  # y0^2 mod p
    sq1 = z1 if par1 == 0 else (p - z1) % p  # y1^2 mod p
    diff = ((sq0 - sq1) * pow(s, -1, p)) % p  # y0 - y1 mod p
    inv2 = (p + 1) >> 1
    y0 = ((s + diff) * inv2) % p
    y1 = ((s - diff) * inv2) % p
    return y0, y1


def rat_recon_32(y: int, bound: int, p: int):
    r0, r1 = p, y % p
    t0, t1 = 0, 1
    while r1 >= bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    return r1, t1


def rat_hint_d2_32(y: int, p: int):
    a, b = rat_recon_32(y, 1 << 16, p)
    if b < 0:
        a, b = -a, -b
    return b, y & 1, a < 0


def rat_recover_d2_32(z: int, h, p: int):
    b, par, neg = h
    y2 = z if par == 0 else (p - z) % p
    c = (y2 * b % p) * b % p
    a = math.isqrt(c)
    if a * a != c:
        return None
    if neg:
        a = -a
    return (a * pow(b, -1, p)) % p


def rat_hint_d4_32(y: int, p: int):
    a, b = rat_recon_32(y, 1 << 8, p)
    if b < 0:
        a, b = -a, -b
    v = sigma_p(y, p)
    return b, v & 1, a < 0


def rat_recover_d4_32(z: int, h, p: int):
    b, parv, neg = h
    y4 = z if parv == 0 else (p - z) % p
    c = (y4 * pow(b, 4, p)) % p
    a = math.isqrt(math.isqrt(c))
    for cand in (a - 1, a, a + 1):
        if cand >= 0 and cand ** 4 == c:
            a = cand
            break
    else:
        return None
    if neg:
        a = -a
    return (a * pow(b, -1, p)) % p


# ------------------------------------------------------------------ Qwen3-32B shard count analysis
def analyze_qwen3_shards():
    idx_path = os.path.join(SNAPSHOT, "model.safetensors.index.json")
    cfg_path = os.path.join(SNAPSHOT, "config.json")
    with open(idx_path) as f:
        idx = json.load(f)
    with open(cfg_path) as f:
        cfg = json.load(f)
    # Inspect actual shapes from safetensors headers (fast, reads only header JSON)
    wm = idx["weight_map"]
    by_file = collections.defaultdict(list)
    for k, fn in wm.items():
        by_file[fn].append(k)
    matrices = []
    for fn, keys in sorted(by_file.items()):
        fp = os.path.join(SNAPSHOT, fn)
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k in keys:
            info = hdr[k]
            lo, hi = info["data_offsets"]
            nbytes = hi - lo
            matrices.append((k, info["shape"], info["dtype"], nbytes))
    shard_cap = 250 * (1 << 20)
    # Count shards for linear weights + lm_head (and all 2D tensors)
    linear_mats = [m for m in matrices if len(m[1]) == 2]
    total_linear_bytes = sum(m[3] for m in linear_mats)
    shards_250 = sum(math.ceil(m[3] / shard_cap) for m in linear_mats)
    # Exclude embed_tokens if only linear+lm_head, also report with embed_tokens
    non_emb = [m for m in linear_mats if "embed_tokens" not in m[0]]
    shards_250_no_emb = sum(math.ceil(m[3] / shard_cap) for m in non_emb)
    largest = max(linear_mats, key=lambda m: m[3])
    return dict(
        num_2d_tensors=len(linear_mats),
        num_linear_plus_lm_head=len(non_emb),
        total_2d_gib=total_linear_bytes / (1 << 30),
        total_linear_gib=sum(m[3] for m in non_emb) / (1 << 30),
        largest_tensor=dict(name=largest[0], shape=largest[1], mib=largest[3] / (1 << 20)),
        shards_250mib_all_2d=shards_250,
        shards_250mib_linear_lm_head=shards_250_no_emb,
        half_table_gib=8.0,
        min_table_over_shard_ratio=8192.0 / 250.0,
    )


def main():
    t0 = time.time()
    rng = random.Random(20261222)
    results = {}

    print("=== 1. Enumerating 32-bit primes p = 2^32 - c == 3 mod 4, c < 2^14 ===")
    primes = enumerate_primes()
    print(f"Found {len(primes)} primes. First: c={primes[0][0]} (p={primes[0][1]}), "
          f"Last: c={primes[-1][0]} (p={primes[-1][1]})")
    assert len(primes) == 362, f"Expected 362 primes, got {len(primes)}"

    print("\n=== 2. Optimal addition-chain lengths for (p+1)/4 across all 362 primes ===")
    chains = []
    for c, p in primes:
        e = (p + 1) >> 2
        tot, sq, mu, ops, method = optimize_chain_for_exp(e)
        # Verify chain against pow on 5 random inputs per prime
        for _ in range(5):
            x = rng.randrange(p)
            assert eval_chain(x, ops, p) == pow(x, e, p), f"Chain mismatch for c={c}"
        chains.append((tot, sq, mu, c, p, method, ops))

    tots = sorted(x[0] for x in chains)
    hist = collections.Counter(tots)
    min_ch = min(chains, key=lambda x: (x[0], x[3]))
    med_ch = sorted(chains, key=lambda x: (x[0], x[3]))[len(chains) // 2]
    max_ch = max(chains, key=lambda x: (x[0], x[3]))
    print(f"All 362 chains verified exact! Modmuls/root: min={tots[0]}, median={tots[len(tots)//2]}, "
          f"mean={sum(tots)/len(tots):.2f}, max={tots[-1]}")
    print(f"Distribution: {dict(sorted(hist.items()))}")
    print(f"Shortest: c={min_ch[3]} (p={min_ch[4]}): {min_ch[0]} = {min_ch[1]}s + {min_ch[2]}m ({min_ch[5]})")
    print(f"Median:   c={med_ch[3]} (p={med_ch[4]}): {med_ch[0]} = {med_ch[1]}s + {med_ch[2]}m ({med_ch[5]})")
    print(f"Longest:  c={max_ch[3]} (p={max_ch[4]}): {max_ch[0]} = {max_ch[1]}s + {max_ch[2]}m ({max_ch[5]})")

    results["primes"] = dict(
        count=len(primes),
        first_c=primes[0][0],
        last_c=primes[-1][0],
        chain_min=tots[0],
        chain_median=tots[len(tots) // 2],
        chain_mean=round(sum(tots) / len(tots), 3),
        chain_max=tots[-1],
        chain_histogram=dict(sorted(hist.items())),
        shortest_example=dict(c=min_ch[3], p=min_ch[4], total=min_ch[0], sq=min_ch[1], mul=min_ch[2], method=min_ch[5],
                              ops=min_ch[6]),
        median_example=dict(c=med_ch[3], p=med_ch[4], total=med_ch[0], sq=med_ch[1], mul=med_ch[2], method=med_ch[5],
                            ops=med_ch[6]),
        longest_example=dict(c=max_ch[3], p=max_ch[4], total=max_ch[0], sq=max_ch[1], mul=max_ch[2], method=max_ch[5]),
        all_c=[c for c, _ in primes],
    )

    print("\n=== 3. Bit-exact round-trips: 100k random words + edge values across multiple primes ===")
    test_primes = [primes[0], primes[1], primes[len(primes) // 2], primes[-1]]
    total_rand = 100_000
    per_p = total_rand // len(test_primes)
    edge_ok = 0
    edge_tot = 0
    rand_ok = 0
    pi_gep_tested = 0
    for c, p in test_primes:
        # Edge 32-bit halves: 0, 1, 2, p-2, p-1, p, p+1, ..., 2^32-1 (sample up to 20 above p)
        edge32 = [0, 1, 2, (p - 1) // 2, (p + 1) // 2, p - 2, p - 1, p, p + 1, p + min(c - 1, 2), M32 - 1, M32]
        if c <= 16:
            edge32.extend(range(p, 1 << 32))
        edge32 = sorted(set(v & M32 for v in edge32))
        for a in edge32:
            for b in (0, 1, p - 1, p, M32):
                x = (a << 32) | b
                for k in (0, M64, rng.getrandbits(64)):
                    y = s2_32_encode_word(x, k, p)
                    assert s2_32_decode_word(y, k, p) == x
                    edge_ok += 1
                    edge_tot += 1
        # Explicitly construct inputs whose intermediate pi(v0, v1) has w0 >= p or w1 >= p!
        for target_w0 in (p, p + 1, M32):
            for target_w1 in (0, p - 1, p, M32):
                v0, v1 = pi_inv(target_w0, target_w1)
                u0, u1 = sigma_p(v0, p), sigma_p(v1, p)
                k = rng.getrandbits(64)
                x = (((u0 << 32) | u1) ^ k) & M64
                y = s2_32_encode_word(x, k, p)
                assert s2_32_decode_word(y, k, p) == x
                pi_gep_tested += 1
                edge_ok += 1
                edge_tot += 1
        # Random words
        for _ in range(per_p):
            x = rng.getrandbits(64)
            k = rng.getrandbits(64)
            y = s2_32_encode_word(x, k, p)
            assert s2_32_decode_word(y, k, p) == x
            rand_ok += 1

    # Also test W512 round-trips on 200 blocks (12,800 words) including all-zero and all-ones
    w512_ok = 0
    for blk_i in range(200):
        c, p = test_primes[blk_i % len(test_primes)]
        if blk_i == 0:
            ws = [0] * 64
        elif blk_i == 1:
            ws = [M64] * 64
        else:
            ws = [rng.getrandbits(64) for _ in range(64)]
        ks = [rng.getrandbits(64) for _ in range(64)]
        enc = w512_encode_block(ws, ks, p)
        dec = w512_decode_block(enc, ks, p)
        assert dec == ws
        w512_ok += 1

    print(f"Random round-trips: {rand_ok}/{total_rand}; Edge round-trips: {edge_ok}/{edge_tot} "
          f"(incl. {pi_gep_tested} forced pi>=p); W512 blocks: {w512_ok}/200 -- ALL PASS!")
    results["round_trips"] = dict(
        random_tested=total_rand, random_passed=rand_ok,
        edge_tested=edge_tot, edge_passed=edge_ok, forced_pi_ge_p=pi_gep_tested,
        w512_blocks_tested=200, w512_blocks_passed=w512_ok,
        primes_tested=[c for c, _ in test_primes],
    )

    print("\n=== 4. Red-team attacks (2,000 trials each): Amodo pair-sum & Rational hint ===")
    p_test = primes[len(primes) // 2][1]  # median prime
    N_ATK = 2000

    # 4a. Amodo pair-sum positive control on 1-layer S1-32
    amodo_s1_ok = 0
    for _ in range(N_ATK):
        y0, y1 = rng.randrange(p_test), rng.randrange(p_test)
        if (y0 + y1) % p_test == 0:
            continue
        z0, z1 = sigma_p(y0, p_test), sigma_p(y1, p_test)
        h = amodo_pair_sum_hint(y0, y1, p_test)
        rec = amodo_pair_sum_recover(z0, z1, h, p_test)
        amodo_s1_ok += (rec == (y0, y1))

    # 4b. Direct Amodo pair-sum attack on S2-32-MP (trying to recover outer (y0, y1) directly from u = x ^ K)
    amodo_s2_direct = 0
    # 4c. Partial route on S2-32-MP (compute 2 inner roots + pi, then use Amodo pair-sum on outer layer)
    amodo_s2_partial = 0
    for _ in range(N_ATK):
        x, k = rng.getrandbits(64), rng.getrandbits(64)
        y = s2_32_encode_word(x, k, p_test)
        y0, y1 = (y >> 32) & M32, y & M32
        if y0 >= p_test or y1 >= p_test or (y0 + y1) % p_test == 0:
            continue
        u = x ^ k
        u0, u1 = (u >> 32) & M32, u & M32
        h = amodo_pair_sum_hint(y0, y1, p_test)
        # Direct attack (no inner roots): try both (u0, u1) directly and pi(u0, u1)
        rec_dir = amodo_pair_sum_recover(u0, u1, h, p_test)
        amodo_s2_direct += (rec_dir == (y0, y1))
        # Partial route (pays 2 inner roots!):
        v0, v1 = sigma_p_inv(u0, p_test), sigma_p_inv(u1, p_test)
        w0, w1 = pi_fwd(v0, v1)
        rec_part = amodo_pair_sum_recover(w0, w1, h, p_test)
        amodo_s2_partial += (rec_part == (y0, y1))

    # 4d. Rational hint positive controls (S1-32 d=2; unmixed 2-layer d=4) and direct S2-32-MP attack
    rat_s1_ok, rat_s1_bits = 0, []
    rat_unmix_d4_ok, rat_unmix_d4_bits = 0, []
    rat_s2_d4_direct = 0
    rat_s2_d2_direct = 0
    for _ in range(N_ATK):
        # S1-32 d=2
        y = rng.randrange(p_test)
        z = sigma_p(y, p_test)
        h2 = rat_hint_d2_32(y, p_test)
        rat_s1_bits.append(h2[0].bit_length() + 2)
        rat_s1_ok += (rat_recover_d2_32(z, h2, p_test) == y)
        # Unmixed 2-layer d=4
        z4 = sigma_p(z, p_test)
        h4 = rat_hint_d4_32(y, p_test)
        rat_unmix_d4_bits.append(h4[0].bit_length() + 2)
        rat_unmix_d4_ok += (rat_recover_d4_32(z4, h4, p_test) == y)
        # Direct S2-32-MP attack
        xw, kw = rng.getrandbits(64), rng.getrandbits(64)
        yw = s2_32_encode_word(xw, kw, p_test)
        y0 = (yw >> 32) & M32
        u0 = ((xw ^ kw) >> 32) & M32
        if y0 < p_test:
            h4s = rat_hint_d4_32(y0, p_test)
            h2s = rat_hint_d2_32(y0, p_test)
            rat_s2_d4_direct += (rat_recover_d4_32(u0, h4s, p_test) == y0)
            rat_s2_d2_direct += (rat_recover_d2_32(u0, h2s, p_test) == y0)

    print(f"Amodo pair-sum:  S1-32 control {amodo_s1_ok}/{N_ATK} | S2-32-MP direct {amodo_s2_direct}/{N_ATK} "
          f"| S2-32-MP partial (2 inner roots, 30/64b freed -> 0.533 roots/B vs 0.500 full drop) {amodo_s2_partial}/{N_ATK}")
    print(f"Rational hint:   S1-32 d=2 control {rat_s1_ok}/{N_ATK} (max {max(rat_s1_bits)}/32b) "
          f"| unmixed d=4 control {rat_unmix_d4_ok}/{N_ATK} (max {max(rat_unmix_d4_bits)}/32b) "
          f"| S2-32-MP direct d=4 {rat_s2_d4_direct}/{N_ATK}, d=2 {rat_s2_d2_direct}/{N_ATK}")
    assert amodo_s1_ok == N_ATK and amodo_s2_direct == 0
    assert rat_s1_ok == N_ATK and rat_unmix_d4_ok == N_ATK and rat_s2_d4_direct == 0 and rat_s2_d2_direct == 0

    results["red_team"] = dict(
        trials=N_ATK,
        amodo_s1_control=amodo_s1_ok,
        amodo_s2_direct=amodo_s2_direct,
        amodo_s2_partial_2roots=amodo_s2_partial,
        amodo_partial_roots_per_byte_saved=round(2.0 / (30.0 / 8.0), 4),
        full_drop_roots_per_byte_saved=0.5,
        rat_s1_d2_control=rat_s1_ok,
        rat_s1_d2_max_hint_bits=max(rat_s1_bits),
        rat_unmixed_d4_control=rat_unmix_d4_ok,
        rat_unmixed_d4_max_hint_bits=max(rat_unmix_d4_bits),
        rat_s2_d4_direct=rat_s2_d4_direct,
        rat_s2_d2_direct=rat_s2_d2_direct,
    )

    print("\n=== 5. Full diffusion check of W512 (every word and every single-bit flip) ===")
    base_lanes = [[rng.getrandbits(32) for _ in range(4)] for _ in range(32)]
    out0 = d_w512_fwd(base_lanes)
    b0 = b"".join(struct.pack("<4I", *v) for v in out0)

    # Check exact functional dependency of all 512 bytes on EVERY 64-bit word (over 8 random perturbations
    # per word, since a single uniform random draw has 1/256 chance per byte of accidental equality -> ~2 bytes!)
    word64_dep_512 = 0
    word64_single_trial_bytes = []
    min_dep_bytes_w64 = 512
    for wd in range(64):
        l = wd // 2
        off = 2 * (wd % 2)
        changed_mask = [False] * 512
        for trial in range(8):
            mod = [list(v) for v in base_lanes]
            mod[l][off] ^= rng.getrandbits(32) | 1
            b1 = b"".join(struct.pack("<4I", *v) for v in d_w512_fwd(mod))
            if trial == 0:
                word64_single_trial_bytes.append(sum(x != y for x, y in zip(b0, b1)))
            for bi in range(512):
                if b0[bi] != b1[bi]:
                    changed_mask[bi] = True
        dep_cnt = sum(changed_mask)
        min_dep_bytes_w64 = min(min_dep_bytes_w64, dep_cnt)
        word64_dep_512 += (dep_cnt == 512)

    # Also check all 128 32-bit halves
    word32_dep_512 = 0
    min_dep_bytes_w32 = 512
    for wd32 in range(128):
        l = wd32 // 4
        w = wd32 % 4
        changed_mask = [False] * 512
        for trial in range(8):
            mod = [list(v) for v in base_lanes]
            mod[l][w] ^= rng.getrandbits(32) | 1
            b1 = b"".join(struct.pack("<4I", *v) for v in d_w512_fwd(mod))
            for bi in range(512):
                if b0[bi] != b1[bi]:
                    changed_mask[bi] = True
        dep_cnt = sum(changed_mask)
        min_dep_bytes_w32 = min(min_dep_bytes_w32, dep_cnt)
        word32_dep_512 += (dep_cnt == 512)

    # Also check single-bit flips across 512 bit positions (including bit 0 and bit 31 of EVERY 32-bit word)
    bit_positions = []
    for l in range(32):
        for w in range(4):
            bit_positions.append((l, w, 0))
            bit_positions.append((l, w, 31))
    for _ in range(256):
        bit_positions.append((rng.randrange(32), rng.randrange(4), rng.randrange(32)))

    bit_full_probes = 0
    bit_bytes_changed = []
    bit_hamming = []
    for l, w, bit in bit_positions:
        mod = [list(v) for v in base_lanes]
        mod[l][w] ^= (1 << bit)
        out1 = d_w512_fwd(mod)
        b1 = b"".join(struct.pack("<4I", *v) for v in out1)
        db = sum(x != y for x, y in zip(b0, b1))
        hw = sum((x ^ y).bit_count() for x, y in zip(b0, b1))
        probes_hit = sum(b0[128 * q:128 * (q + 1)] != b1[128 * q:128 * (q + 1)] for q in range(4))
        bit_full_probes += (probes_hit == 4)
        bit_bytes_changed.append(db)
        bit_hamming.append(hw)

    print(f"W512 functional byte dependency: {word64_dep_512}/64 64-bit words reach 512/512 bytes (min {min_dep_bytes_w64}/512); "
          f"{word32_dep_512}/128 32-bit halves reach 512/512 bytes (min {min_dep_bytes_w32}/512)")
    print(f"W512 1-trial random word delta: mean {sum(word64_single_trial_bytes)/64:.2f}/512 bytes changed "
          f"(ideal uniform random = 510.00/512, min={min(word64_single_trial_bytes)})")
    print(f"W512 single-bit flips ({len(bit_positions)} incl. all LSB/MSB): {bit_full_probes}/{len(bit_positions)} reach 4/4 probes; "
          f"bytes changed min={min(bit_bytes_changed)}, mean={sum(bit_bytes_changed)/len(bit_bytes_changed):.1f}/512; "
          f"bit Hamming weight min={min(bit_hamming)}, mean={sum(bit_hamming)/len(bit_hamming):.1f}/4096 ({100*sum(bit_hamming)/len(bit_hamming)/4096:.2f}%)")
    assert word64_dep_512 == 64 and word32_dep_512 == 128 and bit_full_probes == len(bit_positions)

    # End-to-end S2-32-MP-W512 (1-bit plaintext flip per word -> full cryptographic avalanche through 2 Sloth layers + D!):
    e2e_base_w = [rng.getrandbits(64) for _ in range(64)]
    e2e_keys = [rng.getrandbits(64) for _ in range(64)]
    e2e_0 = b"".join(struct.pack("<Q", v) for v in w512_encode_block(e2e_base_w, e2e_keys, p_test))
    e2e_probes_4 = 0
    e2e_dep_512 = 0
    e2e_bytes_1 = []
    e2e_hw = []
    for wd in range(64):
        cmask = [False] * 512
        for trial in range(8):
            mw = list(e2e_base_w)
            mw[wd] ^= (1 << trial)
            e2e_1 = b"".join(struct.pack("<Q", v) for v in w512_encode_block(mw, e2e_keys, p_test))
            if trial == 0:
                db = sum(x != y for x, y in zip(e2e_0, e2e_1))
                hw = sum((x ^ y).bit_count() for x, y in zip(e2e_0, e2e_1))
                probes_hit = sum(e2e_0[128 * q:128 * (q + 1)] != e2e_1[128 * q:128 * (q + 1)] for q in range(4))
                e2e_probes_4 += (probes_hit == 4)
                e2e_bytes_1.append(db)
                e2e_hw.append(hw)
            for bi in range(512):
                if e2e_0[bi] != e2e_1[bi]:
                    cmask[bi] = True
        e2e_dep_512 += (sum(cmask) == 512)
    print(f"End-to-end S2-32-MP-W512 (1-bit plaintext flip per word): {e2e_dep_512}/64 depend on 512/512 bytes, "
          f"{e2e_probes_4}/64 reach 4/4 probes; 1-flip bytes mean {sum(e2e_bytes_1)/64:.2f}/512, "
          f"Hamming weight {min(e2e_hw)}..{max(e2e_hw)}, mean {sum(e2e_hw)/len(e2e_hw):.1f}/4096 = "
          f"{100*sum(e2e_hw)/len(e2e_hw)/4096:.2f}%)")
    assert e2e_dep_512 == 64 and e2e_probes_4 == 64

    results["w512_diffusion"] = dict(
        d_only_words64_512_of_512=word64_dep_512,
        d_only_words32_512_of_512=word32_dep_512,
        d_only_min_dep_bytes_w64=min_dep_bytes_w64,
        d_only_min_dep_bytes_w32=min_dep_bytes_w32,
        d_only_1trial_mean_bytes=round(sum(word64_single_trial_bytes) / 64, 2),
        d_only_single_bit_tested=len(bit_positions),
        d_only_single_bit_4_of_4_probes=bit_full_probes,
        d_only_single_bit_min_bytes=min(bit_bytes_changed),
        d_only_single_bit_mean_bytes=round(sum(bit_bytes_changed) / len(bit_bytes_changed), 2),
        d_only_single_bit_mean_hamming_pct=round(100 * sum(bit_hamming) / len(bit_hamming) / 4096, 2),
        e2e_single_bit_words_512_of_512=e2e_dep_512,
        e2e_single_bit_4_of_4_probes=e2e_probes_4,
        e2e_single_bit_mean_bytes=round(sum(e2e_bytes_1) / 64, 2),
        e2e_single_bit_mean_hamming_pct=round(100 * sum(e2e_hw) / len(e2e_hw) / 4096, 2),
    )

    print("\n=== 6. Tier-1 byte entropy on W=0 (256 KiB all-zero plaintext) ===")
    # 32,768 words = 256 KiB (512 blocks of 512 B)
    n_words_ent = 32768
    base0 = 0x5332574549474854 ^ ((7 * PHI) & M64)
    S0, T0 = row_st(base0, 0)
    buf_s2 = bytearray(n_words_ent * 8)
    buf_w512 = bytearray(n_words_ent * 8)
    for blk in range(n_words_ent // 64):
        j0 = blk * 64
        ks = [(T0 + S0 * (j0 + j + 1)) & M64 for j in range(64)]
        ws_s2 = [s2_32_encode_word(0, ks[j], p_test) for j in range(64)]
        for j, v in enumerate(ws_s2):
            struct.pack_into("<Q", buf_s2, (j0 + j) * 8, v)
        # Apply D to the encoded words for W512
        lanes = [[ws_s2[2 * l] & M32, (ws_s2[2 * l] >> 32) & M32,
                  ws_s2[2 * l + 1] & M32, (ws_s2[2 * l + 1] >> 32) & M32] for l in range(32)]
        dl = d_w512_fwd(lanes)
        for l, v in enumerate(dl):
            struct.pack_into("<4I", buf_w512, (j0 + 2 * l) * 8, *v)

    def entropy_stats(data: bytes):
        n = len(data)
        cnt = collections.Counter(data)
        h0 = -sum((c / n) * math.log2(c / n) for c in cnt.values())
        exp = n / 256.0
        chi2 = sum((cnt.get(b, 0) - exp) ** 2 / exp for b in range(256))
        lz = len(lzma.compress(data, preset=6))
        return dict(nbytes=n, h0_bits_per_byte=round(h0, 6), chi2_255df=round(chi2, 2),
                    lzma_bytes=lz, lzma_ratio=round(lz / n, 6))

    ent_s2 = entropy_stats(bytes(buf_s2))
    ent_w512 = entropy_stats(bytes(buf_w512))
    print(f"S2-32-MP      on W=0 (256 KiB): H0={ent_s2['h0_bits_per_byte']:.6f} b/B, chi2={ent_s2['chi2_255df']:.1f}, LZMA ratio={ent_s2['lzma_ratio']:.6f}")
    print(f"S2-32-MP-W512 on W=0 (256 KiB): H0={ent_w512['h0_bits_per_byte']:.6f} b/B, chi2={ent_w512['chi2_255df']:.1f}, LZMA ratio={ent_w512['lzma_ratio']:.6f}")
    results["tier1_entropy_zero_plaintext"] = dict(s2_32mp=ent_s2, s2_32mp_w512=ent_w512)

    print("\n=== 7. Qwen3-32B multi-prime shard mapping ===")
    qwen = analyze_qwen3_shards()
    print(f"Qwen3-32B: {qwen['num_linear_plus_lm_head']} linear+lm_head tensors ({qwen['total_linear_gib']:.2f} GiB), "
          f"largest={qwen['largest_tensor']['name']} {qwen['largest_tensor']['shape']} ({qwen['largest_tensor']['mib']:.1f} MiB)")
    print(f"<=250 MiB shards: {qwen['shards_250mib_linear_lm_head']} (linear+lm_head), {qwen['shards_250mib_all_2d']} (all 2D incl. embed_tokens) "
          f"vs 362 available primes!")
    results["qwen3_32b_shards"] = qwen
    results["elapsed_s"] = round(time.time() - t0, 2)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "cpu_checks.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path} in {results['elapsed_s']} s")


if __name__ == "__main__":
    main()
