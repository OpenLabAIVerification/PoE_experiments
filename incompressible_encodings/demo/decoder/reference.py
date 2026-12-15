"""CPU reference of the S2-64 weight encoding (README.md), in plain Python integers.

sigma, sigma_inv, pi, pi_inv and root_chain are copied from ../../kv2/sloth/sloth_checks.py (lines 68-146, written
on this node, 14 Dec 2026); nothing from ../../record/ is used. The per-row key and the word layout (README.md):

  word j of row r = bytes [8j, 8j+8) of the row, little-endian uint64 (4 consecutive BF16 of one row);
  base = session_key ^ (matrix_id * 0x9E3779B97F4A7C15) ^ (row * 0xD1B54A32D192ED03)     (mod 2^64)
  S = splitmix64(base) | 1;  T = splitmix64(base ^ 0x5DEECE66D);  K_j = T + S * (j + 1)  (mod 2^64)
  encode: y = sigma_inv(pi(sigma_inv(x ^ K_j)));   decode: x = sigma(pi_inv(sigma(y))) ^ K_j

Run directly (CUDA_VISIBLE_DEVICES="" python -I reference.py) for the self-checks.
"""
import os
import random
import struct
import sys

P = (1 << 64) - 189
M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
E = (P + 1) // 4
SESSION_KEY = 0x5332574549474854
PHI = 0x9E3779B97F4A7C15
ROWC = 0xD1B54A32D192ED03
TSALT = 0x5DEECE66D


# ---------------------------------------------------------------- field (copied from sloth_checks.py)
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


# ---------------------------------------------------------------- keys
def splitmix64(z):
    z = (z + PHI) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def row_key(matrix_id, row, session_key=SESSION_KEY):
    """(S, T) of one row."""
    base = (session_key ^ ((matrix_id * PHI) & M64) ^ ((row * ROWC) & M64)) & M64
    return splitmix64(base) | 1, splitmix64(base ^ TSALT)


def word_key(S, T, j):
    return (T + S * (j + 1)) & M64


# ---------------------------------------------------------------- words
def encode_word(x, k):
    return sigma_inv(pi(sigma_inv(x ^ k)))


def decode_word(y, k):
    return sigma(pi_inv(sigma(y))) ^ k


def _words(b):
    return list(struct.unpack(f"<{len(b) // 8}Q", b))


def _bytes(ws):
    return struct.pack(f"<{len(ws)}Q", *ws)


def encode_rows(data, K, matrix_id, row0=0, session_key=SESSION_KEY):
    """Encode raw bytes of whole rows (row-major, K BF16 per row, first row = row0). Returns bytes."""
    rb = 2 * K
    assert K % 4 == 0 and len(data) % rb == 0
    out = []
    for i in range(len(data) // rb):
        S, T = row_key(matrix_id, row0 + i, session_key)
        ws = _words(data[i * rb:(i + 1) * rb])
        out.append(_bytes([encode_word(x, word_key(S, T, j)) for j, x in enumerate(ws)]))
    return b"".join(out)


def decode_rows(data, K, matrix_id, row0=0, session_key=SESSION_KEY):
    rb = 2 * K
    assert K % 4 == 0 and len(data) % rb == 0
    out = []
    for i in range(len(data) // rb):
        S, T = row_key(matrix_id, row0 + i, session_key)
        ws = _words(data[i * rb:(i + 1) * rb])
        out.append(_bytes([decode_word(y, word_key(S, T, j)) for j, y in enumerate(ws)]))
    return b"".join(out)


# ---------------------------------------------------------------- edge words
def edge_words():
    """Plain words that exercise the edge cases, as (name, plaintext x, key k) triples are built by the caller; here:
    values that the encoder or decoder sees at each stage."""
    vals = [0, 1, 2, 3, P - 2, P - 1, P, P + 1, P + 2, M64 - 1, M64, (1 << 63), (1 << 63) - 1, (1 << 32) - 1, 1 << 32,
            (1 << 64) - (1 << 32), (1 << 64) - (1 << 32) - 1, 0xFFFFFFFF00000000 - 1]
    vals += [P + d for d in range(189)]                          # every value >= p
    vals += [P - 1 - d for d in range(64)]
    return sorted(set(v & M64 for v in vals))


def find_pi_ge_p(n, seed=1):
    """Words u < p with pi(u) >= p (so the encoder's outer sigma_inv passes pi's output through): search pi_inv of
    values >= p. Returns up to n such u (as encoder-inner values) together with the x that leads to them for a key."""
    out = []
    for v in range(P, 1 << 64):
        u = pi_inv(v)
        if u < P:
            out.append(u)
        if len(out) >= n:
            break
    return out


def selfcheck(n_random=20000, seed=20261215):
    rng = random.Random(seed)
    # field facts
    from math import gcd
    assert P % 4 == 3
    assert pow(2, P - 1, P) == 1 and pow(3, P - 1, P) == 1
    r, s, m = root_chain(12345)
    assert r == pow(12345, E, P) and s + m == 70, (s, m)
    # pi / pi_inv bijective on samples and edges
    for v in edge_words() + [rng.getrandbits(64) for _ in range(1000)]:
        assert pi_inv(pi(v)) == v and pi(pi_inv(v)) == v
    # sigma / sigma_inv
    for v in edge_words() + [rng.getrandbits(64) for _ in range(2000)]:
        assert sigma(sigma_inv(v)) == v, hex(v)
        assert sigma_inv(sigma(v)) == v, hex(v)
    # words round trip, including edge plaintexts and edge keys
    S, T = row_key(7, 3)
    keys = [0, M64, P, P - 1, word_key(S, T, 0), word_key(S, T, 999)]
    n = 0
    for x in edge_words():
        for k in keys:
            assert decode_word(encode_word(x, k), k) == x
            n += 1
    for _ in range(n_random):
        x, k = rng.getrandbits(64), rng.getrandbits(64)
        assert decode_word(encode_word(x, k), k) == x
        n += 1
    # pi output >= p cases
    us = find_pi_ge_p(8)
    for u in us:
        assert pi(u) >= P
        # an x whose inner value is u: x = sigma(u) ^ k for any key
        k = rng.getrandbits(64)
        x = sigma(u) ^ k
        y = encode_word(x, k)
        assert y == pi(u) and decode_word(y, k) == x
    # rows
    K = 12
    data = bytes(rng.getrandbits(8) for _ in range(3 * 2 * K))
    enc = encode_rows(data, K, 5, row0=11)
    assert decode_rows(enc, K, 5, row0=11) == data and enc != data
    return dict(words_round_trip=n, pi_ge_p_found=len(us))


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("run with CUDA_VISIBLE_DEVICES=''", file=sys.stderr)
    print(selfcheck())
