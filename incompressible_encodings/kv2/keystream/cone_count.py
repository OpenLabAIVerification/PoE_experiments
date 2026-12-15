"""Exact backward-cone operation counts for the keystream cards (KVT-12, KVT-C, KV-CFB-2L).

Written for KV round 2 (14 Dec 2026). CPU only, numpy and the standard library. Run with:
    CUDA_VISIBLE_DEVICES="" python3 -I cone_count.py

Model (the cards' own, re-derived from SASH's ALT1 mix in bfly_ref.py; nothing is imported from record/):
- A block is 2^L units of 16 B. Stage s pairs unit i (bit b = 0, side a) with i | 2^b (side b), b = stages[s].
- Even stage index: a first (a' = a*K + rot-words(b), then b' = b ^ f(a') ^ C).
  Odd stage index:  b first (b' = b ^ f(a) ^ C, then a' = a*K + rot-words(b')).
- Issue-slot cost of one pair mix (lower bounds, 4 words of 32 bits per unit):
    both outputs: 4 IMAD + 4 LOP3 + 1 SHF = 9
    only the first-computed output: 4 (a-first, a) or 5 (b-first, b)
    only the second-computed output: 9 (it needs the first one)
  Every output needs both inputs, so the needed set doubles at each stage whose bit is not yet free.
- Leaves (KVT): one Philox4x32-4 per 128-B leaf line (units sharing bits 3..L-1) plus an affine per-unit term.
  Two leaf prices: 'card' (calibrated so that the 128-B line on bits 0-2 at L = 12 costs the card's 91,424 with
  best-case sides) and 'mine' (24 slots per Philox-4 line, 4 IADD per unit).
- Feed-forward pad = x_L + x_(L-4): 4 IADD per output unit; data XOR: 4 LOP3 per output unit (KVT only).
- KV-CFB-2L: stages over bits 0..9 then 9..0, no feed-forward; input = c_prev XOR tweak (4 LOP3 per unit needed).
"""
import itertools
import json
import sys

import numpy as np

COST_FULL = 9
COST_FIRST = {0: 4, 1: 5}     # stage parity -> cost when only the first-computed output is needed
COST_SECOND = 9


def cone(L, stages, S, rng_sides=None):
    """Backward cone of output-unit set S (bool array of 2^L). Returns (mix ops, full, half_first, half_second, needed)."""
    need = S.copy()
    n = 1 << L
    idx = np.arange(n)
    ops = full = h1 = h2 = 0
    for s in reversed(range(len(stages))):
        b = stages[s]
        par = s & 1
        lo = (idx >> b) & 1 == 0
        a_need = need & lo                      # side a units needed
        b_need = need[idx | (1 << b)] & lo      # partner (side b) needed, indexed by side-a unit
        a_need_at = a_need                      # indexed by side-a unit i
        both = a_need_at & b_need
        only_a = a_need_at & ~b_need
        only_b = ~a_need_at & b_need & lo
        nb, na, nbb = int(both.sum()), int(only_a.sum()), int(only_b.sum())
        full += nb
        if par == 0:      # a first
            first, second = na, nbb
        else:             # b first
            first, second = nbb, na
        h1 += first
        h2 += second
        ops += nb * COST_FULL + first * COST_FIRST[par] + second * COST_SECOND
        need = need | need[idx ^ (1 << b)]
    return ops, full, h1, h2, need


def unit_set(L, free_bits, fixed_value):
    """Units whose bits outside free_bits equal fixed_value's bits."""
    n = 1 << L
    idx = np.arange(n)
    mask = 0
    for b in free_bits:
        mask |= 1 << b
    return (idx & ~mask) == (fixed_value & ~mask)


def leaf_cost(need, price):
    units = int(need.sum())
    lines = len(set((np.nonzero(need)[0] >> 3).tolist()))
    if price == "card":
        # calibrated below so that KVT-12's 128-B line on bits 0-2 (best case) gives 91,424
        return lines * CARD_LINE + units * CARD_UNIT
    return lines * 24 + units * 4


CARD_LINE, CARD_UNIT = 17.3, 2.0      # placeholder, recalibrated in main()


def kvt_probe(L, free_bits, nsamp=64, seed=1, price="mine", ff=True):
    """Mean / min / max cone over random probe positions (fixed bits random)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nsamp):
        fv = int(rng.integers(0, 1 << L))
        S = unit_set(L, free_bits, fv)
        mix, full, h1, h2, need = cone(L, list(range(L)), S)
        nout = int(S.sum())
        extra = (8 * nout if ff else 4 * nout)      # FF add + data XOR per output unit
        out.append(dict(mix=mix, full=full, h1=h1, h2=h2, units=int(need.sum()),
                        total=mix + extra + leaf_cost(need, price)))
    tot = np.array([o["total"] for o in out])
    return dict(mean=float(tot.mean()), min=int(tot.min()), max=int(tot.max()),
                full=out[0]["full"], half=out[0]["h1"] + out[0]["h2"], units=out[0]["units"])


def best_case_line(L, free_bits, price, ff=True):
    """Cone with every half mix on its cheap side (the card's A2 lower bound): enumerate fixed-bit values greedily."""
    # the side at each expanding stage is the probe's own bit there; pick the cheap side bit by bit
    fv = 0
    for s in range(L):
        if s in free_bits:
            continue
        par = s & 1
        # a first (par 0): only-a cheap -> probe bit 0 ; b first: only-b cheap -> probe bit 1
        if par == 1:
            fv |= 1 << s
    S = unit_set(L, free_bits, fv)
    mix, full, h1, h2, need = cone(L, list(range(L)), S)
    nout = int(S.sum())
    extra = (8 * nout if ff else 4 * nout)
    return mix + extra + leaf_cost(need, price), mix, full, h1, h2, need


def whole_block(L, price, ff=True):
    n = 1 << L
    mix = L * (n // 2) * COST_FULL
    lines = n // 8
    extra = (4 * n if ff else 0)      # FF add; no data XOR for a pad
    leaves = lines * CARD_LINE + n * CARD_UNIT if price == "card" else lines * 24 + n * 4
    return mix + extra + leaves


def cfb2l(free_bits, nsamp=64, seed=2):
    """KV-CFB-2L: L = 10, stages bits 0..9 then 9..0, no FF. Input XOR tweak: 4 ops per needed input unit;
    tweak leaf: affine per unit (4 IADD) plus one Philox-10 per block (about 100 slots)."""
    L = 10
    stages = list(range(10)) + list(range(9, -1, -1))
    rng = np.random.default_rng(seed)
    tot = []
    for _ in range(nsamp):
        fv = int(rng.integers(0, 1 << L))
        S = unit_set(L, free_bits, fv)
        mix, full, h1, h2, need = cone(L, stages, S)
        units = int(need.sum())
        tot.append(mix + 4 * units + 4 * units + 100 + 4 * int(S.sum()))
    tot = np.array(tot)
    return dict(mean=float(tot.mean()), min=int(tot.min()), max=int(tot.max()))


def cfb2l_layer_cuts(line_bits=(7, 8, 9)):
    """Pair hub on KV-CFB-2L: the cheater keeps m = state after k stages of Pi(c_prev XOR tweak) in place of c_prev
    and c_j. A probe into c_prev needs the forward image of its line through stages 0..k-1 (to invert them);
    a probe into c_j needs the backward cone of its line through stages 19..k. Bytes of m read per hit, each side,
    and their mean (hits land on both blocks equally)."""
    L = 10
    stages = list(range(10)) + list(range(9, -1, -1))
    n = 1 << L
    idx = np.arange(n)
    S = unit_set(L, set(line_bits), 0)
    rows = []
    for k in range(0, 21):
        fwd = S.copy()
        for s in range(k):
            fwd = fwd | fwd[idx ^ (1 << stages[s])]
        bwd = S.copy()
        for s in reversed(range(k, 20)):
            bwd = bwd | bwd[idx ^ (1 << stages[s])]
        bi, bo = 16 * int(fwd.sum()), 16 * int(bwd.sum())
        rows.append(dict(k=k, bytes_prev=bi, bytes_cur=bo, mean=(bi + bo) / 2))
    return rows


def main():
    global CARD_LINE, CARD_UNIT
    res = {}
    # 1. Reproduce the card's KVT-12 count: best-case sides, 128-B line on bits 0-2, L = 12.
    tot_mine, mix, full, h1, h2, need = best_case_line(12, {0, 1, 2}, "mine")
    res["kvt12_line_first_bits_bestcase_mix_ops"] = mix
    res["kvt12_line_first_bits_bestcase_full_half"] = [full, h1 + h2]
    # calibrate the 'card' leaf price: card total 91,424 = mix + FF/XOR + leaves
    target_leaves = 91424 - mix - 8 * 8
    CARD_UNIT = 2.0
    CARD_LINE = (target_leaves - 4096 * CARD_UNIT) / 512
    res["card_leaf_price_per_line_and_unit"] = [round(CARD_LINE, 2), CARD_UNIT]
    res["kvt12_line_first_bits_bestcase_total_card"] = best_case_line(12, {0, 1, 2}, "card")[0]
    res["kvt12_line_first_bits_bestcase_total_mine"] = tot_mine

    # 2. Mean over random probe positions (sides follow the probe's bits)
    for price in ("card", "mine"):
        res[f"kvt12_line_first_bits_random_{price}"] = kvt_probe(12, {0, 1, 2}, price=price)
        res[f"kvt12_line_last_bits_random_{price}"] = kvt_probe(12, {9, 10, 11}, price=price)
    res["kvt12_line_last_bits_bestcase_card"] = best_case_line(12, {9, 10, 11}, "card")[0]

    # 3. 1 KiB reads (64 units): token-major layout (bits 0-5) and the card's fragment layout (bits 0-4 and 8)
    for price in ("card", "mine"):
        res[f"kvt12_1KiB_tokenmajor_bits0-5_{price}"] = kvt_probe(12, {0, 1, 2, 3, 4, 5}, price=price)
        res[f"kvt12_1KiB_cardlayout_bits0-4,8_{price}"] = kvt_probe(12, {0, 1, 2, 3, 4, 8}, price=price)
        res[f"kvt12_1KiB_worst_layout_bits0-2,9-11_{price}"] = kvt_probe(12, {0, 1, 2, 9, 10, 11}, price=price)
    # 4. One token row (bits 0-7 free: 256 units = 4 KiB), for a per-row write; and the whole page
    res["kvt12_row_bits0-7_mine"] = kvt_probe(12, set(range(8)), price="mine", nsamp=16)
    res["kvt12_whole_page_mine"] = whole_block(12, "mine")
    res["kvt12_whole_page_card"] = whole_block(12, "card")

    # 5. KVT-C: L = 13, 14 (cluster bits among the first-processed bits; same structure)
    for L in (13, 14, 15):
        res[f"kvtc_L{L}_line_bestcase_card"] = best_case_line(L, {0, 1, 2}, "card")[0]
        res[f"kvtc_L{L}_line_random_card"] = kvt_probe(L, {0, 1, 2}, price="card", nsamp=16)
        res[f"kvtc_L{L}_1KiB_bits0-5_card"] = kvt_probe(L, {0, 1, 2, 3, 4, 5}, price="card", nsamp=16)
        res[f"kvtc_L{L}_whole_block_card"] = whole_block(L, "card")

    # 6. Smaller pages, for the 'fewer stages' question
    for L in (8, 10, 11):
        res[f"kvt_L{L}_line_random_card"] = kvt_probe(L, {0, 1, 2}, price="card", nsamp=32)

    # 7. KV-CFB-2L, L = 10, 20 stages
    res["cfb2l_line_bits7-9"] = cfb2l({7, 8, 9})
    res["cfb2l_line_bits0-2"] = cfb2l({0, 1, 2})
    res["cfb2l_1KiB_bits4-9"] = cfb2l({4, 5, 6, 7, 8, 9})
    res["cfb2l_whole_block_ops"] = 20 * 512 * COST_FULL + 1024 * 8 + 100
    cuts = cfb2l_layer_cuts()
    res["cfb2l_layer_cuts_min_mean_bytes_per_hit"] = min(r["mean"] for r in cuts)
    res["cfb2l_layer_cuts"] = cuts
    # the single-pass network (10 stages, bits 0..9) for comparison: the 7 Dec pair hub
    L = 10
    n = 1 << L
    idx = np.arange(n)
    S = unit_set(L, {0, 1, 2}, 0)
    single = []
    for k in range(0, 11):
        fwd = S.copy()
        for s in range(k):
            fwd = fwd | fwd[idx ^ (1 << s)]
        bwd = S.copy()
        for s in reversed(range(k, 10)):
            bwd = bwd | bwd[idx ^ (1 << s)]
        single.append((k, 16 * int(fwd.sum()), 16 * int(bwd.sum())))
    res["single_pass_L10_cuts_min_mean_bytes"] = min((a + b) / 2 for _, a, b in single)

    json.dump(res, sys.stdout, indent=1)
    print()
    with open("cone_count.out.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
