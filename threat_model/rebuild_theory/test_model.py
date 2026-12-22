#!/usr/bin/env python3
"""Checks of model.py against numbers published in the repository. Run: python test_model.py"""
import math
import model as m

# Sections 1-2 check the figures the independent review recomputed, which assumed pinned codes (corrections
# stored); section 3 checks version 3 (codes not pinned, the whole image).
m.PINNED = True
m.CARDS = m.cards()


def close(a, b, rel):
    assert abs(a - b) <= rel * abs(b), (a, b)


def card(name):
    return next(c for c in m.CARDS if c.name.startswith(name))


# the lane chain and the hardware's peak rates (accounting_protocol/reset_lab/README.md, "Why a sparse read ...")
assert m.N == 40_550_400
close(m.T_H / m.N, 47.9e-12, 0.002)                      # honest read: 47.9 ps of the whole GPU per line
close(m.P_INT / m.COMP_INSTR, 44.9e9, 0.002)             # at most 44.9 G compressions per second
close(m.HONEST_RATE, 2.67e12, 0.003)                     # the challenge's own read rate

bf = card("filler: butterfly 32 KiB")
close(bf.omega(), 169, 0.01)                             # 364 compressions per read: 169 x an honest read
close(bf.bulk_rate(), 287e9, 0.005)                      # at most 287 GB/s for the whole GPU
close(100 * m.bulk(bf, 1.10), 0.059, 0.01)               # 0.059% of the layout within 1.10 T_h
close(100 * m.bulk(bf, 1.30), 0.177, 0.01)               # 0.177% within 1.30 T_h
close(10 * m.COMP_LAT, 3.87e-6, 0.005)                   # 10 levels in order: at least 3.87 us per line

# the bulk limit of the cost model (COST_MODEL.md section 4): s <= f (D - 1) T_h min(R, BW / (2 - f)) / M
close(m.ceiling(1.31), 0.31 * m.T_H * m.BW / m.M, 1e-12)

# the dictionary cheater's stored share: 2 bytes per non-zero, and corrections of 1.17 bits per 8-bit code for a
# rebuild in FP32 or BF16, 1.94 for one in FP8 (cheating/overhead/storage/README.md)
close(m.F_DICT, 1 - 1.17 / 8 - 16 / 5120, 1e-9)
close(m.F_DICT_FP8, 1 - 1.94 / 8 - 16 / 5120, 1e-9)

# the closed form agrees with the bisection wherever stalls are negligible (lat = 0)
c = card("rotation + FlatQuant")
c0 = m.Card("x", "t", c.f, instr=c.instr, macs=c.macs)
for D in (1.05, 1.31, 2.0):
    close(m.on_demand(c0, D, 1.0), c0.f * D / c0.omega(), 1e-6)
    close(m.on_demand(c0, D, 0.15), c0.f * (D - 1 + 0.15) / c0.omega(), 1e-6)

# monotone in the deadline, never above the card's limit
for c in m.CARDS:
    prev = 0.0
    for i in range(0, 101):
        u = m.undetected(c, 1 + i / 100)
        assert u + 1e-12 >= prev and u <= c.limit() + 1e-12, c.name
        prev = u

# the referees' strongest S2-64 cheater at 1.31 T_h frees 1.82% (COST_MODEL.md T9, their T_h and KV share);
# this model with their idle share 0.15 must land within a quarter of it
close(100 * m.on_demand(card("encoding: S2-64"), 1.31, 0.15), 1.82, 0.25)
# the mixed strategy is at least either schedule alone and at most their sum
for c in m.CARDS:
    for D in (1.05, 1.31, 2.0):
        b = m.best(c, D)
        assert b + 1e-12 >= max(m.on_demand(c, D), m.bulk(c, D)), c.name
        assert b <= min(c.limit(), m.on_demand(c, D) + m.bulk(c, D)) + 1e-12, c.name
# figures the independent review recomputed (review/REVIEW.md, review/recompute.out), within the 6.8% by which the
# tensor rate was raised after it
close(card("filler: stacked butterfly").omega(), 322, 0.01)          # 692 compressions per read, block kept
close(100 * m.idle_part(card("rotation + block-256")), 31.8, 0.03)    # block-256 in the model's own charging
assert abs(m.idle_part(card("rotation + block-32")) - m.F_DICT_FP8) < 1e-9          # block-32 is at its cap
close(card("rotation + Hadamard").omega(), 27, 0.08)                  # bit-sliced coordinates: 27-29 x honest
close(card("encoding: S1-64").omega(), 4.9, 0.02)                     # 4 KiB block kept after its first read
close(100 * m.idle_part(m.dict_card(8)), 0.60, 0.01)                  # 0.53 -> 0.60 with the smaller corrections
# one rotation per layer keeps the line-by-line route (one folded dictionary fits on chip); version 3 counts a
# layer's MLP bytes (3 layers on chip: 1.06% of the image), still above what compute allows
assert abs(m.idle_part(m.dict_card(8, per_layer=True)) - m.idle_part(m.dict_card(8))) < 1e-12
close(m.dict_card(8, per_layer=True).od_cap, m.F_DICT * 3 * m.MLP_LAYER / m.M, 1e-9)
assert m.dict_card(8, per_layer=True).od_cap > m.idle_part(m.dict_card(8))

# the charge rule: what costs no time is charged to every reply; monotone; a missing reply is the whole image
c = m.dict_card(8, per_layer=True)
assert m.charge(c, None) == 1.0
close(m.charge(c, 0.0), m.idle_part(c) + m.HOST_FLOOR, 1e-12)
assert m.charge(c, 0.0) < m.charge(c, 1e-4) < m.charge(c, 5e-4) < m.charge(c, 1e-3) <= 1.0
assert m.charge(c, 1e-3, with_host=False) + 1e-12 >= m.best(c, 1 + 1e-3 / m.T_H, steps=12)   # an upper limit on best()
close(m.host(3.9e-3), 2 * m.HOST_FLOOR, 1e-12)            # the second 0.5 GiB cost 3.9 ms or more
# the sampling term: never below the mean charge, shrinking with the number of challenges
for n in (600, 14400, 345600):
    assert m.time_average(0.02 * n, n) > 0.02
assert m.time_average(0.02 * 345600, 345600) < m.time_average(0.02 * 14400, 14400) < m.time_average(0.02 * 600, 600)
assert m.time_average(0.02 * 345600, 345600) < 0.0215
assert abs(m.READ_BYTES / m.BW - 1.331e-3) < 1e-6

# ---- 3. version 3 -------------------------------------------------------------------------------------------
m.PINNED = False
m.CARDS = m.cards()
# the tensor classes add up to the measured weights (norms and biases are the 1.4 MB left)
close(m.B_QK + m.B_VO + m.B_MLP + m.B_EMB, m.W_BYTES, 1e-4)
close(m.W_BYTES / m.M, 0.363, 0.01)
# no corrections when the codes are not pinned: 2 bytes per non-zero of a 5,120-byte row stay
close(m.dict_card(8).f, 1 - 16 / 5120, 1e-12)
assert m.dict_card(8).f > m.F_DICT
# the floor: a dense step of 5,120 x 128 FP8 multiply-adds less 12%, about 13.5 honest reads; bulk at the HBM limit
fl = m.floor_card()
close(fl.omega(), 13.5, 0.01)
close(fl.bulk_rate(), m.BW, 1e-12)
close(m.idle_part(fl, 1.0), 1 / fl.omega(), 1e-12)
# one-sided tensors are cheaper to rebuild than to read
assert m.emb_head_card().omega() < 0.5 and m.vo_card().omega() < 1.0
# one folded dictionary layer fits on chip beside the embedding's and the head's
assert m.on_chip_layers() == 1
# q/k by the bandwidth route fit in the bandwidth an honest answer leaves idle
q = m.qk_card()
assert m.B_QK / m.M * m.N * q.hbm < m.PHI_BW * m.BW * m.T_H
# the whole image: monotone in the excess, a missing reply is the whole image, the floor variant above the
# dictionary cheater, pinned codes below it, the excess never freeing more than the fastest option allows
for role in ("prefill", "decode"):
    dp, fp = m.image_parts(role), m.image_parts(role, "floor")
    assert m.charge_mix(dp, None) == 1.0
    prev = 0.0
    for x in (0.0, 1e-4, 3e-4, 1e-3, 3e-3):
        a = m.charge_mix(dp, x, 0.15)
        assert a + 1e-12 >= prev
        prev = a
        assert m.charge_mix(fp, x, 0.15) + 1e-12 >= a
        assert m.charge_mix(fp, x, 1.0) + 1e-12 >= m.charge_mix(fp, x, 0.15)
        top = max([p.card.fb() * p.card.bulk_rate() / m.M for p in fp if p.bulk] + [1 / (fl.omega() * m.T_H)])
        assert m.mix_freed(fp, x, 1.0) - m.mix_freed(fp, 0.0, 1.0) <= top * x + 1e-12
    m.PINNED = True
    pp = m.image_parts(role)
    m.PINNED = False
    for x in (0.0, 3e-4, 1e-3):
        assert m.charge_mix(pp, x, 0.15) <= m.charge_mix(dp, x, 0.15) + 1e-12
    # with no excess: the embedding and head, the q/k by bandwidth, less the 64 folded dictionaries, plus a little
    z = m.mix_freed(dp, 0.0, 0.15) - m.FOLD_ALL
    assert m.B_EMB / m.M + m.B_QK / m.M - m.FOLD_ALL < z < m.B_EMB / m.M + m.B_QK / m.M - m.FOLD_ALL + 0.003
print("all checks passed")
