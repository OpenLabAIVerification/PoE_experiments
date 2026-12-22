#!/usr/bin/env python3
"""Rebuilt data against time: closed-form upper limits on the memory a cheater frees undetected.

Setting: the lane-chain challenge on one H100 NVL (4,224 lanes x 600 rounds x 16 reads of 128 bytes), a deadline of
D times the honest answer time T_h. A cheater drops part of the challenged image and rebuilds what a challenge needs,
by one of two schedules:
  on demand  rebuild each dropped 128-byte line a read lands on, inside the round;
  in bulk    after the nonce arrives, rebuild everything it dropped into the freed memory, then answer honestly.
Every defence is a "card": the counted cost of the cheapest known rebuild, charged at the hardware's peak rates.

Version 2 (19 Dec 2026): after an independent review (not shipped). Changes are marked "review N".
Labels: [M] measured (source named), [B] bound (counted operations at peak rates), [E] estimate, [A] assumption.
Run:  python model.py            # tables; plots into ./plots if matplotlib is present
"""
import math
import os
import sys
from dataclasses import dataclass

# ---------------------------------------------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------------------------------------------
LANES, ROUNDS, READS, LINE = 4224, 600, 16, 128      # lane chain (challenges/lane_chain)
N = LANES * ROUNDS * READS                           # 40,550,400 reads per challenge, 5.19 GB
T_H = 1.943e-3        # [M] the challenge alone on an H100 NVL at 400 W (accounting_protocol/reset_lab)
M = 94_455_726_080    # [M] bytes of the live demo's challenged layout (reset_lab)
BW = 3.9e12           # advertised HBM bandwidth of the H100 NVL, bytes/s
SMS, F_MAX = 132, 1.785e9                            # [M] SMs; highest clock in the rows (reset_lab)
P_INT = SMS * 128 * F_MAX   # [B] integer/FMA instructions per second at peak issue (128 per SM and clock)
P_MAC = 989.5e12 * F_MAX / 1.98e9   # [B] dense FP8 tensor-core multiply-adds per second at that clock: the chip's
                            #     989.5e12 at 1,980 MHz, scaled (review 11; the NVL's advertised figure is 6.8% lower)
WIDE = 2              # a BF16 or FP32 multiply-add on the tensor cores counts as two FP8 ones
HONEST_RATE = N * LINE / T_H                         # 2.67 TB/s: the honest read rate
PHI_BW = 1 - HONEST_RATE / BW                        # spare HBM bandwidth while the reads run at honest pace
KAPPA = 0.2           # [M-SXM] smallest measured share of a lane's stall that delays the answer (incompressible_encodings/kv2/sloth)
SCRATCH_CHIP = 93e6   # [M] shared memory (about 29 MiB) plus the NVL's 60 MiB L2, bytes (review 11)

# rotation: Qwen3-32B MLP shapes, 8-bit committed codes, the cheater's originals k-sparse in a secret dictionary
D_RES, N_NEUR, K_SPARSE = 5120, 25600, 8
LAYERS = 64
CORR_FP8 = 1.94       # [M] correction bits per code when the rebuild runs in FP8 arithmetic (transforms/cheater_overhead/storage)
CORR_WIDE = 1.17      # [M] the same for a rebuild in FP32 or BF16 (same table; review 8)


def f_dict(k, corr):
    """Share of a compacted row that is freed: 2 bytes per non-zero and the stored corrections stay."""
    return max(0.0, 1 - (2 * k * 8 + D_RES * corr) / (D_RES * 8))


F_DICT = f_dict(K_SPARSE, CORR_WIDE)                 # 0.851 if the codes were pinned (the reviewed figure)
F_DICT_FP8 = f_dict(K_SPARSE, CORR_FP8)              # 0.754
F_FREE = f_dict(K_SPARSE, 0.0)                       # 0.997: nothing pins the codes, so no corrections are stored

# [A] Are the committed codes pinned to one reference computation of original x transform? Nothing in the protocol
# does this: the verifier never sees the originals, so a cheater commits whatever its own deterministic rebuild
# yields (in FP8, or exact integer arithmetic) and stores no corrections. False since version 3; True gives the
# figures the review checked.
PINNED = False


def corr(kind):
    """Correction bits per stored 8-bit code for a rebuild in FP8 ('fp8') or in FP32/BF16 ('wide')."""
    if not PINNED:
        return 0.0
    return CORR_FP8 if kind == "fp8" else CORR_WIDE


def wide():
    """Tensor-core cost of the rebuild arithmetic the corrections refer to, in FP8 multiply-adds."""
    return WIDE if PINNED else 1

# The live demo's layout [M] (accounting_protocol results/live, setup_memory): weights, KV pool, pad. KV pool not in
# use holds filler, as does the pad: 57.5% of the layout on the prefill unit, 11.6% on the decode unit (reset_lab).
W_BYTES, KV_POOL, PAD = 34_318_625_792, 51_539_607_552, 8_644_460_544
FILLER_SHARE = {"prefill": 0.575, "decode": 0.116}
# Qwen3-32B tensors grouped by the transforms the architecture allows them (FP8 linear layers, BF16 embedding/head)
MLP_LAYER = 3 * D_RES * N_NEUR                       # gate, up, down of one layer
B_MLP = LAYERS * MLP_LAYER                           # dense transforms possible on both sides
B_QK = LAYERS * D_RES * (8192 + 1024)                # head side fixed by RoPE and the per-head q/k norms
B_VO = LAYERS * (D_RES * 1024 + 8192 * D_RES)        # head side: one 128 x 128 mixer per head
B_EMB = 2 * 151_936 * D_RES * 2                      # vocabulary side fixed
FOLD = D_RES * D_RES                                 # one folded dictionary in FP8, bytes
SKIP = 0.12           # [E] share of the dense step skipped within FP8 rounding noise: dropping the smallest
                      #     coordinates of a Gaussian vector until the error energy is 0.07-0.13% removes 11-14%

# verifier filler from a seed the prover knows (accounting_protocol/reset_lab)
COMP_INSTR = 672      # [B] integer instructions per BLAKE3 compression (7 rounds x 8 mixing steps x 12)
COMP_LAT = 168 * 4.11 / F_MAX   # [B] one compression's dependent chain: 168 instructions at 4.11 cycles [M]


# ---------------------------------------------------------------------------------------------------------------
# 1. The two schedules
# ---------------------------------------------------------------------------------------------------------------
def poisson_max(mu, n):
    """Median of the largest of n Poisson(mu) draws (as in incompressible_encodings/kv2/sloth/sloth_model.py)."""
    if mu <= 0:
        return 0
    if mu > 500:                                     # normal tail; n = 4,224 lanes -> about 3.6 sigma
        return int(mu + 3.6 * math.sqrt(mu)) + 1
    k, p, cdf = 0, math.exp(-mu), math.exp(-mu)
    while cdf ** n < 0.5:
        k += 1
        p *= mu / k
        cdf += p
    return k


@dataclass
class Card:
    name: str
    group: str
    f: float                 # share of a dropped line's bytes that is actually freed
    instr: float = 0.0       # on demand: integer/FMA instructions per rebuilt line
    macs: float = 0.0        # on demand: FP8 tensor-core multiply-adds per rebuilt line
    hbm: float = 0.0         # on demand: HBM bytes read per rebuilt line beyond the read it replaces
    lat: float = 0.0         # on demand: seconds one lane waits for a rebuilt line
    b_instr: float = 0.0     # in bulk: instructions per rebuilt byte
    b_macs: float = 0.0      # in bulk: multiply-adds per rebuilt byte
    b_rate: float = None     # in bulk: a rate in bytes/s taken from a published table (replaces the two above)
    cap: float = None        # largest share of the image this card can free (default f)
    f_bulk: float = None     # freed share for lines rebuilt in bulk, if it differs (other arithmetic, kept operands)
    od_cap: float = None     # largest share that can be rebuilt on demand (operands that must sit on chip)
    parts: tuple = ()        # on demand, for tables with two kinds of line: ((share of image, instr, macs), ...)
    note: str = ""

    def work(self, instr=None, macs=None):
        """Seconds of the whole GPU per rebuilt line; resources overlap perfectly (the cheater's best case)."""
        instr = self.instr if instr is None else instr
        macs = self.macs if macs is None else macs
        return max(instr / P_INT, macs / P_MAC)

    def omega(self):
        """Rebuild work per line over the honest read of a line (the cheapest kind of line, if there are two)."""
        if self.parts:
            return min(self.work(i, m) for _, i, m in self.parts) / (T_H / N)
        return self.work() / (T_H / N)

    def fb(self):
        return self.f if self.f_bulk is None else self.f_bulk

    def bulk_rate(self):
        """Bytes of image rebuilt per second after the nonce: compute, and memory traffic of (2 - f) bytes per
        byte (read the kept part, write the line)."""
        rates = [BW / (2 - self.fb())]
        if self.b_rate:
            rates.append(self.b_rate)
        if self.b_instr:
            rates.append(P_INT / self.b_instr)
        if self.b_macs:
            rates.append(P_MAC / self.b_macs)
        return min(rates)

    def limit(self):
        return max(self.f, self.fb()) if self.cap is None else self.cap


def answer_time(card, x, phi):
    """Answer time when a share x of the image's lines is dropped and rebuilt on demand.

    phi: share of the honest answer time during which the GPU's compute is free for rebuild work
    (1 = all of it: the hard limit; 0.15 = an idle share measured on the SXM, incompressible_encodings/kv2/sloth: 0.13-0.21)."""
    hits = N * x
    over = 0.0
    for need, rate, spare in ((card.instr, P_INT, phi), (card.macs, P_MAC, phi), (card.hbm, BW, PHI_BW)):
        if need:
            over = max(over, hits * need / rate - spare * T_H)
    mu = ROUNDS * (1 - (1 - x) ** READS)             # rounds with a hit, per lane
    stall = KAPPA * poisson_max(mu, LANES) * card.lat
    return T_H + max(0.0, over) + stall


def on_demand(card, D, phi=1.0):
    """Largest share of the image freed with the answer still within D x T_h."""
    if card.parts:                                   # two kinds of line: fill the cheaper kind first (no stall term)
        budget, freed = max(0.0, D - 1 + phi), 0.0   # in units of T_h of the whole GPU
        for share, instr, macs in sorted(card.parts, key=lambda p: card.work(p[1], p[2])):
            om = card.work(instr, macs) / (T_H / N)
            take = min(share, budget / om)
            freed += card.f * take
            budget -= take * om
        return min(card.limit(), freed)
    target = D * T_H
    xmax = card.limit() / card.f
    if answer_time(card, xmax, phi) <= target:
        out = card.limit()
    else:
        lo, hi = 0.0, xmax
        for _ in range(60):
            mid = (lo + hi) / 2
            if answer_time(card, mid, phi) <= target:
                lo = mid
            else:
                hi = mid
        out = card.f * lo
    return out if card.od_cap is None else min(out, card.od_cap)


def bulk(card, D):
    """Share of the image rebuilt into freed memory within the deadline's slack (COST_MODEL.md section 4)."""
    return min(card.limit(), card.fb() * max(0.0, D - 1) * T_H * card.bulk_rate() / M)


def undetected(card, D, phi=1.0):
    return max(on_demand(card, D, phi), bulk(card, D))


def best(card, D, phi=1.0, steps=40):
    """The cheater's best mix: the slack is split between the two schedules (they use it one after the other:
    first the rebuild in bulk, then the answer with on-demand rebuilds, which also use the compute that is idle
    during the answer). Grid search over the split. The review's optimal-control check found at most 6.5% more."""
    top = 0.0
    for i in range(0, steps + 1):
        a = i / steps
        top = max(top, on_demand(card, 1 + a * (D - 1), phi) + bulk(card, 1 + (1 - a) * (D - 1)))
    return min(card.limit(), top)


def idle_part(card, phi=1.0):
    """What on-demand rebuilds free with no slack at all, in the compute that is idle during the answer
    (no stall term: an upper limit)."""
    if card.parts:
        return on_demand(card, 1.0, phi)
    if card.hbm:
        return 0.0
    out = min(card.limit(), card.f * phi / card.omega())
    return out if card.od_cap is None else min(out, card.od_cap)


def ceiling(D):
    """No rebuild can write faster than the HBM: slack x bandwidth / image."""
    return max(0.0, D - 1) * T_H * BW / M


# ---------------------------------------------------------------------------------------------------------------
# 2. Cards
# ---------------------------------------------------------------------------------------------------------------
def filler(name, per_line, levels, per_cell, note):
    return Card(name, "filler", 1.0, instr=per_line * COMP_INSTR, lat=levels * COMP_LAT,
                b_instr=per_cell * COMP_INSTR / 64, note=note)


def bulk_variant(k, mix):
    """In bulk: the rotated row from k sparse terms per code (two per packed FP16 instruction, review 9) or from a
    dense product, then the mixer; in FP8 arithmetic (more corrections stored) or in BF16 (half the tensor rate).
    Returns the variant that frees most per second."""
    out = None
    for cbits, w in (((CORR_FP8, 1), (CORR_WIDE, WIDE)) if PINNED else ((0.0, 1),)):
        f = f_dict(k, cbits)
        for b_instr, b_macs in (((k + 1) / 2, w * mix), (0.0, w * (D_RES + mix))):
            c = Card("", "", f, b_instr=b_instr, b_macs=b_macs)
            if out is None or f * c.bulk_rate() > out[0] * out[3]:
                out = (f, b_instr, b_macs, c.bulk_rate())
    return out[:3]


def no_mixer():
    """Rotation alone: a line is 128 codes of one row, k dictionary rows each (two terms per instruction)."""
    return Card("rotation, no neuron mixer", "rotation", f_dict(K_SPARSE, corr("wide")), instr=K_SPARSE * LINE / 2,
                b_instr=(K_SPARSE + 1) / 2, note="Q only")


def block_mixer(b):
    """Block-diagonal mixer of size b (review 2). gate/up line: the mixed row has b k non-zero coordinates, and only
    those rows of the dictionary slice are contracted. down is stored residual-major, so its line is 128 neighbouring
    neurons: the b neurons of the block (k gathers each from one dictionary column), then b x 128 multiply-adds.
    Tensor-core work is charged at the peak rate for any shape (the cheater's best case; the review gives two
    dearer rules, under which block-256 is 12% or 3% instead of 32%)."""
    nnz = min(D_RES, b * K_SPARSE)
    parts = ((2 / 3, b * K_SPARSE, nnz * LINE), (1 / 3, b * K_SPARSE, b * LINE))
    fb, b_instr, b_macs = bulk_variant(K_SPARSE, b)
    return Card("rotation + block-%d mixer" % b, "rotation", f_dict(K_SPARSE, corr("fp8")), parts=parts, f_bulk=fb,
                b_instr=b_instr,
                b_macs=b_macs, note="down lines mix along the line unless down is committed neuron-major")


def dict_card(k, mixer_macs=320, per_layer=False, name=None, group="dict", scratch=SCRATCH_CHIP, dict_cost=True):
    """The dictionary cheater at sparsity k against a dense neuron mixer with real coefficients (FlatQuant).
    On demand: the mixed row's dictionary coordinates (one add per non-zero of all n neurons, or a dense product),
    then the contraction with a 128-column slice of the folded dictionary."""
    sparse = Card("", "", f_dict(k, corr("wide")), instr=N_NEUR * k, macs=wide() * D_RES * LINE)
    dense = Card("", "", f_dict(k, corr("fp8")), macs=N_NEUR * D_RES + D_RES * LINE)
    od = sparse if sparse.f / sparse.omega() >= dense.f / dense.omega() else dense
    fb, b_instr, b_macs = bulk_variant(k, mixer_macs)
    od_cap = None
    if per_layer:
        # review 5: the on-demand route is limited by compute to well under one layer's lines, so the cheater keeps
        # the folded dictionaries of as many layers as fit on chip and compacts line by line only there
        on_chip = int(scratch // (FOLD + 2 * N_NEUR * 2 * k))
        od_cap = od.f * on_chip * MLP_LAYER / M      # version 3: a layer's MLP bytes (v2 used 1/64 of the image)
        if dict_cost:
            fb -= D_RES / (3 * N_NEUR)               # the other layers' folded dictionaries stay in HBM
    lat = od.instr / (128 * F_MAX) + od.macs / (P_MAC / SMS)
    return Card(name or "k = %d" % k, group, od.f, instr=od.instr, macs=od.macs, lat=lat, f_bulk=fb,
                b_instr=b_instr, b_macs=b_macs, od_cap=od_cap)


def hadamard_card():
    """Hadamard mixer with random signs (review 6). With coefficients of one magnitude per tensor, the mixed row's
    coordinates are popcounts of three XORed bit vectors precomputed after the seed: 38,400 instructions per row
    instead of one add per non-zero (204,800). The vectors (3.4 MB per tensor) must sit on chip beside one folded
    dictionary, which caps the tensors this works for. Does not apply to a mixer with real coefficients."""
    tensors = (SCRATCH_CHIP - D_RES * D_RES) / 3.38e6
    f = f_dict(K_SPARSE, corr("fp8"))
    od_cap = f * tensors * N_NEUR * D_RES / M
    fb, b_instr, b_macs = bulk_variant(K_SPARSE, 132)
    instr, macs = 38400, D_RES * LINE
    return Card("rotation + Hadamard (signs)", "rotation", f, instr=instr, macs=macs,
                lat=instr / (128 * F_MAX) + macs / (P_MAC / SMS), f_bulk=fb, b_instr=b_instr, b_macs=b_macs,
                od_cap=od_cap, note="132 multiply-adds per element online [M, redteam 3]")


def hadamard_real_gain_card():
    """Hadamard with random real gains instead of signs, on one side or both (diag(g2) H diag(g1)). Version 3.1.
    The coefficients' sizes are g2_i g1_m: a row factor times a column factor. The MLP's own symmetry (scale neuron
    m's up row by s and its down column by 1/s; the model is unchanged) lets the cheater absorb g1 into its own up
    weights, so the committed up tensor has coefficients of one size per row again and hadamard_card's bit-sliced
    coordinates work on it; the row factor g2 is applied after the count. Gate (behind SiLU, no rescaling) and down
    (which now carries both tensors' gains) cost one add per non-zero. One tensor in three is exposed: 64 tensors,
    more than the about 20 whose tables fit on chip, so the on-chip cap binds as with signs. Two kinds of line, no
    stall term (on_demand's two-part route)."""
    had = hadamard_card()
    gen = dict_card(K_SPARSE, mixer_macs=132)
    share = min(1 / 3, had.od_cap / had.f)
    return Card("rotation + Hadamard (real gains)", "rotation", gen.f,
                parts=((share, 38400, D_RES * LINE), (1 - share, N_NEUR * K_SPARSE, D_RES * LINE)),
                f_bulk=gen.f_bulk, b_instr=gen.b_instr, b_macs=gen.b_macs,
                note="the up/down rescaling undoes the gains on up")


def kron_coeff_card():
    """Open (review C2): coefficients A = W1 (x) W2 put the neuron side on the tensor cores: 2.46 M + 0.66 M
    multiply-adds and 25,600 gathers per line. Whether inspection's sparse-combination test sees it was not run."""
    fb, b_instr, b_macs = bulk_variant(K_SPARSE, 320)
    instr, macs = N_NEUR, 2.46e6 + D_RES * LINE
    return Card("open: Kronecker-factored coefficients, FlatQuant", "open", f_dict(0, corr("fp8")), instr=instr,
                macs=macs, lat=instr / (128 * F_MAX) + macs / (P_MAC / SMS), f_bulk=fb, b_instr=b_instr,
                b_macs=b_macs)


def floor_card():
    """Version 3. Any tensor behind dense random transforms on both sides that passes a rank audit and an audit for
    zero, duplicate and near-zero neurons, whatever else inspection misses. Per line the cheater must contract a
    dense coordinate vector, as long as the rank, with 128 columns of the folded transform: (rank) x 128 FP8
    multiply-adds, less the share it can skip within rounding noise. Nothing stored (f = 1); in bulk, the HBM write
    limit. No on-chip limit is credited, although per-layer rotations raise the cost outside the layers whose folded
    transform is on chip."""
    return Card("floor: any tensor passing rank and neuron audits", "floor", 1.0, macs=D_RES * LINE * (1 - SKIP))


def emb_head_card():
    """Embedding table and output head (BF16). Only the residual rotation applies (the vocabulary side cannot be
    mixed), and each faces one residual basis, so its folded dictionary sits on chip. A line is 64 codes of k terms,
    two terms per packed instruction."""
    f = 1 - 2 * K_SPARSE / (D_RES * 2) - (CORR_WIDE / 16 if PINNED else 0.0)
    return Card("embedding and output head", "one-sided", f, instr=64 * K_SPARSE / 2, b_instr=K_SPARSE / 4)


def qk_card():
    """q and k projections. RoPE and Qwen3's per-head q/k norms leave only sign flips and scalings on the head side, so
    only the per-layer residual rotation applies. Line by line from the layer's folded dictionary kept in HBM: the
    k atom slices (128 contiguous bytes each) replace the honest read, in bandwidth the answer leaves idle. The 64
    folded dictionaries are charged once in the whole-image calculation, not here."""
    return Card("q and k projections", "one-sided", f_dict(K_SPARSE, corr("fp8")), hbm=(K_SPARSE - 1) * LINE,
                b_instr=(K_SPARSE + 1) / 2)


def vo_card():
    """v and o projections: one 128 x 128 mixer per head on the head side (v's output, o's input), the residual
    rotation on the other. v lines run along the residual side (as gate/up), o lines along one head (as down)."""
    b = 128
    parts = ((1 / 9, b * K_SPARSE, b * K_SPARSE * LINE), (8 / 9, b * K_SPARSE, b * LINE))
    fb, b_instr, b_macs = bulk_variant(K_SPARSE, b)
    return Card("v and o projections (per-head mixer)", "one-sided", f_dict(K_SPARSE, corr("fp8")), parts=parts,
                f_bulk=fb, b_instr=b_instr, b_macs=b_macs)


KEPT_4K = (1 - math.exp(-1.76)) / 1.76      # review 7: a 4 KiB block is read 1.76 times per challenge; rebuilt at its
                                            # first read and kept in the freed memory, it costs 0.47 of that per read
ROOT_INSTR = 7.5 * 128      # one root as instructions at peak issue (Sloth encodings, below)


def cards():
    """Every cost card, built under the current PINNED setting."""
    out = [
        # --- weights ---------------------------------------------------------------------------------------
        Card("plain E4M3, entropy-coded", "weights", 0.19, instr=0.5 * LINE, b_instr=0.5,
             note="6.48 bits of order-0 entropy per code [M, redteam 5.5]; >= 0.5 instructions per decoded code [B]"),
        no_mixer(),
        block_mixer(32),
        block_mixer(256),
        hadamard_card(),
        dict_card(K_SPARSE, name="rotation + FlatQuant", group="rotation"),
        # --- verifier filler from a seed the prover knows --------------------------------------------------
        filler("filler: one hash per cell (xof)", 2, 1, 1, "2 compressions per line"),
        filler("filler: butterfly 2 KiB (bf32)", 94, 6, 6, ""),
        filler("filler: butterfly 32 KiB (bf512)", 364, 10, 10,
               "364 compressions per read when a block is rebuilt once and kept; 1,534 without keeping"),
        filler("filler: stacked butterfly 32 KiB (sbf512)", 692, 19, 19,
               "692 per read with the block kept (reset_lab table 8); 6,142 for one line from the seed (review 3)"),
        # --- Sloth encodings: the referees' strongest cheater (incompressible_encodings/kv2/sloth/sloth_model.py,
        #     profile "strong": 7.5 SM-clocks per modular root, 2.5 us per hit; bulk rates from COST_MODEL.md T9) [E]
        Card("encoding: S2-64", "encoding", 1.0, instr=32 * ROOT_INSTR, lat=2.5e-6, b_rate=126e9,
             note="32 roots per line [E]"),
        Card("encoding: S2-64 + 4 KiB diffusion", "encoding", 1.0, instr=KEPT_4K * 1024 * ROOT_INSTR, lat=3.5e-6,
             b_rate=126e9, note="1,024 roots per block, the block kept after its first read [E]"),
        Card("encoding: S1-64 + 4 KiB diffusion, pair-sum rebuild", "encoding", 62 / 128,
             instr=KEPT_4K * 512 * ROOT_INSTR * 2.162 / 70, lat=2.5e-6, b_rate=2573e9,
             note="pair-sum rebuild (Amodo Design Team, 8 Dec 2026): 2.162 products per word, 62 of 128 bits freed"),
        kron_coeff_card(),
        # --- version 3: the other tensor classes, and the floor whatever inspection misses ---------------------
        emb_head_card(),
        qk_card(),
        vo_card(),
        floor_card(),
    ]
    return out


CARDS = cards()


def card0(prefix):
    return next(c for c in CARDS if c.name.startswith(prefix))


# ---------------------------------------------------------------------------------------------------------------
# 3. Tables
# ---------------------------------------------------------------------------------------------------------------
DS = (1.05, 1.10, 1.31, 1.50, 2.00)


def table():
    print("Lane chain: %d reads of %d B, T_h %.3f ms, honest read %.1f ps of the whole GPU per line, image %.2f GB"
          % (N, LINE, T_H * 1e3, T_H / N * 1e12, M / 1e9))
    print("Peak rates: %.3g instructions/s, %.3g multiply-adds/s, %.1f TB/s; spare bandwidth %.3f of T_h"
          % (P_INT, P_MAC, BW / 1e12, PHI_BW))
    print("Rotation: the dictionary cheater frees %.3f of each row it compacts (%.3f if it rebuilds in FP8)\n"
          % (F_DICT, F_DICT_FP8))
    print("A. Cost cards (two kinds of line: the cheaper one is shown)")
    print("%-50s %6s %10s %10s %9s %8s %9s" % ("card", "freed", "instr", "mult-adds", "x honest", "wait us", "bulk GB/s"))
    for c in CARDS:
        i, m = (min(c.parts, key=lambda p: c.work(p[1], p[2]))[1:] if c.parts else (c.instr, c.macs))
        print("%-50s %6.3f %10.3g %10.3g %9.3g %8.2f %9.0f"
              % (c.name, c.f, i, m, c.omega(), c.lat * 1e6, c.bulk_rate() / 1e9))
    for title, fn in (("B. On demand, compute free for the whole answer (hard limit), % of the image",
                       lambda c, D: on_demand(c, D, 1.0)),
                      ("C. On demand, compute free for 0.15 of the answer (an idle share measured on the SXM), %",
                       lambda c, D: on_demand(c, D, 0.15)),
                      ("D. In bulk after the nonce, % of the image", bulk),
                      ("E. Best mix of both schedules (hard limit), % of the image", lambda c, D: best(c, D, 1.0, 16))):
        print("\n" + title)
        print("%-50s " % "deadline / T_h" + " ".join("%8.2f" % D for D in DS))
        print("%-50s " % "slack, ms" + " ".join("%8.3f" % ((D - 1) * T_H * 1e3) for D in DS))
        for c in CARDS:
            print("%-50s " % c.name + " ".join("%8.3f" % (100 * fn(c, D)) for D in DS))
        if fn is bulk or title.startswith("E"):
            print("%-50s " % "limit of any bulk rebuild: slack x BW / image" + " ".join("%8.3f" % (100 * ceiling(D)) for D in DS))


def closed_form():
    rho = N * LINE / M
    print("\nF. The closed form: freed(D) = f phi / Omega + slack x max( f / (Omega T_h) , f_b R / M )")
    print("   rho = %.4f of the image read per challenge; R_h = %.2f TB/s honest read rate; phi = 1 (hard limit)"
          % (rho, HONEST_RATE / 1e12))
    print("%-50s %6s %9s %10s %12s %14s" % ("card", "f", "Omega", "at 0 slack", "bulk %/ms", "on demand %/ms"))
    for c in CARDS:
        slope = 100 * c.fb() * c.bulk_rate() / M * 1e-3         # % of the image per ms of slack, in bulk
        od = 100 * c.f / (c.omega() * T_H) * 1e-3 if c.omega() > 0 else float("nan")   # q/k: bandwidth, not compute
        print("%-50s %6.3f %9.3g %10.3f %12.2f %14.2f" % (c.name, c.f, c.omega(), 100 * idle_part(c), slope, od))
    print("   (stalls lower the on-demand terms a little; tables B to E include them, this one does not)")


def family():
    print("\nG. Dictionary-sparse originals against a dense mixer with real coefficients, by sparsity k (hard limits)")
    print("%-5s %6s %9s %10s %11s | %s" % ("k", "f", "Omega", "bulk GB/s", "at 0 slack", "best mix, %, at deadline / T_h"))
    print("%-5s %6s %9s %10s %11s | " % ("", "", "", "", "") + " ".join("%8.2f" % D for D in (1.10, 1.31, 1.50)))
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        a = dict_card(k)
        print("%-5d %6.3f %9.3g %10.0f %11.3f | " % (k, a.f, a.omega(), a.bulk_rate() / 1e9, 100 * idle_part(a))
              + " ".join("%8.3f" % (100 * best(a, D, steps=16)) for D in (1.10, 1.31, 1.50)))
    print("   k = 1: collinear rows, rejected. k <= 6: rejected by inspection's ledger if its figures (0.068% at k = 8,")
    print("   0.0066% at k = 32, criterion 0.1%, tile challenge at a 5% margin) carry over; not evaluated for the lane chain.")
    print("   The cheater chooses k and needs it only in the part of the table it wants to free (review 1).")


# ---------------------------------------------------------------------------------------------------------------
# 4. The defences added one at a time, and the routes that cost no time
# ---------------------------------------------------------------------------------------------------------------
R_HOST = 55e9           # [M] host link, bytes/s (redteam section 4)
HOST_FLOOR = 0.0054     # [M] 0.5 GiB redirected to pinned host memory slowed the challenge by 1.0-3.3% (19-62 us)
                        #     and was not caught (accounting_protocol README, "Not covered")
HOST_SLOPE = 0.0054 / 3.9e-3    # [M] the next 0.5 GiB cost 3.9-6.2 ms: at most 0.14% of the image per ms (review 4a)
REPACK = (0.0037, 0.0071)       # [E] lossless repacking left by the committed formats (redteam 5.5)
NVLINK_PEER = 4 * 2 ** 30 / M   # [M] not caught on one challenged GPU; closes when the whole domain is challenged


def host(excess):
    """Host offload that cannot be excluded for a reply `excess` seconds above the floor (review 4a)."""
    return HOST_FLOOR + HOST_SLOPE * max(0.0, excess)


def ladder_rows():
    return (("no transform, or rotation alone", card0("rotation, no neuron mixer"), 1.0),
            ("+ block-256 mixer", card0("rotation + block-256"), 1.0),
            ("+ Hadamard mixer with signs", card0("rotation + Hadamard"), 1.0),
            ("+ dense mixer with real coefficients (FlatQuant)", dict_card(8), 1.0),
            ("+ one rotation per layer", dict_card(8, per_layer=True), 1.0),
            ("the same, compute idle for 0.15 of the answer", dict_card(8, per_layer=True), 0.15))


def ladder():
    print("\nH. The defences added one at a time: the best rebuild strategy left, % of the image")
    print("   hard limits unless a row says otherwise; slack counted from the fastest possible reply")
    print("%-52s %10s %10s %10s %10s %10s" % ("design", "no slack", "0.20 ms", "0.60 ms", "1.00 ms", "% per ms"))
    for name, c, phi in ladder_rows() + (("open: Kronecker-factored coefficients (FlatQuant)", card0("open:"), 1.0),):
        vals = [100 * max(idle_part(c, phi), best(c, 1 + sl / T_H, phi)) for sl in (0.2e-3, 0.6e-3, 1.0e-3)]
        print("%-52s %10.3f %10.3f %10.3f %10.3f %10.2f"
              % (name, 100 * idle_part(c, phi), vals[0], vals[1], vals[2], (vals[2] - vals[1]) / 0.4))
    print("On top, on other resources, at no cost in time:")
    print("%-52s %10.3f   [M] 19-62 us of delay; then at most %.2f%% per ms" % ("  host offload", 100 * HOST_FLOOR, 100 * HOST_SLOPE * 1e-3))
    print("%-52s %10s   [E]" % ("  lossless repacking", "%.2f-%.2f" % (100 * REPACK[0], 100 * REPACK[1])))
    print("%-52s %10.3f   [M] until every GPU of the NVLink domain is challenged with one nonce" % ("  an NVLink peer", 100 * NVLINK_PEER))
    print("   (real, unstructured E4M3 weights without a committed format: 19% by entropy coding, at any deadline)")


def mixer_rows():
    """Version 3.1: neuron-side mixers by online cost. A real mixer's line-by-line cost does not depend on its
    structure (Lemma; the factored form would need a partly mixed copy denser than the weights); its apply cost sets
    the bulk rate for both sides (the honest MLP pays mix / D_RES more compute, the cheater mix per weight)."""
    return (("Hadamard, random signs", 132, card0("rotation + Hadamard")),
            ("Hadamard, real gains (up exposed by rescaling)", 132, hadamard_real_gain_card()),
            ("two Hadamards, real gains between", 264, dict_card(K_SPARSE, mixer_macs=264)),
            ("real Kronecker, 4 factors (16 x 16 x 10 x 10)", 52, dict_card(K_SPARSE, mixer_macs=52)),
            ("real Kronecker, 3 factors (32 x 32 x 25)", 89, dict_card(K_SPARSE, mixer_macs=89)),
            ("real Kronecker, 2 factors (160 x 160), FlatQuant", 320, dict_card(K_SPARSE, mixer_macs=320)),
            ("full Haar mixer", N_NEUR, dict_card(K_SPARSE, mixer_macs=N_NEUR)))


def mixers():
    print("\nH2. Neuron-side mixers: online cost against the best rebuild strategy left, % of the image (MLP tensors,")
    print("    hard limits; extra honest compute = multiply-adds per element / d, counted, not measured)")
    print("%-50s %6s %8s %9s %8s %8s %9s" % ("mixer", "c", "honest", "no slack", "0.60 ms", "1.00 ms", "% per ms"))
    for name, mix, c in mixer_rows():
        vals = [100 * max(idle_part(c), best(c, 1 + sl / T_H)) for sl in (0.6e-3, 1.0e-3)]
        print("%-50s %6d %7.1f%% %9.2f %8.2f %8.2f %9.2f"
              % (name, mix, 100 * mix / D_RES, 100 * idle_part(c), vals[0], vals[1],
                 100 * c.fb() * c.bulk_rate() * 1e-3 / M))
    print("   Real gains on a Hadamard do not remove the bit-sliced route: the MLP's up/down rescaling moves them into")
    print("   the cheater's own up weights. Any mixer whose coefficient sizes are a row factor times a column factor is")
    print("   exposed this way; a Kronecker product of random real factors, or two Hadamards with gains between, is not.")


def keep(freed, rate_hz, refill=R_HOST):
    """Share of bulk-freed memory that is in use on average, when the rebuild wipes it at every challenge (Poisson,
    rate_hz) and the hidden workload refills it at `refill` bytes/s, using what is back so far (review 10)."""
    rt = rate_hz * freed * M / refill
    return 1.0 if rt == 0 else (1 - math.exp(-rt)) / rt


def volatility():
    print("\nI. Bulk-freed memory is wiped by the rebuild at every challenge. Share in use on average if it is refilled")
    print("   from host at %.0f GB/s (a workload that needs no refill is not affected), by challenge rate" % (R_HOST / 1e9))
    print("%-22s " % "freed, % of image" + " ".join("%7s" % ("%g Hz" % r) for r in (1, 4, 16, 64)))
    for fr in (0.005, 0.01, 0.02, 0.04):
        print("%-22.1f " % (100 * fr) + " ".join("%7.2f" % keep(fr, r) for r in (1, 4, 16, 64)))


# ---------------------------------------------------------------------------------------------------------------
# 5. No deadline: every reply is charged for its excess time over the fastest possible reply
# ---------------------------------------------------------------------------------------------------------------
# A cheater missing a share x at a challenge needs extra time to rebuild it, so x <= g(t - t_floor) with
#   g(e) = [idle-compute rebuilds + host floor + repacking]   (cost no time: charged to every reply)
#        + e x [the dearer of bulk and on-demand rebuild per second] + e x [host slope].
# Challenges arrive as a Poisson process the prover cannot predict, so the mean charge over replies bounds the
# time-averaged missing share, plus a sampling term. A wrong or missing reply is charged the whole image.
READ_BYTES = N * LINE                       # bytes one challenge reads
FLOORS = (("no reply beats the best honest one seen [A, optimistic]", None),   # per role: fastest GPU answer + least transport
          ("measured reads without the fold, 1.607 ms [A]", 1.607e-3),          # [M] accounting_protocol README, section 4
          ("reads at the advertised bandwidth, 1.331 ms [B]", READ_BYTES / BW))


def rebuild_charge(card, excess, phi=1.0):
    """Closed form of best() without the stall term: what cost no time, plus the excess spent on the schedule that
    frees more per second. An upper limit on best()."""
    e = max(0.0, excess)
    od_rate = 0.0 if (card.parts or card.hbm) else card.f / (card.omega() * T_H)
    out = idle_part(card, phi) + e * max(od_rate, card.fb() * card.bulk_rate() / M)
    return min(card.limit(), out)


def charge(card, excess, phi=1.0, with_host=True, repack=0.0):
    """Largest share that can have been missing at a challenge answered `excess` seconds above the floor.
    excess None: no valid reply, the whole image."""
    if excess is None:
        return 1.0
    out = rebuild_charge(card, excess, phi) + repack
    if with_host:
        out += host(excess)
    return min(1.0, out)


def time_average(total, n_expected, alpha=1e-6, theta=None, design=0.02):
    """Upper limit on the time-averaged missing share from the sum of charges over a window in which the schedule
    expects n_expected challenges; exceeded with probability at most alpha, for every prover.

    exp(-theta S + rate * integral (1 - exp(-theta x)) dt) is a martingale for Poisson challenges the prover cannot
    predict, and 1 - exp(-theta x) >= theta x (1 - theta / 2) on [0, 1]. theta must be fixed before the window
    (review C4); by default it is set from a design value of the mean charge, not from the data."""
    L = math.log(1 / alpha)
    if theta is None:
        theta = min(1.0, math.sqrt(2 * L / (design * n_expected)))
    return (total + L / theta) / ((1 - theta / 2) * n_expected)


def charges_table(path):
    import json
    d = json.load(open(path))
    card = dict_card(8, per_layer=True)
    print("\nJ. No deadline: the live demo's own replies, each charged for its excess over a floor. % of the image.")
    print("   Cheater: 8-sparse originals in the layers it compacts, FlatQuant mixer, one rotation per layer.")
    print("   rebuild: idle-compute rebuilds + excess x bulk rate. + host: measured host offload added. + repack: the")
    print("   low end of the repacking estimate added. 24 h: limit on the time average of the last column at 4 Hz,")
    print("   exceeded with probability 1e-6. p99: what one deadline at the 99th percentile of the same replies leaves.")
    print("   Reply times [M] from the demo; curves are this model's. An NVLink peer is not included.")
    for role in ("prefill", "decode"):
        t = [x * 1e-3 for x in d[role]["reply_ms"]]
        g = [x * 1e-3 for x in d[role]["gpu_ms"]]
        n = len(t)
        ts = sorted(t)
        p99 = ts[int(0.99 * (n - 1))]
        best_seen = min(g) + min(a - b for a, b in zip(t, g))
        print("  %s: %d replies, fastest %.3f ms, median %.3f, 99th percentile %.3f, slowest %.3f; fastest GPU answer"
              " + least transport %.3f" % (role, n, ts[0] * 1e3, ts[n // 2] * 1e3, p99 * 1e3, ts[-1] * 1e3, best_seen * 1e3))
        for fname, fl in FLOORS:
            fl = best_seen if fl is None else fl
            below = sum(1 for x in t if x < fl)
            print("    floor: %s; mean excess %.3f ms; replies below the floor: %d" % (fname, (sum(t) / n - fl) * 1e3, below))
            for label, phi in (("compute idle for the whole answer", 1.0), ("compute idle for 0.15 of the answer", 0.15)):
                a = sum(charge(card, x - fl, phi, with_host=False) for x in t) / n
                b = sum(charge(card, x - fl, phi) for x in t) / n
                c = sum(charge(card, x - fl, phi, repack=REPACK[0]) for x in t) / n
                day = time_average(c * 345600, 345600)
                print("      %-36s rebuild %6.3f   + host %6.3f   + repack %6.3f   24 h %6.3f   p99 %6.3f"
                      % (label, 100 * a, 100 * b, 100 * c, 100 * day, 100 * charge(card, p99 - fl, phi, repack=REPACK[0])))


# ---------------------------------------------------------------------------------------------------------------
# 5b. Version 3: the whole image. Each tensor class with the transforms its architecture allows; filler; KV apart.
# ---------------------------------------------------------------------------------------------------------------
FOLD_ALL = LAYERS * FOLD / M        # the 64 folded dictionaries in HBM: paid once by a cheater that uses them


@dataclass
class Part:
    name: str
    share: float              # share of the image
    card: Card
    od: float = None          # share of the image it can rebuild line by line (on-chip limits); None: all of it
    bulk: bool = True         # can be rebuilt in bulk after the nonce
    dicts: bool = False       # needs the 64 folded dictionaries in HBM


def on_chip_layers(k=K_SPARSE):
    """Layers whose folded dictionary fits on chip beside the embedding's and the head's (which pay far more per
    byte of chip: the cheater places them first)."""
    return int((SCRATCH_CHIP - 2 * FOLD) // (FOLD + 2 * N_NEUR * 2 * k))


def image_parts(role, variant="dict"):
    """The live demo's image for one unit. variant 'dict': the 8-sparse dictionary cheater with FlatQuant on the MLP;
    'floor': the MLP replaced by the floor card (whatever inspection misses beyond rank and neuron audits).
    Live KV is left out (not bounded by this model)."""
    n = on_chip_layers()
    parts = [Part("embedding and output head", B_EMB / M, emb_head_card()),
             Part("q and k projections", B_QK / M, qk_card(), dicts=True),
             Part("v and o, layer(s) on chip", n * B_VO / LAYERS / M, vo_card(), bulk=False),
             Part("v and o, other layers", (LAYERS - n) * B_VO / LAYERS / M, vo_card(), od=0.0, dicts=True)]
    if variant == "floor":
        parts.append(Part("MLP (floor card)", B_MLP / M, floor_card()))
    else:
        mlp = dict_card(K_SPARSE, dict_cost=False, name="MLP, FlatQuant")
        parts += [Part("MLP, layer(s) on chip", n * MLP_LAYER / M, mlp, bulk=False),
                  Part("MLP, other layers", (LAYERS - n) * MLP_LAYER / M, mlp, od=0.0, dicts=True)]
    parts.append(Part("filler (bf512)", FILLER_SHARE[role], filler("bf512", 364, 10, 10, "")))
    return parts


def _od_items(parts):
    """Line-by-line options: [part index, share of the image left, x honest read (None: bandwidth route), HBM bytes
    per line, freed share per dropped line]."""
    out = []
    for i, p in enumerate(parts):
        cap = p.share if p.od is None else min(p.share, p.od)
        if cap <= 0:
            continue
        c = p.card
        if c.parts:
            out += [[i, cap * s, c.work(a, b) / (T_H / N), 0.0, c.f] for s, a, b in c.parts]
        elif c.hbm:
            out.append([i, cap, None, c.hbm, c.f])
        else:
            out.append([i, cap, c.omega(), 0.0, c.f])
    return out


def mix_freed(parts, excess, phi=1.0):
    """Largest share freed at a reply `excess` seconds above the floor. With no excess: line-by-line rebuilds in the
    compute (phi of the answer) and the bandwidth (PHI_BW) the answer leaves idle, cheapest first. Then the excess,
    as one time budget, on whichever option frees most per second: bulk rebuild of a part, or more line-by-line
    rebuilds. Fractional knapsack: exact for these linear costs; stalls are not charged (an upper limit)."""
    left = [p.share for p in parts]
    items = _od_items(parts)
    freed = 0.0
    comp, band = phi, PHI_BW * BW * T_H
    for it in sorted([x for x in items if x[2] is not None], key=lambda x: x[2] / x[4]):
        x = min(it[1], left[it[0]], comp / it[2] if it[2] > 0 else float("inf"))
        comp -= x * it[2]
        it[1] -= x
        left[it[0]] -= x
        freed += it[4] * x
    for it in [x for x in items if x[2] is None]:
        x = min(it[1], left[it[0]], band / (N * it[3]))
        band -= x * N * it[3]
        it[1] -= x
        left[it[0]] -= x
        freed += it[4] * x
    e = max(0.0, excess)
    opts = []                 # (freed share per second, dropped share per second, part, item or None)
    for i, p in enumerate(parts):
        if p.bulk:
            opts.append((p.card.fb() * p.card.bulk_rate() / M, p.card.bulk_rate() / M, i, None))
    for it in items:
        if it[2] == 0:
            continue
        rate = 1 / (it[2] * T_H) if it[2] is not None else BW / (N * it[3])     # dropped share per second
        opts.append((it[4] * rate, rate, it[0], it))
    for fr, xr, i, it in sorted(opts, key=lambda o: -o[0]):
        if e <= 0:
            break
        cap = left[i] if it is None else min(left[i], it[1])
        x = min(cap, xr * e)
        if x <= 0:
            continue
        e -= x / xr
        left[i] -= x
        if it is not None:
            it[1] -= x
        freed += fr / xr * x
    return freed


def charge_mix(parts, excess, phi=1.0, with_host=True, repack=0.0):
    """charge() for the whole image: the cheater either leaves the per-layer dictionaries out (and the parts that
    need them) or keeps all 64 in HBM and pays FOLD_ALL once; the better of the two."""
    if excess is None:
        return 1.0
    best_ = mix_freed([p for p in parts if not p.dicts], excess, phi)
    if any(p.dicts for p in parts):
        best_ = max(best_, mix_freed(parts, excess, phi) - FOLD_ALL)
    out = best_ + repack + (host(excess) if with_host else 0.0)
    return min(1.0, out)


def kv_entropy(role):
    """Live KV share, and what entropy coding would free if FP8 KV had the weights' 6.48 bits per code [E]."""
    live = max(0.0, 1 - W_BYTES / M - FILLER_SHARE[role])
    return live, 0.19 * live


def image_table():
    print("\nK. The whole image (version 3): each tensor class with the transforms its architecture allows")
    print("   %d layer(s) of folded dictionary on chip beside the embedding's and the head's; 64 folded dictionaries in"
          " HBM cost %.2f%% of the image, paid once" % (on_chip_layers(), 100 * FOLD_ALL))
    print("%-34s %8s %7s %9s %12s %12s %11s" % ("class", "% image", "freed", "x honest", "no slack, %", "  phi .15, %",
                                              "bulk %/ms"))
    for p in image_parts("decode"):
        c = p.card
        om = "bandwidth" if c.hbm else ("%.2f" % c.omega())
        z1 = 100 * mix_freed([p], 0.0, 1.0)
        z2 = 100 * mix_freed([p], 0.0, 0.15)
        bk = 100 * c.fb() * c.bulk_rate() / M * 1e-3 if p.bulk else float("nan")
        name = p.name + (" [decode]" if p.name.startswith("filler") else "")
        print("%-34s %8.2f %7.3f %9s %12.3f %12.3f %11.2f" % (name, 100 * p.share, c.f, om, z1, z2, bk))
    for role in ("prefill", "decode"):
        live, ent = kv_entropy(role)
        print("   live KV, %s unit: %.1f%% of the image; not bounded here. Entropy coding at the weights' 6.48 bits per"
              " code would free %.1f%% at almost no cost [E]" % (role, 100 * live, 100 * ent))


def image_charges(path):
    import json
    d = json.load(open(path))
    global PINNED
    print("\nL. No deadline, the whole image (version 3): the demo's replies charged as in table J. % of the image.")
    print("   dict: the 8-sparse dictionary cheater wherever it compacts (FlatQuant MLP, one rotation per layer), codes")
    print("   not pinned. pinned: the same with pinned codes (the reviewed assumption). floor: the MLP at the floor card,")
    print("   whatever inspection misses beyond rank and neuron audits. Live KV and an NVLink peer are not included.")
    rows = []
    for role in ("prefill", "decode"):
        t = [x * 1e-3 for x in d[role]["reply_ms"]]
        g = [x * 1e-3 for x in d[role]["gpu_ms"]]
        n = len(t)
        p99 = sorted(t)[int(0.99 * (n - 1))]
        best_seen = min(g) + min(a - b for a, b in zip(t, g))
        print("  %s unit (filler %.1f%% of the image)" % (role, 100 * FILLER_SHARE[role]))
        print("    %-8s %-46s %-6s %8s %8s %8s %8s %8s" % ("variant", "floor", "phi", "rebuild", "+ host", "+ repack",
                                                         "24 h", "p99"))
        for variant in ("dict", "pinned", "floor"):
            PINNED = variant == "pinned"
            parts = image_parts(role, "floor" if variant == "floor" else "dict")
            for fname, fl in FLOORS:
                fl = best_seen if fl is None else fl
                for phi in (1.0, 0.15):
                    a = sum(charge_mix(parts, x - fl, phi, with_host=False) for x in t) / n
                    b = sum(charge_mix(parts, x - fl, phi) for x in t) / n
                    c = sum(charge_mix(parts, x - fl, phi, repack=REPACK[0]) for x in t) / n
                    day = time_average(c * 345600, 345600)
                    q = charge_mix(parts, p99 - fl, phi, repack=REPACK[0])
                    rows.append((role, variant, fname, phi, day))
                    print("    %-8s %-46s %-6.2f %8.3f %8.3f %8.3f %8.3f %8.3f"
                          % (variant, fname[:46], phi, 100 * a, 100 * b, 100 * c, 100 * day, 100 * q))
        PINNED = False
    print("  Bottom line, 24 h column, most favourable (best honest reply seen, compute idle 0.15) to hard limits")
    print("  (reads at the advertised bandwidth, compute idle for the whole answer):")
    for role in ("prefill", "decode"):
        for variant in ("dict", "pinned", "floor"):
            v = [r[4] for r in rows if r[0] == role and r[1] == variant]
            lo = [r[4] for r in rows if r[0] == role and r[1] == variant and r[2] == FLOORS[0][0] and r[3] == 0.15][0]
            hi = [r[4] for r in rows if r[0] == role and r[1] == variant and r[2] == FLOORS[2][0] and r[3] == 1.0][0]
            print("    %-8s %-7s %6.2f%% to %6.2f%%  (range over all rows %.2f-%.2f%%)"
                  % (role, variant, 100 * lo, 100 * hi, 100 * min(v), 100 * max(v)))
        live, ent = kv_entropy(role)
        print("    %-8s plus live KV (not bounded): up to %.1f%% by entropy coding alone [E]" % (role, 100 * ent))


# ---------------------------------------------------------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------------------------------------------------------
# Chart colours: a fixed categorical order, assigned by position in each chart and never cycled.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"


def _axes(plt, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.grid(True, which="minor", color=GRID, linewidth=0.3, alpha=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    return fig, ax


def plots(outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    slack = [i * 0.025e-3 for i in range(1, 81)]                    # 0.025 .. 2 ms
    xs = [s * 1e3 for s in slack]
    ylab = "memory freed undetected, % of the challenged image"
    xlab = "slack: deadline minus honest answer time, ms (honest answer %.3f ms)" % (T_H * 1e3)

    def curve(c, phi):
        return [100 * max(idle_part(c, phi), best(c, 1 + s / T_H, phi, steps=16)) for s in slack]

    # 1. every card, by group: the best mix of both schedules
    groups = (("weights", ("weights", "rotation"), "Weights: memory freed against slack"),
              ("filler", ("filler",), "Verifier filler from a known seed"),
              ("encodings", ("encoding",), "Sloth encodings, strongest costed cheater"),
              ("summary", None, "Memory freed against slack"))
    summary = ("plain E4M3, entropy-coded", "rotation, no neuron mixer", "rotation + block-256 mixer",
               "rotation + FlatQuant", "encoding: S2-64", "encoding: S1-64 + 4 KiB diffusion, pair-sum rebuild",
               "filler: butterfly 32 KiB (bf512)")
    for fname, grp, title in groups:
        fig, ax = _axes(plt, title + (" (hard limits)" if grp is None else " (solid: hard limits; dashed: idle share 0.15)"),
                        xlab, ylab)
        cards = [c for c in CARDS if ((c.name in summary) if grp is None else (c.group in grp))]
        assert len(cards) <= len(PALETTE)
        for c, col in zip(cards, PALETTE):
            ax.plot(xs, curve(c, 1.0), label=c.name, linewidth=2, color=col)
            if grp is not None:                      # dashed: compute free for only 0.15 of the answer
                ax.plot(xs, curve(c, 0.15), linestyle="--", linewidth=1.1, color=col)
        ax.plot(xs, [100 * ceiling(1 + s / T_H) for s in slack], color=INK2, linestyle="-.", linewidth=1,
                label="limit of any rebuild in bulk: slack x HBM bandwidth")
        ax.axhline(100 * HOST_FLOOR, color=INK2, linestyle=":", linewidth=1, label="host offload, measured (0.54%)")
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 100)
        ax.set_xlim(0, 2)
        ax.legend(fontsize=8, loc="lower right", frameon=False, labelcolor=INK)
        sec = ax.secondary_xaxis("top", functions=(lambda s: 1 + s / (T_H * 1e3), lambda d: (d - 1) * T_H * 1e3))
        sec.set_xlabel("deadline / honest answer time", color=INK2, fontsize=9)
        sec.tick_params(colors=INK2, labelsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, fname + ".png"), dpi=140)
        plt.close(fig)

    # 2. the ladder: each defence added, the best rebuild strategy left
    fig, ax = _axes(plt, "Defences added one at a time: the best rebuild strategy left", xlab, ylab)
    fig.set_size_inches(10.6, 5.4)
    for (name, c, phi), col in zip(ladder_rows(), PALETTE):
        ax.plot(xs, curve(c, phi), linewidth=2, color=col, linestyle="--" if phi < 1 else "-", label=name)
    ax.axhline(100 * HOST_FLOOR, color=INK2, linestyle=":", linewidth=1, label="host offload, measured (0.54%):\non top, at no cost in time")
    ax.set_yscale("log")
    ax.set_ylim(5e-2, 150)
    ax.set_xlim(0, 2)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelcolor=INK)
    fig.subplots_adjust(left=0.08, right=0.60, top=0.92, bottom=0.11)
    fig.savefig(os.path.join(outdir, "ladder.png"), dpi=140)
    plt.close(fig)

    # 3. the surviving family: what the cheater frees against the sparsity its originals keep
    ks = [1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 90, 128, 185, 256, 362, 512]
    fig, ax = _axes(plt, "Dictionary-sparse originals against a dense mixer with real coefficients (hard limits)",
                    "k: non-zero dictionary coordinates per original row", ylab)
    for (name, sl), col in zip((("slack 1.00 ms", 1.0e-3), ("slack 0.60 ms", 0.6e-3), ("slack 0.20 ms", 0.2e-3)), PALETTE):
        ys = [100 * max(idle_part(dict_card(k)), best(dict_card(k), 1 + sl / T_H, steps=16)) for k in ks]
        ax.plot(ks, ys, linewidth=2, color=col, marker="o", markersize=4)
        ax.text(ks[-1] * 1.08, ys[-1], name, color=INK, fontsize=8, va="center", clip_on=False)
    ax.axvspan(0.8, 6.5, color=GRID, alpha=0.5, linewidth=0)
    ax.text(0.9, 0.025, "k <= 6: rejected by inspection's ledger\n(if its figures carry over to this challenge)",
            color=INK2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"])
    ax.set_xlim(0.8, 600)
    ax.set_ylim(0.02, 20)
    fig.subplots_adjust(left=0.09, right=0.86, top=0.92, bottom=0.11)
    fig.savefig(os.path.join(outdir, "sparsity.png"), dpi=140)
    plt.close(fig)

    # 4. version 3: the whole image, charged per reply against its excess over the floor. The prefill and decode
    #    units give the same curves: the filler is never the cheaper rebuild, so its share does not enter.
    global PINNED
    ex = [i * 0.02e-3 for i in range(0, 76)]                         # 0 .. 1.5 ms
    fig, ax = _axes(plt, "The whole image: share a cheater can have freed, against a reply's excess time",
                    "reply time minus the fastest possible reply, ms",
                    "share of the image that can have been missing, %")
    fig.set_size_inches(10.6, 5.4)
    for (variant, label), col in zip((("dict", "8-sparse dictionary, FlatQuant MLP"),
                                      ("pinned", "the same, codes pinned (reviewed assumption)"),
                                      ("floor", "floor: anything passing rank and neuron audits")), PALETTE):
        PINNED = variant == "pinned"
        parts = image_parts("decode", "floor" if variant == "floor" else "dict")
        for phi, ls in ((1.0, "-"), (0.15, "--")):
            ys = [100 * charge_mix(parts, x, phi, repack=REPACK[0]) for x in ex]
            ax.plot([x * 1e3 for x in ex], ys, color=col, linestyle=ls, linewidth=2 if phi == 1.0 else 1.3,
                    label="%s;\n  compute idle %s" % (label, "for the whole answer" if phi == 1.0 else "for 0.15 of it"))
    PINNED = False
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 22)
    ax.text(0.02, 0.6, "host offload (0.54%) and repacking (0.37%) included; live KV and an NVLink peer not included;\n"
            "prefill and decode units give the same curves (the filler is never the cheaper rebuild)",
            color=INK2, fontsize=7.5, transform=ax.transData)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelcolor=INK)
    fig.subplots_adjust(left=0.07, right=0.62, top=0.92, bottom=0.11)
    fig.savefig(os.path.join(outdir, "whole_image.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    table()
    closed_form()
    family()
    ladder()
    mixers()
    volatility()
    here = os.path.dirname(os.path.abspath(__file__))
    image_table()
    if os.path.exists(os.path.join(here, "demo_replies.json")):
        charges_table(os.path.join(here, "demo_replies.json"))
        image_charges(os.path.join(here, "demo_replies.json"))
    try:
        plots(os.path.join(here, "plots"))
        print("\nplots written")
    except ImportError:
        print("\n(no matplotlib: plots skipped)", file=sys.stderr)
