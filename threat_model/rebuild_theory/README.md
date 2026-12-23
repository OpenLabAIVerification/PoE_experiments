# Rebuilt data against time: what a rebuilding cheater can still free, and its best strategy

Status: version 3.1, 19 Dec 2026, with the gaps of 22 Dec listed below. CPU arithmetic only. Nothing here was
measured except the demo's reply times and layout, which are copied in. Limits are counted operations at the
hardware's peak rates, plus the assumptions in "What rests on what". Labels: [M] measured (source named), [B] bound
(counted at peak rates), [E] estimate, [A] assumption. Every number is printed by `model.py` (`model.out`). Version
history at the end. The wider threat model this belongs to is [`../README.md`](../README.md).

**Known gaps, added 22 Dec 2026** (not yet worked into the model or the tables; `../README.md`, section 7):
- Codes that are not pinned cost more than the rise in f counted here. A cheater can commit coarser codes on a keyed
  sub-grid and store them bit-packed: one bit of every 8-bit code at twice the rounding step, with no rebuild work.
  Every path that relies on a transform alone needs pinned codes, or an encoding applied after the prover's last
  lossy step.
- The idle share of 0.15 was the integer units', measured on the H100 SXM lane chain. A cheater that rebuilds in FP64
  or on tensor cores is not bound by it. Quote only the columns with compute idle for the whole answer until the share
  is measured on the H100 NVL.

## Question
Rotation, inspection and the timed challenge are meant to work together. Taken as one system, which cheaters
survive all three, and how much memory does the best of them free per unit of time? Start from a fixed set:
- one rotation per layer, with a dense mixer on the neuron side;
- the lane chain's 128-byte reads;
- today's inspection.

Restart from better defences where the analysis finds them.

## Answer in short
1. **The bound that holds whatever inspection misses** (section 2) needs three things:
   - dense random transforms on both sides of a tensor, chosen after the weights are fixed;
   - a rank audit;
   - an audit for zero, duplicate and near-zero neurons.

   Then rebuilding one 128-byte line costs at least about 13.5 honest reads, because the line is a dense vector
   (as long as the rank) times 128 columns of a fresh matrix. Rebuilding in bulk is capped by the HBM write speed:
   4.1% of the image per ms. Nothing else about the weights' structure is assumed.
2. **That covers the MLP only.** The tensors the architecture lets us mix on one side only can be rebuilt almost
   for free by a cheater that makes them sparse in a secret dictionary (section 3):
   - embedding table and output head: 3.3% of the image;
   - q and k projections: 3.2%;
   - v and o projections, which only get a 128-wide mixer per head: 3.2%.
3. **Nothing pins the committed codes to one reference computation.** The verifier never sees the originals, so a
   cheater commits whatever its own rebuild yields and stores no corrections. Its freed share per compacted row
   rises from 0.851 to 0.997.
4. **The bottom line on the live demo's own replies**, time-averaged, excluding live KV (section 4):

   | Cheater | Prefill unit | Decode unit |
   |---|---|---|
   | 8-sparse dictionary cheater | 7.6–10.3% | 7.1–10.0% |
   | Floor, whatever inspection misses | 8.7–17.5% | 8.1–17.0% |

   Each range runs from the most favourable assumptions to hard limits. Version 2 said 1.5–3.5%, because it treated
   the whole image as MLP weights with pinned codes.
5. **What else stays open:**
   - Live KV is not bounded here. If FP8 KV entropy-codes like the weights do (6.48 bits per code), that alone frees
     1.2% (prefill) or 9.9% (decode) of the image at almost no cost [E].
   - An NVLink peer adds 4.5% until the whole NVLink domain is challenged with one nonce.
6. **What to change** (section 6):
   - Move the embedding table to the host.
   - Protect the output head and q/k some other way (an encoding), or count them.
   - Close KV (per-token noise or an encoding).
   - Shrink the gap between an honest reply and the fastest possible one.

## 1. Setting and the charge rule
A cheater drops part of the challenged image, of size M, and rebuilds what a challenge needs. There are two ways:
- **line by line**: rebuild each dropped line a read lands on, inside the round that reads it;
- **in bulk**: after the nonce arrives, rebuild what it dropped into the freed memory.

Each address in the lane chain depends on the data just read. So which lines a challenge reads is known only in the
round that reads them, and no line can be rebuilt ahead of its read except by rebuilding everything in bulk.

Each defence is a card with three counted numbers:
- **f**: the share of a dropped line that is really freed.
- **Ω**: the work to rebuild one line, over the honest read of one line (47.9 ps of the whole GPU).
- **R**: the bulk rebuild rate. It is at most BW / (2 − f), because a bulk rebuild reads what was kept and writes
  the line.

Two more inputs come from the setting:
- **φ**: the share of the honest answer during which compute is free. 1 is the hard limit; 0.15 is the idle share
  measured on the H100 SXM.
- **excess**: a reply's time above the fastest possible reply.

    freed(excess) ≤ f·φ/Ω  +  excess × (the larger of f/(Ω·T_h) and f·R/M)

**The rule has no deadline. Every reply is charged for its excess time instead.**
- A reply that took t can have had at most freed(t − t₀) missing, where t₀ is the fastest possible correct reply.
- Routes that cost no time are charged to every reply: line-by-line rebuilds in idle compute or idle bandwidth,
  host offload (0.54%, measured at 19–62 µs of delay [M]) and lossless repacking (0.37–0.71% [E]).
- A wrong or missing reply is charged the whole image.

Challenges arrive as a Poisson process the prover cannot predict. So the mean charge bounds the time-averaged
missing share, plus a sampling term that is fixed before the window (`time_average()`). This rule also replaces the
choice of a deadline and its percentile allowance.

## 2. What holds whatever inspection misses
**In bulk:** HBM writes at most 3.9 TB/s, which is 4.1% of the image per ms [B].
- This limits only the bulk schedule, not the cheater: a cheater never has to write lines nobody reads.
- Whatever it hasn't written must be produced line by line inside the round that reads it.
- So the bound rests on the line-by-line cost.

**Line by line:** take a tensor with a dense transform on each side, chosen after the weights are fixed. A committed
line is m_rᵀ·W·Qᵀ restricted to 128 columns: m_r is one column of the neuron mixer, Q the residual rotation.
- **(a) Coordinates:** the cheater first forms the row's coordinates in its own basis, c = m_rᵀ·A for W = A·D.
- **(b) Dense step:** then it contracts c with 128 columns of the folded transform (Q·D). That costs (number of
  coordinates) × 128 multiply-adds.

Hidden structure can cut step (a). A secret dictionary does: 204,800 adds instead of a dense product, and no audit
sees it. Step (b) can't fall below the rank, because the coordinates span the row space.
- **Why the rank:** refactoring each 128-column block separately after the rotation is known still leaves an inner
  dimension equal to the rank.
- **What the rank audit catches:** rank is the same in every basis, so a secret basis can't hide low rank.

On the neuron side, unused parts of the mixer (dead or duplicate neurons) don't lower the rank: a 25,600-neuron
layer has rank at most 5,120 anyway. But the elementwise nonlinearity pins the neuron basis, so a sparsity audit on
the untransformed weights sees them. Inspection knows the transforms and can undo them inside its proof.

**What can be hidden on step (b):** the committed codes aren't pinned. So the cheater can skip the smallest
coordinates and commit the result, making the error part of its model.
- With dense random transforms the coordinates are close to Gaussian.
- Skipping coordinates until the added error equals FP8 rounding noise (0.07–0.13% of the energy) saves 11–14% of
  step (b) [E; `SKIP` = 0.12].
- Approximations by sampling fail: each output is a sum with heavy cancellation, so the sampling error exceeds the
  weight itself.
- How much error a layer tolerates is measurable, and it limits this shortcut.

**The floor card:** f = 1, 5,120 × 128 × 0.88 FP8 multiply-adds per line, which is Ω 13.5, and bulk at 3.9 TB/s.
- With no excess it frees 7.4% (all compute idle) or 1.1% (idle share 0.15).
- In bulk it frees 4.13% per ms.
- No on-chip limit is credited. Per-layer rotations would raise the cost outside the layers whose folded transform
  fits on chip.
- This is a defensible argument, not a proof. Lower bounds on time against stored space for matrix–vector products
  might make it one; I haven't checked whether their model of computation fits.

**Where the floor does not apply:** tensors with a transform on one side only (section 3). Without a dense mixer on
the other side, c stays k-sparse and step (b) is k × 128.

## 3. The whole image: tensor classes and the transforms each allows
Layout of the live demo [M] (`../../accounting_protocol/`, live results, `setup_memory`):
- weights 34.3 GB, 36.3% of M;
- KV pool 51.5 GB;
- pad 8.6 GB.

KV pool not in use is filler, as is the pad. That makes the filler 57.5% of the image on the prefill unit and 11.6%
on the decode unit [M, `../../accounting_protocol/reset_lab/`], and leaves live KV at 6.2% and 52.1%.

The table is `model.out` table K, for the dictionary cheater with codes not pinned. φ is the idle compute share
during the answer.

| Class | Share of image | Allowed transforms | Rebuild work per line, × honest read | Freed with no excess (φ 1 / φ 0.15), % | Bulk, % per ms |
|---|---|---|---|---|---|
| Embedding table and output head (BF16) | 3.29 | residual rotation only (vocabulary side fixed); one basis each, so the folded dictionary sits on chip | 0.18 | 3.29 / 3.29 | 4.12 |
| q and k projections | 3.20 | residual rotation only (RoPE and the per-head q/k norms fix the head side) | bandwidth: 8 slices of the folded dictionary from HBM instead of 1 read | 3.19 / 3.19 | 4.10 |
| v and o projections | 3.20 | residual rotation; one 128 × 128 mixer per head | 0.71 (only in the layer whose dictionary is on chip) | 0.05 / 0.05 | 4.10 |
| MLP (gate, up, down) | 26.6 | rotation per layer; dense FlatQuant mixer on the neuron side | 142 (only in the layer on chip) | 0.42 / 0.11 | 2.94 |
| Filler, 32 KiB butterfly | 57.5 / 11.6 | verifier's keyed generator | 169 | 0.59 / 0.09 | 0.30 |
| Live KV | 6.2 / 52.1 | none | not modelled | — | — |

Notes:
- **On chip:** 93 MB [M] holds the embedding's and the head's folded dictionaries plus one layer's.
- **Paying for the per-layer dictionaries:** a cheater that uses them keeps all 64 in HBM, 1.78% of the image, paid
  once. The model takes the better of using them or not.
- **The q/k route needs no compute:** 1.16 GB of extra reads fit the bandwidth an honest answer leaves idle (2.39 GB
  at 3.9 TB/s; about 1.07 GB at the 3.23 TB/s the read-only chain reaches [M]).
- **Embedding and head are nearly free:** 1.3 M lines a challenge at 0.18 honest reads each, about 11 µs of GPU time.

## 4. The bottom line on the demo's replies
These are the 1,502 replies of the live demo [M] (`demo_replies.json`), each charged for its excess over a floor.
`model.out` table L gives each row; the plot is `plots/whole_image.png`.

The floor t₀ (the fastest possible reply) is an assumption, taken three ways:
1. no reply beats the best honest one seen (the fastest GPU answer plus the least transport) [A, optimistic];
2. the measured reads without the fold, 1.607 ms [A];
3. the reads at the advertised bandwidth, 1.331 ms [B].

The figure shown is the 24 h time average at 4 Hz, exceeded with probability 10⁻⁶, % of the image.

| Variant | Prefill: favourable → hard limits | Decode: favourable → hard limits |
|---|---|---|
| 8-sparse dictionary cheater where it compacts; codes not pinned | 7.6 → 10.3 | 7.1 → 10.0 |
| The same with codes pinned (the assumption the review checked) | 6.2 → 8.3 | 5.8 → 8.1 |
| Floor: MLP at the floor card, whatever inspection misses beyond rank and neuron audits | 8.7 → 17.5 | 8.1 → 17.0 |
| MLP weights only, codes not pinned (version 2's scope; table J) | 2.2 → 4.4 | 1.9 → 4.1 |
| Not included: live KV by entropy coding alone [E] | +1.2 | +9.9 |
| Not included: an NVLink peer, until the whole domain is challenged | +4.5 | +4.5 |

"Favourable" means floor 1 with compute idle for 0.15 of the answer. "Hard limits" means floor 3 with compute idle
for the whole answer.

What makes up the favourable decode figure for the dictionary cheater (7.1%):

| Term | % of the image |
|---|---|
| Embedding table and head | 3.3 |
| q/k | 3.2 |
| Less the 64 folded dictionaries | −1.8 |
| Bulk rebuild in the mean excess of 0.25 ms (v/o first, then MLP) | 1.0 |
| Host offload | 0.6 |
| Repacking | 0.4 |
| On-chip layer, plus the sampling term | small |

The prefill and decode units give the same curves against excess: the filler is never the cheaper rebuild, so its
share doesn't enter. They differ only through their reply times.

## 5. Per-card results (tables A–I)
These are each defence alone, as if the whole image were that card. Hard limits; % of the image; codes not pinned.

| Design (`model.out` table H, `plots/ladder.png`) | No slack | 0.6 ms | 1.0 ms | % per ms |
|---|---|---|---|---|
| No transform, or rotation alone | 99.7 | 99.7 | 99.7 | — |
| + block-256 mixer | 41.8 | 46.8 | 50.2 | 8.4 |
| + Hadamard mixer with signs (bit-sliced coordinates, Ω 27; capped by on-chip tables) | 2.7 | 5.1 | 6.7 | 4.0 |
| + dense mixer with real coefficients (FlatQuant), k = 8 | 0.70 | 2.38 | 3.57 | 3.0 |
| + one rotation per layer | 0.70 | 2.27 | 3.38 | 2.8 |
| the same, compute idle for 0.15 of the answer | 0.11 | 1.72 | 2.79 | 2.7 |
| open: Kronecker-factored coefficients (inspection not checked) | 1.37 | 3.06 | 4.25 | 3.0 |

Neuron-side mixers by online cost (`model.out` table H2, version 3.1). c is the online multiply-adds per hidden element;
the extra honest MLP compute is c / d, counted, not measured.

| Mixer | c | Extra honest MLP compute | No slack | 0.6 ms | 1.0 ms | % per ms |
|---|---|---|---|---|---|---|
| Hadamard, random signs | 132 | 2.6% | 2.73 | 5.13 | 6.73 | 4.10 |
| Hadamard, real gains (up exposed by the up/down rescaling) | 132 | 2.6% | 2.92 | 5.39 | 7.03 | 4.10 |
| Two Hadamards, real gains between | 264 | 5.2% | 0.70 | 2.74 | 4.18 | 3.57 |
| Real Kronecker, 4 factors (16 × 16 × 10 × 10) | 52 | 1.0% | 0.70 | 3.05 | 4.71 | 4.10 |
| Real Kronecker, 3 factors (32 × 32 × 25) | 89 | 1.7% | 0.70 | 3.05 | 4.71 | 4.10 |
| Real Kronecker, 2 factors (160 × 160), FlatQuant | 320 | 6.2% | 0.70 | 2.38 | 3.57 | 2.94 |
| Full Haar mixer | 25,600 | 500% | 0.70 | 0.91 | 1.06 | 0.04 |

The real-gains row sits slightly above the signs row only because the model prices it by its two-part route (no
stall term; leftover time spent on fully priced lines); in substance the two are the same.

Other defences on the same axes (`model.out` tables A–F). Ω is the rebuild work per line over the honest read.

| Card | f | Ω | No slack, % | Bulk, % per ms |
|---|---|---|---|---|
| Filler, one hash per cell | 1 | 0.93 | 100 | 3.04 |
| Filler, butterfly 32 KiB (adopted) | 1 | 169 | 0.59 | 0.30 |
| Filler, stacked butterfly 32 KiB | 1 | 322 | 0.31 | 0.16 |
| Encoding S2-64 (referees' strongest cheater) [E] | 1 | 21 | 4.7 | 0.13 |
| Encoding S2-64 + 4 KiB diffusion [E] | 1 | 320 | 0.31 | 0.13 |
| Encoding S1-64 + 4 KiB diffusion, pair-sum rebuild [E] | 0.48 | 4.9 | 9.8 | 1.32 |
| Floor card (section 2) | 1 | 13.5 | 7.4 | 4.13 |

Readings:
1. **Hadamard against FlatQuant:**
   - In bulk, Hadamard is about a third cheaper to rebuild, and both run near the HBM write limit.
   - Line by line, random signs allow coordinates by popcounts: 38,400 instructions per row against FlatQuant's
     204,800.
   - Random real gains in place of signs do **not** remove that (version 3.1; this reading said they did before).
     The MLP has a symmetry: scaling neuron m's up row by s and its down column by 1/s leaves the model unchanged.
     The gains make every coefficient's size a row factor times a column factor (g2_i · g1_m). The cheater absorbs
     g1 into its own up weights, so the committed up tensor has coefficients of one size per row again, and g2 is
     applied after the count. Gate (behind SiLU) and down (which then carries both gains) stay at one add per
     non-zero. That still exposes 64 tensors, more than the about 20 whose tables fit on chip, so the on-chip cap
     binds as with signs (table H2).
   - Any mixer whose coefficient sizes split into a row factor times a column factor is exposed the same way. A
     Kronecker product of random real factors is not, and neither are two Hadamards with real gains between them.
2. **Block mixers are weak.** `down` lines run along the neuron side unless `down` is committed neuron-major, and then
   a block of b neurons costs only b × 128 multiply-adds.
3. **k = 8 is near the cheater's optimum for bulk** (table G, `plots/sparsity.png`). Output quality does not bound k:
   the cheater needs only the few tensors it wants to free to be sparse.
4. **Bulk-freed memory is wiped at every challenge** (table I). At 4 Hz with a host refill this takes 7–13% off the
   bulk figures, and nothing off a workload that needs no refill.

## 6. Defences this suggests
- **Move the embedding table to the host.** Inference reads one row per token, so the honest cost is a few KB of
  PCIe per token. Its 1.6% of the image becomes filler.
- **The output head and q/k can't be mixed on their second side.** Options:
  - an incompressible encoding on just these tensors (about 4.8% of the image), whose decoding cost lands on every
    pass over them;
  - or count them.
- **Pinning the codes** removes the 17% rise in f. It would need committed originals and a proof that the committed
  tensor is their canonical rounding, which is about the size of the weights-link proof over all weights (an
  estimated 1,430 CPU-hours per rotation epoch). It is probably not worth it.
- **KV:** per-run, per-token noise the prover doesn't choose overwrites sparse structure but not dense, predictable
  structure (`../README.md`, section 5). An encoding is the other route. On the decode unit this is the largest
  open term.
- **The gap between an honest reply and the fastest possible one** sets every bulk term. Two levers:
  - bring the honest kernel closer to the floor;
  - argue the floor itself.
- **Measure the idle share on the NVL.** The floor variant spans 8 to 17% almost entirely through φ.
- **Free fixes the review found:** commit `down` neuron-major; challenge every GPU of the NVLink domain with one
  nonce; flag replies below the floor. (The review's fourth, real gains in any Hadamard mixer, does not work: see
  reading 1 of section 5.)
- **Neuron-side mixer: a Kronecker product of three or four random real factors** (table H2). Line by line it costs
  the cheater as much as any real mixer, full Haar included. In bulk it lets the cheater rebuild at the HBM write
  limit, where FlatQuant's two 160 × 160 factors hold it to 2.9% per ms. Its online cost is 52–89 multiply-adds per
  element against FlatQuant's 320: about +1.0–1.7% MLP compute instead of +6.2% (counted, not measured). Draw the
  factors from verifier randomness, not learned. Keep the residual side one full Haar rotation: it is free, and the
  dense step of every line runs against it.

## What rests on what
- **Counted at peak rates [B]:**
  - 128 instructions per SM and clock;
  - FP8 tensor cores at the chip's 989.5 TFLOP/s scaled to 1,785 MHz, for any shape;
  - 3.9 TB/s;
  - perfect overlap.

  On-chip traffic, energy and the 400 W cap are not charged. All of these favour the cheater.
- **Assumed [A]:**
  - the honest-reply floors above;
  - no cheaper line rebuild than the floor card for tensors with dense transforms on both sides (section 2: an
    argument, not a proof);
  - rank and neuron audits are part of inspection;
  - the attack cards (dictionary, block, Hadamard, one-sided) are the cheapest known, not proven cheapest.
- **Estimates [E]:**
  - the skipped share of the dense step (11–14%);
  - the encodings' cards;
  - repacking;
  - KV's entropy, taken as equal to the weights'.
- **Measured [M]:**
  - the layout, the demo's reply times, the challenge time T_h and on-chip sizes;
  - host offload;
  - correction bits (they matter only if the codes are pinned).
- **Not covered:**
  - live KV and hidden rows;
  - an NVLink peer;
  - stalls of the honest prover, which are charged as excess like anything else;
  - models other than Qwen3-32B.

## Lemma: a dense mixer destroys sparsity in the dictionary
Let W = A·D, with A an n × d' matrix. Let row i of the mixer U have no zero entry and be in general position. This
holds with probability 1 for a Haar matrix and for a Kronecker product of two Haar matrices. It holds for Hadamard
with a random permutation and signs unless signed sums cancel exactly. Then coordinate c of row i of U·A is zero only
if column c of A is zero. So a mixed row has as many non-zero dictionary coordinates as A has non-zero columns: all
of them, for a full-rank original.

Proof: the coordinate is Σ_k U[i,k]·A[k,c], a linear form in row i of U. A non-zero linear form vanishes only on a
set of measure zero. ∎

## Defences considered and rejected
- **A larger mixer to slow the bulk rebuild.** The honest side pays m per activation and the cheater m per weight.
  But bringing the bulk rate down to 300 GB/s needs m ≈ 2,800, which is +55% on every MLP pass.
- **A dither on the codes that is slow to generate.** Without pinned codes the cheater simply commits its own codes.
- **Certifying that no sparse vector lies in a tensor's column space.** An overcomplete dictionary avoids it at no
  cost.
- **Counting exactly orthogonal neuron pairs.** A non-orthogonal dictionary avoids it at no cost.

## Version history
- **Version 1 (19 Dec, night).** Bottom line 0.2–1.6%. It was withdrawn after an independent review, which is not
  shipped here.
- **Version 2 (19 Dec, 05:30 CET), after the review:**
  - output quality does not bound k;
  - one rotation per layer keeps the line-by-line route (one 26 MB dictionary fits on chip);
  - block-256 is about 32%, not 5–7%;
  - Hadamard with signs is 27× the honest read, not 142×;
  - routes that cost no time are charged to every reply;
  - corrections 1.17 bits per code, not 1.94;
  - two multiply-adds per packed instruction;
  - tensor rate +6.8%;
  - the stacked butterfly's and the encodings' block costs;
  - the sampling bound's parameter fixed in advance.

  Bottom line 1.5–3.5%, for MLP weights only.
- **Version 3 (19 Dec, morning):**
  - the whole image by tensor class (embedding/head, q/k, v/o, MLP, filler; live KV reported apart);
  - codes not pinned, so no stored corrections;
  - the bound that holds whatever inspection misses (section 2) in place of the write ceiling as the main
    statement;
  - the per-layer on-chip cap counts a layer's MLP bytes (version 2 used 1/64 of the image; at hard limits the
    figures don't change).
- **Version 3.1 (19 Dec, evening):**
  - real gains on a Hadamard mixer do not remove the bit-sliced route (the MLP's up/down rescaling undoes them on
    up); the review's "free fix" withdrawn;
  - table H2: neuron-side mixers by online cost, with Kronecker products of three and four random real factors
    and two Hadamards with gains between. Nothing else changed.

## Files
- `model.py`: cards, schedules, tables A–L, the whole-image calculation (`image_parts`, `mix_freed`,
  `charge_mix`), plots.
- `model.out`: the tables.
- `test_model.py`: checks against `../../accounting_protocol/reset_lab/`, the encodings' cost model and the review's recomputed figures (under
  pinned codes), plus version 3's properties.
- `demo_replies.json`: the live demo's reply times, copied unchanged.
- `plots/`: `whole_image.png` (version 3), `ladder.png`, `sparsity.png`, `weights.png`, `filler.png`,
  `encodings.png`, `summary.png`.
