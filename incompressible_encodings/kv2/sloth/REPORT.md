# KV round 2, Sloth family: S2-64, S2-64-D4K, S1-64-D4K (referee report)

14 Dec 2026, referee `kv2/sloth`. Theory and CPU checks only; nothing ran on a GPU. Cards: `../../record/kv_round1_journal.json`. Every claim used here was recomputed or is marked as the card's.

## Verdicts

| Card | Verdict | Decisive argument | Kind | The one GPU measurement that settles it |
|---|---|---|---|---|
| **S1-64-D4K** | **survives with changes** (first in the family) | One Sloth layer is hintable: keep 34 of 64 bits and rebuild cheaply (400/400 on CPU). The 4 KiB butterfly applied after the root makes every 128-byte read rebuild all 512 words of its block (CPU: each word reaches all 32 reads). Per byte saved this costs at least S2-64's full drop for any hint cost of 0.25 SM-clocks per word or more, at half of S2-64's encode. Undetected 0.03–0.83% of the image (central 0.19%) at 1.31 T_h. | estimate; the dependency is exact (CPU) | batched 64-bit hint rebuild of one 4 KiB block on the NVL; at 0.8 SM-clocks per word or more it stays at or under the host floor even against the strongest cheater modelled |
| **S2-64** | **survives with changes** (fallback) | 32 roots per 128-byte read make a prover that keeps KV in compact form 6–38× slower than the honest answer with BF16 weights (13–82× with FP8 weights). Plain committed KV gives about 1×. 0.12–1.8% of the image goes undetected at 1.31 T_h (central 0.40%). Needs no block structure and does not rest on the hint price. Risk: honest decode attention ×1.2–3.7 on compute, ×1.5–2.1 on power. | estimate (root cost from SXM pipe rates; NVL clocks, cap and step times measured) | S2-64 decode fused into vLLM's decode attention on the NVL, back to back at the 400 W cap (batch 64 at 1k, batch 1 at 32k). Above ×2 on attention, a batch-64 step costs more than ×1.35. |
| **S2-64-D4K** | **killed** (S1-64-D4K dominates it; held in reserve) | Same block and tail restructuring as S1-64-D4K, at twice the encode cost and 1.5× the decode cost. Its lower undetected saving (0.005–0.11% of the image) buys nothing once S1-64-D4K is at or under the measured host-offload floor (0.54% of the image), which holds for a hint rebuild of at least 0.8 SM-clocks per word (phase-2 estimate 1.0–1.8; 5.0 as built). | estimate | the same hint-rebuild measurement; revive it if the result is below 0.8 SM-clocks per word |

**Addendum (15 Dec 2026).** A cheaper rebuild of one Sloth layer, the pair-sum published by Amodo Design on 8 Dec 2026, changes the arguments behind two of these verdicts (estimates): S1-64-D4K's undetected saving roughly doubles, to S2-64's level, and S2-64-D4K's revival condition is met. S2-64 is not affected. See the addendum at the end.

Terms used throughout:
- **Image**: the challenged layout, 94,304 MiB (98.9 GB) on the NVL (measured, protocol README).
- **T_h**: the honest answer of the accounting chain, 1.863 ms (measured range 1.851–1.875).
- **SM-clock**: one streaming multiprocessor for one cycle; the NVL has 132 SMs.
- **Ω**: the cheater's work for one 128-byte read divided by the honest work for one read. The honest work is T_h spread over 40.55 M reads: 45.9 ps of the whole GPU, or 8.5 SM-clocks at 1.4 GHz.
- **Undetected saving**: the largest fraction of memory a cheater can free while its answer stays within the deadline.
- **3× margin**: problem 4.4 wants a cheater to be at least 3× too slow. I also report the saving that stays under three times the deadline: savings that are caught, but without the margin 4.4 asks for.

**Assumption behind every saving below.** The cheater keeps the plaintext's compact form for free: the model is built to emit compressible KV. The key bound to the plaintext does not prevent this; it only makes the encoded bytes pseudorandom. For honest KV the cheater must also store the compact plaintext:
- honest KV compresses by about 25–30% (estimate), so the saving per unit of work is 0.25–0.30 of the figures below;
- S1-64-D4K's hint saves nothing on honest KV: a 34-bit hint plus at least 70% of the plaintext is more than the 64 stored bits.

## 1. The first question: what each design denies, and against what baseline

**What plain committed KV plus the accounting chain already gives (estimates, `sloth_model.out` section D).**
- **A compact form costs nothing.** The chain folds any bytes. A prover whose KV has a compact form answers a read by decompressing 64 elements: no extra dependent memory read, tens to hundreds of instructions, so Ω ≈ 1. The whole compressible fraction goes undetected:
  - honest BF16 KV: about 25–30% of KV by entropy coding (estimate, not measured on real KV). That is 5.9–7.0% of the image with BF16 weights and 13.8–16.5% with FP8 weights (the KV pool is 23.4% or 55.1% of the image);
  - a model built to be compressible: up to nearly all KV, 21% or 50% of the image.
- **Recomputing from tokens is closed for the honest model, except layer 0.**
  - A dropped slot at layer l needs a forward pass of that token through layers 0..l−1. That is at least 0.31 ms of weight reads for l = 1, 2.45 ms for l = 8, 9.8 ms for l = 32 and 19.3 ms for l = 63, per round that holds such a read. The whole challenge takes 1.86 ms and one round 3.1 µs.
  - Layer 0's K and V depend only on the token, and its K and V projections (21 MB) fit in L2. That is 1.6% of KV, free to drop under plain KV.
- **Floors that do not depend on the encoding (measured, protocol README).**
  - 0.5 GiB answered from pinned host memory adds +1.0–3.3% to the answer and is not caught; 1 GiB is caught. 0.5 GiB is 0.54% of the image.
  - Up to 4 GiB on the NVLink peer is not caught, because the domain challenge is not built. That protocol gap dominates every number here until it is closed.
  - L2 holds about 0.05% of the image.

**What the three cards deny.** Estimates on the NVL for the 128-byte accounting chain (`sloth_model.out` section C):

| | S2-64 | S1-64-D4K (hint cheater) | S2-64-D4K |
|---|---|---|---|
| Work per 128-B KV read | 32 roots: 240–1,024 SM-clocks | 512 hint rebuilds: 256–2,560 SM-clocks, 47% of the block saved | 1,024 roots: 7,680–32,768 SM-clocks |
| Ω (with first-hit caching where it helps) | 22–141 | 11–352 | 344–4,503 |
| All KV in compact form, answer / T_h, BF16 weights | ×6.2–38 | ×6.6–86 (47% of KV saved) | ×167–1,065 |
| The same, FP8 weights | ×13–82 | ×14–198 | ×392–2,492 |
| The same, over a 1.31 T_h deadline (BF16 weights) | ×4.7–29 | ×5.0–66 | ×128–813 |
| Undetected saving, % of the image, central, at 1.10 / 1.31 / 1.40 / 1.91 T_h | 0.17 / 0.40 / 0.50 / 1.07 | 0.09 / 0.19 / 0.23 / 0.47 | 0.01 / 0.03 / 0.04 / 0.08 |
| Same at 1.31 T_h, strongest to weakest cheater | 1.82–0.12 | 0.83–0.03 | 0.11–0.005 |
| Caught, but not with a 3× margin (answer under 3 × 1.31 T_h), central | savings below 3.4% | below 1.4% | below 0.17% |

So each card's margin is far larger than plain KV's. Plain KV gives about ×1 on its compressible fraction. The cards give ×5–2,500 on a full compact form and hold partial savings to 0.005–1.8% of the image.

Two further properties hold for all three:
- **The undetected saving, as a share of the image, does not depend on the KV pool's size.** The cheater's cost scales with the reads that land in dropped bytes, and reads land in proportion to size.
- **The slack in the deadline is the cheater's budget.** The honest answer varies, all measured: up to 1.31× the median between steps, 1.40× at the cap with cut GEMMs, 1.91× uncut. S2-64's central undetected saving grows from 0.17% at 1.10 T_h to 1.07% at 1.91 T_h.

## 2. Inputs and their status

| Input | Value | Status |
|---|---|---|
| Accounting chain | 4,224 lanes × 600 rounds × 16 dependent 128-B reads (40.55 M reads, 5.19 GB). T_h 1.851–1.875 ms, read-only 1.607–1.624 ms. Honest max/median 1.31; serving 1.11–1.40×, uncut up to 1.91× | measured, NVL (protocol README, `chal.py`) |
| Image and KV share | 94,304 MiB. KV pool 22,108 MiB (23.4%) with BF16 weights, 50.76 GiB (55.1%) with FP8 weights | measured, NVL |
| vLLM steps (BF16 weights) | decode, batch 1 at ~1.3k: 20.87 ms; at 30k: 23.17 ms. Batch 32: 23.90 ms. Prefill of 1,024 tokens: 143.2 ms. 8,192-token chunks: 1,233 ms (empty context), 1,634 ms (8k–30k context) | measured, NVL (`baseline/results/vllm_efficiency.json`) |
| Clocks and reads | SM clock up to 1,785 MHz, 840–1,200 MHz back to back at the cap. Read 3.26 TB/s held, 3.67 TB/s burst | measured, NVL |
| Integer pipes | IMAD.WIDE 28.7 per clock per SM; with ALU 40.7; IMAD with ALU 74.5 | measured on the SXM, 7 Dec (7 Dec record) |
| Energy per 32-bit integer op next to the read | 12–18 pJ | SXM (7 Dec record) |
| Idle integer share and catch-up | 0.13–0.21 and 0.2–0.8 (lane chain with 16 reads per round) | SXM (7 Dec record) |
| 64-bit Sloth on the SXM | one root 5.80 µs dependent (1,980 MHz). Hint rebuild in bulk 7.3–7.5× the read (415 GB/s, ~5.0 SM-clocks per word as built; estimate was 1.5–2.6×) | SXM (7 Dec record); both are upper bounds on a cheater's cost |
| Root | 70 modular products (61 squarings + 9 multiplies; card: 76). 15–32 SM-clocks per root | chain: CPU check; SM-clocks: estimate from the card's count at SXM rates |
| SASH sloth64, H200 (verification-arena docs) | bulk decode 61 GB/s (7.6 G roots/s). Dropping 1% of weight pages added 3.3 ms to a 3.8 ms answer, same probe count (4,224 × 1,200 × 8) | measured by SASH (not record) |

**Cheater profiles** (`sloth_model.py`, `PROFILES`):

| Profile | Clock | Root cost (SM-clocks) | Idle share | Catch-up | Per-hit latency | Hint (SM-clocks per word) | Caching |
|---|---|---|---|---|---|---|---|
| Strong | 1.785 GHz | 7.5 | 0.15 | 0.2 | 2.5 µs | 0.5 | first hit, in about 80 MB of unchallenged room |
| Central | 1.4 GHz | 20 | 0.07 | 0.4 | 6 µs | 1.5 | as strong |
| Weak | 1.2 GHz | 32 | 0 | 0.8 | 13 µs | 5.0 | none |

- The strong profile's root cost is half the card's best, for unmeasured FP64 or tensor-pipe help. Its root rate (31 G/s) is at or above what 400 W can feed at 12–18 pJ per operation (18–27 G roots/s).
- SASH's measured 7.6 G roots/s lies between the central (9.2 G/s) and weak (5.0 G/s) profiles.

The answer-time model: honest time, plus work not absorbed by idle integer capacity, plus catch-up × the stall of the most-stalled lane. The stall uses the Poisson maximum, over 4,224 lanes, of the number of rounds that contain a hit. This is the 7 Dec additive model; on the SXM it fitted to about 30%.

## 3. S2-64

### Restated and checked
- **Construction.**
  - Unit: one 64-bit word (4 BF16 values), p = 2^64 − 189. The CPU check confirms p is prime and p ≡ 3 mod 4.
  - σ(y) = y² if y is even, p − y² if y is odd. Values ≥ p are left unchanged.
  - π: two Speck-like ARX rounds on the 32-bit halves.
  - Encode: y = σ⁻¹(π(σ⁻¹(x ⊕ K))), two roots per word. Decode: two squarings and π⁻¹.
  - Card's key: per 16-token chunk, keyed BLAKE3 over (layer, block, nonce, plaintext hash). Per row a Philox pair (S, T) gives K_j = T + S(j+1).
- **CPU checks.** Round trip 6,020/6,020, including 0, p−1, inputs ≥ p and a zero key. An all-zero row gives 16 distinct words.
- **The card's figures that hold:**
  - 316 instructions per byte to encode and 1,264 per root;
  - 32 roots per 128 B;
  - 31–66 GB/s at 1.86 GHz on the SXM;
  - prefill of 2k tokens in 8–17 ms;
  - 0.25–0.55 ms per batch-64 step.
- **Corrections:**
  - The root needs 70 products, not 76 (−8% for both sides).
  - The card's bulk pairing is moot: the accounting chain is now the only challenge.
  - The card's lane-chain free fraction (0.1–0.6%) assumed an idle integer share of 0.6 (the SXM measured 0.007–0.21) and 52 µs of slack. The NVL's deadline slack is 186–745 µs (1.10–1.40 T_h).

### Honest cost on the NVL (estimates)
- **Encode per token written** (256 KiB): 5.2–15.9 µs of the whole GPU at 1.0–1.4 GHz. Charged serially to the measured steps:

  | Step | Added cost |
  |---|---|
  | Prefill, 1,024 tokens | +3.8–11.4% |
  | 8,192-token chunk | +2.6–10.6% |
  | Decode, batch 1 | +0.03–0.08% |
  | Decode, batch 32 | +0.7–2.1% |
  | Decode, batch 64 | +1.3–3.8% |

  - That is 0.5–2.3× the card's own 5% prefill budget.
  - Encoding when a block fills, as the card does, comes in bursts: +2.7–8.1 ms every 16th step on a 23.9 ms batch-32 step.
  - The encode costs 7–35× the protocol's whole commit cost (0.11–0.18% of execute time).
- **Decode inside attention.**
  - Card count 7.4 instructions per byte; mine is 7.1. It is bound by the ALU pipe at a floor of 0.084 SM-clocks per byte.
  - The NVL leaves 0.041–0.072 SM-clocks per byte of read at 1.0–1.785 GHz (the SXM left 0.081).
  - Attention multiplier on compute: ×1.3–2.5 at 1.785 GHz, ×1.7–3.2 at 1.4 GHz, ×2.4–4.5 at 1.0 GHz (the card's counts, optimistic to pessimistic). With my floor and the 0.55–0.6 efficiency the SXM's squaring decode reached: ×1.2–3.7.
  - Power: the decode at the full read rate draws 290–434 W of integer power, on a 400 W card whose read alone sits near the cap. That gives attention ×1.47–2.09 regardless of clock (SXM pJ figures).
- **Whole step**, optimistic / central / pessimistic:

  | Case | Multiplier |
  |---|---|
  | Batch 1, 1k | ×1.002 / 1.007 / 1.015 |
  | Batch 1, 8k | ×1.01 / 1.05 / 1.12 |
  | Batch 1, 32k | ×1.04 / 1.19 / 1.42 |
  | Batch 64, 1k (BF16 weights) | ×1.08 / 1.35 / 1.77 |
  | Batch 64, 3k (FP8 weights; attention is 61% of the step) | ×1.20 / 1.98 / 3.17 |
  | Prefill 2k | ×1.04 / 1.07 / 1.12 |
  | Prefill 16k | ×1.04 / 1.06 / 1.10 |
  | Geometric mean | ×1.05 / 1.16 / 1.33 |

  Batch 64 at 8k or 32k does not fit: the pool holds 88k tokens with BF16 weights and 208k with FP8 weights.
- **In vLLM.**
  - Decode: a per-word transform between the TMA load of a K/V tile and the tensor-core product. The paged layout is unchanged.
  - Prefill: decode the context once per layer into a plain workspace scratch, then run stock FlashAttention (about +0.4%). The scratch is challenged as workspace.
  - Write: one kernel at the end of each step.

### Cheater against the accounting chain (estimates)
- **Per read.**
  - 128 B: 32 roots, 240–1,024 SM-clocks (1.0–6.5 ns of the whole GPU), Ω 22–141.
  - 1 KiB (`chal_kb.py`): 256 roots; the same cost per byte.
  - Dependent latency: two roots in series, 2.5–13 µs (card: 2.6–3.8; the SXM measured 5.8 µs per root as built).
- **Per round**, all KV dropped: 15,844 KV reads × 32 = 507 k roots. That is 16–102 µs of the whole GPU against a 3.1 µs round (×2.35 with FP8 weights).
- **Over 600 rounds**, central profile, BF16 weights:

  | KV dropped | Answer / T_h |
  |---|---|
  | 0.1% | ×1.012 |
  | 1% | ×1.16 |
  | 3% | ×1.58 |
  | 10% | ×3.0 |
  | 100% | ×19.5 |

- **Attacks.**
  - **Algebraic hints.** Two layers without π form one degree-4 map: 50 bits kept, 22% saved (400/400). With π, the same hint recovers 0 of 200. The best partial route computes the inner root and hints the outer layer (400/400); it saves 47% for one root per word, which is 0.267 roots per byte saved against 0.25 for a full drop, so no gain. That nothing beats this is a conjecture: π is not algebraic, but there has been no cryptographic review.
  - **Lattice on partial bits:** the same trade.
  - **Precomputation:** none. The key depends on slot, position and plaintext.
  - **Batching across lanes:** this is the throughput model above; there is no locality to amortise.
  - **L2 and shared memory:** the floor of about 0.05% of the image.
  - **Host link:** the 0.54% floor. A host CPU adds a few percent to the GPU's root rate (128 cores at about 200 ns per root, about 0.6 G/s, against 9–31 G/s; estimate), and its results must cross the link.
  - **Idle workspace:** not available to a cheater here. The protocol challenges workspace through the last-writer map. The only unchallenged room is about 80 MB: L2, the 20 MiB staging buffer and margins.
  - **Pair hub:** does not apply (no chaining).
  - **Recompute from tokens:** worse than a root at every layer except 0.
- **Undetected saving:**
  - at 1.31 T_h: 0.12–1.8% of the image, central 0.40%;
  - central across the deadlines 1.10–1.91 T_h: 0.17–1.07%; up to 4.3% for the strongest cheater at 1.91 T_h;
  - with 1 KiB reads, slightly more (central 2.0% of KV instead of 1.7%).
- **Caught with a 3× margin:** a full drop, by ≥4.7× over a 1.31 T_h deadline even for the strong profile. Partial savings get a 3× margin only above 3.4% of the image (central) or 13% (strong).

### Fit with the protocol
- **Write and records.**
  - Encode every token at the end of its step, all 64 layers, in place, after the record kernel has hashed the plain KV. The key needs that hash anyway. Records stay over plain bytes.
  - A gate goes before the encode kernel. The running step's plain tokens are the version that the layer and gate fix, as the protocol already requires.
- **Key.** Per token: k = keyed BLAKE3(epoch key drawn after the weights root; slot, position, the token's plain KV hash).
  - The slot must be in the key, or identical KV in two slots deduplicates for free.
  - The plaintext hash stops steering: choosing plaintext within the audit's tolerance so that the encoded word compresses. It does not stop a payload hidden in the low bits. That channel does not depend on the encoding and belongs to the audit (round-1 card CK-64 puts it at 9.9% of BF16 KV at 1 ulp; 7 Dec record).
  - Per-slot key material: 32 B, challenged like the digest array.
- **Verifier.**
  - It decodes each opened read (two squarings and π⁻¹ per word; CPU, microseconds) and checks the plain bytes' path to the record. It never computes a root.
  - The key comes from committed data.
  - It sees plaintext, as it already does through the replay.
- **Partial blocks:** none beyond the running step.
- **Stale blocks** keep their encoded bytes, key and record.
- **Prefix caching** shares blocks that are already encoded.
- **Preempted requests** are re-encoded when written again.

### Verdict: survives with changes
1. Per-token encode at the end of each step (no 16-token chunk, no plain tail, no bursts).
2. Per-token key that includes the slot.
3. Records over the plain bytes; the verifier decodes.
4. Drop the bulk pairing and the lane-chain numbers built on an idle share of 0.6 and 52 µs of slack.
5. State the undetected saving against the deadline in µs.
6. Use the 128-byte chain.

Decisive risk: honest attention cost on the NVL. The measurement that settles it is the fused decode attention at the cap.

## 4. S2-64-D4K

### Restated and checked
- **Construction.** S2-64 words, then D: an invertible 8-stage butterfly using SASH's ALT1 pair mix, over 256 units of 16 B. The block is 4 KiB: one KV head's K or V over 16 tokens.
- **CPU checks** (own implementation from SASH's stage code, `sloth_checks.out` section 7):
  - D⁻¹(D(x)) = x;
  - changing any of the 512 input words changes all 32 of the block's 128-byte reads (512/512), so every read needs 1,024 roots.
- **Decode count.** The card says 9.7 instructions per byte. Inverting D costs 3–4 instructions per byte (13–16 operations per 32-byte pair per stage, plus shared-memory exchanges), so the total is 10.1–11.1, with an ALU floor of 0.12–0.13 SM-clocks per byte.

### Honest cost on the NVL (estimates)
- **Encode:** as S2-64 (prefill +2.6–11.5%, batch 64 +1.3–3.9%).
- **Attention:** ×1.6–3.0 at 1.785 GHz, ×2.8–5.3 at 1.0 GHz; ×1.70–2.42 on power.
- **Step:** batch 64 at 1k ×1.14 / 1.44 / 1.93; FP8 batch 64 at 3k ×1.37 / 2.24 / 3.63; geometric mean ×1.07 / 1.19 / 1.38.
- **In vLLM:** a decode tile for one head over 16 tokens is 16 pieces of 256 B at a 2 KiB stride; D⁻¹ runs in shared memory.
- **Plain tail.** The block cannot be sealed before its 16th token, so on average 7.5 tokens per sequence stay plain (1.9 MiB per sequence). That is 120 MiB at 64 sequences (0.13% of the image) and 480 MiB at 256 (0.51%). A cheater whose KV compresses gets it free, and it is larger than this card's whole undetected saving.

### Cheater (estimates)
- **Per read.**
  - 128 B: Ω 709–4,503 on demand, 344–1,168 with first-hit caching (each block is hit 1.68 times per answer). Caching is limited to the ~80 MB of unchallenged room, because workspace is challenged.
  - 1 KiB: in vLLM's token-major layout a read spans 4 heads of one token, so 4 blocks (4,096 roots).
- **Full drop:** ×167–1,065 the honest answer.
- **Undetected:** 0.005–0.11% of the image at 1.31 T_h.

### Verdict: killed (S1-64-D4K dominates it; held in reserve)
- It needs the same restructuring as S1-64-D4K, costs twice the encode and 1.5× the decode, and its extra margin sits below the host floor as soon as S1-64-D4K does.
- Revive it if the hint rebuild measures below 0.8 SM-clocks per word. Then S1-64-D4K's strong-cheater saving (0.83–1.5%) exceeds the floor and this card would be the only one in the family under it.

## 5. S1-64-D4K

### Restated and checked
- **Construction.** One root per word, r = σ⁻¹(x ⊕ K), no π; then s = D(r). Decode: D⁻¹, then σ(r) ⊕ K.
- **What changed since 7 Dec.** BF+S64 was killed on 7 Dec. That design put the butterfly into the keystream before the root, so a read needed only 16 words. Here D comes after the root, so a read needs all 512 roots or hint rebuilds of its block (the CPU check above). Bulk restore, which killed BF+S64, is not asked for, since there is one challenge type. This is not a revival.
- **Hint** (`sloth_checks.out` section 3): keep the rational-reconstruction denominator b (≤32 bits), the root's parity and the sign of a. That is 34 bits and 46.9% saved, 400/400 (card: 35 bits, 45%). The rebuild costs about 6–7 modular products plus an integer square root per word; a root costs 70.
- **Encode:** 160 instructions per byte, half of S2-64. The card holds.
- **Decode count.** The card says 5.9 instructions per byte. Mine, with D⁻¹, is 6.3–7.3, with an ALU floor of 0.069–0.084 SM-clocks per byte. That is the same as S2-64: D⁻¹ adds what the second squaring removes. The honest gain over S2-64 is the encode, not the decode.

### Honest cost on the NVL (estimates)
- **Encode:** prefill +1.4–5.8% (2.7–8.1 µs per token); batch-64 step +0.7–2.0%; bursts at block fill +1.4–4.2 ms.
- **Attention:** with the card's counts ×1.0–1.8 at 1.785 GHz and ×1.7–3.3 at 1.0 GHz; with my count about S2-64's ×1.2–3.7; on power ×1.33–1.87.
- **Step:** geometric mean ×1.01 / 1.09 / 1.21 with the card's counts. With my count it is close to S2-64's ×1.05 / 1.16 / 1.33, less 2–5 points on prefill.

### Cheater (estimates)
- **Per read.** Hint rebuild of the whole block, 512 × 0.5–5.0 SM-clocks: Ω 11–352. Full drop, 512 roots: Ω 172–2,251.
- **What the SXM measurement means.** The phase-2 builder measured the hint at 7.3–7.5× the read (as built). That is an upper bound on the cheater's cost, not a lower bound; the builder's estimate for a tuned kernel was 1.5–2.6× (1.0–1.8 SM-clocks per word).
- **Sensitivity** (strong profile, 1.31 T_h): the undetected saving as a function of the hint rebuild cost. Even at 0.25 it is below S2-64's strong-profile 1.82%. At 0.8 or more it is at or under the 0.54% host floor.

  | Hint rebuild (SM-clocks per word) | Undetected, % of the image |
  |---|---|
  | 0.25 | 1.52 |
  | 0.5 | 0.83 |
  | 1.0 | 0.45 |
  | 1.5 | 0.31 |
  | 5.0 | 0.11 |

- **Full hint over all KV** (47% of KV saved): ×6.6–86 the honest answer.
- **With 1 KiB reads the amplification shrinks.** Per byte read, the hint rebuilds needed are:
  - 128-B reads: 4 (1.9 with caching);
  - 1 KiB reads, D over a head's 16 tokens: 2;
  - 1 KiB reads, D over one token's 4 KiB: 0.5.

  Pair this card with the 128-byte chain.
- **Other attacks.**
  - D's intermediate states are block-sized and nothing is chained, so there is no pair hub.
  - Storing r instead of s saves nothing.
  - Hints on s fail: D is not algebraic over F_p.
  - Mixing hinted and kept words trades linearly.

### Fit with the protocol
As S2-64 (per-token key, records over plain bytes, the verifier decodes), plus a choice for the D unit:
- **(a) D over one token's 4 KiB at one layer**, covering K and V of all 8 heads. No tail beyond the running step. Decode attention then needs one kernel instance to handle all 8 KV heads of a token range, which stock per-head paged attention does not do (RP-64 needs the same).
- **(b) Keep the per-head 16-token block.** Store tail rows as rooted words r (no D), and apply D in place when the block fills: cheap ALU work, no new roots.
  - Stock per-head paged attention is kept.
  - The tail has one-layer protection: the hint saves 47% at about 6 products per word, with no amplification.
  - The verifier derives each block's state (tail or sealed) from the committed write history.

### Verdict: survives with changes
1. Choose the D unit, (a) or (b).
2. Per-token keys that include the slot, and encode at the end of each step.
3. Correct the decode count to 6.3–7.3 instructions per byte.
4. Use the 128-byte chain only.
5. In the analysis, bound caching by the ~80 MB of unchallenged room.
6. Measure the hint rebuild on the NVL.

## 6. Findings beyond these cards
1. **Integer decode inside attention is power-bound on the NVL.** 6–11 integer operations per byte at the full read rate draw 230–570 W (SXM pJ figures) on a 400 W card. Attention therefore costs ×1.3–2.4 from power alone. The keystream designs face the same bound.
2. **The slack sets the undetected saving for encodings that work word by word.** Per-step deadlines would let the witness use about 1.10 T_h when nothing runs. That cuts S2-64's central undetected saving about sixfold (1.07% at 1.91 T_h to 0.17% at 1.10 T_h). This holds for any encoding.
3. **For prefill-heavy serving, the encode matters more than the decode.** A two-root encode is 2.6–11% of a measured prefill step; a one-root encode is half of that.
4. **Keys must include the slot**, or equal KV in two slots deduplicates under any deterministic encoding.
5. **Ω per read overstates protection** unless deadline slack, the measured idle integer share and the unchallenged room are included. Report the undetected saving against a deadline in µs.

## 7. Open measurements (GPU; none run here)
1. Fused decode attention with the S2-64 decode, and with D⁻¹ plus one squaring for S1-64-D4K, on the NVL back to back at the cap (batch 64 at 1k, batch 1 at 32k), against the same kernel without decode.
2. Batched 64-bit hint rebuild of a 4 KiB block on the NVL (Montgomery batch inversion, exact square root on the FP64 pipe). Threshold: 0.8 SM-clocks per word.
3. 64-bit root throughput on every pipe at the cap, and its dependent latency.
4. The accounting chain with injected regeneration work and stalls on the NVL (idle integer share and catch-up).
5. Not a GPU job: the entropy of real Qwen3-32B BF16 KV under a random-access code.

## 8. Files
- `sloth_checks.py`, `sloth_checks.out` (CPU checks):
  - field facts and the root's addition chain;
  - S2 round trip;
  - the d = 2 hint (34 bits, 400/400) and the d = 4 hint (50 bits);
  - failure of the hint with π (0/200);
  - the inner-root plus outer-hint route;
  - D's invertibility and word dependency (512/512).
- `sloth_model.py`, `sloth_model.out` (cost model, inputs labelled measured NVL, measured SXM, computed or estimated):
  - honest encode and decode against measured vLLM steps;
  - attention on compute and on power;
  - cheater per read, per round and over 600 rounds;
  - undetected saving by deadline, 1 KiB reads, hint sensitivity, baselines.
- Section 9 of `sloth_checks.py` and C7 of `sloth_model.py` belong to the addendum below.

Both run with `CUDA_VISIBLE_DEVICES="" python3 -I <script>`, standard library only.

## Addendum (15 Dec 2026): the pair-sum rebuild
**Credit.** The attack is from "Sloth-encoded data compresses 2× when the plaintext is known" (Amodo Design Team,
Amodo Design Notes, 8 Dec 2026, https://amododesign.com/notes/memory-accounting-encoding-attack/), an update to their
note "Memory Accounting" (24 Nov 2026, https://amododesign.com/notes/2026-11-24-memory-accounting/). Amodo's note says
that a reader of that post found it. It was written against Amodo's own encoding, one Sloth root over p = 2⁸⁹ − 1;
this addendum applies it to the cards here.

**The attack.** A cheater that knows the plaintext and the key knows each root's square: σ(c) = q means c² = q for an
even c and −q for an odd one. It keeps only s = c₁ + c₂ for each pair of words, plus the two parity bits. Then
c₁ − c₂ = (c₁² − c₂²)/s, so both roots come back without a square root. With Montgomery's batch inversion, one
inversion serves a whole block.

**Checked on CPU** (`sloth_checks.out`, section 9):
- One Sloth layer over p = 2⁶⁴ − 189: 20,000 of 20,000 pairs rebuilt. Without the parity bits, exactly one guess
  passes the squaring check in 20,000 of 20,000, so they can be dropped at the price of up to four tries.
- Kept: 66 of 128 bits per pair, 48.4% saved (50.0% with the parity guessed). The 34-bit hint of section 5 saves
  46.9%.
- A 4 KiB block (512 words) is rebuilt exactly with 1,107 modular products, 2.162 per word, its one inversion
  included. The 34-bit hint costs 6–7 products plus an integer square root per word; a root costs 70.
- S2-64: the outer layer's square is π of the inner root, not the plaintext. Using q = x XOR k rebuilds 0 of 2,000;
  with the inner roots computed, 2,000 of 2,000. Per byte saved, this route costs 0.266 roots against 0.250 for a
  full drop: no gain, as for the 34-bit hint (section 3).

**Effect on the cards** (`sloth_model.out`, C1, C3 and C7; estimates, with the cost of one modular product taken as
a root's cost / 70):
- Rebuild per word: 0.23 / 0.62 / 0.99 SM-clocks (strong / central / weak profile), against 0.50 / 1.50 / 5.00 for the
  34-bit hint.
- **S1-64-D4K.** Undetected saving at 1.31 T_h, BF16 layout: 1.67% / 0.38% / 0.11% of the image, against 0.83% /
  0.19% / 0.03% with the 34-bit hint. S2-64 gives 1.82% / 0.40% / 0.12%. The card loses its security advantage over
  S2-64; what remains is its lower decode and encode cost.
- **S2-64-D4K.** Section 4 revives it if a hint rebuild costs less than 0.8 SM-clocks per word. The pair-sum's
  estimate is below that in the strong and central profiles, so the condition is met (estimate; measurement 2 of
  section 7, done with the pair-sum, settles it). The pair-sum does not help against this card: like S2-64, it has π
  between its roots.
- **S2-64.** Not affected.
- **Honest KV.** As with the 34-bit hint, a cheater that must also keep the compact plaintext saves nothing: 33 bits
  per word plus at least 70% of the plaintext is more than the 64 stored bits.
