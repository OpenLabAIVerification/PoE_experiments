# KV round 2, keystream family: KVT-12, KVT-C, KV-CFB-2L (referee report)

14 Dec 2026. Theory only: no GPU was used, Python ran on the CPU, and no code from `record/` was run. Every number is tagged **measured** (with where), **estimated**, or **bound**. A bound is a hard limit: the spec issue rate, the max clock, or the advertised bandwidth.

## Verdicts

| Card | Verdict | Decisive argument | Basis | Measurement that settles it |
|---|---|---|---|---|
| **KVT-12**: 64 KiB page (16 tokens × 8 KV heads × K and V of one layer), 12-stage butterfly pad | Survives with changes | The pad does not depend on the data, so making KV compressible gains nothing the cheater can keep through a challenge. Each dropped 128-B probe costs a 91.4k-op rebuild (recounted), Ω ≥ 66 (bound) on the 128-B chain. Plain committed KV leaves 17.6–48% free at ×1.0; KVT-12 makes anything above 3.5% (bound) or 1.0–1.9% (estimate) at least 3.3× too slow. Changes: section 3.5. Open risk: decode on the NVL already runs at the 400 W cap (measured), so 4.6 int ops/B make attention ×1.34–1.79 (estimate). | Security: bound, assuming ideal mixes, with the measured chain time. Cost: estimate. | Streaming read at the 400 W cap plus 4.6 mix ops/B |
| **KVT-C**: 128 KiB pages on 2-SM clusters, L = 13 (variant L = 14) | Survives with changes, as KVT-12's L = 13 option | Doubles the rebuild cost (Ω ≥ 132, bound) for about 3% more attention time (estimate); the 3× point halves to 1.7% (bound). This is the geometry of KV-CBK (killed 7 Dec), but the restore target that killed it is now challenged, and encoded writes remove the weak tail. Same protocol changes as KVT-12. L = 14 only with 1 KiB challenges. | Bound (rebuild cost), estimate (honest cost); DSMEM unmeasured | DSMEM all-to-all next to HBM streaming at the cap, at least 1.4 TB/s |
| **KV-CFB-2L**: ciphertext-chained 16 KiB per-head blocks, 20-stage network | Killed | Dominated. 7.1 int ops/B gives attention ×1.55–2.29 (estimate). Hits are byte-priced, Ω ≥ 91 (bound): below KVT-C's 132, only 1.4× KVT-12's 66. Seed blocks Ω ≥ 50 (bound); 1 KiB reads Ω ≥ 12. The verifier re-encodes whole streams, across shared prefixes. Its pair-hub repair holds (checked). | Bound and estimate | None needed |

**Limit for the whole family.** Every card here denies only *persistent* savings, that is, memory the cheater keeps using while it answers. A *time-shared* saving is memory used between challenges and refilled after the nonce. With or without the encoding, it costs about T_c/T_h ≈ 1 + 13.6·s (bound) to 1 + 22–29·s (estimate). The reason is general: the honest decoder must keep up with the KV read, so a cheater can rebuild at about the write rate. Whether time-shared savings count is a decision for the author (section 8).

## Terms
- **s**: the share of challenged memory a cheater frees. Challenged memory is 98.9 GB in the BF16-weights layout.
- **Probe**: one read of the accounting chain: 128 B in chal.py, 1 KiB in chal_kb.py.
- **Honest probe time**:
  - 128 B: 1.851–1.875 ms / 40,550,400 probes = 45.9 ps (measured on the NVL).
  - 1 KiB: 1.75–1.76 ms / 5,068,800 probes = 346 ps (measured, quick harness; notes/HISTORY.md).
- **Cone**: the integer ops needed to rebuild one probe's stored bytes without storing them.
- **Ω**: cone time divided by the honest probe time. A cheater who drops s pays about T_c/T_h = 1 + Ω·s − φ.
- **φ**: the share of the GPU's integer issue rate that a challenge leaves idle.
  - SXM lane chain (record): 0.13–0.21 at 16 reads per round, about 0.01 at 8.
  - NVL accounting chain: unmeasured. I use 0–0.15, which adds φ/Ω to the undetected saving.
- **m**: the deadline margin; the deadline is (1 + m)·T_h.
  - m = 0.10 is the protocol's target.
  - m = 0.40 covers the measured slowdown of up to 1.40× after large steps.
  - "3× too slow" means T_c ≥ 3(1 + m)·T_h.

## 1. The question each design must answer first

A prover that controls the model can make its KV compressible. One exact construction:
- Declare 8 KV heads per layer, but give only 2 of them distinct K and V projection rows.
- The copies come out bit-identical, because the GEMM accumulates identical weight columns in the same order.

Plain committed KV, 128-byte chain:

| Route | Saving s | Cheater time | Basis |
|---|---|---|---|
| Duplicated KV heads (8 → 2) | 17.6% (BF16 weights), 41.3% (FP8 weights) | ×1.00: same reads at other addresses | estimate; the construction is exact |
| 4-bit codebook, about 100 int ops per 128-B line | same | ×1.05–1.12 with no idle integer capacity; less with φ > 0 | estimate |
| Recompute from tokens, random layer l ≥ 1 | — | Each dependent round needs a forward through layers 0..l−1, which reads l/64 of the weights. At least 0.26 ms per 3.1 µs round at l = 1 (×85); 8.4 ms at l = 32 (×2,700). | bound (3.9 TB/s) |
| Recompute layer 0 only (embedding row plus layer-0 K and V, which sit in L2) | 0.37% (BF16), 0.86% (FP8) | ×1.25 / ×1.59: 10 KiB embedding read per probe, Ω ≈ 68 in bytes | estimate |
| Host link | 0.5 GiB (0.54%) not caught; 1 GiB caught | +1.8% / −0.4% at 0.5 GiB; +197–327% at 1 GiB | measured, NVL (notes/DESIGN.md) |

So plain committed KV denies no persistent saving below the whole compressible part of the pool.

KVT-12, 128-byte chain:

| | Bound | Estimate (74.3 lane-ops/clk/SM at 1.0–1.785 GHz) |
|---|---|---|
| Ω | 66 | 124–222 |
| Undetected at m = 0.10, φ = 0 | ≤ 0.15% | 0.05–0.08% |
| Undetected at m = 0.40 | ≤ 0.61% | 0.18–0.32% |
| 3× too slow at m = 0.10 | s ≥ 3.5% | s ≥ 1.0–1.9% |
| Store nothing, all KV compressed | ×16.5 (BF16 layout), ×37 (FP8 layout) | ×53 / ×123 at 1 GHz |

Time-shared refill:
- Plain KV with a codebook: slope 22 (estimate).
- KVT-12: slope 28 (estimate).
- Both: 13.6 (bound).

**Answer:** KVT-12 denies persistent savings above about 1–3.5% at the 3× margin, where plain KV denies none. Against time-shared savings it adds essentially nothing: at most ×1.3.

Floors that no encoding removes:
- host link: 0.5 GiB (measured);
- the declared, unchallenged 20 MiB staging buffer and the 5.4 MiB spare in the account check;
- on-chip shared memory: about 29 MiB (estimate);
- L2: 60 MiB, usable only with backing addresses.

The keystream's own undetected saving at m = 0.10 (0.05–0.15%) is at or below these floors.

## 2. Constants

| Constant | Value | Source |
|---|---|---|
| Chain, 128 B | 4,224 lanes × 600 rounds × 16 independent reads; rounds dependent. 67,584 probes per round, 3.10 µs per round, 1.851–1.875 ms per answer. | measured, NVL (src/chal.py) |
| Chain, 1 KiB | 2 reads per lane per round, 8,448 probes per round, 1.75–1.76 ms per answer | measured, NVL |
| Probes per 64 KiB page per answer | 26.9 (128 B), 3.4 (1 KiB) | derived |
| KV share of challenged memory | 23.4% (BF16 weights: 22,108 of 94,304 MiB); 55% (FP8 weights) | measured layout |
| Decode power and clock | vLLM serving at 395–400 W, SM 840–1,725 MHz (results/vllm_trace/smi.csv). Memory-bound GEMV at 2.87–3.28 TB/s draws 397.8–399.7 W at 1,080–1,440 MHz (baseline/results/ceilings.json). Idle 62 W; 92.6 W with a context. | measured, NVL |
| vLLM step times, Qwen3-32B BF16 | Batch 1: 20.83 ms at 1k, 23.1–23.9 ms at 30k. Batch 32 at about 640 tokens: 23.9 ms. Batch 33–40 with a full pool: 31.1–32.4 ms. Prefill: 143 ms for 1,024 tokens; 1,233–2,006 ms per 8k chunk. Attention streams KV at about 2.4–2.8 TB/s (derived). | measured, NVL |
| Integer issue rate | SXM record: 74.3 lane-ops/clk/SM, IMAD and LOP3 co-issued. NVL preliminary (nvl_constants item 1, quick mode): 60–62 per clock per pipe. | 7 Dec record; preliminary |
| Energy per op | SXM record: 12–18 pJ. NVL preliminary: IMAD 15.7, LOP3 14.7, SHF 15.6, IADD3 14.5 pJ at 1,785 MHz. I use 10 / 12 / 16 pJ (low / central / high); the low end assumes the capped clock runs at lower voltage. | record; preliminary; estimate |
| Spec issue limit | 128 lane-ops/clk/SM × 132 SMs × 1,785 MHz = 30.2 T/s | bound |

## 3. KVT-12

### 3.1 Restated, and the card's numbers checked
- **Page:** 2^12 units of 16 B = 64 KiB: 16 token slots × 8 KV heads × (K, V) × 128 dims, BF16, one layer.
- **Key:** per page, from Philox-10(session key, layer, page, generation g).
- **Leaves:** one Philox4x32-4 call per 128-B line; a unit's leaf is that value plus (u mod 8)·M.
- **Network:** 12 stages of SASH's ALT1 mix over unit bits 0..11, then a feed-forward: pad = x12 + x8.
- **Stored bytes:** plaintext XOR pad.
- **Card's lifecycle:** free pages are pre-filled with pad(g); token writes XOR into them; a freed page gets g + 1 and is refilled.
- **Decode:** fused into split-KV attention. The pad is generated in registers and XORed after the TMA load, before mma.

Checks (cone_count.py; exact counts using the card's issue costs):

| Card claim | Recount | Verdict |
|---|---|---|
| Cone of a 128-B line on bits 0–2: 91.4k ops | 91,424 in the best case. Over probe positions: mean 100.0k, range 91.6k–108.7k. | Holds; 91.4k is the minimum, a valid lower bound |
| Line on the last-processed bits: 35.6k | 34.9k best case, mean 44.6k | Holds |
| Whole page: about 300k | 255k (card's leaf prices), 266k (mine); 2.5–2.7 cones | Roughly holds |
| Decode costs 4.62 int ops/B | 3.4 for the mixes, plus about 1.0–1.5 for feed-forward, data XOR, leaves and exchanges: 4.4–4.9 | Holds |
| Ω ≥ 54 (SXM bound), 109 (estimate) | NVL, 128-B chain: Ω ≥ 66 (bound), 124–222 (estimate) | Holds |
| 0.55–1.1% saved for free (φ = 0.6) | Measured φ is 0.01–0.21 (SXM record), so the free saving is φ/Ω: ≤ 0.23% (bound, φ = 0.15) and 0.07–0.12% (estimate) | Wrong by 5–10×, in the defender's favour |
| Attention ×1.05; step ×1.010 (b1 32k), ×1.025 (b64 2k) | NVL: attention ×1.34–1.79; step ×1.063 (b1 32k), ×1.120 (b64 1k), central estimates | Wrong on the NVL: power cap (3.2) |
| "Workspace restore dominates the cheater's saving" | The workspace is challenged as is. Wrong data on 0.1% of a slice is caught with 98% per answer (notes/DESIGN.md). | Obsolete, in the defender's favour |
| Host offload about 2% | 0.5 GiB not caught, 1 GiB caught (measured, NVL) | Corrected |
| "Prefix-cache sharing needs nothing" | vLLM keeps a freed block's bytes and hash, and reuses them for the same prefix. Refilling on free destroys them. | Wrong; fix in 3.4 |
| Pad cancellation (plaintext := pad) needs bit-exact plaintext checks | The verifier replays a model committed before the key, bit for bit. | Closed, provided the replay stays bit-exact |

### 3.2 Honest cost on the NVL
Decode on the NVL is limited by power (measured):
- vLLM serving: 395–400 W at 840–1,725 MHz.
- GEMV streaming: 398–399 W at 1.1–1.4 GHz.

On the SXM the read used about 624 of 700 W, which left 2–3 ops/B free. The NVL has no such room, so the cost is set by energy:

  attention ≈ 1 + k·e_op / e_B, with e_B = (398 W − idle) / stream rate = 91–134 pJ/B.

Issue rate is not the limit. At 1.3 GHz, 4.62 ops/B keeps up with 2.8 TB/s (estimate).

Central estimate [low–high]; attention is ×1.49 [1.34–1.79] at every point:

| Point | KV share of step | Step |
|---|---|---|
| Decode b1, 1k | 0.5% | ×1.002 |
| Decode b1, 8k | 3.5% | ×1.017 [1.012–1.028] |
| Decode b1, 32k | 12.8% | ×1.063 [1.044–1.101] |
| Decode b64, 1k | 24.5% | ×1.120 [1.084–1.194] |
| Decode b64, 8k and 32k | — | Does not fit: the pool holds 88,416 tokens (BF16 weights) or 207,904 (FP8) |
| Pool full, BF16 weights | 30.7% | ×1.150 [1.105–1.242] |
| Pool full, FP8 weights | 64.5% | ×1.315 [1.222–1.509] |
| GM over the fitting grid | — | ×1.033 [1.023–1.052] |

Writes and prefill (estimates):
- **Prefill encode** at write costs ×1.0003–1.0004. The second 8k chunk decodes its prefix once, into a plain scratch area.
- **Decode-step writes** are about free when fused into attention, which already generates the open page's pad.
- **Unfused**, a per-row cone kernel (204k ops per row and layer) costs about +0.1% at b64 and +0.6–1% at b1.

**Reading.** The 4.4 metric shows about ×1.03, because its grid is dominated by weights at batch 1. KV-heavy serving costs ×1.12–1.32, and up to ×1.5 in the high case.

### 3.3 Cheater cost against the accounting chain
Per probe:

| Probe | Cone | Time per probe | Ω |
|---|---|---|---|
| 128 B | 91.4k min, 100.0k mean | 3.03 ns (bound); 5.7–10.2 ns (estimate, 1.785 to 1.0 GHz) | ≥ 66 (bound); 124–222 (estimate) |
| 1 KiB, token-major (bits 0–5) | 145.8k min, 155.3k mean | 4.8 ns (bound); 15.8 ns (estimate at 1 GHz) | ≥ 14 (bound); 26–46 (estimate) |

128-B chain; honest round 3.10 µs, honest answer 1.86 ms:

| s | Dropped probes per round | Added per round | Added per answer | T_c/T_h |
|---|---|---|---|---|
| 0.1% | 68 | +0.20 µs (bound) / +0.69 µs (estimate) | +0.12 / +0.41 ms | ×1.07 / ×1.22 |
| 1% | 676 | +2.05 / +6.9 µs | +1.23 / +4.1 ms | ×1.66 / ×3.2 |
| All KV (23.4%) | 15,844 | +48 / +162 µs | +29 / +97 ms | ×16.5 / ×53 |

Attacks considered:
- **Precomputing the pad:** storing it costs the page.
- **Partial or intermediate states:** a stored fraction f of any network layer saves at most about f of the work. This is the card's node-subset argument; plausible, not proven.
- **Batching across lanes:** dropped probes average 0.045 per page per round, so there is nothing to share.
- **Caching a page within an answer:** a rebuilt page (2.6 cones) serves its other ~26 probes only while it stays on chip. About 460 pages fit in shared memory (29 MiB, 0.03%).
- **L2:** 60 MiB, and only with backing addresses.
- **Idle workspace:** now challenged.
- **Declared staging buffer:** 20 MiB; a floor for every design.
- **Host link:** 0.5 GiB free, the same as without the encoding.
- **Recompute from tokens:** only layer 0 is cheap enough. With the pad added it costs ×1.5–2.0 for 0.37% (estimate).
- **Pair hub, 34-bit hint:** do not apply (no chaining, no Sloth).
- **Algebraic shortcut through stages 0–2 on the affine-in-line leaves:** none known. Those stages are 60% of the cone, so a shortcut could cut Ω by up to 2.5×.
  - Run the card's CPU check first: avalanche, and GF(2) rank of the low bit planes.
  - Philox-10 per line instead costs about +0.28 ops/B.
- **1 KiB chain:** Ω drops about 4.7×, to ≥ 14 (bound).
  - The 3× point moves to 16.5% (bound) or 5.0–9.0% (estimate).
  - Storing nothing is still ×4.3 (bound) or ×11.7 (estimate).
  - So KVT-12 must be paired with the 128-B chain.
- **Time-shared refill:** 1.9 TB/s (estimate, power-limited) to 3.9 TB/s (bound). That gives 1 + 13.6·s (bound) to 1 + 28·s (estimate), the same as plain compressible KV.

Saving s, as % of challenged memory:

| Challenge | m | Undetected (bound / estimate) | 3× too slow (bound / estimate) |
|---|---|---|---|
| 128 B | 0.10 | 0.15 / 0.05–0.08 | 3.5 / 1.0–1.9 |
| 128 B | 0.40 | 0.61 / 0.18–0.32 | 4.9 / 1.4–2.6 |
| 1 KiB | 0.10 | 0.72 / 0.22–0.39 | 16.5 / 5.0–9.0 |

Add φ/Ω for idle integer capacity: +0.23% (bound) at φ = 0.15.

### 3.4 Fit with the protocol: four required changes
1. **Layout: token-major lines.**
   - Problem: the card's fragment order puts tokens g, g+1, g+8 and g+9 in one 128-B line, so one read would open 4 records.
   - Fix: keep vLLM's token-major rows, as the records already hash them. Network bits 0–2 select the 8 units of a line (64 dims of one head); bit 3 the half-head; bits 4–6 the head; bit 7 K or V; bits 8–11 the slot.
   - Each line then sits on the first-processed bits and inside one slot, and writes are whole 128-B lines.
   - Decoder cost: one shuffle or ldmatrix pass, about +0.1–0.3 ops/B (estimate).
2. **Pad key from the record header, not a generation counter.**
   - Problem: the card's generation counter would force allocator replay on the verifier.
   - Fix: key = (session key from the witness at setup, layer, physical block, request id, block index within the request). The opened record's header and the read address supply all of these, and the key is injective while request ids are unique.
   - Prefix-cache reuse needs an 8-B pad tag per block next to vLLM's block table.
3. **No refill on free.**
   - Problem: refilling destroys prefix-cached content. It also replaces the verifier's filler in never-used blocks, which the prover cannot regenerate, with a pad it can regenerate.
   - Fix: stale blocks keep their encoded bytes and are challenged as stale KV at the same cone price. Never-used blocks keep the verifier's filler.
4. **Encoded writes inside attention.** The new row is encoded with the open page's pad inside the attention kernel (unfused: a per-row cone kernel). Unwritten slots keep content the ledger already names, so no plain tail is left at rest.

What changes elsewhere:
- **Per-step commit:** no new work. The records kernel still reads the stored (encoded) bytes in place. The pause gate sits before the fused attention-and-write kernel; a pause waits for at most one attention kernel, now ×1.34–1.79 longer.
- **Verifier:** needs the session key and, per sampled KV read, the line's pad (at least 91.4k 32-bit ops; the whole page is 255k, about 0.1 ms in C), XORed with the replayed plaintext.
  - That is about 4–10× the BLAKE3 work of the read's current opening (estimate).
  - The zero-knowledge statement grows by one pad per sampled KV read; the ZK proof itself is out of scope.
  - No allocator replay.
- **Chunked prefill:** the decoded prefix sits in the workspace as plaintext, so keep scratch slices ≤ 64 MiB. The hole is then ≤ 0.07%.

### 3.5 Verdict: survives with changes
**Changes required:**
- token-major lines on the first-processed bits;
- the pad keyed from the record header, with no generation counter;
- no refill on free;
- encoded writes fused into attention;
- paired with the 128-B chain only;
- the CPU leaf-structure check before any GPU work.

**Decisive argument (bound, assuming ideal mixes):** a cone of at least 91.4k ops per dropped probe makes any persistent saving above 3.5% at least 3.3× too slow. Plain committed KV denies none.

**What could still kill it:** honest cost on the capped NVL, attention ×1.34–1.79 (estimate). CK-64 and RP-64 carry the same cost on this card; KVT-12 is the cheapest of the three keystreams.

**Measurement:** a streaming read at 400 W, at least 2 s back to back, with 4–5 mix ops/B added. At least 0.9 of the plain rate keeps attention ≤ ×1.1. My estimate predicts 0.56–0.75.

## 4. KVT-C

### 4.1 Restated and checked
- **Construction:** KVT-12 with larger pages.
  - L = 13: 128 KiB = 32 tokens × 8 heads, on a 2-SM cluster.
  - L = 14: 256 KiB = 64 tokens × 8 heads, on a 4-SM cluster.
- **Stage order:** the cluster bits come first, on leaves local to each SM, followed by one DSMEM all-to-all.
- **Cones recounted:** 182,816 (L = 13) and 365,608 (L = 14) in the best case; the card says 182.9k and 365.9k. Means over positions: 196.5k and 408.7k.
- **1 KiB probes:** 292.9k / 588.8k minimum.
- **Decode:** 4.97 / 5.28 ops/B, plus 0.5 / 0.75 B/B of DSMEM traffic.

### 4.2 Honest cost on the NVL (estimate; DSMEM at 4 pJ/B)

| L | Attention | Step b64 1k | Step, pool full BF16 | Step, pool full FP8 | GM |
|---|---|---|---|---|---|
| 13 | ×1.54 [1.38–1.87] | ×1.133 | ×1.166 | ×1.350 | ×1.036 |
| 14 | ×1.58 [1.42–1.94] | ×1.143 | ×1.179 | ×1.377 | ×1.039 |

- L = 13 costs about 3% more attention time than KVT-12.
- Open-page pad work rises by 1.6% (L = 13) or 3.1% (L = 14) at 1k context.
- Prefix caching works at 32- or 64-token granularity.
- DSMEM must supply 1.4 TB/s (L = 13) or 2.1 TB/s (L = 14) across the GPU, next to HBM streaming at the cap.

### 4.3 Cheater cost

| L | Ω, 128 B (bound / estimate) | Ω, 1 KiB | 3× point, 128 B, m = 0.10 | 3× point, 1 KiB | Store nothing (BF16) |
|---|---|---|---|---|---|
| 13 | 132 / 244–436 | 28 / 51–91 | 1.7% / 0.5–0.9% | 8.2% / 2.5–4.5% | ×32 / ×103 |
| 14 | 264 / 508–907 | 56 / 102–183 | 0.9% / 0.25–0.45% | 4.1% / 1.3–2.2% | ×63 / ×214 |

- **Undetected saving:** no meaningful change from KVT-12; it is already at or below the floors.
- **Time-shared refill:** the same as KVT-12.
- **The card's motivation:** the card's motivation is a host link saturated by verifier noise. The accounting protocol has no such noised link, so the 0.5 GiB host floor stays.

### 4.4 What changed since KV-CBK was killed on 7 Dec
- **The idle-workspace restore target:** now challenged. What remains is the 20 MiB staging buffer, a floor for every design.
- **The L = 8 tail:** removed by encoded writes.
- **The cost:** now derived (estimate), though still unmeasured.

### 4.5 Fit with the protocol
The same four changes as KVT-12. At L = 13 a 128-B line holds 64 B from each of two heads of one slot, so a read still opens one record. vLLM block size 32 is supported.

### 4.6 Verdict: survives with changes, as KVT-12's L = 13 option
- **Changes:** the same as KVT-12.
- **When to build:** after KVT-12, and only if the DSMEM measurement passes.
- **L = 14:** only for 1 KiB challenges.
- **Decisive argument:** each added stage doubles the cone but adds only about 1/12 to honest decode. At L = 13 the 3× point halves (3.5% to 1.7%, bound) for about +3% attention time (estimate).
- **Measurement:** DSMEM all-to-all on 2-SM clusters next to a full-rate HBM stream at 400 W, at least 1.4 TB/s across the GPU.

## 5. KV-CFB-2L

### 5.1 Restated and checked
- **Streams and blocks:** one stream per (sequence, layer, KV head). One block = 32 tokens × (K, V) × 128 dims = 16 KiB, so L = 10. Eight streams share a 128 KiB page.
- **Encoding:** c_j = p_j XOR Π(c_{j−1} XOR τ_j). Π is the ALT1 mix over bits 0..9 and then 9..0: 20 stages, no feed-forward. The seed block uses Π(τ_0).
- **Decode:** 7.12 ops/B, plus one predecessor block per attention split.
- **Cones recounted:**
  - Line on bits 7–9: 73.0–77.3k ops; the card says 66.8k because it prices the input XOR lower.
  - Line on bits 0–2: 58.9–63.7k; card 53.0k.
- **Pair hub, layer cuts k = 0..20 (cone_count.py, cfb2l_layer_cuts):**
  - One side of every cut needs the whole 16 KiB block.
  - The best cut averages 8,256 B per hit, against 1,536 B for the single-pass network the 7 Dec attack broke.
  - The repair holds for layer cuts. Mixed cuts rest on the card's argument only.

### 5.2 Honest cost on the NVL (estimate)
- Attention: ×1.81 [1.58–2.29] at b1, including the predecessor reads.
- Step:

  | Point | Step |
  |---|---|
  | b1, 32k | ×1.104 |
  | b64, 1k | ×1.191 |
  | Pool full, BF16 weights | ×1.239 |
  | Pool full, FP8 weights | ×1.503 [1.36–1.81] |
  | GM | ×1.052 |

- Prefill: sequential along each stream on a side stream, ×1.00–1.03 (card; plausible).

### 5.3 Cheater cost
- **Non-seed hit:** reads the 16 KiB predecessor. Ω in bytes ≥ 91 (bound, 3.9 TB/s), 109 (estimate). The compute part (≥ 53 bound, 167 estimate at 1 GHz) overlaps the read.
- **Seed blocks:** compute only, Ω ≥ 50 (bound), below KVT-12's 66. Seeds are 1 block in T/32, about 3% of KV at 1k context.
- **Free share:** about 0.13% from the chain's spare bus share (estimate).
- **1 KiB reads:** Ω ≥ 12 (bound); chaining buys nothing there.
- **3× point at m = 0.10:** 2.5% (bound) / 1.4% (estimate).
- **Time-shared refill:** at about the write rate, as for the other cards.

### 5.4 Fit with the protocol
- **Lifecycle:** the same problems as KVT-12's card (refill on free, a pad the prover can regenerate).
- **Verifier per sampled read:** must re-encode the stream from its seed, about 0.1 G ops per read at 32k context.
- **Prefix caching:** chains across requests, so the verifier must hold other requests' chains too.
- **Zero-knowledge statement:** would contain whole stream encodings.

### 5.5 Verdict: killed (the other two beat it)
- **Against KVT-C L = 13:** it loses on every axis. Ω is 132 against 91 (and 50 for seeds); Ω on 1 KiB reads is 28 against 12; attention is ×1.54 against ×1.81; KVT-C's verifier works per page.
- **Against KVT-12:** it costs more (×1.81 against ×1.49 attention) for a bound-level Ω only 1.4× higher (91 against 66), and its seeds are lower (50).
- **Its pricing by bytes:** this only helps against a cheater with more compute, which is out of scope.
- **Not killed by the 7 Dec rule:** the pair-hub repair holds.
- **The card's own assessment:** "not recommended for building".

## 6. Findings for the whole family
1. **Persistent against time-shared savings.**
   - A locality keystream must decode at the KV read rate, so a cheater can rebuild at about the write rate.
   - Time-shared savings cost 1 + (13.6 to 29)·s for every card here; plain compressible KV costs 1 + (13.6 to 22)·s.
   - This is the 7 Dec finding "no locality-only encoding passes the bulk gate", applied to a refill after the nonce.
2. **The NVL's power cap prices honest decode by energy.**
   - attention ≈ 1 + k·e_op/e_B, with e_B ≈ 91–134 pJ/B.
   - k = 4.6–7.1 ops/B gives ×1.34–2.29 (estimate).
   - This applies to any integer decoder on this card, Sloth designs included.
3. **Probe size.**
   - The cone grows by about 2^(L−1) mixes per probe bit, while the honest probe time grows 8× from 128 B to 1 KiB. So Ω falls about 5× on the 1 KiB chain.
   - If 1 KiB becomes the challenge, only L ≥ 14 keeps the bound-level gates.
4. **Floors that no encoding removes:**
   - host link: 0.5 GiB (measured);
   - staging buffer: 20 MiB;
   - shared memory: 29 MiB (estimate);
   - L2: 60 MiB, usable only with backing addresses.

   The undetected savings of all three cards at m = 0.10 are at or below these floors.
5. **Protocol rules for any KV keystream:**
   - token-major lines inside one slot and on the first-processed bits;
   - the pad keyed from the record header;
   - stale blocks keep their encoded bytes, with no refill on free;
   - never-used blocks keep the verifier's filler;
   - the records keep hashing the stored bytes in place.

## 7. Open measurements, in order of what they decide
1. **Streaming read plus k = 0–6 mix ops/B, at least 2 s at 400 W, logging rate and clock.** This is nvl_constants item 5 with a streaming variant added. Decides honest cost for all three cards and for Sloth. KVT-12 needs at least 0.9 of the plain rate at 4.6 ops/B; my estimate predicts 0.56–0.75.
2. **DSMEM all-to-all (2- and 4-SM clusters) next to a full HBM stream at the cap.** Decides KVT-C; needs at least 1.4 TB/s.
3. **A real cheater on the 128-B chain (s = 0.1–3%).** Confirms Ω (predicted 66–222) and measures φ.
4. **A bulk pad-and-write refill kernel at the cap.** Predicted 1.9–3.9 TB/s.
5. **A CPU leaf-structure check through stages 0–2.**

## 8. Decisions for the author
- **Do time-shared savings count?**
  - If yes, no keystream adds margin over plain committed KV, and the only levers are the deadline and how often challenges come.
  - If only persistent savings count, KVT-12 (or KVT-C at L = 13) moves from denying nothing to denying all but 1–3.5% of memory.
- **Which chain does KV pair with?** KVT-12 needs the 128-B chain. On 1 KiB reads it keeps only the store-nothing gate (×4.3, bound).

## Files
All in this folder:
- `cone_count.py` writes `cone_count.out.json` and `cone_count.out.txt`.
- `cost_model.py` reads `cone_count.out.json` and writes `cost_model.out.json` and `cost_model.out.txt`.

Run either with `CUDA_VISIBLE_DEVICES="" python -I <script>` from this folder (CPU, standard library).

Sources:
- the round-2 task statement (not in this repository);
- the accounting protocol (`accounting_protocol/`, pull request #4): README.md, src/chal.py, chal_kb.py, b3k.py,
  prover.py, results/vllm_trace, baseline/results/ceilings.json, and its design notes (not in this repository);
- nvl_constants/results/item1_int_87.json (preliminary);
- `../../record/`: journals, briefs and phase notes;
- SASH DESIGN.md and bfly_ref.py.
