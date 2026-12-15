# Incompressible encodings, KV round 1: ideas, cost models, refutation (theory only)

Started 2026-12-07 (the author): KV is the harder case, so it gets its own round, in parallel with the weights' phase 2.
Read `PHASE1_BRIEF.md` (task, tier-1 threat model, measured H100 constants, prior designs, rules), the phase-1 results
in `phase1/` (`SYNTHESIS_REPORT.md`, `CARDS_AND_VERDICTS.md`; especially KV-CBK, the token-chained KV card, BF+S64 and
the pair-hub attack), and the decisions at the top of `PHASE2_CONTRACT.md`. Phase-1b results on per-activation encodings
(GPT's additive sparse mask) may be in `phase1b/` by the time you read this; use them if present.

## Decisions that apply (the author, 12-07)
- An encoding has to make one kind of memory challenge hard. Sparse challenges must be sparse multi-round, like our lane
  chain; bulk challenges are allowed too. Judge each design against the challenge it pairs with; the deadline is that
  challenge's honest time.
- ZKP of correct decoding is out of scope. Designs killed in phase 1 stay dead unless you show what changed.

## Why KV is different
- **Encode is on the honest path.** KV is written during inference: in prefill, a whole chunk's KV at once (gigabytes);
  in decode, one token per sequence per step. Encode-expensive designs (the Sloth/WS family: 1,450-3,760 instructions
  per byte to encode) do not fit. Phase 1 estimated the KV encode budget at 320-400 instructions per byte; recompute it.
- **Reads dominate.** Every decode step reads the whole context's KV, a volume that grows with context and batch, so the
  per-byte decode budget is as tight as for weights (bandwidth-bound) on a larger volume. Decode happens inside the
  attention kernel (FlashAttention / paged decode attention), not in a GEMV.
- **Encode and decode budgets differ.** A few hundred integer ops per byte may be affordable at write time; about 5 per
  byte at read time (the weights' decode budget). An encoding asymmetric in the honest direction (encode moderately
  expensive, decode cheap) is allowed if regeneration stays hard.
- **Layout.** Paged KV: vLLM blocks of 16 tokens; per layer, K and V of shape [blocks, 16, kv_heads, head_dim]
  (backend-dependent). Blocks fill one token at a time; the newest block of each sequence is partial.
- **Partially filled blocks.** A small or partial block is cheap to regenerate. Phase 1 (KV-CBK): with 128-token
  blocks the partial tail averages about 64 tokens per (sequence, layer): about 6% of KV at 1k context, 100% below 128
  tokens, up to 2 GiB at batch 64.
- **What the verifier knows.** Weights are fixed by a commitment; KV depends on the inputs. For a challenge over KV the
  verifier must know or later check the expected bytes: recompute from committed inference logs (prompts and outputs),
  commitments written with the KV, or sampled recomputation. Context document tab 3, section 4.3 (lines 1820-1854 of
  `context/poe_context_doc_2026-12-07.txt`). State which assumption each design needs and what it costs the verifier.
- **Freed KV.** Freed blocks keep stale content until overwritten; SASH keeps them claimable as the last writer's pages.
- **SASH's KV encoding** (verification-arena copy, `encodings/kvbfly.py`, `docs/DESIGN.md`): butterfly keystream,
  L = 8 (4 KiB = 16 tokens x 128 dims of one head), encoded on write, decoded inside the attention kernel a whole block
  per tile. Phase 1 put its per-probe cost at Omega about 5 (weak).

## KV constants (from the models' config.json)
- Qwen3-8B: 36 layers, 8 KV heads, head_dim 128: 73,728 K+V elements per token, 144 KiB/token in BF16 (72 in FP8);
  4.5 GiB per sequence at 32k context in BF16.
- Qwen3-32B: 64 layers, 8 KV heads, head_dim 128: 131,072 elements per token, 256 KiB/token in BF16 (128 in FP8);
  8 GiB per sequence at 32k context in BF16. Weights: about 32 GB in FP8.
- A Qwen3-32B decode step at 32k context, batch 1: 16.4 ms measured (`honest_cost/transform_overhead`).
- Everything else (HBM, ALU, tensor cores, power, host link, lane chain): `PHASE1_BRIEF.md`.

## What a card must contain
As in `PHASE1_BRIEF.md`, plus: the encode cost at write time (prefill chunk and decode token) and the decode cost
inside attention at read time (decode at 1k, 8k, 32k context, batch 1 and 64; prefill at 2k and 16k), as multipliers on
the attention kernel and on the whole step; how partial blocks are handled; which challenge it pairs with and how the
verifier knows the expected bytes; and freed and stale KV.

## Rules
As `PHASE1_BRIEF.md`: no GPU, no torch, numpy and the standard library only with `CUDA_VISIBLE_DEVICES=""`; no installs
or downloads (reading papers on the web is fine); write only under
`~/PoE-m1-m2-rotation/rotation/encodings/kv1/scratch/<your label>/`. Measured, estimated or bound, with units.
