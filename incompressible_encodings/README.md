# Incompressible encodings of weights and KV: what an honest server pays on one H100 NVL at its 400 W power cap (cost model, a measured decoder and a vLLM integration)

## Question
A timed memory challenge catches a prover that freed memory only if the freed bytes are slow to bring back. A prover
that controls the model can make its weights or KV compressible, keep them small, and rebuild what a challenge reads.
Can the stored bytes be encoded so that they are not compressible, and how much does decoding them cost an honest
server while it serves?

**Setting** (decided by the author, 15 Dec 2026):
- The verifier holds no weights and never sees plaintext.
- A cheater may rebuild what it dropped after the challenge arrives.
- Success means realistic serving runs at under 1.2× the plain time (complete) or under 1.5× (partial). Only a
  serving measurement counts.

**Hardware and model:**
- Qwen3-32B in BF16, on one H100 NVL 94 GB at the 400 W power cap, server `nvl-node-2`, 14–15 Dec 2026.
- The first round (7 Dec) measured on one H100 SXM 80 GB (`record/`).

## Answer
- **The encodings.** The study costs two families of designs:
  - keystreams: the plaintext XORed with a pad from a butterfly network, as in SASH (TBK-64 for weights; KVT-12 and
    KVT-C for KV);
  - Sloth: modular square roots that are slow to compute and fast to check by squaring (a wide Sloth layer for
    weights; S1-64-D4K, S2-64 and S2-64-D4K, with 64-bit words, for KV or both).
- **Measured, S2-64 on weights:**
  - The decoder is exact. Every encoded matrix of Qwen3-32B decodes bit for bit, and vLLM serving with decoded
    weights gives the same tokens and logits as the same pipeline without decoding (`demo/`).
  - At the cap the total overhead falls with tokens per pass (`synthesis/COST_MODEL.md`, T12):
    - prefill 8,192 tokens per pass: +3.5%;
    - prefill 2,048 tokens per pass: +20%;
    - decode at batch 256: +103%;
    - decode at batch 1: +238%.
  - Most of the small-pass overhead is the integration, not the decode. Each matrix is cut into panels, each panel is
    decoded to a scratch buffer, and one stock GEMM runs per panel. The same pipeline without decoding already costs
    most of it.
- **Estimated: the best case after all engineering fixes** (`synthesis/COST_MODEL.md`, T4 to T8). This is the decode
  work alone, at the energy the measured integer mix costs at the cap:
  - **Prefill:** every design meets the 1.2× bar from about 512–2,048 tokens per pass on a dense model. On a sparse
    MoE the expert matrices need 8k–16k tokens per pass when each token uses 1/16 of the experts, and 16k–32k at
    1/32.
  - **Decode:** no design meets the 1.2× bar. The keystream TBK-64 costs about 1.6–1.7× at batch 1 and 1.35–1.4× at
    batch 64. The cheapest Sloth design (a wide Sloth layer with a cheap key, not built) costs about 1.8–1.9× at batch
    1 and 1.5× at batch 64. S2-64 costs 2.4× and 1.8×. The power cap is the limit: at the cap, a decoded read that is
    the whole step allows only about 0.5 integer instructions per byte for 1.2× (T2).
  - **KV in decode** adds time on top in proportion to the live KV, for every design (T6).
- **Security, estimated** (T9, T10). The keystreams leave a cheater the memory it can rewrite within the deadline's
  slack, as plain memory does. The Sloth designs limit that by computation. Against them, the larger hole is a cheater
  that rebuilds on demand, which the KV referees costed (`kv2/`). One layer of Sloth can be rebuilt cheaply by a
  cheater that knows the plaintext: the pair-sum found by a reader of Amodo Design's "Memory Accounting" note and
  published by Amodo on 8 Dec 2026 (credit and sources in `kv2/sloth/REPORT.md`, addendum). It doubles S1-64-D4K's
  hole, to S2-64's level, and raises wide Sloth's; S2-64 is not affected. How much undetected memory is acceptable is
  not decided.

## Parts
| Folder | What | Status |
|---|---|---|
| [`nvl_constants/`](nvl_constants/) | H100 NVL constants the model needs: integer issue rates, energy per operation, read rate and energy with integer work at the cap, tensor-core rates, host link | measured |
| [`kv2/keystream/`](kv2/keystream/REPORT.md), [`kv2/sloth/`](kv2/sloth/REPORT.md) | Round 2 for KV: two referees re-judge the round-1 designs (keystreams; Sloth) on honest cost and against cheaters | estimates, CPU checks |
| [`synthesis/`](synthesis/COST_MODEL.md) | The cost model: assumptions, equations, every scheme's parameters, tables for prefill, decode, MoE, tensor parallelism, KV and security, and checks against measurement | estimates, checked against measurement |
| [`demo/decoder/`](demo/decoder/) | The S2-64 weight encoding as CUDA kernels: correctness, sanitizers, streaming rates, panels of real matrices | measured |
| [`demo/vllm/`](demo/vllm/) | S2-64-encoded weights in vLLM: correctness and overhead for decode and prefill | measured |
| [`s2_32mp/`](s2_32mp/) | Surviving 32-bit multi-prime Sloth candidate (`S2-32-MP` / `W512`), Hopper dual-issue probe, and first-principles hardware-scaling floors | measured, bounds |
| [`rejected/`](rejected/) | Rejected candidate designs (`SRP-128K-T512`, `OFTM` / `OFTM-BCF`, `S1-32-MP(OFTM-E4M3)`): code, kernels and failure analyses | measured, bounds |
| [`record/`](record/) | The first round (7 Dec): designs, refutations and SXM measurements | measured on the SXM, not rerun |

## Running it
CPU, from the repository root, standard library:
```bash
python incompressible_encodings/synthesis/cost_model.py --print     # the cost model's tables (without --print: rewrites COST_MODEL.md)
python incompressible_encodings/s2_32mp/tables.py                  # S2-32-MP / W512, dual-issue probe and hardware-scaling bounds
python incompressible_encodings/rejected/tables.py                 # rejected designs (SRP-128K-T512, OFTM / OFTM-BCF, S1-32-MP hybrid)
(cd incompressible_encodings/kv2/keystream && python cone_count.py && python cost_model.py)
(cd incompressible_encodings/kv2/sloth && python sloth_checks.py && python sloth_model.py)
```
The table scripts of the measured parts and the GPU commands are in each part's README.

## Differences from the measured code
- **Paths.** Absolute paths in scripts are replaced by placeholders, with no other change to measured code beyond
  comments. The `script_sha256` values in the rows refer to the measured versions. Details are in each part's README.
- **The cost model's inputs.** The cost model reads its inputs from the rows of `nvl_constants/` and `demo/`. Some
  figures come from the accounting protocol (pull request #4, not yet on main), and `synthesis/inputs.json` lists
  them with their sources.
- **An earlier estimate column.** The vLLM rows carry a column `estimate_pct`, computed by an earlier version of the
  cost model that isn't included. `synthesis/cost_model.py` replaces it (T12).
