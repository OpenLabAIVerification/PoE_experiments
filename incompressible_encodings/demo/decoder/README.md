# Demo: exact S2-64 decoding of BF16 weights on the H100 NVL

S2-64 stores the weights in an encoded form, one 64-bit word (four BF16 values) at a time. Turning a plain word into
its encoded form takes two modular square roots, each an exponentiation of 70 modular products. Turning it back takes
two modular squarings and a small permutation. The intent: a prover that freed the memory of the encoded weights and
kept only the plain ones would have to recompute the expensive direction to answer a memory challenge on them, while
the honest server, which keeps the encoded words, pays the cheap direction whenever it uses them. The construction is
assessed, with CPU checks and cost estimates, in [`../../kv2/sloth/REPORT.md`](../../kv2/sloth/REPORT.md) (section
3). This folder is its first GPU implementation: an encoder, a decoder of row panels and a copy baseline, in CUDA,
exact against a CPU reference, with the decoder's cost measured on one H100 NVL. It measures the honest side only.
[`../vllm/`](../vllm/) uses this package inside vLLM.

**A demo:** the per-row keys come from splitmix64, not from a cryptographic pseudorandom function. A deployment would
use one; its cost is per row, not per word.

## Question
What does an exact S2-64 decode cost on the H100 NVL at its 400 W power cap, and is it bit-exact? Four measurements:
1. the decoder's instruction count per word (static, from the compiled code);
2. the streaming rate of decode over an 8 GiB buffer, against a copy and a plain read with the same launches;
3. decode of 16 MiB panels of a real Qwen3-32B matrix, each followed by a cuBLAS GEMM, against the plain GEMM;
4. the encode rate.

This is kernel level only. The cost inside vLLM serving is in [`../vllm/`](../vllm/).

## Answer
One H100 NVL (`GPU-11`, PCI bus 07, on `nvl-node-2`), 400 W power cap, 15 Dec 2026: final tests 16:37–16:38 CET,
measurements to 17:01 CET. All figures are measured, except the instruction count, which is a static count of the
compiled code.
- **Bit-exact.** GPU encode and decode equal a CPU reference in Python integers on 1,048,576 random words, on 263 edge
  values of the keyed input, on 40 words whose permutation output is ≥ p, and on 26 words planted to take each of the
  decoder's rare exact paths: 22 of 22 checks. Ten Qwen3-32B matrices (layer 0, merged qkv and gate_up, lm_head)
  decode back to their original bits, whole and in 16 MiB panels (10 of 10). compute-sanitizer memcheck, racecheck,
  synccheck and initcheck find no error or hazard (89 checks each).
- **Decode cost: 65.75 instructions per word = 8.22 per byte** in the decode loop, the rare exact path excluded (78.6
  issue slots per word if each multiply with a 64-bit result counts twice). The copy kernel's loop takes 1.62 per word.
- **Streaming.** Decoding an 8.01 GiB buffer into a full-size output runs at **1,526 GB/s (39.1% of 3.9 TB/s)** in
  single 1.88 ms units after idle, and **1,245 GB/s (31.9%)** back to back at the cap, where the SM clock falls to
  1,065–1,095 MHz. A read-only kernel with the same launches reads at 94.0% and 89.1%: decode runs at 0.42 (single)
  and 0.36 (cap) of the read rate. Decoding into one 16 MiB scratch, as an integration does, gives 1,313 and 1,150 GB/s.
- **Panel pattern.** Decoding one 15.6 MiB panel of Qwen3-32B's merged gate_up matrix takes 12.64–13.85 µs (single)
  and 13.93–14.31 µs (cap). Decode then GEMM, panel by panel, against one plain GEMM over the whole matrix: **4.46× at
  M = 1 token, 4.42× at 64, 1.79× at 512, 1.21× at 2,048 and 1.04× at 8,192** (single; at the cap 3.90×, 3.44×,
  1.76×, 1.22×, 1.12×). At M ≤ 64 most of this is not the decode's arithmetic: GEMMs on single panels alone take
  2.21–2.26× the whole-matrix GEMM, the copy baseline adds 1.71–1.74×, and the decode's arithmetic 1.15–1.16× over
  the copy (single).
- **Encode:** 19.4–20.6 GB/s (three runs, in place, on 8.01 GiB).

Not tried: decoding panel i + 1 on a second stream while panel i's GEMM runs, and a fused decode-and-GEMV kernel for
M ≤ 64.

## The encoding
Exactly as in `reference.py` (the CPU reference, Python integers) and `kernels/s2w.cu`:
- **Words.** Weights are BF16, row-major [N, K] (vLLM's layout: K contiguous, a multiple of 4). Word j of row r is
  bytes [8j, 8j + 8) of the row, read as a little-endian uint64: four consecutive BF16 values of one row.
- **Field.** p = 2⁶⁴ − 189, a prime with p ≡ 3 (mod 4). The 189 words ≥ p pass σ and σ⁻¹ unchanged.
- **σ, the squaring map.** For r < p: σ(r) = r² mod p if r is even, p − (r² mod p) if r is odd. It is a bijection of
  [0, p).
- **σ⁻¹.** For x < p: r = x^((p+1)/4) mod p. If r² ≡ x (mod p), σ⁻¹(x) is whichever of r and p − r is even. Otherwise
  p − x is a square, and σ⁻¹(x) is whichever of (p − x)^((p+1)/4) mod p and p minus it is odd. One exponentiation is
  an addition chain of 61 squarings and 9 multiplications, 70 modular products (`root_chain`).
- **π, the permutation.** Two add-rotate-xor rounds on the 32-bit halves (x, y) = (high, low), with c = 0x9E3779B9
  in the first round and 0x7F4A7C15 in the second: x ← ((x ⋙ 8) + y mod 2³²) ⊕ c, then y ← (y ⋘ 3) ⊕ x. π⁻¹ runs
  the rounds backwards.
- **Keys, per row.** splitmix64(z): z ← z + 0x9E3779B97F4A7C15; z ← (z ⊕ (z ≫ 30))·0xBF58476D1CE4E5B9;
  z ← (z ⊕ (z ≫ 27))·0x94D049BB133111EB; return z ⊕ (z ≫ 31), all mod 2⁶⁴. With
  base = session_key ⊕ (matrix_id·0x9E3779B97F4A7C15) ⊕ (row·0xD1B54A32D192ED03): S = splitmix64(base) | 1,
  T = splitmix64(base ⊕ 0x5DEECE66D), and the key of word j is K_j = T + S·(j + 1) mod 2⁶⁴. The demo's session key is
  0x5332574549474854 (the bytes of "S2WEIGHT").
- **Encode:** y = σ⁻¹(π(σ⁻¹(x ⊕ K_j))). **Decode:** x = σ(π⁻¹(σ(y))) ⊕ K_j.

## The kernels and the package
- **API** (`s2w/__init__.py`; torch CUDA tensors):
  - `encode_(w, matrix_id, session_key)` encodes a whole [N, K] matrix in place (once, at load);
  - `decode_rows(enc, out, row0, nrows, matrix_id, session_key)` decodes rows [row0, row0 + nrows) into the first
    nrows·K elements of `out`;
  - `copy_rows(...)`, the copy baseline ("null decoder"), makes the same launches and memory accesses and copies the
    bytes unchanged. It separates data movement from the decode's arithmetic.

  Every call launches on torch's current stream, never synchronises the host and allocates nothing. Calls can be
  captured in a CUDA graph once the module is loaded (`s2w.load()`, or any earlier call).
- **Build.** `build.sh` compiles `kernels/s2w.cu` with nvcc 13.4 for sm_90a into `build/s2w.cubin`: machine code (SASS)
  only, no PTX. The package loads it through the CUDA driver API (libcuda through ctypes: `cuModuleLoadData`,
  `cuLaunchKernel`) into torch's context.
- **Launch geometry, the same for every kernel.** Blocks of 256 threads (8 warps). Each warp takes one task: a row, or
  a segment of a row. A step is two coalesced warp loads of 16 bytes per lane (8 bytes in the `_v1` kernels, used when
  a pointer is only 8-byte aligned); the next step's loads are issued before the current step is computed. Lanes 0–7
  of warp 0 compute the keys (S, T) of the block's rows into shared memory. The host chooses the segments per row with
  a fitted rule (`_plan1`, fitted on a development sweep, `logs/dev_nseg2.json`).
- **Decode.** Each squaring mod p works on 32-bit limbs with wide multiplies (inline PTX) and a short reduction. That
  reduction is exact unless a carry could leave the result ≥ p. A word is flagged when its input or π⁻¹'s output has
  an all-ones high half (it could be ≥ p), or when a squaring's middle limb is ≥ 2³² − 2¹¹. A step with any flagged
  word is recomputed by the exact path (fully unrolled, so it needs no local memory). The squaring's form was chosen
  among several PTX and C versions by this static instruction count.
- **Encode.** Exact arithmetic; σ⁻¹ by the addition chain.
- No kernel spills or uses a stack frame (`build/resources.txt`): decode uses 80 registers per thread, encode 60, copy
  and read-only 32.

## Tests
All passed on the final code. Every row records the same kernel source, cubin and package (sha256 in "Differences
from the measured code"). The test numbers below are those of the rows.

**Tests 1 and 2, and graph capture** (`tests/test_gpu.py`, `results/test_gpu.json`): 22 of 22 checks.
- **Test 1**, the CPU reference's self-check: 21,578 words round trip (edge plaintexts with edge keys, and random
  ones); 8 inputs whose π output is ≥ p are found and used; σ and π are checked as bijections on samples, the root
  chain against Python's `pow`.
- **Test 2**, GPU against CPU:
   - `encode_` equals the CPU encoder on 1,048,576 random words; `decode_rows` equals the CPU decoder on 1,048,576
     random encoded words; whole matrix and the row ranges [0, 1), [1023, 1024), [17, 317), [513, 1024), [1, 1023);
   - edge words: x ⊕ K_j equal to each of 263 edge values (0, 1, p − 1, every value from p to 2⁶⁴ − 1, and others),
     and 40 words whose π output is ≥ p; encoded words equal to the edge values; 26 encoded words planted to take each
     kind of rare path (input high half all ones 8, first squaring 6, second squaring 6, π⁻¹ output 6); the per-word
     test kernel took its exact fallback 282 times;
   - shapes K = 4, 12, 516, 1,028, 4,100 and 5,120, int64 views, the 8-byte kernels, `copy_rows`.
- **Graph capture** (check 3 in the row): `decode_rows` and `torch.mm` captured in one CUDA graph and replayed give
  bit-identical results, also after new inputs and new encoded weights.

**Test 3: real weights** (`tests/test_weights.py`, `results/test_weights.json`). Qwen3-32B, snapshot 9216db57, layer
0 and lm_head; vLLM's merged qkv and gate_up are concatenations. Each matrix is encoded with its own matrix_id, then
decoded whole and in panels of about 16 MiB into one scratch:

| Matrix (layer 0) | Shape [N, K] | MiB | Panels × rows | Whole decode == W | Panel decode == W | copy_rows == encoded | Rows 0, N−1 == CPU encoder | Words changed by encode | ok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q | [8,192, 5,120] | 80.0 | 6 × 1,638 | True | True | True | True | 1.000000 | True |
| k | [1,024, 5,120] | 10.0 | 1 × 1,638 | True | True | True | True | 1.000000 | True |
| v | [1,024, 5,120] | 10.0 | 1 × 1,638 | True | True | True | True | 1.000000 | True |
| o | [5,120, 8,192] | 80.0 | 5 × 1,024 | True | True | True | True | 1.000000 | True |
| gate | [25,600, 5,120] | 250.0 | 16 × 1,638 | True | True | True | True | 1.000000 | True |
| up | [25,600, 5,120] | 250.0 | 16 × 1,638 | True | True | True | True | 1.000000 | True |
| down | [5,120, 25,600] | 250.0 | 16 × 327 | True | True | True | True | 1.000000 | True |
| lm_head | [151,936, 5,120] | 1,484 | 93 × 1,638 | True | True | True | True | 1.000000 | True |
| qkv (merged) | [10,240, 5,120] | 100.0 | 7 × 1,638 | True | True | True | True | 1.000000 | True |
| gate_up (merged) | [51,200, 5,120] | 500.0 | 32 × 1,638 | True | True | True | True | 1.000000 | True |

**Test 4: compute-sanitizer** (`tests/san_small.py`, `results/sanitizers.json`), at small sizes: `encode_`,
`decode_rows` and `copy_rows` on 7 small shapes with 4 row ranges each, the int64-view path, forced 2 and 3 segments
per row, the instrumented and read-only kernels, and the per-word kernel on 789 edge words. Before any timing; rerun
after the last code change.

| Tool | Summary | Checks ok | Exit code |
|---|---:|---:|---:|
| memcheck | ERROR SUMMARY: 0 errors | 89 | 0 |
| racecheck | RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings) | 89 | 0 |
| synccheck | ERROR SUMMARY: 0 errors | 89 | 0 |
| initcheck | ERROR SUMMARY: 0 errors | 89 | 0 |

## Measurement 1: instructions per word (static count)
`sass.py` finds the main loop of each kernel in the compiled code (`cuobjdump -sass` of the cubin) and counts its
instructions. The rare exact path's blocks, skipped by branches, are excluded. Words per trip = 2 per 16-byte load.
`results/sass_counts.json` holds the counts with their source: the SASS listing of the measured build (54,334,537 B,
sha256 e7fdf3a0…), which is `cuobjdump -sass` of the measured cubin (sha256 5f0896a7…, as in `build/sha256.txt`). It
was derived on 15 Dec 2026 on the CPU. Its counts equal those of `results/sass.json`, the row that `sass.py` writes,
which records no source hash. This is a count of the code, not a measured instruction mix: profiler counters are
restricted to administrators on this server, so there are no Nsight Compute figures.

| Kernel | Instructions per loop trip | Words per trip | Rare-path instructions excluded | Instructions per word | per byte | Issue slots per word (IMAD.WIDE = 2) | per byte |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s2w_decode_v2` | 526 | 8 | 923 | 65.750 | 8.219 | 78.625 | 9.828 |
| `s2w_copy_v2` | 52 | 32 | 0 | 1.625 | 0.203 | 1.625 | 0.203 |
| `s2w_read_v2` | 63 | 32 | 0 | 1.969 | 0.246 | 1.969 | 0.246 |

Decode minus the copy loop: 64.125 instructions per word = 8.016 per byte. By opcode family (the full opcodes are in
the row):

| Decode loop, opcode family | Per trip (8 words) | Per word |
|---|---:|---:|
| `IADD3` | 104 | 13.000 |
| `IMAD.WIDE` | 103 | 12.875 |
| `LOP3` | 64 | 8.000 |
| `IADD3.X` | 48 | 6.000 |
| `ISETP` | 34 | 4.250 |
| `SEL` | 32 | 4.000 |
| `IMAD` | 30 | 3.750 |
| `IMAD.X` | 24 | 3.000 |
| `IMAD.IADD` | 23 | 2.875 |
| `SHF.W` | 16 | 2.000 |
| `SHF.W.HI` | 16 | 2.000 |
| `IMAD.MOV` | 13 | 1.625 |
| `LDG` | 4 | 0.500 |
| `STG` | 4 | 0.500 |
| `BRA` | 3 | 0.375 |
| `BSSY` | 2 | 0.250 |
| `BSYNC` | 2 | 0.250 |
| `LDC` | 2 | 0.250 |
| `VIADD` | 2 | 0.250 |

Achieved rate, from measurement 2 (decode into a full-size output, single): 1,526 GB/s at 1,418 MHz on 132 SMs =
0.1227 SM-clocks per byte = 0.981 SM-clocks per word, so 67.0 of these instructions per SM per clock (80.1 issue
slots). For the integer rates this card reaches, see [`../../nvl_constants/`](../../nvl_constants/).

## Measurement 2: streaming
An 8.01 GiB buffer (840,294 rows × 5,120 BF16, random bits, encoded once with `encode_`) in 3 chunks of 280,098 rows
(2.87 GB). A unit works on one chunk and the units rotate over the chunks, so no unit finds its input in the 50 MiB
L2. Two targets:
- **full-size output:** one launch over the chunk, into the same rows of an 8 GiB output;
- **16 MiB scratch:** 171 launches of 1,638 rows (16,773,120 B) into one 16 MiB scratch, captured as one CUDA graph.
  This is the pattern of an integration that decodes a panel just before a GEMM uses it.

The read-only kernels make the same launches without the arithmetic and without stores. `torch` `copy_` is a
reference. Rate = encoded bytes read per second (= decoded bytes written).

**Conditions.** *Single:* one unit (0.78–2.33 ms of GPU time, by variant) after at least 120 ms idle, every variant once
per round in a fresh random order, 20 rounds; the unit is one CUDA graph between two one-block stamp kernels, and its
time runs from the first stamp's end to the second stamp's start (GPU global timer). The SM clock in single mode comes
from instrumented copies of the kernels ("twins"), which record each block's clock cycles and time. *Cap:* the unit back
to back for 3.5 s, the first 1 s dropped, 3 rounds; NVML sampled every 10 ms (SM clock, power, the power-cap flag) and
the energy counter. Medians; [min–max] over the 20 single units, [p10–p90] over the steady units at the cap.

| Variant | Single GB/s, median [min–max] | % of 3.9 TB/s | SM MHz (instrumented twin) | Event − span µs | Cap GB/s, median [p10–p90] | % of 3.9 TB/s | NVML SM MHz | W (energy counter) | Power-capped samples % | Steady units |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode → 16 MiB scratch | 1,313 [1,306–1,316] | 33.7 | 1,757 | 57 | 1,150 [1,116–1,209] | 29.5 | 1,485 | 397–400 | 100 | 3,510 |
| decode → full-size output | 1,526 [1,522–1,530] | 39.1 | 1,418 | 53 | 1,245 [1,198–1,297] | 31.9 | 1,065–1,095 | 398–399 | 100 | 3,713 |
| copy → 16 MiB scratch | 1,652 [1,649–1,659] | 42.4 | 1,764 | 57 | 1,675 [1,664–1,692] | 43.0 | 1,628–1,785 | 394–398 | 0–100 | 4,837 |
| copy → full-size output | 1,694 [1,691–1,696] | 43.4 | 1,759 | 53 | 1,624 [1,584–1,673] | 41.6 | 1,140–1,155 | 397–399 | 100 | 4,661 |
| read-only, 16 MiB-panel launches | 2,459 [2,423–2,488] | 63.0 | 1,761 | 56 | 2,541 [2,491–2,631] | 65.2 | 1,350–1,395 | 398–399 | 100 | 7,072 |
| read-only, one launch | 3,666 [3,612–3,715] | 94.0 | 1,634 | 52 | 3,477 [3,395–3,484] | 89.1 | 345 | 412–427 | 100 | 9,379 |
| torch `copy_` → full-size output (reference) | 1,231 [1,230–1,232] | 31.6 | – | 52 | 1,646 [1,609–1,719] | 42.2 | 915–1,110 | 397–398 | 100 | 4,781 |

NVML SM MHz, W and the power-capped share are ranges over the 3 rounds' values. "Event − span" is the CUDA-event time
of a single unit minus its stamped time: the idle GPU's start-up, present in every variant and left out of the rates.

| Rate ratio | decode / copy | decode / read-only | copy / read-only |
|---|---:|---:|---:|
| full-size output, single | 0.901 | 0.416 | 0.462 |
| full-size output, cap | 0.766 | 0.358 | 0.467 |
| 16 MiB scratch, single | 0.795 | 0.534 | 0.672 |
| 16 MiB scratch, cap | 0.687 | 0.453 | 0.659 |

In the two numbers of the memory-challenge convention, for full-size launches: read-only 94.0% single and 89.1% at the
cap; full response (decode, output written) 39.1% and 31.9% of 3.9 TB/s.

**Caveats.**
- *Power.* At the cap the decode into the full-size output runs at 1,065–1,095 MHz, into the scratch at 1,485 MHz,
  and the read-only kernel at 345 MHz. A single decode unit into the full-size output (1.88 ms) already runs at
  1,418 MHz; into the scratch (2.18 ms) it stays at 1,757 MHz.
- *Scratch writes are not free.* Copy into the 16 MiB scratch (1,652 GB/s) is no faster than copy into the full-size
  output (1,694 GB/s), while the read-only kernel with the same 171 launches reads 2,459 GB/s. The scratch's lines may
  be written back to HBM while the reads stream through L2; without profiler counters this is not resolved.
- *Launches of 16 MiB.* The rate with 171 scratch launches, as a share of one launch over the chunk (single): decode
  0.861, copy 0.975, read-only 0.671.
- *Instrumented twins.* Their per-block bookkeeping slows the 16 MiB-panel launches: their span gives 0.975 (decode),
  0.843 (copy) and 0.727 (read-only) of the stamped rate. On full-size launches it gives 0.993, 1.004 and 1.006. Only
  their clock is used.
- *torch `copy_`* is captured in the graph as a memcpy node; it is a reference only.
- `bench/stream.py` ran three times (`logs/runs.log`); the row and `logs/stream.log` hold the last run.

## Measurement 3: the panel pattern with a real matrix
Qwen3-32B's layer-0 gate_proj and up_proj, concatenated as vLLM merges them: gate_up [51,200, 5,120] BF16
(524,288,000 B, snapshot 9216db57), encoded with matrix_id 2001. A panel is 1,600 rows = 16,384,000 B = 15.6 MiB, so
the matrix is 32 panels (1,600 rows also keep the GEMM's output rows 16-byte aligned). Activations x [M, 5,120] BF16,
random; y = x·W_panelᵀ by `torch.mm` (cuBLAS) into a preallocated [M, 1,600]. A unit is n panel steps, the panels
rotating over the matrix so each comes from HBM (n = 96, 96, 64, 32, 8 for M = 1, 64, 512, 2,048, 8,192), captured as
one CUDA graph. Variants:
- *GEMM on plain panel:* `torch.mm` on a panel of the plain matrix (the unencoded model, panel by panel);
- *decode + GEMM:* `decode_rows` of the encoded panel into a 16 MiB scratch, then `torch.mm` on the scratch;
- *copy + GEMM:* the same with `copy_rows`; *decode alone*, *copy alone*; *GEMM on scratch:* `torch.mm` on the
  scratch alone;
- *whole-matrix GEMM* (`bench/panel_whole.py`): `torch.mm` on the whole plain matrix in one call, as vLLM runs it
  without encoding (12, 12, 4, 1, 1 calls per unit by M), divided by 32 to give a time per panel.

Checks before timing, at every M: the decoded panel equals the plain panel, and `mm` on it equals `mm` on the plain
panel, bit for bit. Conditions as in measurement 2 (single: 20 rounds, every variant of every M in a fresh random order;
cap: 3 rounds).

Time per 15.6 MiB panel, µs, medians:

| M | Cond. | Whole-matrix GEMM | GEMM on plain panel | decode + GEMM | copy + GEMM | decode alone | copy alone | GEMM on scratch | decode / whole GEMM | decode / panel GEMM | (decode+GEMM) / whole GEMM | (decode+GEMM) / panel GEMM | (copy+GEMM) / panel GEMM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | single | 4.76 | 10.54 | 21.24 | 18.38 | 12.64 | 10.00 | 8.49 | 2.65 | 1.20 | 4.46 | 2.02 | 1.74 |
| 1 | cap | 5.21 | 9.85 | 20.34 | 17.50 | 14.11 | 9.74 | 7.80 | 2.71 | 1.43 | 3.90 | 2.06 | 1.78 |
| 64 | single | 5.12 | 11.55 | 22.64 | 19.70 | 12.64 | 9.99 | 10.06 | 2.47 | 1.09 | 4.42 | 1.96 | 1.71 |
| 64 | cap | 6.39 | 10.92 | 21.96 | 18.76 | 14.31 | 9.76 | 10.38 | 2.24 | 1.31 | 3.44 | 2.01 | 1.72 |
| 512 | single | 17.29 | 20.40 | 30.91 | 27.68 | 12.70 | 10.01 | 18.41 | 0.73 | 0.62 | 1.79 | 1.51 | 1.36 |
| 512 | cap | 21.22 | 24.68 | 37.40 | 31.39 | 14.19 | 9.78 | 21.94 | 0.67 | 0.57 | 1.76 | 1.52 | 1.27 |
| 2,048 | single | 64.98 | 67.14 | 78.33 | 72.17 | 12.87 | 10.03 | 64.27 | 0.20 | 0.19 | 1.21 | 1.17 | 1.08 |
| 2,048 | cap | 76.87 | 80.23 | 93.48 | 86.32 | 14.29 | 9.82 | 78.94 | 0.19 | 0.18 | 1.22 | 1.17 | 1.08 |
| 8,192 | single | 269.18 | 263.95 | 280.51 | 265.49 | 13.85 | 10.13 | 256.93 | 0.05 | 0.05 | 1.04 | 1.06 | 1.01 |
| 8,192 | cap | 298.71 | 323.34 | 335.06 | 312.82 | 13.93 | 10.16 | 313.68 | 0.05 | 0.04 | 1.12 | 1.04 | 0.97 |

From the whole-matrix GEMM to decode + GEMM, as a product of three factors (ratios of the medians above):

| M | Cond. | panelling (panel GEMM / whole) | null decoder (copy+GEMM / panel GEMM) | decode arithmetic (decode+GEMM / copy+GEMM) | total (decode+GEMM / whole) | decode+GEMM − copy+GEMM, µs | decode+GEMM − panel GEMM, µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | single | 2.21 | 1.74 | 1.16 | 4.46 | 2.86 | 10.70 |
| 1 | cap | 1.89 | 1.78 | 1.16 | 3.90 | 2.84 | 10.49 |
| 64 | single | 2.26 | 1.71 | 1.15 | 4.42 | 2.94 | 11.09 |
| 64 | cap | 1.71 | 1.72 | 1.17 | 3.44 | 3.19 | 11.03 |
| 512 | single | 1.18 | 1.36 | 1.12 | 1.79 | 3.22 | 10.50 |
| 512 | cap | 1.16 | 1.27 | 1.19 | 1.76 | 6.01 | 12.72 |
| 2,048 | single | 1.03 | 1.08 | 1.09 | 1.21 | 6.16 | 11.20 |
| 2,048 | cap | 1.04 | 1.08 | 1.08 | 1.22 | 7.16 | 13.25 |
| 8,192 | single | 0.98 | 1.01 | 1.06 | 1.04 | 15.02 | 16.56 |
| 8,192 | cap | 1.08 | 0.97 | 1.07 | 1.12 | 22.24 | 11.72 |

Reading the tables:
- **Decode alone** takes 12.64–13.85 µs per panel single (1,183–1,296 GB/s of encoded bytes) and 13.93–14.31 µs at
  the cap (1,145–1,176 GB/s).
- **Small M (1 and 64, the decode steps of serving).** A GEMM on one 16 MiB panel takes 10.54–11.55 µs single, against
  4.76–5.12 µs per panel for the whole-matrix GEMM. The decode alone takes 2.47–2.65× (single) and 2.24–2.71× (cap)
  the whole-matrix GEMM's time per panel. Even fully overlapped with the GEMM, a decode at this kernel's rate would
  keep the pair at or above these factors (estimate from the measured times).
- **Large M.** At M = 2,048 decode + GEMM takes 1.21× (single) and 1.22× (cap) the whole-matrix GEMM; at M = 8,192
  1.04× and 1.12×. At the cap and M = 8,192 the plain GEMM on panels is itself 1.08× the whole-matrix GEMM, and
  decode + GEMM is 1.04× the plain GEMM on panels.
- **Clock and power at the cap** (NVML, ranges over the 3 rounds; W from the energy counter): at M = 1 the GEMM on
  plain panels stays at 1,785 MHz and 294–304 W and is never power-capped, while the decode alone runs at
  1,485–1,560 MHz at 396–399 W, power-capped in 100% of samples. At M = 8,192 the GEMM on plain panels runs at
  915–922 MHz, decode + GEMM at 960–990 MHz.

Spread around the median, % (single: min/max of the 20 units; cap: p10/p90 of the steady units, 1,163–81,933 units
per variant):

| M | whole-matrix GEMM (single · cap) | GEMM on plain panel (single · cap) | decode + GEMM (single · cap) | copy + GEMM (single · cap) | decode alone (single · cap) | copy alone (single · cap) | GEMM on scratch (single · cap) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | +0/+0 · -6/+3 | -7/+1 · +0/+0 | -5/+0 · +0/+0 | -6/+3 · +0/+0 | -3/+0 · -6/+4 | -4/+0 · +0/+1 | -9/+6 · +0/+0 |
| 64 | +0/+0 · -7/+3 | -8/+5 · -1/+2 | -5/+1 · -1/+4 | -6/+6 · +0/+0 | -3/+0 · -5/+2 | -4/+0 · +0/+1 | -11/+11 · -13/+0 |
| 512 | -1/+0 · -7/+6 | -1/+1 · -3/+2 | -2/+0 · -3/+5 | -2/+3 · -2/+5 | -3/+0 · -5/+3 | -4/+1 · +0/+1 | -3/+1 · -4/+5 |
| 2,048 | -1/+1 · -5/+7 | -1/+0 · -4/+2 | -1/+0 · -2/+5 | -1/+0 · -3/+4 | -3/+0 · -8/+3 | -5/+1 · +0/+1 | -1/+5 · -5/+3 |
| 8,192 | -1/+1 · -4/+7 | -1/+1 · -7/+4 | -1/+1 · -6/+7 | +0/+0 · -6/+4 | -2/+1 · -6/+7 | -4/+2 · -1/+1 | -1/+3 · -8/+4 |

## Measurement 4: encode rate
`encode_` in place on the 8.01 GiB buffer of measurement 2, once per run (`results/stream.json`, "encode"):

| Run | ms | GB/s | NVML SM MHz | NVML W (averaged, lags) |
|---|---:|---:|---:|---:|
| 0 | 444.5 | 19.4 | 1,785 | 112 |
| 1 | 419.3 | 20.5 | 1,785 | 206 |
| 2 | 418.6 | 20.6 | 1,785 | 220 |

In test 3, the host timer around `encode_` of the 500 MiB gate_up gives 26 ms = 20.3 GB/s.

## Running it
From this folder (`incompressible_encodings/demo/decoder/`), on one H100 (sm_90a; the numbers above are for an H100
NVL at its 400 W cap).

Placeholders ("Placeholders" in the repository's README): `POE_MODEL_CACHE` (test 3 and measurement 3 read Qwen3-32B
snapshot 9216db5781bf21249d130ec9da846c4624c16137 from it), `POE_SCRATCH` (`TMPDIR` of `build.sh` and `run.sh`), and
one for this folder:
- **`S2W_VLLM_ENV`**: a shell script that `run.sh` sources to set up the Python environment: Python 3.12 with torch
  (CUDA), numpy, safetensors and nvidia-ml-py. The rows were measured with Python 3.12.14 and torch 2.13.0+cu129, in
  the vLLM environment that `../vllm/` also uses; vLLM itself is not needed here.

Tools: `nvcc` and `cuobjdump` of CUDA 13.4 on `PATH`, `compute-sanitizer`, `nvidia-smi`, `numactl`.

**The GPU guard.** `run.sh` and `common.py` pin one GPU by UUID and PCI bus id. They stop if that GPU is busy (≥ 1 GiB
used or any compute process), and a run stops itself if another process appears on the GPU. In both files the UUID is
the label `GPU-11`: before a GPU run, set `UUID` in `run.sh`, and `UUID` and `BUS` in `common.py`, to your GPU's.
`run.sh` binds the run to NUMA node 0, the node of the measured GPU.

```bash
./build.sh                    # build/s2w.cubin, build/s2w.sass; rewrites build/ptxas.txt, resources.txt, sha256.txt
CUDA_VISIBLE_DEVICES="" python -I reference.py               # CPU self-check of the reference
python sass_counts.py         # measurement 1 (CPU): results/sass_counts.json from cuobjdump of build/s2w.cubin
python sass.py                # the same count, printed (sass.py --json results/sass.json writes the short row)
./run.sh san_memcheck compute-sanitizer --tool memcheck --error-exitcode 9 python tests/san_small.py
./run.sh san_racecheck compute-sanitizer --tool racecheck --error-exitcode 9 python tests/san_small.py
./run.sh san_synccheck compute-sanitizer --tool synccheck --error-exitcode 9 python tests/san_small.py
./run.sh san_initcheck compute-sanitizer --tool initcheck --error-exitcode 9 python tests/san_small.py
./run.sh test_gpu python tests/test_gpu.py                   # tests 1, 2 and graph capture
./run.sh test_weights python tests/test_weights.py           # test 3
./run.sh stream python bench/stream.py 20 3                  # measurements 2 and 4
./run.sh panel python bench/panel.py 20 3                    # measurement 3
./run.sh panel_whole python bench/panel_whole.py 20 3        # measurement 3, the whole-matrix GEMM
python tables.py              # every table and figure of this README, from the rows (CPU, standard library)
```
- `run.sh NAME CMD` writes `logs/NAME.log` and adds the launch and end to `logs/runs.log`; the scripts write
  `results/*.json`. A rerun replaces the shipped rows and logs. Measured durations of the last runs
  (`python tables.py runs`): `stream` 2 min 16 s, `panel` 8 min 07 s, `panel_whole` 1 min 28 s, every test under 10 s.
- `results/sanitizers.json` summarises the four `logs/san_*.log` and their lines in `logs/runs.log`; no script writes
  it.
- `test_weights.py` writes the snapshot path into its row (`notes`); replace it by `<POE_MODEL_CACHE>` before
  committing a new row.
- Rebuilding gives a cubin with another sha256 than the measured one: with `-lineinfo` the cubin holds the source
  file's path. The SASS listing does not; compare listings instead (see "Differences from the measured code").
  `build.sh` writes absolute paths into `build/sha256.txt`; the shipped one has `<repo>` instead.

## Files
| File | What |
|---|---|
| `kernels/s2w.cu` | the kernels: encode, decode, copy (null decoder) and read-only, each in a 16-byte (`_v2`) and an 8-byte (`_v1`) version; the instrumented twins (`_clk`) of the `_v2` kernels; a per-word test kernel (`s2w_words`: fast path and exact fallback) |
| `build.sh` | nvcc 13.4 → `build/s2w.cubin` (sm_90a SASS only), its SASS listing, ptxas output, registers per kernel, sha256 |
| `s2w/__init__.py` | the package: `encode_`, `decode_rows`, `copy_rows`, `load`; launches through the driver API (ctypes) |
| `reference.py` | the CPU reference in Python integers, with its self-check (`python -I reference.py`) |
| `tests/test_gpu.py`, `tests/test_weights.py`, `tests/san_small.py` | tests 1–3 and graph capture; the small program run under compute-sanitizer (test 4) |
| `bench/stream.py`, `bench/panel.py`, `bench/panel_whole.py`, `bench/harness.py` | measurements 2–4 and their timing harness (single and cap modes, NVML sampling) |
| `bench/dev_*.py` | development checks (rates, host time per call, L2-resident panels, segments per row); no reported number; output in `logs/dev_*` |
| `common.py`, `run.sh` | the GPU guard (free check, a watchdog for other processes, NVML Xid events), the NVML sampler, the rows' provenance; `run.sh` runs one step |
| `sass.py` | measurement 1: the static count from `cuobjdump -sass` of the cubin (`results/sass.json`) |
| `sass_counts.py` | the same count from a listing or the cubin, with per-opcode counts and the sources' sha256 (`results/sass_counts.json`) |
| `tables.py` | prints this README's tables and figures from the rows (CPU, standard library) |
| `results/` | `test_gpu.json`, `test_weights.json`, `sanitizers.json`, `sass.json`, `sass_counts.json`, `stream.json`, `panel.json`, `panel_whole.json` |
| `logs/` | the output of every step; `runs.log`: launch and end of every run (CET) |
| `build/ptxas.txt`, `build/resources.txt`, `build/sha256.txt` | records of the measured build: ptxas output, registers and spills per kernel, sha256 of the kernel source and the cubin |
| `build/dec_v2.txt` | an earlier SASS listing of the decode kernel, from before the final build; no number here comes from it |

Not in the repository: `build/s2w.cubin` and `build/s2w.sass`; `build.sh` makes them.

## Differences from the measured code
The rows record the sha256 of the files each run used (`meta.sha256`; `build/sha256.txt` for the build). Every row
records the same kernel source, cubin and package. The shipped files differ from the measured ones as listed here, so
the recorded sha256 values refer to the measured versions (`python tables.py runs`):

| File | sha256 recorded (first 12) | sha256 now |  |
|---|---:|---:|---:|
| `bench/panel.py` | 15810c4f2d7c | ee175b3d855c | changed |
| `bench/panel_whole.py` | 3c07515eb6f6 | 0122ceda5d63 | changed |
| `bench/stream.py` | 0fb66d3f5769 | 08af09b7a273 | changed |
| `build/s2w.cubin` | 5f0896a7fbea | not in the repository | – |
| `common.py` | 2a74cb38d8e4 | 143921c4a433 | changed |
| `kernels/s2w.cu` | 8b9e0e4acff7 | 477e2b8463b6 | changed |
| `s2w/__init__.py` | a631977d07f0 | b3f4203f9514 | changed |
| `tests/san_small.py` | 1ed8bb7141cf | 1ed8bb7141cf | same |
| `tests/test_gpu.py` | 3b2d2e50df7b | 063f9be0a6ba | changed |
| `tests/test_weights.py` | 7b18259bbd76 | 2808a53f1768 | changed |

- **Paths.** `tests/test_weights.py`, `bench/panel.py`, `bench/panel_whole.py`: the Qwen3-32B snapshot is found under
  `POE_MODEL_CACHE` (same snapshot) instead of a fixed path; unset, they stop with a message. `build.sh`: `TMPDIR` is
  `$POE_SCRATCH/tmp`, and `nvcc` and `cuobjdump` come from `PATH` instead of a fixed CUDA 13.4 location. `run.sh`: the
  folder is the script's own, the Python environment is the script named by `S2W_VLLM_ENV`, `TMPDIR` is
  `$POE_SCRATCH/tmp`; unset, they stop with a message. `sass.py`: `cuobjdump` from `PATH`.
- **References to working notes** in docstrings and comments now point to this README: `reference.py`,
  `s2w/__init__.py`, `tests/test_gpu.py`, `tests/test_weights.py`, `bench/stream.py`, `bench/panel.py`, and comment
  lines 2 and 101 of `kernels/s2w.cu`. The measurement and test numbers in docstrings and in the rows' notes are the
  ones used here.
- **`kernels/s2w.cu`: two comment lines only.** Compiled with the same nvcc (13.4, V13.4.92) and flags on 15 Dec 2026
  (CPU only), the shipped file gives a SASS listing identical to the measured build's (sha256 e7fdf3a0…, the listing
  recorded in `results/sass_counts.json`).
- **GPU identifier.** In `common.py` and `run.sh` the GPU's UUID is replaced by the label `GPU-11`, which is why
  `common.py`'s sha256 differs; the guard needs the real UUID (see "Running it").
- **`sass.py`** differs from the version that wrote `results/sass.json` only in the `cuobjdump` path.
  `results/sass_counts.json` records the sha256 of the shipped `sass.py` and `sass_counts.py`.
- **New:** `sass_counts.py`, `results/sass_counts.json`, `tables.py`, this README.
- **Rows and logs** are unchanged except for identifiers: the GPU's UUID (`GPU-11`) and paths (`<POE_MODEL_CACHE>`,
  `<HF_HOME>`, `<repo>`).
- **Not included:** the cubin and its SASS listing (54 MB; the counts are in `results/sass_counts.json`), and the
  working notes of the study.
