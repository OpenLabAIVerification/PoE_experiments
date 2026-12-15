<!-- version of 2026-12-07T14:18:55Z (UTC) -->
# Phase 1b: per-activation encodings with an additive sparse mask (CPU numerics plus theory)

Started 2026-12-07, in parallel with phase 1 (the author). Read `PHASE1_BRIEF.md` first: its task, threat model (tier 1,
all-zero plaintext as the worst case), measured H100 constants and rules apply here too, with the exceptions below.

## The idea (from a GPT proposal the author forwarded)
Pay for the encoding per activation vector, not per weight. For a committed m x n weight matrix W, draw from fresh
per-replica randomness a sparse invertible matrix A and a sparse matrix B (about 4 non-zeros per row each), store a
dense C, and compute W.x from C with sparse corrections on the vectors:
- input side (A is n x n): C.A = W + B, inference W.x = C.(A.x) - B.x;
- output side (A is m x m): A.C = W + B, inference W.x = A.(C.x) - B.x.
The extra work is about 4(m + n) multiply-adds per token against m.n for the product (0.195% for a square 4,096
layer). The additive B gives C full entropy even for W = 0, which a purely multiplicative change of basis cannot.
GPT also showed that an exact INT8 version is impossible (an affine bijection of the signed integer box onto itself is
a signed permutation), so this lives in floating point with a quality tolerance.

## Problems already identified (check them, do not assume them)
1. **Orientation attack.** With A on the input side of a tall matrix (m > n, e.g. Qwen3-8B gate/up 12288 x 4096), an
   all-zero-weight cheater stores A^-1 (n x n) and the sparse B, and computes any stored row as a combination of 4 rows
   of A^-1: C[i,:] = sum_k B[i,k] A^-1[k,:]. Memory saving about 1 - (bytes of A^-1)/(bytes of C); a probe costs a few
   small reads. Proposed fix: put A on the larger side (output side for gate/up, input side for down).
2. **Conditioning against locality.** The cheater must reproduce stored FP8 bytes, which needs only about 3-4
   significant bits. If A is well conditioned, entries of A^-1 decay with distance in A's sparsity graph (Demko-Moss-
   Smith; Benzi-Golub), so a truncated expansion (Neumann series, a few solver iterations, a local neighbourhood) may
   reproduce most bytes, with stored corrections for the rest. If A is ill conditioned, C is large and A.(C.x) - B.x
   cancels catastrophically in FP8/BF16. On a random 4-per-row graph a neighbourhood grows about 4^d, so "local" may
   still be thousands of multiply-adds per entry: quantify it.
3. **Quality.** B must be about as large as W, so FP8 rounding noise on C grows; measure it against plain FP8 of W.

## Questions to answer, with numbers
- For Qwen3-8B MLP matrices (gate, up 12288 x 4096; down 4096 x 12288; real BF16 weights of a few layers), A on the
  larger side, A = I + eps.E (E random sparse, about 4 per row, scaled), B sparse with a magnitude scale beta relative
  to W: sweep eps and beta.
  1. Fidelity: relative output error of the encoded path (C stored in block-FP8 E4M3 with one scale per 128 x 128 tile,
     corrections in BF16 or FP32) against W.x, next to plain block-FP8 of W, on activations with realistic outlier
     channels (Gaussian plus a few large channels; say what you used). Also W = 0 (tier 1).
  2. Cheater: the least work to reproduce a challenged 128-byte sector (128 consecutive FP8 codes of one row) exactly:
     Neumann terms or solver iterations needed, multiply-adds, bytes read and dependent steps; the fraction of codes
     reproduced at each truncation and the correction storage for the rest; time-memory tradeoffs (storing partial
     inverses, rows of A^-1, neighbourhood tables) and the memory saving each buys.
  3. Confirm or refute the orientation attack numerically (small scale is fine) and check the fix.
  4. Compare per-probe cheater cost with the lane chain's honest round (about 1.7 us, about 4.3 MB per round, about
     33,600 probes of 128 B per round) and with the phase-1 cards' cheater estimates.
- Theory: the honest cost per token (sparse gathers, fusion with the GEMM, where B.x and A.(C.x) run, before SiLU), the
  cheater's lower bound under stated assumptions (decay rate as a function of eps and the graph's expansion), and
  variants within the family (other sparsity patterns, A on both sides, low-rank plus sparse masks, combining with our
  function-preserving transforms). Is there a parameter window where fidelity is acceptable and the cheater pays at
  least 3x the deadline?

## Rules (as PHASE1_BRIEF.md, with these changes)
- CPU only. torch may be used on the CPU for FP8 rounding (`torch.float8_e4m3fn`), but only with
  `CUDA_VISIBLE_DEVICES=""` set in the same command, and never call anything in `torch.cuda` or move tensors to a GPU.
  numpy and scipy are fine. Python: `<venv>/bin/python`.
- Limit threads: `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`, and run under `nice -n 10`. This node
  serves other jobs; keep any single run under about 30 minutes and 64 GB of RAM.
- Weights (read only): `<HF_HOME>/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/`
  (BF16 safetensors; `model.safetensors.index.json` maps tensors to shards).
- Write only under `~/PoE-m1-m2-rotation/rotation/encodings/phase1b/<your label>/`; save every script and its output.
