# S2-64-encoded weights in vLLM: Qwen3-32B BF16 on one H100 NVL at the 400 W cap

The weights of every linear layer of Qwen3-32B are stored in an encoded form (S2-64) inside vLLM and decoded again in
every forward pass, panel by panel, just before a stock cuBLAS GEMM uses them. Everything below was measured on
2026-12-15 (times in UTC) on one H100 NVL, `GPU-12` (PCI bus C4) of the server `nvl-node-2`, at its 400 W power cap.

## Question
Incompressible encodings store the weights in a form that is cheap to decode but expensive to rebuild, so that a
prover who frees weight memory cannot rebuild it in time to answer a memory challenge. S2-64 is such a form: each 64-bit
word (four BF16 weights) is XORed with a key derived from the session key, the matrix, the row and the word position,
then passed through two modular square roots with a small permutation in between. Decoding inverts this with two
modular squarings, which are cheap; rebuilding the stored form needs the two square roots, which are expensive. The
definition, the GPU kernels and their own measurements are in `../decoder/`.

An honest server must then decode every weight once per forward pass. **What does that cost when serving with vLLM at
the power cap, for decode steps (batches 1 to 256) and for prefill (chunks of 128 to 8,192 tokens)? How much of it is
the decoding itself, and how much is the panelling that lets a stock GEMM consume decoded weights?**

Three modes, with the same vLLM settings and KV pool:
- **plain**: unmodified vLLM; the plugin is not loaded.
- **copy**: the plugin with a null decoder. Each weight matrix is processed in **row panels** (blocks of consecutive
  rows). A panel is copied unchanged into a scratch buffer, then one cuBLAS GEMM consumes it. This mode measures the
  cost of panelling and of the extra data movement, without any decoding.
- **s2w** (S2-64 weights): the same panels and GEMMs, but each panel is decoded instead of copied.

A **pass** is one step of vLLM's engine: input preparation, the forward pass, lm_head and greedy sampling. Per pass:
**total** = s2w/plain − 1; **panel cost** = copy/plain − 1; **decode work** = (s2w − copy)/plain. The total is the
sum of the other two.

## Answer
All figures are measured (5 interleaved rounds per mode; medians, with the range of the per-round ratios in the tables).
- **The integration is correct.** Every panel of all 257 encoded matrices decodes bit for bit to the original weights
  (2,031 of 2,031 panels in the 32 MiB plan, 1,048 of 1,048 in the 64 MiB plan), and after a run all 257 matrices
  still decode to the checkpoint bytes. s2w produces the same tokens and bit-identical logits as copy (2,112 of 2,112
  logits rows). copy and plain differ about as much as plain vLLM differs from itself between batch sizes: 24 of 36
  requests identical in both comparisons, largest logit difference 1.71875 against 1.6640625.
- **Decode steps cost +237.9% (batch 1) to +103.0% (batch 256) per pass.** Most of that is the panelling: copy alone
  adds +189.1% at batch 1 and +72.6% at batch 256. The decode work itself adds +43.8% to +54.1% at batches 1–128 and
  +30.4% at batch 256 (10.91 to 18.13 ms per pass).
- **Prefill amortises the decode**, because one decode per pass is shared by all tokens of the pass: total +178.8% at
  128 tokens, +67.5% at 512, +20.0% at 2,048 and +3.5% at 8,192. The decode work falls from +53.6% to +2.4%, the panel
  cost from +125.2% to +1.1%.
- **At small batches the panelling, not the decoding, is the problem.** Each panel is a separate GEMM, and the
  weights move twice (written to the scratch, read back by the GEMM). Fixed 16 MiB panels are worse than the 32/64 MiB
  plan (batch 1: +301.2%; 8,192 tokens: +14.0%). Decoding the next panel on a second stream changes the s2w pass time by
  −2.3% to +0.3%, because s2w already runs at the power cap.
- The cost model in `../../synthesis/` gives the floor for this design (decode work only, after a fused
  decode-and-multiply kernel and with decoded panels kept in L2) and compares that floor with these totals
  (`../../synthesis/COST_MODEL.md`).

## How it hooks into vLLM
- **An out-of-tree quantization method `s2w`** (`s2w_vllm/__init__.py`), registered with vLLM's
  `register_quantization_config` and selected with `LLM(..., quantization="s2w")`. The engine core runs in the
  benchmark's process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, in every mode), so importing `s2w_vllm` before the engine is
  built registers it where the model is built. Plain mode does not import it.
- **Which matrices are encoded.** `get_quant_method` gives every `LinearBase` layer an `S2WLinearMethod` and the
  `ParallelLMHead` an `S2WLMHeadMethod`; both keep vLLM's unquantised BF16 weights. Per layer these are the merged
  `qkv_proj` (q, k and v rows), `o_proj`, the merged `gate_up_proj` (gate and up rows) and `down_proj`, each encoded as
  one matrix in vLLM's layout; plus `lm_head`. The embedding table and the norms stay plain. After loading,
  `process_weights_after_loading` gives each matrix a fixed id from its layer prefix and encodes it in place (mode s2w)
  or leaves it as it is (mode copy).
- **One custom op.** `apply()` calls `s2wdemo::panel_linear(x, weight, matrix_id)` (`s2w_vllm/core.py`), a
  `torch.library.custom_op` with a fake implementation, so `torch.compile` treats it as opaque and CUDA graphs (FULL and
  PIECEWISE) capture its launches. For each row panel it decodes (s2w) or copies (copy) the panel into one persistent
  scratch buffer, then runs `torch.mm(x, panel.t(), out=y[:, r0:r0+n])`: one stock cuBLAS GEMM over the full K, written
  into the panel's column slice of the output. Writing into the slice launches no copy of the output (`test_mm_slice.json`, under Correctness).
  Because every output element comes from one GEMM over the full K, s2w and copy compute bit-identical outputs. The
  op uses only the current stream, allocates only its output and never synchronises with the host. The panel plan
  and the mode are looked up at run time by matrix id, so the compiled graph and its cache are the same for every
  panel size and both modes.
- **Panel plans.** Equal panels near a target size, a multiple of 64 rows. The measured plan uses panels of about
  32 MiB for calls with fewer than 1,024 tokens and about 64 MiB from 1,024 tokens on (`S2W_PANEL_MIB=0:32,1024:64`),
  chosen from the kernel-level sweep below; fixed 16 MiB panels were measured alongside. One scratch buffer holds the
  largest panel.
- **The decoder** is `../decoder/s2w` (`S2W_DECODER=real`): `encode_`, `decode_rows` and `copy_rows` (the null decoder
  of mode copy, with the same launch geometry and memory access). Before it was ready, a stand-in with the same
  interface (`standin/s2w`: encoding does nothing, decoding copies) was used for the stand-in sweeps and the first
  trial runs.

### Setup (as recorded in the rows)
- GPU: NVIDIA H100 NVL GPU-12, PCI bus 00000000:C4:00.0, power limit 400 W, max SM clock 1785 MHz, driver 595.112.07
- vLLM 0.28.1rc1.dev472+gd9105ea80, torch 2.13.0+cu129, CUDA runtime 12.9; model Qwen/Qwen3-32B revision 9216db5781bf21249d130ec9da846c4624c16137
- vLLM settings (every mode): KV pool 23,181,918,208 B = 5,527 blocks of 16 tokens (88,416 tokens usable), max_model_len 32,768, max_num_seqs 256, max_num_batched_tokens 8,192, prefix caching on, CUDA graphs FULL_AND_PIECEWISE (capture sizes 1-512, 51 sizes), compilation mode 3, model runner vllm.v1.worker.gpu.model_runner
- Encoded: 257 matrices, 63,967,068,160 B; parameters 65,524,246,528 B; left plain (embedding table and norms) 1,557,178,368 B = 2.38%
- Panel plan for calls with fewer than 1,024 tokens: target 32 MiB, 2,031 panels per pass; panel MiB by matrix: qkv_proj 25.0, o_proj 26.0/27.0, gate_up_proj 31.2, down_proj 31.2, lm_head 17.5/31.9
- Panel plan for calls with 1,024 tokens or more: target 64 MiB, 1,048 panels per pass; panel MiB by matrix: qkv_proj 50.0, o_proj 40.0, gate_up_proj 62.5, down_proj 62.5, lm_head 60.6/61.9
- Fixed 16 MiB plan: 3,932 panels per pass
- Scratch: 1 x 65,536,000 B (32/64 MiB plans); 1 x 17,039,360 B (16 MiB); pipelined 2 x 65,536,000 B, second stream below 1,024 tokens per call
- Decoder: real, cubin sha256 5f0896a7fbea5bf42e82364831c616a8461d53bef7f25195404b4c8befe4a4c4, row multiple 64
- overhead_main.json: rounds series main: plain 5, copy 5, s2w 5; launches 2026-12-15 15:47-16:34 UTC
- overhead_final.json: rounds series main: plain 5, copy 5, s2w 5; series decbig: plain 5, copy 5, s2w 5; launches 2026-12-15 15:47-16:59 UTC
- overhead_pipelined.json: rounds series pipe: plain 5, copy 5, s2w 5; launches 2026-12-15 17:00-17:29 UTC
- Time of a pass: pass_ms: host wall time from before execute_model (synchronised) to after sample_tokens (synchronised): input preparation, forward, lm_head, greedy sampling; per round the median of the passes kept (>= 5) after 1 s of back-to-back passes, >= 2.5 s; here the median over rounds
- Engine start-up (LLM() incl. load, encoding, compile, graph capture), timing launches: copy median 48 s (43-105 s, 20 launches); plain median 30 s (29-72 s, 15 launches); s2w median 51 s (47-112 s, 20 launches)

### Measurement
- `bench.py` builds one engine per launch with the vLLM settings of the accounting protocol's baseline trace (BF16,
  max_model_len 32,768, max_num_seqs 256, max_num_batched_tokens 8,192, prefix caching on, seed 0, asynchronous
  scheduling off, CUDA graphs FULL_AND_PIECEWISE), except that the KV pool is fixed in bytes, so that it is the same in
  every mode.
- **Pass time** is the host wall time from just before the model runner's `execute_model` (after a device
  synchronisation) to just after its `sample_tokens` (synchronised). vLLM's V2 model runner computes the logits in
  `sample_tokens`, so the encoded `lm_head` is inside the pass time.
- **Decode** configurations first prefill b requests of random tokens (not timed), then time passes that contain the b
  decodes and nothing else. Batches 1–64 use 1,024-token prompts (series `main`); batches 128 and 256 use 512- and
  224-token prompts (series `decbig`, `--configs dec128c512,dec256c224`) so that all requests fit the KV pool without
  preemption. The context of the timed passes is in the table.
- **Prefill** configurations submit one fresh request of N random tokens per pass (max_tokens 1): no prefix-cache hits,
  attention over the chunk only.
- A **series** is a set of interleaved timing launches; its name (`main`, `decbig`, `pipe`) is the file prefix in
  `results/raw/`. Each launch runs its configurations back to back in an order rotated by round. Per configuration, the first 1 s
  of passes is dropped; then at least 2.5 s and at least 5 passes are kept, and the round's value is their median.
  `run_series.sh` interleaves the modes within each round and rotates their order; 5 rounds. NVML samples the SM clock
  and the power every 50 ms; the tables give the median SM clock and the mean power of the kept passes, for plain,
  copy and s2w in that order ("p/c/s").
- A mixed step (64 decodes plus one 2,048-token chunk in one pass) was also timed in series `main`; it is left out of
  the tables (out of scope here) and stays in the raw rows.

## Correctness
- **After a run** (`--postcheck`): every matrix is decoded panel by panel and compared with the checkpoint's
  safetensors bytes.
- **Runs compared** (`bench.py --task correct`, `compare.py`): 32 text prompts with 64 greedy tokens each, then 4
  random-token prompts with 16 tokens each, prefilled together in one pass that is larger than every CUDA-graph size
  and uses the 64 MiB plan. Logits rows are compared only while both runs have produced the same tokens for a request
  (same context). The logits dumps (`results/raw/*.pt`) were not kept; the comparisons are in `results/compare_*.json`.

Load check (correct_s2w, S2W_VERIFY=1): every panel of every matrix decoded once and compared bit for bit with the original weights, for each panel plan:
- 32 MiB plan: 2,031 of 2,031 panels bit-exact (257 matrices)
- 64 MiB plan: 1,048 of 1,048 panels bit-exact (257 matrices)
- 8-byte words changed by the encoding: 100.0-100.0% per matrix
- After the run (36 requests): 257 of 257 matrices decode to the checkpoint bytes (all equal: True); stored bytes equal to plain: 0 of 257

Correctness runs (2026-12-15, UTC, after engine start-up): correct_s2w 15:41 (32/64 MiB plan); correct_copy 15:43 (32/64 MiB plan); correct_plain 15:43; correct_plain_solo 15:44; correct_s2w_pipe 16:39 (32/64 MiB plan, second stream)

Runs compared (bench.py --task correct, greedy; logits rows compared while both runs have the same context):

| runs | requests identical | tokens equal (by position) | logits rows bit-identical | largest abs. logit difference | argmax equal |
|---|---|---|---|---|---|
| s2w vs copy | 36/36 | 2,112/2,112 | 2,112/2,112 | 0.0 | 2,112/2,112 |
| s2w pipelined vs s2w sequential | 36/36 | 2,112/2,112 | 2,112/2,112 | 0.0 | 2,112/2,112 |
| copy vs plain | 24/36 | 1,728/2,112 | 0/1,726 | 1.71875 | 1,714/1,726 |
| s2w vs plain | 24/36 | 1,728/2,112 | 0/1,726 | 1.71875 | 1,714/1,726 |
| plain, each prompt alone vs plain batched | 24/36 | 1,847/2,112 | 35/1,848 | 1.6640625 | 1,836/1,848 |

- Requests per run: 32 x 64 tokens + 4 x 16 tokens; logits dtype torch.bfloat16
- Kernel level (panel_sweep_real1): s2w output equal to copy bit for bit in 35 of 35 (tokens, panel plan) cases; copy equal to the whole-matrix GEMM in 7 of 35, largest difference 0.0625
- Kernels launched by one panel loop (test_mm_slice.json; the copies are the copies into the scratch): M 1: 32 copies, 32 GEMMs, 32 split-K reductions; M 8: 32 copies, 32 GEMMs, 32 split-K reductions; M 64: 32 copies, 32 GEMMs, 32 split-K reductions; M 512: 32 copies, 32 GEMMs; M 2048: 32 copies, 32 GEMMs; M 8192: 32 copies, 32 memsets, 32 GEMMs
- Panel GEMMs into column slices vs one F.linear (test_mm_slice.json, a gate_up-shaped random matrix): M 1: max diff 0.03125; M 8: max diff 0.015625; M 64: max diff 0.03125; M 512: bit-identical; M 2048: bit-identical; M 8192: bit-identical

- **s2w equals copy bit for bit**, in vLLM (every logits row) and at kernel level (35 of 35 cases). So the decoder
  changes nothing in the computation, and the timing difference between s2w and copy is the decode work alone.
- **copy differs from plain** because the panel GEMMs are smaller than the whole-matrix GEMM and cuBLAS picks other
  kernels for them (split-K at small M; `test_mm_slice.json` above). The size of that difference matches vLLM's own
  batch-size dependence (plain with each prompt alone against plain batched).

## Decode
From `tables.py` — Decode: one new token per sequence (overhead_final.json; series main, decbig; NVIDIA H100 NVL GPU-12, 400 W cap):

| batch | context tokens | plain ms | copy ms | s2w ms | total | panel cost | decode work | SM MHz p/c/s | W p/c/s | rounds; fewest kept passes in a round |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1038-1180 | 22.35 | 64.60 | 75.51 | +237.9% [+237.7, +241.8] | +189.1% [+189.0, +196.0] | +48.8% [+45.9, +50.4] | 1350/1785/1740 | 398/342/394 | 5; 31 |
| 8 | 1038-1169 | 23.79 | 63.68 | 75.46 | +217.1% [+214.9, +219.3] | +167.6% [+167.2, +171.5] | +49.5% [+44.3, +52.1] | 1365/1785/1695 | 398/353/398 | 5; 33 |
| 32 | 1037-1151 | 26.88 | 69.07 | 83.62 | +211.0% [+209.4, +213.3] | +156.9% [+156.5, +160.5] | +54.1% [+49.6, +56.8] | 1230/1785/1605 | 398/385/398 | 5; 29 |
| 64 | 1036-1126 | 33.59 | 74.75 | 92.19 | +174.4% [+173.3, +175.5] | +122.5% [+121.4, +123.3] | +51.9% [+51.7, +53.7] | 1170/1650/1500 | 395/397/397 | 5; 27 |
| 128 | 523-594 | 41.43 | 85.20 | 103.33 | +149.4% [+148.8, +152.3] | +105.6% [+105.0, +108.7] | +43.8% [+42.7, +44.5] | 1080/1530/1410 | 396/397/397 | 5; 23 |
| 256 | 234-280 | 59.17 | 102.16 | 120.15 | +103.0% [+102.1, +105.2] | +72.6% [+71.6, +73.6] | +30.4% [+29.9, +31.6] | 975/1365/1335 | 398/397/397 | 5; 20 |

- batch 1: series main; s2w - copy = 10.91 ms per pass
- batch 8: series main; s2w - copy = 11.78 ms per pass
- batch 32: series main; s2w - copy = 14.55 ms per pass
- batch 64: series main; s2w - copy = 17.44 ms per pass
- batch 128: series decbig; s2w - copy = 18.13 ms per pass
- batch 256: series decbig; s2w - copy = 17.99 ms per pass

## Prefill
From `tables.py` — Prefill: one new request of N tokens per pass (overhead_final.json; series main):

| chunk | plain ms | copy ms | s2w ms | total | panel cost | decode work | SM MHz p/c/s | W p/c/s | rounds; fewest kept passes in a round |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 34.20 | 77.01 | 95.35 | +178.8% [+177.1, +180.5] | +125.2% [+124.6, +127.3] | +53.6% [+52.2, +55.9] | 1095/1545/1425 | 394/397/397 | 5; 25 |
| 512 | 87.71 | 127.89 | 146.95 | +67.5% [+66.3, +67.9] | +45.8% [+45.0, +46.4] | +21.7% [+21.3, +22.0] | 915/1215/1215 | 397/398/398 | 5; 17 |
| 2,048 | 326.00 | 367.47 | 391.06 | +20.0% [+18.7, +20.5] | +12.7% [+12.2, +14.6] | +7.2% [+5.9, +7.2] | 915/990/1020 | 399/399/398 | 5; 6 |
| 8,192 | 1405.41 | 1421.49 | 1455.05 | +3.5% [+3.2, +3.9] | +1.1% [+0.5, +2.3] | +2.4% [+1.5, +2.7] | 930/960/960 | 400/399/399 | 5; 5 |

### Power and clock
- plain runs at the cap in every configuration (394–400 W), with the SM clock at 915–1365 MHz.
- copy at batches 1–32 runs below the cap (342, 353 and 385 W) with the SM clock at its maximum of 1785 MHz: its many
  short kernels are bound by latency, not by power. s2w brings these passes back to the cap (394–398 W). Part of the
  decode work there therefore uses power that copy leaves unused, so the decode work at batches 1–32 is lower than it
  would be on top of a pass already at the cap.
- From batch 64 and in every prefill configuration all three modes run at 394–400 W.

## Fixed 16 MiB panels
Variants `copy@16` and `s2w@16` of series main (files `*_copyP16.json`, `*_s2wP16.json`), against the same plain runs.

From `tables.py` — Fixed 16 MiB panels (overhead_main_16MiB.json: variants copyP16, s2wP16; the same plain runs):

| config | copy ms | s2w ms | total | panel cost | decode work | W p/c/s | total, 32/64 MiB plan |
|---|---|---|---|---|---|---|---|
| batch 1 | 79.61 | 89.67 | +301.2% [+299.7, +311.4] | +256.2% [+256.1, +265.9] | +45.0% [+43.6, +45.5] | 398/276/341 | +237.9% |
| batch 8 | 78.76 | 88.91 | +273.6% [+271.3, +278.5] | +231.0% [+230.5, +237.0] | +42.6% [+40.9, +43.2] | 398/284/348 | +217.1% |
| batch 32 | 83.40 | 93.63 | +248.3% [+247.4, +253.1] | +210.2% [+209.9, +214.8] | +38.0% [+37.0, +39.0] | 398/316/372 | +211.0% |
| batch 64 | 89.68 | 100.81 | +200.1% [+199.8, +201.1] | +167.0% [+165.9, +170.1] | +33.1% [+31.0, +34.4] | 395/347/393 | +174.4% |
| chunk 128 | 89.87 | 103.45 | +202.5% [+202.3, +202.7] | +162.8% [+162.0, +167.6] | +39.7% [+34.8, +40.7] | 394/378/397 | +178.8% |
| chunk 512 | 143.98 | 162.77 | +85.6% [+84.5, +86.4] | +64.2% [+62.5, +64.9] | +21.4% [+21.3, +22.2] | 397/395/395 | +67.5% |
| chunk 2,048 | 402.79 | 424.60 | +30.2% [+29.9, +30.8] | +23.6% [+21.8, +23.8] | +6.7% [+6.5, +8.1] | 399/395/394 | +20.0% |
| chunk 8,192 | 1578.49 | 1601.89 | +14.0% [+12.1, +14.2] | +12.3% [+10.9, +12.7] | +1.7% [+1.2, +1.9] | 400/399/399 | +3.5% |

Smaller panels mean more GEMMs per pass (3,932 instead of 2,031 or 1,048) and a larger panel cost; the decode work stays
about the same (+45.0% at batch 1, +1.7% at 8,192 tokens). At batches 1–32 copy with 16 MiB panels runs further below
the cap (276–316 W).

## Second stream
With `S2W_PIPE=1` the op uses two scratch buffers and decodes panel i+1 on a second stream while panel i's GEMM runs
(only for calls with fewer than 1,024 tokens, `S2W_PIPE_MAX_M=1024`). Its output is bit-identical to the sequential op
(table above). Series `pipe` has its own plain runs; the "sequential" columns are from the decode and prefill tables
above (a different series).

From `tables.py` — Second stream (overhead_pipelined.json: series pipe, its own plain runs; panel i+1 decoded on a second stream while panel i's GEMM runs, below 1,024 tokens per call):

| config | plain ms | copy ms | s2w ms | total | panel cost | decode work | W p/c/s | copy ms sequential | s2w ms sequential | total sequential | copy pipelined / sequential - 1 | s2w pipelined / sequential - 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| batch 1 | 22.37 | 58.21 | 74.72 | +233.9% [+231.0, +234.8] | +160.1% [+159.9, +160.6] | +73.8% [+70.4, +74.9] | 398/397/397 | 64.60 | 75.51 | +237.9% | -9.9% | -1.0% |
| batch 8 | 23.85 | 58.94 | 75.66 | +217.3% [+214.2, +218.8] | +147.2% [+146.4, +148.3] | +70.1% [+66.9, +71.6] | 398/398/398 | 63.68 | 75.46 | +217.1% | -7.4% | +0.3% |
| batch 32 | 26.84 | 68.24 | 82.31 | +206.7% [+205.0, +206.9] | +154.2% [+152.4, +154.4] | +52.4% [+52.0, +52.6] | 398/396/398 | 69.07 | 83.62 | +211.0% | -1.2% | -1.6% |
| batch 64 | 33.67 | 75.27 | 91.49 | +171.7% [+171.2, +172.4] | +123.6% [+123.0, +124.5] | +48.2% [+47.3, +48.5] | 396/397/397 | 74.75 | 92.19 | +174.4% | +0.7% | -0.8% |
| batch 128 | 41.47 | 82.71 | 100.94 | +143.4% [+141.8, +144.6] | +99.5% [+98.0, +99.7] | +44.0% [+43.5, +44.9] | 396/397/397 | 85.20 | 103.33 | +149.4% | -2.9% | -2.3% |
| batch 256 | 59.57 | 99.59 | 117.35 | +97.0% [+96.3, +97.8] | +67.2% [+66.7, +67.6] | +29.8% [+29.2, +30.6] | 398/398/398 | 102.16 | 120.15 | +103.0% | -2.5% | -2.3% |
| chunk 128 | 34.37 | 75.55 | 94.03 | +173.5% [+172.7, +173.9] | +119.8% [+119.2, +120.3] | +53.8% [+52.9, +54.2] | 395/397/397 | 77.01 | 95.35 | +178.8% | -1.9% | -1.4% |
| chunk 512 | 89.01 | 128.26 | 146.78 | +64.9% [+64.4, +65.8] | +44.1% [+43.7, +44.9] | +20.8% [+20.3, +21.2] | 397/400/399 | 127.89 | 146.95 | +67.5% | +0.3% | -0.1% |

The overlap makes copy up to 9.9% faster (batch 1), because sequential copy runs below the cap. s2w changes by −2.3% to
+0.3%: sequential s2w is already at the cap, and overlapping work cannot add work per second there. Because the copy
baseline gets faster, the split moves from panel cost to decode work (batch 1: decode work +73.8% instead of +48.8%).
The tables above use the sequential op.

## Kernel level: the panel op outside vLLM
`panel_sweep.py` runs the panel op on the linear layers of four real Qwen3-32B layers (merged as in vLLM), captured in
one CUDA graph per variant, at M tokens per call, back to back at the cap. "pipelined" = the second stream as above.

From `tables.py` — Kernel level: the panel op on the linear layers of layers 8-11 (panel_sweep_real1.json, decoder real; one CUDA graph per variant, 2 interleaved rounds of >= 0.5 s warm-up and >= 1.5 s timed; power limit 400 W; finished 2026-12-15 15:37 UTC):

Total s2w/plain - 1 (mean power of the s2w runs):

| tokens M | plain ms | 16 MiB | 16 MiB pipelined | 32 MiB | 32 MiB pipelined | 64 MiB |
|---|---|---|---|---|---|---|
| 1 | 1.233 | +334.7% (325 W) | +270.9% (397 W) | +271.6% (384 W) | +259.9% (398 W) | +281.9% (398 W) |
| 8 | 1.247 | +319.3% (346 W) | +276.1% (397 W) | +262.5% (396 W) | +254.0% (398 W) | +277.0% (398 W) |
| 64 | 1.565 | +262.3% (382 W) | +236.5% (397 W) | +221.3% (397 W) | +218.8% (397 W) | +218.2% (397 W) |
| 128 | 2.058 | +206.3% (397 W) | +203.6% (397 W) | +174.3% (397 W) | +176.3% (397 W) | +162.3% (398 W) |
| 512 | 5.238 | +84.5% (396 W) | +81.9% (397 W) | +64.1% (396 W) | +63.8% (400 W) | +66.4% (396 W) |
| 2048 | 19.021 | +27.9% (395 W) | +27.8% (398 W) | +25.2% (398 W) | +29.1% (398 W) | +18.8% (399 W) |
| 8192 | 76.011 | +12.5% (399 W) | +15.4% (399 W) | +3.2% (399 W) | +5.2% (399 W) | +1.8% (399 W) |

Panel cost copy/plain - 1 / decode work (s2w - copy)/plain:

| tokens M | 16 MiB | 16 MiB pipelined | 32 MiB | 32 MiB pipelined | 64 MiB |
|---|---|---|---|---|---|
| 1 | +276.0% / +58.7% | +233.3% / +37.5% | +205.4% / +66.2% | +212.8% / +47.2% | +207.6% / +74.3% |
| 8 | +261.3% / +58.1% | +229.6% / +46.5% | +193.0% / +69.5% | +210.1% / +43.9% | +202.7% / +74.2% |
| 64 | +212.1% / +50.2% | +192.6% / +43.8% | +151.0% / +70.4% | +188.4% / +30.5% | +158.5% / +59.7% |
| 128 | +159.9% / +46.4% | +147.5% / +56.0% | +117.5% / +56.8% | +144.5% / +31.7% | +115.2% / +47.1% |
| 512 | +60.0% / +24.5% | +64.9% / +17.1% | +41.0% / +23.2% | +52.3% / +11.6% | +44.5% / +21.9% |
| 2048 | +20.1% / +7.7% | +23.0% / +4.8% | +18.2% / +7.0% | +23.8% / +5.3% | +12.3% / +6.5% |
| 8192 | +10.2% / +2.3% | +14.4% / +1.0% | +0.4% / +2.8% | +3.6% / +1.5% | -0.4% / +2.2% |

Round to round: the totals of the two rounds differ by at most 14.5 percentage points (32 MiB, M 64); plain's two round medians differ by at most 4.0% (M 64). Words changed by the encoding: 100%.

These results set the plan used in vLLM. At M 2,048 and 8,192, 64 MiB panels are clearly better (+18.8% and +1.8%,
against +25.2% and +3.2% with 32 MiB and +27.9% and +12.5% with 16 MiB). Below that, 32 and 64 MiB are close (32 MiB
better at M 1, 8 and 512, 64 MiB at M 64 and 128), and 16 MiB is the worst. The plan therefore switches from 32 to
64 MiB at 1,024 tokens per call.

**Stand-in decoder** (copy only; measured before the decoder was ready). The first sweep, by panel size (the SM copy
below is an elementwise copy kernel on the SMs, as opposed to a `cudaMemcpyAsync`):

Stand-in (stand-in decoder, earlier revision; its copy kernel is not recorded; panel_sweep_standin.json, 2 rounds, finished 2026-12-15 15:20 UTC): copy/plain - 1 (mean power):

| tokens M | plain ms | 2 MiB | 4 MiB | 8 MiB | 16 MiB | 32 MiB | 64 MiB |
|---|---|---|---|---|---|---|---|
| 1 | 1.244 | +1095.3% (186 W) | +636.7% (189 W) | +394.4% (233 W) | +263.4% (283 W) | +202.9% (384 W) | +196.4% (399 W) |
| 8 | 1.244 | +1120.3% (189 W) | +643.3% (195 W) | +396.8% (239 W) | +258.5% (294 W) | +197.7% (390 W) | +193.5% (398 W) |
| 32 | 1.356 | +1078.1% (200 W) | +616.7% (214 W) | +383.0% (255 W) | +241.6% (319 W) | +195.7% (397 W) | +183.8% (398 W) |
| 64 | 1.548 | +951.9% (203 W) | +537.6% (224 W) | +329.9% (280 W) | +213.8% (345 W) | +176.0% (398 W) | +157.8% (398 W) |
| 128 | 2.081 | +690.9% (227 W) | +388.1% (261 W) | +243.1% (317 W) | +155.1% (390 W) | +125.6% (398 W) | +110.0% (399 W) |
| 512 | 5.238 | +281.9% (311 W) | +158.5% (391 W) | +104.2% (395 W) | +62.7% (395 W) | +45.3% (400 W) | +43.4% (398 W) |
| 2048 | 19.193 | +96.6% (395 W) | +44.7% (400 W) | +31.1% (400 W) | +19.3% (397 W) | +18.2% (399 W) | +13.1% (399 W) |
| 8192 | 74.916 | +80.4% (397 W) | +43.7% (399 W) | +23.8% (399 W) | +13.5% (400 W) | +2.3% (399 W) | +1.5% (399 W) |

The same sweep with the stand-in's SM copy kernel (`panel_sweep_standin_sm.json`) gives nearly the same overheads (for
example +266.9% at M 1 with 16 MiB panels, +0.1% at M 8,192 with 64 MiB). With a second stream (`panel_sweep_standin_pipe.json`):

Stand-in (stand-in decoder, SM copy, sequential and pipelined; panel_sweep_standin_pipe.json, 2 rounds, finished 2026-12-15 15:29 UTC): copy/plain - 1 (mean power):

| tokens M | plain ms | 16 MiB | 16 MiB pipelined | 8 MiB pipelined | 32 MiB | 32 MiB pipelined |
|---|---|---|---|---|---|---|
| 1 | 1.227 | +275.1% (286 W) | +192.1% (369 W) | +323.3% (276 W) | +207.0% (366 W) | +171.8% (399 W) |
| 8 | 1.251 | +260.1% (305 W) | +188.6% (388 W) | +320.0% (287 W) | +192.8% (387 W) | +167.5% (398 W) |
| 64 | 1.551 | +216.8% (351 W) | +185.7% (397 W) | +254.4% (343 W) | +172.4% (398 W) | +155.3% (397 W) |
| 512 | 5.145 | +66.1% (395 W) | +66.9% (401 W) | +91.9% (396 W) | +47.6% (400 W) | +52.6% (400 W) |
| 2048 | 19.235 | +19.4% (397 W) | +22.2% (398 W) | +36.8% (399 W) | +19.4% (399 W) | +22.6% (400 W) |
| 8192 | 75.393 | +12.2% (400 W) | +15.5% (400 W) | +27.3% (400 W) | +2.3% (399 W) | +5.0% (398 W) |

From `tables.py` — Probe: one panel at a time, one token (l2_test.json; SM copy; CUDA graphs; microseconds per panel):

| panel MiB | copy into scratch | GEMV on the scratch panel (L2-warm) | GEMV on distinct panels (HBM) | copy then GEMV | same bytes in one whole-matrix GEMV | copy then GEMV / whole |
|---|---|---|---|---|---|---|
| 4 | 3.37 (1,243 GB/s) | 5.95 | 6.26 | 9.28 | 1.67 | 5.5x |
| 8 | 5.77 (1,453 GB/s) | 6.97 | 7.20 | 12.06 | 2.29 | 5.3x |
| 16 | 10.04 (1,671 GB/s) | 11.70 | 11.80 | 20.20 | 4.59 | 4.4x |
| 32 | 20.36 (1,648 GB/s) | 20.62 | 20.33 | 38.45 | 9.18 | 4.2x |

At one token, a GEMV on a 16 MiB panel that is already in L2 takes 11.70 µs; the same bytes inside one whole-matrix
GEMV take 4.59 µs. With the copy into the scratch first, a panel takes 20.20 µs, 4.4 times the whole-matrix GEMV.

## Open problems
- **Panel cost at small batch.** Copy alone adds +189.1% at batch 1 and +125.2% to a 128-token chunk. The causes,
  measured at kernel level: every panel is a separate stock GEMM with a fixed cost that a whole-matrix GEMV does not
  pay, and the weights move twice (written to the scratch by the copy or decode kernel, then read back by the GEMM),
  where plain reads each weight byte once. Larger panels help up to about 32 MiB and then stop helping at small M
  (stand-in copy at one token: +1095.3% with 2 MiB, +202.9% with 32 MiB, +196.4% with 64 MiB), and a second stream
  changes s2w by at most 2.3% at the cap. The cost model's floor assumes a fused decode-and-multiply kernel for small
  batches (decoded words consumed in registers or shared memory, no scratch round trip); that kernel does not exist
  yet.
- **Decode kernel speed.** The decode work alone adds 10.91–18.13 ms per pass (+43.8% to +54.1% at batches 1–128,
  +53.6% to a 128-token chunk), on top of the panel cost. A faster decoder, or decoding inside the GEMM, is needed
  before the small-batch cost can approach the floor. The decoder's own speed is measured in `../decoder/`.

## Running it
GPU commands run from this folder on one free H100 NVL (the weights, the KV pool and the scratch must fit in its
memory), each launch through `run_gpu.sh`. Software: the vLLM build recorded in the rows,
`0.28.1rc1.dev472+gd9105ea80` (a development build; `+gd9105ea80` is its vLLM commit), with torch 2.13.0+cu129,
`pynvml` and `safetensors`, and driver 595.112.07; the model `Qwen/Qwen3-32B` at revision
`9216db5781bf21249d130ec9da846c4624c16137` in the Hugging Face cache.

Placeholders (unset, the scripts stop with a message that names them):

| Variable | What | Used by |
|---|---|---|
| `S2W_VLLM_ENV` | a shell script that `run_gpu.sh` sources: it puts the vLLM environment's Python first on `PATH` and sets `HF_HOME` so that vLLM finds the model. The measured one also set `HF_HUB_OFFLINE=1` and `VLLM_USE_FLASHINFER_SAMPLER=0` (greedy decoding never calls FlashInfer's sampling kernel) | `run_gpu.sh` |
| `S2W_GPU_UUID` | the UUID of the GPU to use (`nvidia-smi -L`) | `run_gpu.sh` (sets `CUDA_VISIBLE_DEVICES`; the scripts open NVML by this UUID) |
| `POE_SCRATCH` | a local disk: temporary files and the vLLM, Inductor and Triton caches (`vllm_s2w_demo/`) | `run_gpu.sh` |
| `POE_MODEL_CACHE` | the Hugging Face hub cache with the Qwen3-32B snapshot, read directly as safetensors | `bench.py --postcheck`, `panel_sweep.py` (through `placeholders.py`) |

```bash
cd incompressible_encodings/demo/vllm
export S2W_VLLM_ENV=<S2W_VLLM_ENV> S2W_GPU_UUID=<GPU UUID> POE_SCRATCH=<POE_SCRATCH> POE_MODEL_CACHE=<POE_MODEL_CACHE>
(cd ../decoder && ./build.sh)                        # the decoder's cubin, see ../decoder/
export S2W_DECODER=real S2W_PANEL_MIB=0:32,1024:64
# correctness: load check and post-run check (s2w), copy, plain batched, plain one prompt at a time
./run_correct.sh correct
S2W_PIPE=1 S2W_PIPE_MAX_M=1024 ./run_gpu.sh correct_s2w_pipe python bench.py --mode s2w --task correct \
  --out results/raw/correct_s2w_pipe
source "$S2W_VLLM_ENV"                               # compare.py needs torch to read the .pt logits dumps
python compare.py results/raw/correct_s2w.pt results/raw/correct_copy.pt --out results/compare_s2w_vs_copy.json
python compare.py results/raw/correct_copy.pt results/raw/correct_plain.pt --out results/compare_copy_vs_plain.json
python compare.py results/raw/correct_s2w.pt results/raw/correct_plain.pt --out results/compare_s2w_vs_plain.json
python compare.py results/raw/correct_plain_solo.pt results/raw/correct_plain.pt --out results/compare_plain_solo_vs_plain.json
python compare.py results/raw/correct_s2w_pipe.pt results/raw/correct_s2w.pt --out results/compare_s2w_pipe_vs_s2w.json
# timing: 5 interleaved rounds per series (variant@16 = fixed 16 MiB panels; a trailing p = second stream)
./run_series.sh main 5 0 plain copy s2w copy@16 s2w@16
BENCH_ARGS="--configs dec128c512,dec256c224" ./run_series.sh decbig 5 0 plain copy s2w
S2W_PIPE_MAX_M=1024 BENCH_ARGS="--configs dec1,dec8,dec32,dec64,dec128c512,dec256c224,pre128,pre512" \
  ./run_series.sh pipe 5 0 plain copyp s2wp
python aggregate.py main decbig --out results/overhead_final.json      # CPU, standard library
python aggregate.py main --out results/overhead_main.json
python aggregate.py main --copy copyP16 --s2w s2wP16 --out results/overhead_main_16MiB.json
python aggregate.py pipe --copy copyp --s2w s2wp --out results/overhead_pipelined.json
# kernel level
./run_gpu.sh sweep_real1 python panel_sweep.py --out results/panel_sweep_real1.json --rounds 2 \
  --variants plain,copy@16,s2w@16,copy@16p,s2w@16p,copy@32,s2w@32,copy@32p,s2w@32p,copy@64,s2w@64 --ms 1,8,64,128,512,2048,8192
S2W_DECODER=standin ./run_gpu.sh sweep_standin_pipe python panel_sweep.py --out results/panel_sweep_standin_pipe.json \
  --variants plain,copy@16,copy@16p,copy@8p,copy@32,copy@32p --rounds 2 --ms 1,8,64,512,2048,8192
./run_gpu.sh l2_test python l2_test.py results/l2_test.json
./run_gpu.sh gemv_test python gemv_test.py results/gemv_test.json
./run_gpu.sh test_mm_slice python test_mm_slice.py results/test_mm_slice.json
# every number of this README, from the shipped rows (CPU, standard library)
python tables.py
```
- `run_gpu.sh` refuses to start if the GPU holds a process or 1 GiB or more of memory, polls every 5 s for other processes on
  the GPU (and stops its own run, marked VOID, if one appears), and logs `nvidia-smi` every 500 ms to
  `logs/NAME.smi.csv`. `run_series.sh` skips launches whose row exists.
- `aggregate.py` reproduces the four shipped `overhead_*.json` files exactly from `results/raw/`. It also prints and
  stores an estimate column from an earlier energy model that is not in this repository; `tables.py` leaves it out.
- The stand-in sweeps `panel_sweep_standin.json` and `panel_sweep_standin_sm.json` ran an earlier `panel_sweep.py` with
  other arguments (see "Differences from the measured code"); the shipped script gives the same sweep with
  `--variants plain,copy@2,copy@4,copy@8,copy@16,copy@32,copy@64` and `S2W_DECODER=standin`.

## Files
| File | What |
|---|---|
| `s2w_vllm/__init__.py` | the vLLM quantization method `s2w` (`S2WConfig`, `S2WLinearMethod`, `S2WLMHeadMethod`) |
| `s2w_vllm/core.py` | the panel op `s2wdemo::panel_linear`, registration and encoding, panel plans, the load check; no vLLM import. Options: `S2W_MODE`, `S2W_DECODER`, `S2W_PANEL_MIB`, `S2W_PIPE`, `S2W_PIPE_MAX_M`, `S2W_VERIFY` |
| `standin/s2w/__init__.py` | the stand-in decoder (same interface; encoding does nothing, decoding copies; `S2W_STANDIN_COPY=sm` or `memcpy`) |
| `bench.py` | one engine per launch: `--task timing` (all configurations, one round) or `--task correct` (tokens and logits; `--postcheck`, `--solo`) |
| `run_gpu.sh`, `run_series.sh`, `run_correct.sh` | one launch on a free GPU; interleaved timing series; the correctness runs |
| `aggregate.py` | the overhead tables of one or more series (CPU) |
| `compare.py` | compares two correctness runs from their `.pt` logits dumps |
| `panel_sweep.py` | the kernel-level sweep of the panel op |
| `l2_test.py`, `gemv_test.py`, `test_mm_slice.py` | probes: one panel at a time against the whole matrix; cuBLAS kernel choice and rate for one panel GEMM (cublasLt and cublas, L2-warm and from HBM; not quoted here); GEMMs into column slices |
| `placeholders.py` | reads `POE_MODEL_CACHE` (stops if unset) |
| `tables.py` | prints every number of this README from `results/` |
| `results/overhead_final.json` | decode and prefill tables (series main and decbig) |
| `results/overhead_main.json`, `results/overhead_main_16MiB.json`, `results/overhead_pipelined.json` | series main alone (32/64 MiB plan), the fixed 16 MiB panels, the second stream |
| `results/compare_*.json` | the correctness comparisons |
| `results/panel_sweep_*.json`, `results/l2_test.json`, `results/gemv_test.json`, `results/test_mm_slice.json` | kernel level |
| `results/raw/*.json` | one file per launch: settings, plugin summary (panel plans, scratch, decoder cubin sha256), every pass (timing) or the generated tokens and checks (correctness), the NVML samples. `try1_*`: the first runs with the stand-in decoder and 16 MiB panels, not used in the tables |
| `logs/` | per launch: output (`NAME.log`) and `nvidia-smi` samples (`NAME.smi.csv`); `launches.txt` (start and end of every launch, UTC); `series_*.txt` (the series' output) |

## Differences from the measured code
- **Placeholders.** `run_gpu.sh` sourced a fixed environment script, pinned the GPU by its UUID (written as
  `GPU-12` in the curated copy, which does not run) and put its temporary
  files and caches under fixed paths. It now reads `S2W_VLLM_ENV`, `S2W_GPU_UUID` and `POE_SCRATCH` (and creates
  `$POE_SCRATCH/tmp`), and stops with a message if one is unset; a comment line names them. `bench.py` (`postcheck`)
  and `panel_sweep.py` read the model cache from `POE_MODEL_CACHE` through the new `placeholders.py` instead of a fixed
  path (one import and one changed line each). In `aggregate.py`, a docstring reference to the energy-model script,
  which is not in this repository, now points to this README. Nothing else changed in the measured code. New files:
  `placeholders.py`, `tables.py`, this README.
- **Revisions.** The rows record no script hashes; the only hash they record is the decoder cubin's
  (`5f0896a7fbea…`, the hash that `../decoder/build/sha256.txt` records for its build). The shipped scripts are the
  revisions of the last runs (series decbig and pipe, `correct_s2w_pipe`). Earlier runs ran earlier revisions, as their
  rows show:
  - `bench.py`: the rows of series main and of the correctness runs have no per-pass context (`ctx`) and no
    `complete` or `context_tokens` in their summaries: the revision before decode configurations with a set prompt
    length (`dec<b>c<prompt>`), the per-pass context and the early stop. `aggregate.py` derives series main's context
    from its 1,024-token prompts.
  - `s2w_vllm/core.py`: in the same rows the plugin summary has no `pipeline_below_tokens`: the revision before
    `S2W_PIPE_MAX_M`. Those runs did not use the second stream (`pipelined` false).
  - `panel_sweep.py`: no sweep row has the `plugin` field that the shipped script writes. `panel_sweep_standin.json`
    and `panel_sweep_standin_sm.json` record arguments of an earlier revision (`--modes`, `--mib`, `--row-mult`).
  - `standin/s2w`: `panel_sweep_standin.json` ran an earlier revision of the stand-in; the row does not record its copy
    kernel (according to the run history, a device-to-device `cudaMemcpyAsync`). The shipped stand-in copies with an
    SM kernel by default.
  - `run_series.sh`: the first launch of series main was written as `main_r0_.json` by a naming bug of the revision
    then in use and renamed to `main_r0_plain.json`; the run itself is unaffected (`logs/launches.txt`). The shipped
    revision has the fix.
  - The `try1_*` rows come from early revisions of `bench.py` and `core.py` (their plugin summary has no panel plan
    list).
- **Not on this branch.** `bench.py`'s docstring cites `accounting_protocol/scripts/vllm_memory.py` for the baseline
  trace's settings; that study is not on this branch, and the settings are listed above. The rows' `estimate`,
  `estimate_pct` and `estimate_8p2_pct` fields come from an earlier energy model whose script is not in this
  repository.
- **Not kept.** The logits dumps of the correctness runs (`results/raw/*.pt`, written by `bench.py --task correct`)
  were not kept, so `compare.py` cannot be rerun on the shipped files; its results are `results/compare_*.json`, whose
  fields `a` and `b` still name the dumps.
- **Identifiers.** In the rows and logs, the GPU's UUID is replaced by `GPU-12` and paths by placeholders (`<repo>`,
  `<POE_SCRATCH>`, `<POE_MODEL_CACHE>`).
