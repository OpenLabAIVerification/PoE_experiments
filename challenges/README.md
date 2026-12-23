# Memory challenges

A timed memory challenge checks that the declared, rotated weights are resident in HBM: the verifier sends a fresh key,
the key selects bytes of the committed weight table, and the prover must return a keyed hash of exactly those bytes
within the honest time plus a margin. A cheater that freed memory must fetch, decompress or rebuild the challenged
bytes inside the deadline. What such a rebuild costs the cheater is measured in
[`../transforms/cheater_overhead/`](../transforms/cheater_overhead/) (storage and speed of the correction diff) and
[`../commitment/inspection/`](../commitment/inspection/) (inspection); what the transforms that make rebuilding
expensive cost the honest prover is in [`../transforms/transform_overhead/`](../transforms/transform_overhead/).
Reading order:

1. **What is challenged** (in [`../commitment/`](../commitment/)).
   [`../commitment/declared_table/`](../commitment/declared_table/): the reference pipeline (commit, transform,
   quantise, mask) and the generator of the declared table that every challenge here reads.
   [`../commitment/committed_formats/`](../commitment/committed_formats/): committed formats that leave a cheater
   nothing to repack (packed E4M3 for prefill, an 8-bit codebook for decode).
2. **How fast an honest H100 reads.** [`read_physics/`](read_physics/): sparse and bulk read speed on real weights,
   keyed BLAKE3 at read speed, near-ridge tensor-core responses, and how the read rate depends on the volume per
   launch and the concurrency within a launch.
3. **Designs from red-blue iteration.** [`redteam/`](redteam/): the attacker/defender exercise (rules, the theory of
   what a cheater must pay, the best designs and the bounds against the best measured attacks).
   [`tile_challenge/`](tile_challenge/): its designs as code (T2 and T3: honest kernels, the CPU reference of the
   digest, honest timings).
4. **A design optimised for cache hardness.** [`lane_chain/`](lane_chain/): independent warp lanes, each a chain of
   data-dependent reads with a tensor-core op per round and no global barrier; cache-hard lanes; the final design
   (one keyed row over the FP32 outputs, 600 rounds, recomputed bit for bit on a second GPU), so far specified and
   measured for finite-E4M3 tables only.
5. **Against other designs.** [`comparison/`](comparison/): two external memory-challenge designs, ported and timed
   like for like on the same H100 against their read-only time.
6. **In deployment.** [`serving/`](serving/): the lane-chained challenge during busy vLLM serving: how fast inference
   pauses, response times by serving phase, host and network paths, and an interruptible DeepGEMM.
   [`network_rtt/`](network_rtt/): CPU-to-GPU round trips with concurrent UDP listeners: whether an extra CPU reader
   prevents millisecond delays when a listener loses its CPU (a CPU-only witness; a responder on a GPU that serves
   inference).
7. **All of memory, while serving.** The [serving accounting protocol](../accounting_protocol/) ([specification](../accounting_protocol/SPEC.md),
   [live results](../accounting_protocol/README.md)) measures Qwen3-32B FP8 prefill and decode with timed challenges
   over 87.97 GiB of GPU memory (`W | KV | pad`) during interruptible inference, KV resets, cross-worker KV handoffs,
   and step commitments, verified offline via paused-image reconstruction and selective single-request replay.

Both challenge families are kept on purpose: the tile designs came out of the iterative red-blue exercise, the
lane chain out of optimising for a different target (cache hardness).

## The challenge versions
Each study keeps the code it measured. New work copies the version it needs into its own folder and names its source,
as `serving/` does. Times are as each study measured them, on the GPU named.

| Version | Code | Reads | Operation on the bytes read | Bytes it accepts | Honest time | Comes from |
|---|---|---|---|---|---|---|
| Single-round sparse reads | [`read_physics/`](read_physics/) | one aligned unit of 32–128 B per MLP row, at a keyed offset | NH hash, or keyed BLAKE3 | any | H100 SXM, 128 B per row with NH: 181.2 µs (2.55 TB/s of useful bytes) | the first measurements |
| T2: v1_sparse and mode S | [`tile_challenge/`](tile_challenge/) | one round: one 128-byte unit (v1_sparse) or 64-byte sector (mode S) per segment, 1.258 GB | keyed products of 32-bit halves, summed mod 2⁶⁴ in 16 groups; keyed BLAKE3 of the sums | any (reads the declared table) | H100 SXM, v1_sparse: 474.4–476.4 µs from key to digest; device time +3.3% over its read-only twin | `read_physics/`'s kernels, the red-team exercise |
| T3: a chain of full rounds | [`tile_challenge/`](tile_challenge/) | R dependent v1_sparse rounds (3; 34 in the long variant), each round's units drawn from the previous round's sums | as T2, with a BLAKE3 chain hash over the rounds | any | H100 SXM, R = 3: 1,358.9–1,359.5 µs from key to digest (device time +1.5% over its read-only twin); R = 34: 15.17 ms | T2 |
| Lane chain, mode 15 | [`lane_chain/`](lane_chain/) | 4,224 independent lanes × 600 dependent rounds × 8 or 16 random 128-byte blocks; addresses from mix64 of the previous round's sum | E4M3 → FP16 tensor-core product with key tiles, a keyed sum over the FP32 output bits; keyed BLAKE3 of the lane records | finite E4M3 codes only | H100 SXM, 48,000 MiB: 1,033 µs (B = 8), 1,912 µs (B = 16), 1.046× and 1.029× the read-only chain; recomputed bit for bit on a second H100 | `read_physics/`; optimised for cache hardness |
| Lane chain, slices and lean modes | [`lane_chain/`](lane_chain/), H100 NVL update | as mode 15, the memory split into 8 slices | as mode 15, in fewer instructions; the same addresses and reply bit for bit | finite E4M3 codes only | H100 NVL, 82.125 GiB, B = 16, full SM clock: 73.8% of 3.9 TB/s with the hash (read-only chain 81.6%) | mode 15 |
| Lane chain in a serving engine | [`serving/`](serving/) | as mode 15, over a 16 GiB filler region beside vLLM | as mode 15; the responder runs inside the vLLM engine | finite E4M3 codes only | H100 SXM, B = 16, round trip on one node: median 1,864 µs with the engine idle, 2,048 µs while serving | mode 15 (its kernels, copied) |
| Aligned 1-KiB lane chain (`lane128_v3`) | [`../accounting_protocol/`](../accounting_protocol/) (`core/lane_v3.cu`) | 4,224 lanes × 150 rounds × 8 random aligned 1-KiB chunks (5.19 GB) over `[W \| KV \| pad]` through a 2-MiB page table in 16 slices; checkpoint stride `C \| S` (`C = 1` or `C = 150`) | Goldilocks Toeplitz fold (`p = 2⁶⁴ - 2³² + 1`) + 128-bit PHT & parallel Davies-Meyer `mix64`; keyed BLAKE3 Merkle root over checkpoints | any | H100 NVL (`400 W`), 87.97 GiB challenged: GPU p50 1.72 ms (decode) / 1.83 ms (prefill); witness RTT p50 1.95–2.03 ms, 0 > 10 ms across 15,511 4 Hz soak replies | the page-table lane chain; aligned 1-KiB reads match Merkle chunk boundaries for interval Check 1 proofs |

Two external designs, ported and timed like for like against ours: [`comparison/`](comparison/).
