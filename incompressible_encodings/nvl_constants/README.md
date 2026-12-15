# H100 NVL constants for the cost model of incompressible encodings (measured)

Integer issue rates, energy per operation, tensor-core rates, HBM and L2 read rates, reads with integer work in the
same kernel, and the host link of the H100 NVL 94 GB, each measured as a single launch and at the 400 W power cap, on
two cards of the server `nvl-node-2` (GPU-10 and GPU-12) on 14 Dec 2026. This README gives the question, the key
numbers and summary tables; [`CONSTANTS.md`](CONSTANTS.md) has every table per card with its spread. `tables.py`
prints both from the rows in `results/`.

## Question
An incompressible encoding stores the served weights (or the KV cache) so that the honest server must decode every
byte before use, and a cheater who dropped bytes from HBM must rebuild or fetch them when challenged. The cost model of
these encodings (`../synthesis/COST_MODEL.md`) prices both sides with a few constants of the GPU:
- the rate and energy of reading HBM, alone and with k integer operations per byte read in the same kernel: what the
  honest decoder costs, and how much decoding is free;
- integer issue rates and energy per operation: the decoders, and a cheater's rebuild;
- tensor-core rates: the honest compute next to the decoder;
- the host link and L2: where a cheater can keep, or from where it can fetch, bytes it dropped from HBM.

The designs of the 7 Dec record (`../record/weights_phase1_synthesis.md`) were ranked with constants measured on the
H100 SXM on 7 Dec, not rerun here. The cost model's card is the H100 NVL, which has a lower power cap. Which of its
constants does the model need, and what are they?

**Why at the power cap.** A server under load keeps the card at its power limit (assumption A1 of the cost model,
measured in vLLM decode steps). There, work added to a pass costs energy, and the power controller pays for it by
lowering the SM clock. Integer work next to a read can then slow the read even when the integer pipes have room. A
single challenge-length launch after an idle gap can behave differently, so every point is measured twice:
- *single*: one launch of about 2 ms (a challenge's length) after a 100 ms idle gap, 15 rounds, all variants of a
  table interleaved in random order;
- *cap*: the same launch back to back for 3 s (item 5: 2.5 s), the first 1 s (item 5: 0.8 s) dropped, 2 rounds
  interleaved. The 400 W limit acts here if the work reaches it.

The tables are numbered by item: 1 integer rates, 2 energy per operation, 3 tensor cores, 4 HBM reads, 5 reads
plus integer work in the same kernel, 6 the host link, 7 L2.

## Answer
Measured on GPU-10 (PCI bus 87) and GPU-12 (bus C4): 132 SMs, SM clock up to 1785 MHz, L2 60 MiB, PCIe Gen5 x16,
power cap 400 W; driver 595.112.07, torch 2.13.0+cu130. Rows written on 14 Dec 2026 between 19:24 and 20:21 UTC.
Each range below spans the two cards' medians; "% of 3.9 TB/s" is of the advertised HBM bandwidth.
- **At the cap, power sets the free decode budget, not the integer pipes.** A streaming read (sequential and
  coalesced, as in a pass over the weights) over a 32 GiB region reads 88.0–89.8% of 3.9 TB/s at the cap, with the SM
  clock at its floor (340–341 MHz) and 425–443 W drawn. Adding a decoder-like integer mix (MIX4: IMAD, LOP3, funnel
  shift and XOR in turn) at k operations per byte read lowers the cap read rate to 0.793–0.806 of the plain rate at
  k = 1, 0.593–0.595 at k = 4 and 0.466–0.474 at k = 6. From k = 0.5 on, the card sits at 399–400 W and the SM clock
  rises with k (1,269–1,272 MHz at k = 6) while the read slows. The read stays within 2% of the plain rate up to
  k = 0.047–0.053 and within 10% up to k = 0.233–0.270 at the cap. Single launches allow 0.550–0.639 and 1.245–1.360.
- **Energy per byte read at the cap** (NVML energy counter, idle included): 124–125 pJ/B for the plain stream, 147–148
  at k = 1, 193 at k = 4, 242–244 at k = 6.
- **Integer rates.** Integer work alone stays below the cap (292–369 W at 1,774–1,784 MHz). At the cap, per SM and
  clock: 60.71–61.78 operations for IMAD, LOP3, IADD3, funnel shift and byte permute (14,229–14,547 G ops/s);
  71.44–71.55 for IMAD and LOP3 alternating; 29.39–29.45 for the 32 × 32 → 64-bit multiply-add; 5.23–5.25 for the full
  64 × 64 → 128-bit multiply; 1.81, 2.86–2.87 and 3.40 64-bit modular multiplications (Montgomery, Goldilocks and
  Mersenne prime: `MODMUL.MONT`, `MODMUL.GOLD`, `MODMUL.M61`). Single launches give nearly the same per clock (IMAD
  61.93–62.08). Energy above idle at the cap: 13.2–15.3 pJ per one-instruction operation, 26.6–26.7 pJ per wide
  multiply-add, 543.9–550.0 pJ per Montgomery multiplication.
- **HBM reads.** Bulk (every byte once, in launches of 8 and 80 GiB): 95.6–95.9% single, 88.0–88.8% at the cap, where it
  draws 430–437 W with the SM clock at 343–345 MHz, above the 400 W limit. Random 1 KiB units over 32 or 80 GiB:
  94.3–95.0% / 84.2–84.5%. Random 128 B units over 32 GiB: 84.8–86.2% / 71.1–73.4%. Over the whole 80 GiB region, random
  128 B reads fall to 45.1–45.2%, single and cap alike, at near-maximum clock and 371–382 W: a limit other than power,
  most likely address translation (not checked). One dependent load: 375 ns (667–670 SM cycles).
- **Random 128 B reads with integer work** (32 GiB region): IMAD keeps the read within 2% up to k = 0.224–0.286
  single and 0.085–0.150 at the cap (per round 0.037–0.172); Montgomery up to 0.012–0.014 and 0.005–0.010 modular
  multiplications per byte. Over 80 GiB (GPU-12 only), where the read is not power-limited, IMAD stays within 2% up to
  k = 5.861 single and 2.401 at the cap.
- **Tensor cores at the cap** (dense cuBLAS, n = 16384): BF16 419 TFLOPS (50.2% of the advertised dense peak), FP8 675
  (40.4%), FP8 with fast accumulation 770–786 (46.1–47.0%), INT8 661–663 (39.6–39.7%), at 396–400 W. The peaks are
  NVIDIA's with-sparsity figures halved, as recalled; they were not re-checked.
- **Host link.** Pinned copies: 54.87–57.17 GB/s (88.6–90.7% of 63.0 GB/s at the cap). The GPU reading pinned host
  memory directly, random 128 B units: 5.02–5.14 GB/s over 8 GiB, 12.41–12.94 over 1 GiB, 53.48–53.51 over 64 MiB;
  1 KiB units over 8 GiB: 40.06–43.46 GB/s. An 8 B copy takes 5.79–5.80 µs host to device and 6.47–7.13 µs device to
  host; one dependent load from host memory 1,213–1,221 ns.
- **L2** (60 MiB, as the driver reports it): random 128 B reads in 4–32 MiB regions run at 217.8–236.9% of 3.9 TB/s
  single and 196.9–224.7% at the cap, 2.50–3.14 times random 128 B HBM reads in the same run. From 40 MiB on the rate
  falls (171.6–173.0% single at 48 MiB). An L2 hit takes 161–162 ns.
- **Timing of single launches.** The single rates of the custom kernels use the kernel's own span (earliest block
  start to latest block end). CUDA events around the launch add 92–112 µs after a 100 ms idle gap and 31–38 µs without
  one (medians; section 8 of `CONSTANTS.md`): time spent outside the kernel. The first full run was timed by CUDA
  events only (`results/event_timed/`); its single rates are 0.924–0.961 times the rerun's (medians per file), and its
  cap rates are the same (1.000–1.003).

## Tables
Printed by `python tables.py --readme`. Each value is the range of the two cards' medians; single values are medians of
15 launches, cap values medians over the launches of 2 rounds' steady windows. Spreads ([p10–p90] of the launches),
per-round values, every k point, the 80 GiB region of item 5, energy per operation in single launches and the
small-copy latencies by size are in [`CONSTANTS.md`](CONSTANTS.md), per card.

**Integer operations** (items 1, 2)

| Op | SASS instructions per op | Single: ops/SM/clk | Cap: ops/SM/clk | Cap: G ops/s | Cap SM MHz | Cap W | Cap: pJ/op, total | Cap: pJ/op above idle | Latency, SM cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMAD | 1.08 | 61.93–62.08 | 61.64–61.78 | 14,501–14,547 | 1,782–1,784 | 325–327 | 22.3–22.5 | 15.0 | 4.11 |
| IMAD.WIDE | 1.20 | 29.53–29.57 | 29.39–29.45 | 6,911–6,913 | 1,778–1,782 | 292–294 | 42.0–42.3 | 26.6–26.7 | 9.14 |
| MUL64.LO | 4.20 | 12.98–13.00 | 12.92–12.95 | 3,040 | 1,778–1,782 | 303–305 | 99.4–99.9 | 64.4–64.5 | 15.29 |
| MUL64.HI | 7.33 | 7.02–7.03 | 6.99–7.00 | 1,641–1,644 | 1,777–1,782 | 318–325 | 194.2–196.7 | 130.5–132.2 | 33.48 |
| MUL64.FULL | 9.56 | 5.26 | 5.23–5.25 | 1,231–1,235 | 1,782–1,784 | 311–313 | 250.7–253.1 | 164.6–165.6 | 40.46 |
| LOP3 | 1.08 | 61.01–61.13 | 60.71–60.86 | 14,281–14,283 | 1,779–1,782 | 309–312 | 21.6–21.7 | 14.1–14.2 | 4.11 |
| IADD3 | 1.08 | 61.04–61.13 | 60.72–60.78 | 14,259–14,282 | 1,777–1,782 | 305–311 | 21.4–21.7 | 14.0–14.2 | 4.11 |
| SHF | 1.08 | 61.02–61.10 | 60.71–60.85 | 14,282–14,308 | 1,782–1,783 | 325–327 | 22.6–22.8 | 15.2–15.3 | 4.11 |
| PRMT | 1.08 | 61.05–61.13 | 60.71–60.85 | 14,229–14,278 | 1,777–1,778 | 296–299 | 20.8 | 13.2–13.3 | 4.11 |
| MODMUL.MONT | 39.31 | 1.82 | 1.81 | 425–426 | 1,774–1,779 | 333–342 | 788.7–798.3 | 543.9–550.0 | 93.41 |
| MODMUL.GOLD | 27.50 | 2.87 | 2.86–2.87 | 672 | 1,776–1,778 | 364–369 | 541.9–545.4 | 384.2–384.9 | 61.35 |
| MODMUL.M61 | 21.31 | 3.41 | 3.40 | 797–799 | 1,777–1,780 | 332–335 | 414.6–417.8 | 281.4–282.7 | 52.28 |
| IMAD+LOP3 | 1.08 | 71.55–71.80 | 71.44–71.55 | 16,801–16,811 | 1,779–1,783 | 360–365 | 21.5 | 15.2 | 5.10 |

**Tensor cores** (item 3; dense n x n x n through cuBLAS; % of the advertised dense peak)

| Dtype | n | Single: TFLOPS | Single: % | Cap: TFLOPS | Cap: % | Cap SM MHz (NVML) | Cap W |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 8192 | 467 | 55.9 | 420–433 | 50.3–51.9 | 870–885 | 398–399 |
| fp8 | 8192 | 713–715 | 42.7–42.8 | 672–680 | 40.2–40.7 | 675–690 | 399–400 |
| fp8_fastacc | 8192 | 760–766 | 45.5–45.8 | 774–775 | 46.3–46.4 | 795–810 | 398–399 |
| int8 | 8192 | 673–683 | 40.3–40.9 | 630–637 | 37.7–38.1 | 1,260–1,290 | 396 |
| bf16 | 16384 | 470–494 | 56.2–59.2 | 419 | 50.2 | 825–840 | 398–400 |
| fp8 | 16384 | 821–823 | 49.2–49.3 | 675 | 40.4 | 645–675 | 399–400 |
| fp8_fastacc | 16384 | 927–944 | 55.5–56.5 | 770–786 | 46.1–47.0 | 765–780 | 399–400 |
| int8 | 16384 | 762–776 | 45.6–46.4 | 661–663 | 39.6–39.7 | 1,245–1,260 | 396–397 |

**HBM reads** (item 4; % of 3.9 TB/s)

| Variant | Region | Single: % | Single SM MHz | Cap: % | Cap SM MHz | Cap W |
|---|---:|---:|---:|---:|---:|---:|
| bulk_80GiB | 80 GiB | 95.6–95.7 | 619–1,177 | 88.8 | 345 | 435–437 |
| bulk_8GiB_slice | 80 GiB | 95.7–95.9 | 1,080–1,384 | 88.0–88.1 | 343 | 430–434 |
| rand128_80GiB | 80 GiB | 45.1–45.2 | 1,755–1,772 | 45.1 | 1,774–1,778 | 371–382 |
| rand128_32GiB | 32 GiB | 84.8–86.2 | 1,250–1,289 | 71.1–73.4 | 1,005–1,035 | 400 |
| rand1024_80GiB | 80 GiB | 94.3–94.7 | 1,105–1,365 | 84.2–84.3 | 340–341 | 423–425 |
| rand1024_32GiB | 32 GiB | 94.4–95.0 | 1,138–1,379 | 84.3–84.5 | 340–341 | 423–425 |

- chase_80GiB_cold: one thread, dependent 8 B loads: 375 ns, 667–670 SM cycles per load.
- chase_4GiB_cold: one thread, dependent 8 B loads: 375 ns, 667–668 SM cycles per load.

**Reads plus integer work: the free budget** (item 5, 32 GiB region; k = integer operations per byte read; largest k at
which the read rate stays within 2%, 5%, 10% of the same kernel's k = 0; cap: per-round values in parentheses)

| Op | Condition | k = 0: % of 3.9 TB/s | Within 2% | Within 5% | Within 10% | Read rate at k = 4.6 / k = 0 |
|---|---|---:|---:|---:|---:|---:|
| IMAD | single | 85.9–86.6 | 0.224–0.286 | 0.692–0.773 | 1.432–1.559 | 0.657–0.661 |
| IMAD | cap | 69.8–69.9 | 0.085–0.150 (0.037–0.172) | 0.317–0.325 (0.178–0.443) | 0.783–0.893 (0.639–1.009) | 0.647–0.652 |
| MODMUL.MONT | single | 86.7–87.5 | 0.012–0.014 | 0.027–0.029 | 0.049–0.052 | 0.032–0.033 |
| MODMUL.MONT | cap | 68.2–71.4 | 0.005–0.010 (0.003–0.010) | 0.013–0.022 (0.007–0.022) | 0.026–0.038 (0.014–0.038) | 0.040–0.042 |
| MODMUL.GOLD | single | 86.7–88.9 | 0.012–0.022 | 0.034–0.041 | 0.069–0.075 | 0.048–0.049 |
| MODMUL.GOLD | cap | 69.0–70.3 | 0.011–0.017 (0.004–0.022) | 0.027 (0.009–0.034) | 0.045–0.056 (0.027–0.067) | 0.061–0.062 |
| STREAM.MIX4 | single | 96.0–96.1 | 0.550–0.639 | 0.775–0.878 | 1.245–1.360 | 0.618–0.626 |
| STREAM.MIX4 | cap | 87.2–88.2 | 0.047–0.053 (0.047–0.053) | 0.116–0.133 (0.116–0.133) | 0.233–0.270 (0.233–0.280) | 0.545–0.561 |

**Streaming read with decoder work (MIX4)** (item 5, 32 GiB region; ratio = read rate / the same kernel's k = 0; pJ per
byte read = NVML energy counter over the steady window, idle included)

| Kernel | k (ops/B) | Single: % of 3.9 TB/s | Single ratio | Cap: % of 3.9 TB/s | Cap ratio | Cap SM MHz | Cap: int ops/SM/clk | Cap W | Cap: pJ per byte read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| STREAM.read-only | 0 | 96.2 | 1.000 | 88.0–89.8 | 1.000 | 341 | – | 425–443 | 124–125 |
| STREAM.MIX4 | 0 | 96.0–96.1 | 1.000 | 87.2–88.2 | 1.000 | 340 | – | 434–442 | 127 |
| STREAM.MIX4 | 0.25 | 95.3–95.5 | 0.993–0.994 | 78.7–79.0 | 0.893–0.906 | 343 | 17.0 | 414–416 | 134–135 |
| STREAM.MIX4 | 0.5 | 94.8–94.9 | 0.987–0.988 | 72.6–74.3 | 0.833–0.842 | 397–404 | 27.0–27.2 | 400 | 138–139 |
| STREAM.MIX4 | 1 | 88.2–89.1 | 0.918–0.928 | 69.1–71.1 | 0.793–0.806 | 525–540 | 38.9 | 399–400 | 147–148 |
| STREAM.MIX4 | 2 | 80.3–81.5 | 0.836–0.848 | 61.4–62.7 | 0.705–0.711 | 750–765 | 48.4 | 400 | 162 |
| STREAM.MIX4 | 3 | 72.1–72.9 | 0.751–0.759 | 57.0–57.1 | 0.647–0.654 | 960 | 52.7 | 400 | 176–177 |
| STREAM.MIX4 | 4 | 64.2–65.3 | 0.668–0.680 | 51.7–52.5 | 0.593–0.595 | 1,110–1,125 | 55.1 | 400 | 193 |
| STREAM.MIX4 | 4.625 | 59.2–60.0 | 0.616–0.624 | 47.9–48.8 | 0.543–0.560 | 1,183–1,199 | 55.3–55.6 | 399–400 | 207–208 |
| STREAM.MIX4 | 6 | 51.2–51.6 | 0.533–0.537 | 41.1–41.3 | 0.466–0.474 | 1,269–1,272 | 57.4–57.6 | 399 | 242–244 |

**Host link** (item 6; pinned host memory; % of 63.0 GB/s, PCIe Gen5 x16)

| Variant | Single: GB/s | Cap: GB/s | Cap: % of 63.0 GB/s |
|---|---:|---:|---:|
| copy_H2D_256MiB | 55.88–55.98 | 57.14–57.17 | 90.7 |
| copy_D2H_256MiB | 54.87–54.96 | 56.03–56.07 | 88.9–89.0 |
| copy_H2D_1024MiB | 56.70–56.96 | 56.90–56.95 | 90.3–90.4 |
| copy_D2H_1024MiB | 55.53–55.93 | 55.81–55.85 | 88.6 |
| mapped_rand128_8GiB | 5.02–5.03 | 5.13–5.14 | 8.1–8.2 |
| mapped_rand1024_8GiB | 40.06–40.16 | 43.44–43.46 | 68.9–69.0 |
| mapped_rand128_1GiB | 12.41–12.44 | 12.93–12.94 | 20.5 |
| mapped_rand128_64MiB | 53.48 | 53.48–53.51 | 84.9 |
| mapped_rand1024_64MiB | 53.62–53.63 | 53.49–53.51 | 84.9 |

- Copy of 8 B (`cudaMemcpyAsync` + synchronize, wall time): H2D 5.79–5.80 µs, D2H 6.47–7.13 µs.
- Copy of 65,536 B (`cudaMemcpyAsync` + synchronize, wall time): H2D 8.32–8.35 µs, D2H 7.62–8.28 µs.
- GPU dependent 8 B load from mapped host memory: 1,213–1,221 ns.

**L2** (item 7; random 128 B reads, region warm in L2; x HBM = ratio to random 128 B reads over 4 GiB in the same run)

| Region | Single: % of 3.9 TB/s | Single: x HBM | Cap: % of 3.9 TB/s | Cap: x HBM | Cap SM MHz |
|---|---:|---:|---:|---:|---:|
| 4 MiB | 236.4–236.9 | 2.71–2.75 | 224.1–224.7 | 3.08–3.14 | 1,315–1,323 |
| 8 MiB | 226.7–227.1 | 2.60–2.64 | 216.2–217.1 | 2.97–3.04 | 1,327–1,330 |
| 16 MiB | 220.8–220.9 | 2.53–2.57 | 211.6–213.4 | 2.90–2.98 | 1,329–1,339 |
| 24 MiB | 219.2–219.5 | 2.51–2.55 | 211.3–213.7 | 2.90–2.99 | 1,334–1,345 |
| 32 MiB | 217.8–218.1 | 2.50–2.54 | 196.9–199.4 | 2.70–2.79 | 1,266–1,269 |
| 40 MiB | 202.1–204.7 | 2.34–2.35 | 169.8–170.0 | 2.33–2.37 | 1,005–1,050 |
| 48 MiB | 171.6–173.0 | 1.98–2.00 | 142.4–142.7 | 1.96–1.99 | 731 |
| 64 MiB | 143.1–144.4 | 1.65–1.67 | 115.5–115.8 | 1.59–1.62 | 584–585 |
| 128 MiB | 113.5–118.3 | 1.32–1.35 | 89.6–89.8 | 1.23–1.25 | 448 |
| HBM reference, 4 GiB | 85.8–87.4 | 1.00 | 71.5–72.9 | 1.00 | 975–1,003 |

- chase_16MiB_warm: 161–162 ns, 286–287 SM cycles per dependent load.
- chase_4GiB_cold: 375 ns, 667–668 SM cycles per dependent load.

## Limits and what was not measured
- **Random reads at the cap wander.** Under the power limit the SM clock of the random-read kernels moves around, and
  the launches spread widely (random 128 B over 32 GiB at the cap, GPU-10: p10–p90 2,389–3,033 GB/s). The cap
  thresholds of item 5 therefore differ between rounds and cards (IMAD within 2% at the cap on GPU-12: 0.037 in one
  round, 0.172 in the other). Use ranges, not single values.
- **Above the limit while only reading.** Bulk and streaming reads at the cap draw 425–443 W with the SM clock at its
  floor: the power controller has no SM clock left to take away.
- **IMAD and LOP3 alternating** reach 71.44–71.80 operations per SM per clock against 60.71–62.08 for the single-pipe
  operations, not twice as many, although the two use different pipes. What limits them was not identified.
- **Single launches are not unthrottled.** A launch of about 2 ms after the idle gap already runs below the maximum
  clock whenever it reads HBM (bulk over 80 GiB: 619–1,177 MHz single), so "single" means "one challenge-length
  launch", not "full clock".
- **Not measured:** latency at the cap (a dependent chain counted in SM cycles does not depend on the clock; single
  launches only); the SM clock of single cuBLAS launches and copies (no clock record, and NVML's 10 ms samples are
  too coarse); energy per byte of items 4, 6 and 7 (the NVML energy counter of the cap rounds is in the rows, but has
  no table); Montgomery and Goldilocks beyond k = 8 modular multiplications per byte (the read is down to 1.5–2.3% of
  3.9 TB/s there; IMAD runs to k = 64); HBM writes, atomics and the floating-point pipes.
- Two cards of one server, one driver, one setting of the power cap.

## Running it
From this folder (`incompressible_encodings/nvl_constants/`). The tables run on a CPU with the standard library only;
the measurements need an H100 NVL 94 GB (item 4 allocates an 80 GiB region).
```bash
# CPU, from the rows in git
CUDA_VISIBLE_DEVICES="" python tables.py > CONSTANTS.md
CUDA_VISIBLE_DEVICES="" python tables.py --readme           # the tables of this README
# GPU, one card per command (87 or C4); run.sh checks before every step that the card is free, else it stops
export NVC_ENV=<NVC_ENV>
bash run.sh 87 build sass san_mem san_race san_sync check_big   # build, instruction mix, sanitizer and full-size checks
bash run.sh 87 mix int hbm l2 host                              # the rerun on GPU-10 (items 5, 1-2, 4, 7, 6)
bash run.sh C4 mix int hbm l2 mix80 host                        # the rerun on GPU-12 (mix80: item 5 over 80 GiB)
bash run.sh 87 tc; bash run.sh C4 tc                            # item 3 (cuBLAS), as in the first run
bash run.sh 87 diag; bash run.sh C4 diag                        # the single-launch timing diagnostic
```
- **Placeholders.** `run.sh` reads two, through a local check that stops with a message naming the variable when one
  is unset:
  - **`NVC_ENV`** (new): a shell script that `run.sh` sources. It must put on `PATH` a Python with torch, numpy and
    pynvml (the rows record Python 3.12.16, torch 2.13.0+cu130 with CUDA runtime 13.0), nvcc 13.4, ninja,
    `cuobjdump` and `numactl`, and set `SANITIZER` to `compute-sanitizer` (needed by the `san_*` steps).
  - **`TMPDIR`**: a folder for temporary files on a local disk, set by `NVC_ENV` or before.
- **GPU selection.** The code and the rows carry the labels `GPU-10` (bus 87) and `GPU-12` (bus C4) in place of the
  two cards' UUIDs. Put your cards' UUIDs in the `case` of `run.sh` and in `nvc.ALLOWED` (UUID → PCI bus id): `nvc.py`
  refuses any other GPU, checks the bus id through NVML, and stops if another process appears on the card or NVML
  reports an Xid error. Steps run under `numactl` on NUMA node 1, the node of both cards; change `NUMA` in
  `run.sh` for another layout.
- **Order.** Whenever a kernel is new or changed, run `san_mem`, `san_race`, `san_sync` (`check.py small` under
  compute-sanitizer, every kernel against a bit-exact Python replay) and `check_big` (full grids over a large region)
  before any measurement. Steps ending in `_quick` (`int_quick` and so on) run fewer rounds and shorter cap windows,
  for trials only.
- **Outputs.** Rows go to `results/<item>_<bus>.json` (a `.json` replaces the shipped `.json.gz` of the same name for
  `tables.py`), the step's output to `logs/<bus>_<step>.log`, nvidia-smi every 100 ms to `logs/smi_<bus>_<step>.csv`,
  every step with its UTC start, end and return code to `logs/runs.log`. A rerun overwrites the files of the same
  name. Kernels are built on first use with `load_inline` into `build/k_<first 10 hex digits of kernels.cu's sha256>/`.

## Files
| File | What it is |
|---|---|
| `kernels.cu` | every custom kernel: `k_tput` and `k_lat` (integer throughput and latency), `k_rand<U, OPK, SEQ>` (random or streaming reads, with OPK = 0 none, 1 IMAD, 2 Montgomery, 3 Goldilocks, 4 MIX4 work; also the GPU's reads of mapped host memory), `k_bulk`, `k_chase` (pointer chase in HBM or host memory), `k_fill`; host wrappers. Each timed kernel records clock64 and globaltimer per block |
| `nvc.py` | shared helpers: the GPU guard, an NVML sampler (10 ms; energy counter in its own thread), the build, single and back-to-back timing, statistics, the provenance block of every row |
| `item1_int.py` | items 1 and 2: integer throughput, latency, energy per operation |
| `item3_tc.py` | item 3: BF16, FP8 (with and without fast accumulation) and INT8 matrix multiplies through torch / cuBLAS |
| `reads.py` | `hbm`: item 4 (bulk, random 128 B and 1 KiB, pointer chase); `l2`: item 7 |
| `item5_mix.py` | item 5: reads plus k integer operations per byte, thresholds; `--region-gib 80` for the 80 GiB region |
| `item6_host.py` | item 6: copies, small-copy latency, the GPU's random reads of pinned mapped host memory, pointer chase |
| `diag/diag_single.py` | the timing diagnostic: CUDA-event time against the kernel's own span, with and without an idle gap |
| `check.py` | bit-exact Python replays of every kernel (`small`, `big`) and of the three modular multiplications |
| `sass.py` | the instruction mix of the built kernels from `cuobjdump` (no GPU): `results/sass.json` |
| `run.sh` | the launcher: free-GPU check before every step, `numactl`, nvidia-smi log, `logs/runs.log` |
| `tables.py` | prints `CONSTANTS.md` and, with `--readme`, the tables of this README (CPU, standard library) |
| `CONSTANTS.md` | every table per card, with spreads, per-round values, the timing diagnostic (section 8) and the comparison with the first run (section 9) |
| `results/*.json`, `results/*.json.gz` | the rows: the rerun with kernel-span single timing (items 1, 4, 5, 6, 7), item 3, `diag_single_<bus>.json`, `sass.json`. The three item 5 files are gzipped (`gzip -9n`); they hold the raw NVML samples of every cap round |
| `results/event_timed/` | the first full run (items 1, 4, 5, 6, 7), below |
| `build/patches/` | earlier code versions, below |
| `logs/` | launcher and step logs, below |

**`results/event_timed/`: the first full run.** Both cards first ran every item with single launches timed by CUDA
events around each launch (`build/patches/nvc_before_span.py`). A diagnostic then showed that this time includes
about 100 µs spent outside the kernel after the idle gap (section 8 of `CONSTANTS.md`), which lowered every single
rate of a 1.5–2 ms launch. `nvc.py` was changed to time single launches by the kernel's own span (and to keep the
CUDA-event rate as `rate_event_per_s` and the difference as `outside_kernel_us`), and items 1, 4, 5, 6 and 7 were
rerun on both cards with the same kernels; those rows are in `results/`. The first run's files of these items were
moved to `results/event_timed/`. Item 3 (cuBLAS, CUDA events either way) and `diag_single_87.json` come from the
first run's `nvc.py` and stayed in `results/`. Section 9 of `CONSTANTS.md` compares the two runs: the first run's
single rates are 0.889–1.006 times the rerun's per variant, its cap rates 0.984–1.060 times, and the rerun's own
CUDA-event rates match the first run's (0.953–1.023). No number of this README comes from `results/event_timed/`.

**`build/patches/`: earlier code versions.**
- `kernels_before_stream.cu`: `kernels.cu` before the streaming variant (`SEQ`) and the MIX4 work (OPK 4) were
  added. It passed the same checks (`logs/runs.log`; their logs were overwritten by the later checks) and ran the trial
  runs `int_quick`, `tc_quick`, `hbm_quick` and `l2_quick`, whose result files were overwritten later; it backs no row.
- `stream_patch.py`: the script that turned `kernels_before_stream.cu` into `kernels.cu` (c8579b58d9), the kernel source
  of every row file (section 9 of `CONSTANTS.md`).
- `nvc_before_span.py`: `nvc.py` before the kernel-span single timing; recorded as 028ef72ad7 in the rows of
  `results/event_timed/`, `item3_tc_*.json` and `diag_single_87.json`. Changed here like `nvc.py` (below).

**`logs/`.**
- `runs.log`: every launcher step, with UTC start, end and return code.
- `<bus>_<step>.log` and `smi_<bus>_<step>.csv`: a step's output and its nvidia-smi log (100 ms). A step run twice
  keeps only its last run: `int`, `hbm`, `l2`, `mix`, `mix80` and `host` belong to the rerun (`results/*.json`), `tc`
  to the first run (`item3_tc_*.json`), `diag` to `diag_single_<bus>.json`. `san_*` and `check_big` are the checks
  of the measured kernels on each card, `87_build.log` their build (ptxas registers and spills), `sass.out` the output
  of `sass.py`.
- `full_87.out`, `full_C4_a.out`, `full_C4_b.out`: the launcher's output of the first full run (the only remaining log
  of its `int`, `hbm`, `l2`, `mix`, `mix80` and `host` steps); `full_87_span.out`, `full_C4_span.out`: of the rerun;
  `gate_87.out`: the checks on GPU-10 (GPU-12's are in `full_C4_a.out`).
- `*_quick.log`, `smi_87_*_quick.csv`, `quick_87.out`, `quick2_87.out`: trial runs; they back no number here.
  `mix_quick` and `host_quick` ran the measured kernels, the other trials `kernels_before_stream.cu`.
- `tables.err`: the (empty) error output of `tables.py`.

## Differences from the measured code
Every row records the sha256 of the files that produced it (`script_sha256`: `nvc.py`, the item script and
`kernels.cu`, in `meta`); these refer to the measured versions. The measured `nvc.py` is 02e923fe12 (the rerun and
`diag_single_C4.json`) and 028ef72ad7 (`build/patches/nvc_before_span.py`: the first run, item 3 and
`diag_single_87.json`). Changes in this repository:
- **GPU UUIDs → labels** in `nvc.py` and `build/patches/nvc_before_span.py` (`ALLOWED`) and in `run.sh` (`case`):
  `GPU-10` and `GPU-12` in place of the two cards' UUIDs, as in every row and log. A rerun must put real UUIDs there
  (Running it).
- **Paths.** `run.sh`: the study folder is the script's own folder instead of a fixed path; the environment script is
  the placeholder `NVC_ENV` and the temporary folder comes from `TMPDIR`, both checked by a local `need` function that
  stops with a message when unset, instead of fixed paths. `nvc.py` and `build/patches/nvc_before_span.py`: the
  docstring line that named the absolute path of the helpers' source now names the accounting protocol's
  `baseline/common.py` and `anomalies/acommon.py`.
- **Comments.** `reads.py`: a docstring reference to the working notes now points at this README. `item5_mix.py`: a
  comment on the streaming variant now reads "(added 14 Dec)".
- Unchanged, and equal to the recorded sha256 where a row records one: `kernels.cu` (c8579b58d9), `item1_int.py`,
  `item3_tc.py`, `item6_host.py`, `diag/diag_single.py`, `check.py`, `sass.py`, `build/patches/kernels_before_stream.cu`
  and `build/patches/stream_patch.py`. No kernel, constant, schedule or measurement procedure changed.
- **Not kept:** the first run's `item5_mix.py` (recorded as e8857979b3). It computed the thresholds from the
  CUDA-event single rates, the only single rates its rows hold; the version here (3f57d7b472) uses the kernel span.
  The kernel build folders (`build/k_*`) are not included either; they are rebuilt on first use.
- **Rows:** the three item 5 files in `results/` and the three in `results/event_timed/` are compressed with
  `gzip -9n`; their decompressed bytes are the measured files. Nothing else in the rows or logs changed beyond the
  identifier replacement.
- **`tables.py`** (not measured code) reads `.json.gz` as well as `.json`, labels the cards `GPU-10` and `GPU-12`,
  points at this README, words one sentence of the item 5 text differently, and gained sections 8 and 9 and the
  `--readme` summary. Sections 1–7 of `CONSTANTS.md` print
  the same numbers as before.
