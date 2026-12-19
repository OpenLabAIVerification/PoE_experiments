# Live vLLM accounting demo

This is a single-node simulation of two disaggregated **roles**. Each run serves Qwen3-32B on one H100 NVL. A separate
local witness sees the commitments, challenges and responses in [SPEC](../SPEC.md). A fresh vLLM worker later checks
selected challenges in plaintext. There is no HTTP transport, cross-machine KV protocol or zero-knowledge prover.

See the [combined experiment](COMBINED.md) for the later paired comparison with interruptible prefill, grouped
decode, the native two-lane responder and pauses during KV resets and transfers. The [optional schedules](COMBINED.md#optional-schedules)
add repeated prefill pauses and early decode replies. The [full replay demo](../coverage_lab/DEMO.md) runs them
with staged commitment and checks every reply. Measurements below describe earlier configurations.

## Sustained measurements

We ran stock and live once on each of two 400 W H100 NVLs per role with identical inputs and output budgets. The order
is reversed on the second board. Each measurement spans ramp, steady state and drain. Source rows, jobs, power caps,
library versions and commands are in [matched](../results/live/matched). Run `python live/tables.py` from the study
directory to reproduce the tables, including the per-run spread.

| Role and board | Requests | Stock seconds | Live seconds | Extra wall time | Live forward tokens/s |
|---|---:|---:|---:|---:|---:|
| Prefill A | 1,664 | 2,083.80 | 2,137.08 | 2.56% | 6,097.8 |
| Prefill B | 1,664 | 2,164.82 | 2,215.77 | 2.35% | 5,881.3 |
| Decode A | 1,216 | 2,292.38 | 2,353.05 | 2.65% | 532.3 |
| Decode B | 1,216 | 2,239.74 | 2,301.45 | 2.76% | 544.2 |

Median added wall time was **2.46% for prefill** and **2.70% for decode**. All four comparisons met the 10% target.
The two comparisons per role give a range under this load. They do not establish an upper bound or a service-level
guarantee. The one-time protocol setup after warmup took 73.1–74.7 seconds.

Each prefill run included 1,109 extensions. The maximum final context was 30,721 tokens, with 27 clients at peak and a
median of 8,192 new tokens per forward. Each decoder imported 1,216 contexts, generated 1,252,509 tokens and reached
30 clients, with a median of 26 sequences per forward. Maximum final context was 26,109 tokens. PCIe ingress was 1,937
GB per prefill run and 2,122 GB per decode run. The separate host-filler resets moved 1,344 GB and 86 GB respectively.
Incoming tokens count toward commitments and memory coverage. Only tokens processed by the unit's own model count
toward forward throughput.

### Response times and evidence

The witness used its own 1 Hz Poisson schedule. Times include waiting for a gate, transfer or commit, plus the
challenge and reply. The witness measures from sending a nonce to receiving the response. The protocol sets no
deadline.

| Unit | Replies | At layer gates | Median ms | p99 ms | Maximum ms |
|---|---:|---:|---:|---:|---:|
| Prefill A | 2,139 | 2,080 | 13.52 | 75.39 | 134.63 |
| Prefill B | 2,183 | 2,131 | 14.06 | 75.47 | 145.31 |
| Decode A | 2,347 | 2,176 | 3.08 | 38.58 | 96.59 |
| Decode B | 2,304 | 2,119 | 2.97 | 38.35 | 98.49 |

At these rates the private records, headers, roots and index extrapolate to 54.74–56.76 GB per GPU-day for prefill and
31.59–32.30 GB for decode. The witness log adds 0.044–0.045 and 0.459–0.468 GB per GPU-day respectively. Diagnostic
interval counts, external inputs and setup files are separate.

### Bounded audits

The [audit rows](../results/live/audits) cover 20 challenges drawn uniformly within each sealed live run. The witness
logged 8,973 replies across the sustained measurements. For the selected challenges a fresh worker on a different
board reconstructed all 4,035,384 selected records, matched every ledger and response root, and reproduced the
scheduler's active and inactive counts. This is a sample. Only the transcript and framing checks cover every reply.

| Role | Random audits | Records including incoming | Forwards per audit, median [min, max] | Window and reconstruction seconds, median [min, max] |
|---|---:|---:|---:|---:|
| Prefill | 12 | 807,979 | 5 [4, 7] | 12.21 [6.56, 19.02] |
| Decode | 8 | 3,227,405 | 1,409 [1,055, 1,640] | 66.93 [57.63, 104.10] |

Prefill audits regenerated the incoming KV from prompt tokens. Decode audits consumed external KV from the private
bank. Both checked the actual injected record bytes. Audit time includes finding the window and rebuilding the image,
including lazy bank reads or source prefill work. It excludes engine and verifier startup. The verifier sampled
challenges after the witness closed its log.

At the reply to decode challenge 1,831 in the second round, the witness had logged 37,313 committed steps and one
pending forward. The reply used the gate after layer 45. The verifier read private metadata starting at step 33,727,
reconstructed the 28 contributing requests starting at step 36,065 and applied the appropriate part of step 37,314.
The independent worker matched all 409,235 selected records and the response. That check needed 1,250 forwards.

### Decode attention cut

`--cut requests:4+cap` (`cut.py`) runs decode attention in the full decode CUDA graphs as one FA3 call per group of 4
requests of the padded batch, with a gate between groups, and caps each call's FA3 splits so that it fits one wave
of SMs (the lab's choice, [pause lab section 4b](../pause_lab/README.md)). Gate ids increase in the order of the
forward: 1000 · layer + 1 … groups − 1 between groups, + 800 after the attention op. The plan, numbering included, is
a dispatch setting of the setup record (`layout.json`, `engine.decode_attention_cut`); `audit.py` installs it before
its engine starts and `evidence.py` accepts only the plan's gate ids. Eight decode runs on board b, without and with
the cut in the order ABBA BAAB, the same inputs, then two audits of run 2-cut; printed by `python live/cut_tables.py`
from [results/live/decode_cut](../results/live/decode_cut).

NVIDIA H100 NVL, power cap 400 W, vLLM 0.28.1rc1.dev472+gd9105ea80, torch 2.13.0+cu129; command `live/serve.py <BANK> <OUT> --mode live --unit decode --requests 38 --rate 4` (with `--cut requests:4+cap` for the cut). Runs in the order of their number, each in a fresh process. Step wall time: from the end of the previous step to the end of this one (online.py), over the steps in which no challenge fell (a challenge counts against the steps T + 1 and T + 2), by the step's decode batch size.

| Run | Cut | Job | Files changed during the run | Steps | Seconds | Challenges | Steps without a challenge | Step wall time, ms: median per batch size (1-4, 5-8, 9-16, 17-24, 25-32) |
|---|---|---|---|---:|---:|---:|---:|---|
| 1-none | none | local-20261216-171300-2299408 | none | 2435 | 87.98 | 355 | 1824 | 18.0, 22.9, 30.4, 44.3, 44.8 |
| 2-cut | requests:4+cap | local-20261216-171757-2303886 | none | 2435 | 89.57 | 346 | 1849 | 18.2, 21.4, 28.4, 44.4, 47.3 |
| 3-cut | requests:4+cap | local-20261216-172302-2312347 | none | 2435 | 89.70 | 337 | 1877 | 18.3, 21.5, 29.4, 45.6, 47.6 |
| 4-none | none | local-20261216-172807-2329000 | none | 2435 | 88.36 | 318 | 1899 | 18.3, 23.0, 30.6, 44.3, 45.1 |
| 5-cut | requests:4+cap | local-20261216-173311-2330662 | none | 2435 | 89.37 | 361 | 1828 | 18.3, 21.5, 29.4, 44.3, 46.9 |
| 6-none | none | local-20261216-173814-2332395 | none | 2435 | 88.54 | 339 | 1838 | 18.4, 23.0, 30.6, 44.5, 45.2 |
| 7-none | none | local-20261216-174310-2334869 | none | 2435 | 89.25 | 343 | 1834 | 18.4, 23.0, 30.7, 44.5, 45.8 |
| 8-cut | requests:4+cap | local-20261216-174804-2335894 | none | 2435 | 91.11 | 337 | 1850 | 18.6, 22.0, 29.9, 46.0, 48.1 |

Run time (same 2435 steps each), median [min, max]: without the cut 88.45 s [87.98, 89.25], 4 runs; with it 89.63 s [89.37, 91.11], 4 runs; +1.3%.

Added step wall time against the runs without the cut, per batch-size bin: median over runs of the per-run medians, ms [min, max over runs].

| Cut | 1-4 | 5-8 | 9-16 | 17-24 | 25-32 |
|---|---|---|---|---|---|
| requests:4+cap | -0.05 (-0.3%) [-0.14, +0.25] | -1.50 (-6.5%) [-1.56, -1.03] | -1.19 (-3.9%) [-2.17, -0.69] | +0.64 (+1.4%) [-0.07, +1.61] | +2.31 (+5.1%) [+1.78, +2.96] |

FA3's split choice on the run's decode steps: tiles of one call (kv heads x splits; one wave is 132 SMs), per padded batch size.

| Padded batch | Steps | vLLM's one call: tiles, median [max]; steps over one wave | requests:4, largest group call with FA3's splits: median [max]; steps with a group over one wave | with the cap: max |
|---:|---:|---|---|---|
| 1 | 248 | 120 [120]; 0 | 120 [120]; 0 | 120 |
| 2 | 200 | 128 [128]; 0 | 128 [128]; 0 | 128 |
| 4 | 3400 | 128 [136]; 8 | 128 [136]; 8 | 128 |
| 8 | 2688 | 136 [160]; 2688 | 144 [144]; 2688 | 128 |
| 16 | 2416 | 168 [184]; 2416 | 136 [144]; 2224 | 128 |
| 24 | 2232 | 200 [216]; 2232 | 136 [136]; 2232 | 128 |
| 32 | 8296 | 240 [240]; 8296 | 136 [144]; 7072 | 128 |

Reply stages (live/reply_stages.py --json), ms: median / p90 / p99 / max.

| Run | Replies | n | nonce sent -> reply received | wait for a gate | challenge launch -> first kernel |
|---|---|---:|---|---|---|
| 1-none | at a gate | 333 | 2.298 / 2.617 / 34.484 / 48.465 | 0.312 / 0.613 / 32.495 / 46.464 | 0.008 / 0.134 / 0.233 / 0.247 |
| 1-none | at the forward's first gate | 16 | 19.839 / 40.563 / 47.562 / 48.465 | 17.859 / 38.573 / 45.561 / 46.464 | 0.007 / 0.030 / 0.176 / 0.200 |
| 1-none | at a later gate after the attention op | 317 | 2.273 / 2.593 / 2.686 / 2.736 | 0.289 / 0.591 / 0.708 / 0.741 | 0.008 / 0.138 / 0.234 / 0.247 |
| 1-none | forward finished (gate -1) | 5 | 2.161 / 2.698 / 2.710 / 2.711 | 0.172 / 0.616 / 0.641 / 0.644 | 0.011 / 0.015 / 0.016 / 0.017 |
| 2-cut | at a gate | 313 | 2.053 / 2.248 / 25.501 / 70.782 | 0.074 / 0.259 / 22.335 / 68.800 | 0.007 / 0.011 / 0.017 / 0.049 |
| 2-cut | at the forward's first gate | 16 | 3.078 / 43.597 / 66.919 / 70.782 | 1.114 / 41.565 / 64.933 / 68.800 | 0.006 / 0.012 / 0.043 / 0.049 |
| 2-cut | at a later gate after the attention op | 27 | 2.080 / 2.226 / 2.281 / 2.289 | 0.081 / 0.236 / 0.277 / 0.284 | 0.006 / 0.014 / 0.017 / 0.017 |
| 2-cut | at a later gate between attention groups | 270 | 2.044 / 2.217 / 4.588 / 17.308 | 0.071 / 0.244 / 0.296 / 0.481 | 0.007 / 0.011 / 0.015 / 0.017 |
| 2-cut | forward finished (gate -1) | 10 | 2.411 / 2.533 / 2.546 / 2.548 | 0.434 / 0.566 / 0.588 / 0.590 | 0.011 / 0.018 / 0.020 / 0.020 |
| 2-cut | commit gate passed, answered after the commit | 4 | 2.233 / 2.305 / 2.315 / 2.316 | 0.001 / 0.002 / 0.003 / 0.003 | 0.006 / 0.006 / 0.007 / 0.007 |
| 3-cut | at a gate | 304 | 2.061 / 2.247 / 15.758 / 52.585 | 0.075 / 0.264 / 13.798 / 50.658 | 0.007 / 0.011 / 0.015 / 0.056 |
| 3-cut | at the forward's first gate | 13 | 8.105 / 21.520 / 48.937 / 52.585 | 6.134 / 19.509 / 46.999 / 50.658 | 0.008 / 0.013 / 0.051 / 0.056 |
| 3-cut | at a later gate after the attention op | 35 | 2.061 / 2.209 / 2.294 / 2.298 | 0.066 / 0.238 / 0.294 / 0.299 | 0.007 / 0.011 / 0.014 / 0.015 |
| 3-cut | at a later gate between attention groups | 256 | 2.057 / 2.220 / 2.291 / 2.316 | 0.074 / 0.239 / 0.302 / 0.327 | 0.008 / 0.011 / 0.014 / 0.017 |
| 3-cut | forward finished (gate -1) | 6 | 2.191 / 2.404 / 2.507 / 2.519 | 0.217 / 0.421 / 0.521 / 0.532 | 0.016 / 0.023 / 0.025 / 0.025 |
| 3-cut | commit gate passed, answered after the commit | 6 | 2.269 / 3.053 / 3.526 / 3.579 | 0.001 / 0.002 / 0.003 / 0.003 | 0.007 / 0.007 / 0.008 / 0.008 |
| 4-none | at a gate | 294 | 2.305 / 2.652 / 18.464 / 30.990 | 0.309 / 0.634 / 16.469 / 29.014 | 0.009 / 0.131 / 0.242 / 0.248 |
| 4-none | at the forward's first gate | 12 | 7.359 / 22.022 / 30.010 / 30.990 | 5.363 / 20.042 / 28.033 / 29.014 | 0.010 / 0.014 / 0.014 / 0.014 |
| 4-none | at a later gate after the attention op | 282 | 2.300 / 2.636 / 2.781 / 16.807 | 0.301 / 0.621 / 0.723 / 0.761 | 0.009 / 0.137 / 0.242 / 0.248 |
| 4-none | forward finished (gate -1) | 7 | 2.562 / 10.734 / 21.675 / 22.891 | 0.555 / 8.770 / 19.712 / 20.928 | 0.009 / 0.020 / 0.021 / 0.021 |
| 4-none | commit gate passed, answered after the commit | 2 | 3.100 / 3.813 / 3.973 / 3.991 | 0.001 / 0.002 / 0.002 / 0.002 | 0.007 / 0.007 / 0.007 / 0.007 |
| 5-cut | at a gate | 325 | 2.064 / 2.259 / 3.263 / 27.027 | 0.078 / 0.271 / 1.268 / 25.076 | 0.007 / 0.012 / 0.015 / 0.017 |
| 5-cut | at the forward's first gate | 19 | 2.532 / 21.518 / 26.525 / 27.027 | 0.613 / 19.522 / 24.568 / 25.076 | 0.006 / 0.008 / 0.013 / 0.013 |
| 5-cut | at a later gate after the attention op | 38 | 2.104 / 2.241 / 2.288 / 2.299 | 0.087 / 0.235 / 0.260 / 0.269 | 0.007 / 0.014 / 0.017 / 0.017 |
| 5-cut | at a later gate between attention groups | 268 | 2.056 / 2.231 / 2.296 / 2.347 | 0.074 / 0.237 / 0.308 / 0.339 | 0.007 / 0.011 / 0.014 / 0.016 |
| 5-cut | forward finished (gate -1) | 11 | 2.122 / 2.736 / 19.240 / 21.074 | 0.150 / 0.731 / 17.274 / 19.112 | 0.011 / 0.018 / 0.019 / 0.019 |
| 5-cut | commit gate passed, answered after the commit | 4 | 2.367 / 15.670 / 20.800 / 21.370 | 0.047 / 12.269 / 16.966 / 17.488 | 0.007 / 0.007 / 0.007 / 0.007 |
| 6-none | at a gate | 314 | 2.311 / 2.655 / 24.598 / 53.769 | 0.307 / 0.644 / 22.634 / 51.830 | 0.009 / 0.151 / 0.237 / 0.251 |
| 6-none | at the forward's first gate | 17 | 7.074 / 30.427 / 50.516 / 53.769 | 5.100 / 28.451 / 48.569 / 51.830 | 0.013 / 0.110 / 0.195 / 0.203 |
| 6-none | at a later gate after the attention op | 297 | 2.295 / 2.637 / 2.732 / 2.763 | 0.292 / 0.617 / 0.695 / 0.744 | 0.009 / 0.149 / 0.237 / 0.251 |
| 6-none | forward finished (gate -1) | 7 | 2.235 / 2.575 / 2.611 / 2.615 | 0.258 / 0.571 / 0.624 / 0.630 | 0.009 / 0.022 / 0.024 / 0.024 |
| 6-none | commit gate passed, answered after the commit | 2 | 3.850 / 4.774 / 4.982 / 5.005 | 0.002 / 0.002 / 0.003 / 0.003 | 0.007 / 0.007 / 0.007 / 0.007 |
| 7-none | at a gate | 316 | 2.330 / 2.702 / 30.577 / 63.031 | 0.304 / 0.648 / 28.507 / 61.003 | 0.008 / 0.132 / 0.221 / 0.250 |
| 7-none | at the forward's first gate | 17 | 11.636 / 33.550 / 58.600 / 63.031 | 9.611 / 31.518 / 56.573 / 61.003 | 0.007 / 0.013 / 0.046 / 0.052 |
| 7-none | at a later gate after the attention op | 299 | 2.320 / 2.682 / 2.790 / 10.371 | 0.292 / 0.623 / 0.736 / 0.753 | 0.009 / 0.138 / 0.222 / 0.250 |
| 7-none | forward finished (gate -1) | 9 | 2.415 / 11.609 / 43.605 / 47.160 | 0.380 / 9.562 / 41.607 / 45.168 | 0.017 / 0.019 / 0.019 / 0.019 |
| 7-none | commit gate passed, answered after the commit | 2 | 2.342 / 2.362 / 2.366 / 2.367 | 0.054 / 0.097 / 0.106 / 0.107 | 0.007 / 0.007 / 0.007 / 0.007 |
| 8-cut | at a gate | 314 | 2.109 / 2.290 / 28.608 / 95.809 | 0.082 / 0.264 / 26.608 / 93.816 | 0.007 / 0.012 / 0.017 / 0.049 |
| 8-cut | at the forward's first gate | 20 | 3.117 / 35.400 / 85.947 / 95.809 | 1.110 / 33.379 / 83.952 / 93.816 | 0.006 / 0.013 / 0.043 / 0.049 |
| 8-cut | at a later gate after the attention op | 34 | 2.119 / 2.230 / 2.303 / 2.321 | 0.099 / 0.236 / 0.278 / 0.292 | 0.007 / 0.015 / 0.016 / 0.017 |
| 8-cut | at a later gate between attention groups | 260 | 2.102 / 2.266 / 2.329 / 2.446 | 0.077 / 0.249 / 0.290 / 0.309 | 0.007 / 0.011 / 0.016 / 0.018 |
| 8-cut | forward finished (gate -1) | 3 | 2.364 / 30.524 / 36.860 / 37.565 | 0.373 / 28.545 / 34.883 / 35.588 | 0.014 / 0.014 / 0.014 / 0.014 |
| 8-cut | commit gate passed, answered after the commit | 3 | 2.183 / 2.337 / 2.371 / 2.375 | 0.001 / 0.078 / 0.095 / 0.097 | 0.006 / 0.006 / 0.006 / 0.006 |

Audit (job local-20261216-175917-2359615, `live/audit.py <RUN> <RESULT> --unit decode --receipt <RECEIPT> --bank <BANK> --cid 41 48 68 114 128 230 323`; plan {'gate_after_attention': 800, 'grouping': 'requests', 'size': 4, 'split_cap': 'one wave'}): 7 of 7 chosen replies accepted.

| Challenge | Commit count | Gate | Kind | Forwards replayed | Response matches |
|---:|---:|---:|---|---:|---|
| 41 | 168 | 59007 | between attention groups | 169 | True |
| 48 | 213 | 63004 | between attention groups | 214 | True |
| 68 | 320 | -1 | forward finished | 321 | True |
| 114 | 614 | 1001 | between attention groups | 615 | True |
| 128 | 655 | 22800 | after the attention op | 655 | True |
| 230 | 1172 | 56800 | after the attention op | 1172 | True |
| 323 | 1968 | 58800 | after the attention op | 1366 | True |

Audit (job local-20261216-175316-2337171, `live/audit.py <RUN> <RESULT> --unit decode --receipt <RECEIPT> --bank <BANK> --sample 5`; plan {'gate_after_attention': 800, 'grouping': 'requests', 'size': 4, 'split_cap': 'one wave'}): 5 of 5 random replies accepted.

| Challenge | Commit count | Gate | Kind | Forwards replayed | Response matches |
|---:|---:|---:|---|---:|---|
| 64 | 284 | 38003 | between attention groups | 285 | True |
| 204 | 1018 | 62001 | between attention groups | 1018 | True |
| 222 | 1131 | 46004 | between attention groups | 1131 | True |
| 307 | 1813 | 1001 | between attention groups | 1211 | True |
| 197 | 992 | 46002 | between attention groups | 992 | True |

A nonce that arrives between forwards, while the host prepares the next step, parks at the next forward's first gate
(1000 without the cut; 1001 with it when the padded batch makes more than one group); those waits are host time and
the cut does not change them. The FA3 table counts tiles from each step's contexts whether or not the run cut.

An earlier test run with `--check` and the first numbering (gate after the attention op at 1000 · layer), and an audit
of 9 chosen replies, are in [results/live/decode_cut/tests](../results/live/decode_cut/tests) and printed by the same
script.

### Dynamic memory coverage

The challenged layout covers 87.97 GiB of the 93.58 GiB board. The 5.62 GiB remainder includes the declared activation
workspace, context, checkpoints, graph and allocator overhead, unchallenged parameter tails and free memory. The
following percentages are time averages across commit intervals. Each range spans the two live boards. The credit
columns are active KV, inactive KV and declared activations. Headroom and pad contain verifier filler. The last column
excludes declared activations to avoid double counting.

| Role and non-weight denominator | Active KV | Inactive KV | Declared | Headroom | Pad | Ledger and digests | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill, board 61.62 GiB | 6.06–6.08 | 1.79–1.83 | 1.39 | 70.01–70.02 | 13.07 | 0.04 | 7.61 |
| Prefill, CUDA 61.13 GiB | 6.11–6.13 | 1.81–1.85 | 1.41 | 70.57–70.59 | 13.17 | 0.04 | 6.86 |
| Decode, board 61.62 GiB | 72.33–72.34 | 1.63 | 0.01 | 3.93–3.94 | 13.07 | 0.04 | 8.99 |
| Decode, CUDA 61.13 GiB | 72.92 | 1.64 | 0.01 | 3.96–3.97 | 13.17 | 0.04 | 8.25 |

The prefill unit finishes after its first sampled token and gives up most of the pool quickly. It can saturate the
token budget while leaving most of the KV allocation as headroom. Challenge coverage and inference attribution
therefore differ substantially for this unit.

### Reproducibility

The two live workers produced identical output digests for each role. Stock and live agreed on every prefill response.
For decode they agreed on 1,068 of 1,216 responses on each board. Stock asynchronous serving took 48,045 steps and
synchronous serving took 48,000. The [full synchronous control](../results/live/control/full.json) ran the same 1,216
decode requests with accounting disabled. Every output matched both live runs. The same 148 responses differed from
stock even with the protocol disabled. This points to the runner and scheduling configuration. The experiment changes
both together, so it cannot isolate which individual kernel or scheduling decision caused each difference.

The [short controls](../results/live/control) exercise both admission policies. On the staggered diagnostic, all 38
live outputs matched uninstrumented V1, while 29 matched stock. On the burst diagnostic both live output digests
agreed with the 72-request V1 control.

The [dispatch test](../results/live/tests/recompute.json) retained 12,661 of 16,842 real forward rows. It reproduced
every retained KV and hidden row after clearing the pool. Removing unrelated rows changed the bytes. Keeping their
positions and lengths with dummy tokens preserved the required batch shape, including attention dispatch and graph
padding. The [gate test](../results/live/tests/gates.json) compared per-layer KV before, during and after repeated
pauses across uncaptured, piecewise and full graph execution.

## Filler from a seed, and the account check from measured parts

Two later changes, measured on one 400 W H100 NVL ("board c") with interleaved runs of the same work. Rows are in
[results/live/integrate](../results/live/integrate). `python live/filler_tables.py` prints every number below, with job
ids, versions and commands. The sections above record the code before these changes.

### The verifier's filler generated on the GPU (`--filler bf512`)

With `--filler host` the authority supplies filler bytes at setup, keyed BLAKE3 under keys only it holds. The prover
keeps a pinned host copy of the whole KV filler and copies reset slots back over PCIe. With `--filler bf512` the
authority draws a fresh 32-byte seed per session from the operating system's random source and hands over the seed
instead. The seed is not secret. The public record names the construction and holds the seed in place of the filler
digests. The bytes depend only on the seed and the address, so a slot gets the same filler at every reset. The
construction is reset_lab's `bf512` ([reset_lab](../reset_lab/README.md)), a keyed-BLAKE3 butterfly over 32 KiB
blocks.
- KV pool: reset_lab's kernel, unchanged. A block is one slot across 16 layers, 4 blocks per slot, so resets stay per
  slot.
- Pad and output-digest array: 32 KiB blocks of consecutive bytes, numbered by offset (`seedfill.cu`). A reset of
  digest-array entries generates the blocks that cover them and writes only those entries. Ledger entries of reset
  slots stay zero.
- Each region has its own key: keyed BLAKE3 of a domain string and the region's name, under the seed.

Resets stay in the forward's stream before the forward, so they are complete at every gate. The kernels run once at
setup, before serving, because modules load lazily. The offline audit regenerates the filler from the seed. The new
kernels first ran under compute-sanitizer (memcheck, racecheck, synccheck and initcheck) at reduced size against
reset_lab's CPU oracle, with no errors ([sanitizers.txt](../results/live/integrate/sanitizers.txt)).

**Runs.** Per unit, three rounds of each path in fresh processes, alternating which path goes first. Prefill served 300
requests and decode 72 requests, at 4 challenges per second, without `--quick`. That is long enough to cover prefill's
ramp, the peak of its activations and its drain, and decode's long tail. Prefill is the unit that resets: 236.0 GB in
119 of its 282 steps per run. Decode reset 44.8 GB in 31 of 3,697 steps. Every run used `--account fixed`, so only the
filler's source differs. Measured, medians with [min–max] over three rounds:

| | Prefill, host | Prefill, bf512 | Decode, host | Decode, bf512 |
|---|---:|---:|---:|---:|
| Wall seconds | 408.21 [398.48–414.03] | 401.65 [395.13–407.33] | 158.68 [156.25–160.12] | 166.91 [157.23–168.40] |
| bf512 against host, per round | | −1.62%, −0.84%, −1.61% | | +6.12%, −1.81%, +6.82% |
| The same without stalls (diagnostic) | | +0.05%, −0.84%, −0.36% | | −1.22%, −1.81%, −0.65% |
| Reset stream time per step with resets, ms: median / p90 / p99 / max | 29.56 / 81.36 / 98.06 / 113.29 | 15.86 / 40.13 / 50.92 / 56.14 | 31.15 / 43.95 / 66.13 / 66.16 | 10.93 / 16.04 / 22.20 / 23.45 |
| Reset stream time per run, s (% of wall) | 4.16 (1.02%) | 2.23 (0.55%) | 0.90 (0.58%) | 0.30 (0.18%) |
| KV reset rate, GB/s | 56.7 | 105.9 | 49.6 | 148.9 |
| Setup, s (of it the filler) | 73.5 (73.39) | 0.5 (0.39) | 73.4 (73.27) | 0.5 (0.39) |
| Host memory (resident) at setup end, GiB | 127.8 | 63.8 | 127.8 | 63.8 |
| Pinned filler copy and authority stream, GiB | 48.01 and 56.06 | none | 48.01 and 56.06 | none |
| Free device memory at setup end, MiB | 1,284.6 | 1,414.6 | 2,444.6 | 2,574.6 |

- **Resets.** The generator halves the reset time in prefill and cuts it to a third in decode. It ran at 106 GB/s in
  prefill against 149 GB/s in decode and 153 GB/s alone in reset_lab. Lower clocks after the heavy prefill forwards
  under the power cap are a likely cause, not measured. The host copy ran at the PCIe rate.
- **Wall time.** The saving is below the noise of these runs. The diagnostic column subtracts long commit intervals
  (below). Without them the paths differ by less than 2% either way.
- **Memory.** The bf512 path frees the 48 GiB pinned copy and the 56 GiB authority stream at setup, and setup drops from
  73 s to under a second. Pinned host memory also costs device memory: the context part is 1,352.8 MiB without the
  pinned copy and 1,482.8 MiB with it (`filler_tables.py`, remainder parts).
- **Replies** (`live/reply_stages.py`, pooled over rounds, the witness's clock). At later gates the paths are the same:
  prefill 14.42 against 14.37 ms median, decode 2.83 against 2.85 ms. The first gate of a forward (gate 1000) waits for
  the resets and the first layer. In prefill steps with resets its median was 44.16 ms with the host copy and 37.53 ms
  with bf512, where the step's median reset time was 40.91 and 20.06 ms. Its round medians spread from 26.70 to 45.98
  ms, so the difference at gate 1000 is within the spread.
- **Stalls.** Seven commit intervals of 6.88–12.87 s hit both paths: three in two prefill host runs, two in two
  prefill bf512 runs, and two in two decode bf512 runs. Replies waiting on them took up to 10.68 s. In the later
  profile runs a per-step clock places them: prefill's in the forward, before its stream synchronize returns;
  decode's in the commit after it. Each coincided with the end of another job's live run on another GPU of the same
  node, and where that job's exit time is known the stall ended with it (from that job's file times, not in the
  rows). The cause is not established. The pilot saw the same kind of stall (below).

**Audit.** A fresh worker regenerated the filler from the seed and checked challenges of two bf512 runs. In prefill:
three at gate 1000, two of them in steps with resets; two with no step in flight; one at the end of the forward that
stalled; and four sampled at random. In decode: one at gate 1000 in a step with resets, one with no step in flight,
and a random sample of two, which drew that one again. Every response and every scheduler label matched.

### The account check from measured parts (`--account profile`, bf512)

The fixed budget leaves 5,750.0 MiB of the board unchallenged in both units, with 1,226.6 MiB (prefill) and 2,574.6
MiB (decode) still free at the peak of serving. The method of the emulation ([SPEC §9](../SPEC.md),
`scripts/run_replay.py`) replaces it. `live/remainder.py` splits the remainder (NVML total less challenged pages) into
parts at the lowest free memory while serving, and the parts sum exactly to it:
- the driver's reserve (NVML total less CUDA's);
- the CUDA context: memory outside PyTorch, including the cost of pinned host memory;
- vLLM's CUDA-graph pool;
- weight bytes outside whole pages;
- vLLM's persistent buffers, with the cuBLAS workspaces;
- the protocol's buffers outside the layout, with the challenge's checkpoint buffer;
- the activations at the peak, outside the layout;
- the allocator's reserve not allocated at the peak;
- free memory.

A profile per unit takes the parts of the bf512 rows of the filler comparison, which agreed to the byte in all three
rounds, and the drop of free memory while serving (prefill's PyTorch reserve grew 188.0 MiB at its peak; decode's did
not grow). With `--account profile` the pad takes the free memory at setup less that growth and a stated margin of 64
MiB, in whole pages and a page count that is a multiple of G. The check is remainder ≤ parts + allowance + margin + G
pages (the pad's rounding at worst) + tolerance. The tolerance is the spread of the reference sums in whole pages, at
least one page: 2.0 MiB, as the sums did not vary. The allowance (below) is 8 MiB. The setup row records the breakdown,
and the verifier sizes the pad from the opened record. Measured parts at the peak of serving, MiB:

| Part | Prefill | Decode | Could a leaner build reuse it? |
|---|---:|---:|---|
| Driver's reserve | 508.6 | 508.6 | no |
| CUDA context, with 120.0 for pinning the input bank | 1,352.8 | 1,352.8 | partly: stack reservation, unused modules (not measured) |
| vLLM's CUDA-graph pool | 366.0 | 366.0 | no |
| Weight bytes outside whole pages | 68.8 | 68.8 | no |
| vLLM's buffers, with 32.0 of cuBLAS workspaces | 300.9 | 300.9 | no |
| Protocol buffers, with the 19.3 checkpoint buffer | 59.7 | 59.7 | no |
| Activations at the peak | 1,288.0 | 23.7 | no |
| Allocator reserve not allocated at the peak | 578.6 | 494.9 | yes |
| Allowance for small buffers not yet measured | 8.0 | 8.0 | yes |
| Margin | 64.0 | 64.0 | yes |
| Pad rounding at worst (G pages) | 32.0 | 32.0 | yes |
| **Expected remainder** | 4,627.4 | 3,279.4 | |
| **Bound: expected + tolerance** | **4,629.4** | **3,281.4** | |
| Of it a leaner build could reuse (estimate) | 682.6 | 598.9 | |

Runs of the same work with the fixed budget (filler comparison, bf512) and with the profile, MiB:

| | Prefill, fixed | Prefill, profile | Decode, fixed | Decode, profile |
|---|---:|---:|---:|---:|
| Pad | 8,244 | 9,396 | 8,244 | 10,740 |
| Remainder | 5,750.0 | 4,598.0 | 5,750.0 | 3,254.0 |
| Free at setup end | 1,414.6 | 262.6 | 2,574.6 | 78.6 |
| Lowest free while serving | 1,226.6 | 74.6 | 2,574.6 | 78.6 |

- **Remainder.** The profile shrinks the unchallenged remainder by 1,152.0 MiB in prefill and 2,496.0 MiB in decode.
  The pad takes it. The parts measured in the profile runs equal the profile's to the byte, and the lowest free memory
  while serving was the margin plus the pad's rounding.
- **Check.** It passed in all six runs, three per unit. The room under the bound was 31.4 MiB (prefill) and 27.4 MiB
  (decode), because the pad's rounding was below its worst case; the first two runs per unit, without the allowance,
  had 23.4 and 19.4 MiB.
- **Bound and reuse.** With this build the remainder is bounded by 4,629.4 MiB (prefill) and 3,281.4 MiB (decode).
  About 682.6 and 598.9 MiB of it could serve a leaner build (estimate): the allocator's reserve that was never
  allocated, the allowance, the margin and the rounding, plus part of the context (not measured). The rest is the
  driver's, the weights', vLLM's and the protocol's, and the activations at the peak.
- **Serving.** Wall time without stalls (diagnostic) matched the fixed budget's: 396.4–396.6 s against 395.1–396.5 s in
  prefill, 155.3–156.5 s against 155.2–157.2 s in decode. Five of the six profile runs had one or two stalls of
  11.70–12.27 s, like those above.
- **Limits.** A profile holds for the build, board, unit, inputs and input bank it was measured with. If a run's
  activations grow more than the profile's growth plus the margin, PyTorch runs out of memory: nothing else holds
  room. Only these inputs were tested.
- **Room for the native responder.** The responder (another branch) adds small buffers outside PyTorch: a 64-byte
  device buffer, a mapped host buffer, a stream, an instantiated graph and its module, estimated at most 4 MiB, not
  measured. If they are allocated before the pad is sized they raise the remainder, and the 8 MiB allowance holds
  them. If they are allocated after, they come out of the 64 MiB margin. On that build the profile is to be measured
  again, and the buffers become part of the context.

**Audit.** The verifier sized the pad from the opened record and checked the account with the profile. It then
checked five challenges sampled from one profile run per unit; every response and scheduler label matched.

## Workload and comparison

The configuration uses the [vLLM Qwen3-32B recipe](https://recipes.vllm.ai/Qwen/Qwen3-32B) as a starting point. The
one-board memory budget and the split into separate prefill and decode units are specific to this experiment. [Online
quantization](https://docs.vllm.ai/en/stable/features/quantization/online/) converts the model's transformer linear
layers to static per-tensor FP8 weights and dynamic per-token FP8 activations. The pool uses [FP8
KV](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/). Residuals, embedding, output head and
linear outputs use the model's BF16 path. The test records the actual quantization kernel and checks the GPU's tensor
layout. This is a systems measurement. It does not evaluate model quality with the default KV scales.

- `prepare.py` tokenizes the public prose in [common/corpus](../../common/corpus), runs the model one prompt at a
  time, saves each physical KV prefix in logical order and retains the first greedy token. `transfer.py` verifies the
  source digests and keeps the bank in pinned host memory. The connector uses the scheduler message format of
  DecodeBenchConnector. It implements its own placement and transfer, copying real layer data over PCIe into vLLM's
  allocation on the forward stream.
- Prefill starts fresh sessions and extends others with a whole-block prefix from the bank and additional text. Its
  first sampled token completes the request. Decode imports a prefix and accepts its first sampled token, then
  repeatedly runs one generated token per scheduled request. The input bank cycles during long runs. Local prefix
  caching is disabled, so even repeated requests have to pay for ingress. There are no same-unit cache hits, restores
  or shared blocks.
- Both roles use continuous batching through the in-process vLLM engine. As requests finish, waiting clients enter
  subject to the KV budget for their eventual length. Decode admits at most one incoming stream per iteration to
  spread the initial load. `--burst` admits all that fit at once. Greedy generation ignores EOS to make the amount of
  work fixed. Each unit's initial ramp and final drain are included.
- `bare` runs the stock model runner and default asynchronous scheduling. `control` uses the uninstrumented
  synchronous V1 runner. `live` adds announcements, resets, pause gates, the witness, record computation, the ledger
  and private evidence writes to synchronous V1. Only live installs hooks. No installed vLLM file changes. The stock
  run pays for the same transfer mechanism and workload. The comparison uses elapsed seconds for the same fixed work
  on the same board. It includes engine scheduling, admission, transfers, generation, challenges and commitments. It
  excludes engine startup, warmup, loading the host bank, authority setup, witness startup and offline verification.
- Input tokens, output budgets and the amount of attention work are fixed across a pair. The two vLLM runners can
  group requests differently. Output hashes are recorded separately. A difference in tokens across runners is distinct
  from failure to reproduce a committed record on the pinned live runner.

## Run locally

The tested Linux environment uses vLLM `0.28.1rc1.dev472+gd9105ea80`, PyTorch `2.13.0+cu129` and Python `3.12.14`. The
worker hooks depend on that vLLM build. Use a cached model, CUDA development tools, Ninja, BLAKE3, NumPy and NVML. Run
inside a local GPU allocation from the `accounting_protocol` directory. The launcher checks the device is idle, takes
a per-device lock and restricts CUDA visibility. Set `POE_MODEL_CACHE` to the Hugging Face hub cache and `POE_SCRATCH`
to a private, spacious working directory. Use a fresh output directory for every run. The KV pool is 48 GiB and the
bank holds contexts from 8,192 to 24,576 tokens. Budget host memory for the pinned bank and, with the default
`--filler host`, a pinned copy of the full KV filler per live worker; the authority then also needs free shared memory
during setup. `--filler bf512` needs neither (below). Keep the run directories private.

```bash
export HF_HOME="$(dirname "$POE_MODEL_CACHE")"
export PYTHONPATH="$PWD/live:$PWD/src"
python live/test_protocol.py
python live/recompute_test.py

bank="$POE_SCRATCH/incoming"
live/job.sh "$GPU" python live/prepare.py "$bank" --count 32
run="$POE_SCRATCH/live-prefill"
live/job.sh "$GPU" python live/serve.py "$bank" "$run" --mode live --unit prefill --requests 72
live/job.sh "$GPU" python live/serve.py "$bank" "$POE_SCRATCH/live-decode" --mode live --unit decode --requests 72
```

Use `--check` for an extra comparison of every recorded token, position and slot to vLLM's own GPU inputs. `--quick`
shortens decode outputs for debugging. Both flags are excluded from the throughput tables. `--ingress-chunk` sets the
incoming-KV chunk (item 3 of the checks below). `--eager-modules` sets `CUDA_MODULE_LOADING=EAGER`: CUDA loads every
kernel of every library when it starts, instead of at a kernel's first launch, where a first launch puts all later
work behind all earlier work, a parked forward included (item 3). It is off by default and not practical as it stands:
in the one attempt on board a the engine did not finish starting while the driver compiled the PTX of the loaded
libraries into its JIT cache, and the run was stopped. The row records the mode CUDA used (`module_loading`), the
engine's opening time and the time to ready. The GPU diagnostics
`live/gates_test.py` and `live/recompute_test.py --gpu` run with the same launcher, as do the responder's tests:
`live/responder_test.py kernels` (reduced size, under `compute-sanitizer`) and `live/responder_test.py protocol` (a
real witness process, a stand-in engine with gates, and every reply checked against the log and the Python
challenge). `python live/reply_stages.py RUN` breaks each reply of a run into host stages.

`--filler bf512` generates the verifier's filler on the GPU from a seed instead of keeping the authority's bytes in a
pinned host copy (`--filler host`, the default). `--account profile` (with bf512 only) sizes the pad from the unit's
measured profile and checks the remainder against it instead of the fixed budget (`--account fixed`, the default). A
profile holds for the build, board and input bank it was measured with: pinned host memory costs device memory, so a
larger bank needs a new profile. The filler's kernels first ran under compute-sanitizer at reduced size. The rows were
made as follows (`audit.py` takes the sealed receipt as above):

```bash
export POE_BOARD_LABEL="board c"     # recorded in the rows
live/job.sh "$GPU" compute-sanitizer --tool memcheck python live/seedfill_test.py   # and racecheck, synccheck, initcheck
live/fillers.sh "$GPU" "$bank" "$POE_SCRATCH/fillers/prefill" prefill 300 4 host 2  # host, bf512, bf512, host
live/fillers.sh "$GPU" "$bank" "$POE_SCRATCH/fillers/decode" decode 72 4 bf512 2
FIRST_ROUND=3 live/fillers.sh "$GPU" "$bank" "$POE_SCRATCH/fillers/prefill" prefill 300 4 host 1
FIRST_ROUND=3 live/fillers.sh "$GPU" "$bank" "$POE_SCRATCH/fillers/decode" decode 72 4 bf512 1
for unit in prefill decode; do
  python live/filler_rows.py results/live/integrate/fillers/$unit "$POE_SCRATCH"/fillers/$unit/{1,2,3}-{host,bf512}
done
live/job.sh "$GPU" python live/audit.py "$POE_SCRATCH/fillers/prefill/1-bf512" "$POE_SCRATCH/audit.json" \
  --receipt "$receipt" --unit prefill --cid 126 231 10 435 833 832      # or --sample 4; decode adds --bank "$bank"
for r in 1 2 3; do                                                      # the profile runs, prefill 300 and decode 72
  live/job.sh "$GPU" python live/serve.py "$bank" "$POE_SCRATCH/account/prefill/$r-bf512" --mode live --unit prefill \
    --requests 300 --rate 4 --filler bf512 --account profile
done
python live/filler_rows.py results/live/integrate/account/prefill "$POE_SCRATCH"/account/prefill/{1,2,3}-bf512
python live/filler_tables.py
```

### Verify a challenge

The trusted receipt is the SHA-256 from the witness's closing line. Retain it independently at witness shutdown. The
following illustrates obtaining it directly from the local witness file while it is still trusted. Computing a fresh
receipt from an untrusted prover-supplied log would defeat the check.

```bash
receipt=$(tail -n 1 "$run/witness.log" | python -c 'import json,sys; print(json.load(sys.stdin)["sha256"])')
live/job.sh "$GPU" python live/audit.py "$run" "$POE_SCRATCH/check.json" \
    --receipt "$receipt" --unit prefill --sample 1
```

The default recomputes even the incoming KV, using the original isolated source prefill shape. `--bank "$bank"` uses
the saved external KV as an input and checks its committed records. It avoids doing the other unit's work. Use `--cid`
with specific challenge IDs for debugging. `--sample` selects whole challenges uniformly without replacement, offline.
Verification checks the whole response for each selection. A local single-user machine simulates the trust boundaries.
In deployment the verifier must control the authority's key file, witness and receipt.

## What gets checked

1. **Setup.** With `--filler host`, `authority.py` generates the verifier filler in a separate CPU process. Its
   interface supplies bytes through an anonymous file, and `image.py` hashes the actual filler. With `--filler bf512`,
   the authority draws a fresh 32-byte seed from the operating system's random source and hands it over instead;
   `seedfill.py` generates the filler on the GPU (below) and the record holds the seed in place of the filler digests.
   `image.py` hashes every live model parameter, registers whole
   pages of dense weight tensors, the single layer-major KV allocation, ledger, hidden digest array and pad, and
   commits the layout and dispatch settings. The verifier regenerates the same layout, weight root and filler
   independently on GPU. The account check bounds the board bytes outside challenged pages. vLLM can use this space
   for graphs, allocator reserve and temporary activations. The worker preallocates protocol buffers, but vLLM still
   allocates during execution.
2. **Before each forward.** `online.py` observes releases, fresh bindings, external prefixes and actual runner row
   order. `state.py` keeps per-slot expiry deadlines. Release starts the inactive interval and a write cancels expiry
   only for the overwritten slot. The worker announces the slots, resets and empty restore list through the existing
   witness link before resetting expired slots to the verifier filler, in the forward's stream: copied from the pinned
   host copy, or generated from the seed. A partially reused block retains the old expiry on its unwritten tail.
3. **While serving.** The witness process independently issues Poisson challenges. A native thread in the worker
   (`responder.py`) reads them from the witness link, with no Python on the reply path. With no step announced it
   answers at once with no gate, and the next announcement waits until that reply is sent. Otherwise it arms the
   gates at once, even while the forward is still being enqueued. A gate after each attention operation parks on the
   next layer boundary. A commit gate after the forward and before the commit kernels parks with the state before the
   commit (gate −1). Before it arms the gates, the thread launches the challenge as one CUDA graph (lane128 and the
   response root, on a high-priority stream) whose first kernel waits for a host-mapped word. Starting it after the
   park is a host store, so no CUDA call lies between a park and its release: another thread's `cudaFree` waits for a
   parked forward and holds up launches meanwhile. The challenge is started only once its first kernel runs; if it has
   not run shortly after the park (a kernel's first launch, with lazy module loading, puts all later work behind the
   parked forward), the gates are released and armed again later. The thread computes the effective nonce, starts the
   challenge, sends the reply and releases the gate. A launched challenge waits at most 50 ms for its start, then
   does nothing and the thread tries again: work submitted after a first launch, or another thread's `cudaFree`, can
   wait for it. If the commit gate has already passed, the launched challenge ends unused and the reply waits for the
   commit and states it, with no gate. All prover messages go through one lock, held for microseconds, so the commit
   count and gate of a reply match the witness's log. No deadline is imposed. With a decode attention cut (`--cut`,
   `cut.py`), the full decode graphs also hold a gate between the attention op's groups of requests (ids
   1000 · layer + 1 … groups − 1), the gate after the attention op moves to position 800 (the plan's
   `gate_after_attention`), and with `+gemm` (not run) a gate follows each linear layer's GEMM (`gemm_gates.py`,
   positions 801–804). The ids of a step increase in the order of the forward; the KV write
   stays whole, so the layer count is unchanged.

   Incoming KV (a decode unit's received prompt KV) is copied after the step's resets and before its forward, in
   chunks of `--ingress-chunk` rows (default 256; a row is one slot, all layers), the step's received rows taken in
   announced row order. A gate follows each chunk: gate k (1 to 999, SPEC 6.3's position k before the first layer)
   says rows [0, k·chunk) are in place and no later row and no layer has started, so a nonce that arrives during the
   copy waits for one chunk, not for the whole context. The connector copies exactly the announced rows in that order
   and refuses anything else. The public record states the chunk size (`engine.ingress_chunk`; absent: 0, one copy
   and no such gates, as before). `--ingress-chunk 0` runs that way.
4. **Commit.** The existing BLAKE3 kernels read KV in place and the real BF16 final hidden rows. Injected prefix rows
   come first with the prescribed zero-output digest. Each step commits the ordered records, full ledger root, empty
   workspace map and scheduler events under the previous chain value. File writes include row headers, records,
   releases, bindings, injections, resets and a seek index with ledger roots. No hidden or KV snapshots are stored in
   that evidence. The reusable external input bank is separate.
5. **Offline.** `evidence.py` validates the sealed transcript, then seeks into private evidence. In this profile each
   active request advances every step, for at most a fixed lifetime. If H is the lifetime plus the inactive limit plus
   one, no record can survive H further steps. An extra H of metadata before the earliest possible source reconstructs
   the starting ledger. The verifier checks announcements, event and record commitments, binding and expiry rules,
   ledger roots and labels. It reads at most two such horizons of older metadata plus the challenged step and any
   pending step. Earlier private records are unnecessary.
6. **Reconstruction.** `recompute.py` invokes the real model on the requests contributing to the committed ledger and
   the in-flight forward. Other rows preserve dispatch shapes with dummy tokens, a null block table and disabled KV
   writes. They still consume arithmetic. `audit.py` compares the recomputed records, restores the old versions of
   forward slots above the gate and keeps the pre-commit ledger and hidden digests. Resets are complete at every gate,
   and incoming KV at every layer gate. At an incoming-KV gate k, `evidence.py` requires that the running step has
   that many chunks of received rows, and `audit.py` restores the old version of the received rows from k·chunk on and
   of every forward slot. The verifier checks the reconstructed ledger and recomputes the challenge over the resulting
   image.

The activation workspace is declared by inference under SPEC §3.1. The conservative credit uses the larger of the BF16
residual plus gate/up projection and the sampled hidden rows plus logits. Fused intermediates and graph padding get no
extra credit. Scheduler coverage uses post-step labels over successive commit intervals. The verifier derives the
challenged state's labels independently from events. Headroom, static filler, pad, ledger, digest buffers and the rest
of the board get no inference credit. With `--account fixed` the account check is a fixed budget for this hardware and
software profile, with no claim that the remainder is irreducible. With `--account profile` (bf512) it is the unit's
profile measured part by part (below), and the README states how much of it a leaner build could reuse.

The profile rejects preemptions, local prefix hits, skipped active requests, unsupported cache geometry and
speculative decoding. These assumptions make the lookback finite. Extending to shared prefixes requires the dependency
rules of SPEC §8.2. The demo leaves weight and KV encoding unchanged.

## Benchmark procedures

On a single idle GPU, `live/rounds.sh "$GPU" "$bank" "$POE_SCRATCH/rounds" prefill 72` runs stock, live, live and
stock in fresh processes. Change the unit to `decode` for the other queue. Avoid overlapping setup or teardown with a
timed run. To repeat the diagnostic comparison, run `live/serve.py` with `--unit decode --quick --requests 38` for
each of `--mode bare`, `--mode control` and `--mode live`. Add `--check --rate 4` to the live diagnostic. The short
burst control uses `--mode control --unit decode --requests 72 --burst`.

For the sustained comparison reserve four idle devices, placing each pair on one NUMA node. Set `PA`, `PB`, `DA` and
`DB` to their indices as listed by `nvidia-smi`. The launcher uses `numactl` for CPU affinity. It waits until all
workers are ready before starting the timed runs, and holds every model until the last timed run ends. It swaps modes
within each pair in the next round.

```bash
live/paired.sh "$bank" "$POE_SCRATCH/matched" 1664 1216 "$PA" "$PB" "$DA" "$DB"
python live/tables.py --matched "$POE_SCRATCH/matched"
```

Without `--matched`, the tables read the sanitized summary rows under [results/live](../results/live). All detailed
traces, KV streams, key files, witness logs and private replay artifacts remain outside the repository. The
per-request hashes in the controlled experiments are diagnostics for the supplied public corpus. They are never part
of a witness message.

## Differences from the measured code

The sustained serving, full control and random audit rows record the implementation before the bf512 filler and the
measured account check. With the defaults (`--filler host --account fixed`) the shipped code runs the same protocol;
it adds diagnostics for the comparison (device memory at setup stages and around pinning the bank, CUDA events around
each step's resets, a free-memory probe after each commit, a per-step host clock, PyTorch's pools and the cuBLAS
workspaces after serving), and runs the account check after the filler setup instead of before it. `live/tables.py`
compares the recorded hashes to the checkout and lists any files changed since a run. Job IDs and version information
are in its final table.

The filler comparison ([fillers](../results/live/integrate/fillers)) ran with `--account fixed`, before the account
check was measured; its rows record neither the per-step host clock nor the device memory around pinning the bank. The
first two runs per unit with `--account profile` ([account](../results/live/integrate/account)) ran before the 8 MiB
allowance was added to the expected remainder, so their recorded limit is 8 MiB lower; the third ran the shipped
code.

Those rows were answered by a Python listener on the witness link's reader thread. It armed the gates only once the
whole forward was enqueued, waited for a lock that the commit held through its GPU work, launched the challenge from
Python and called the forward finished (gate −1) after a host synchronization. The native responder replaced it
afterwards: `online.py`, `responder.py`, `witness_proc.py` and `reply_stages.py` differ from the hashes in those rows.
The commit gate also moved the commit's host measure: `median_after_ms` now runs from the end of the forward's
enqueue, so it includes the forward's tail on the GPU.

The decode attention cut's GEMM gates (`+gemm`, `gemm_gates.py`) were not run in the demo: the gate test with them
(`live/gates_test.py --cut requests:4+cap+gemm`) hung in its first forward, an 8,192-token prefill outside CUDA
graphs. The main thread spun with the interpreter lock held while the GPU sat parked at a gate, and the test's Python
listener, which releases the gate, never ran; the test was stopped and no row written. The cut's test run and its
audit (`results/live/decode_cut/tests`) predate the renumbering of the gates: there the gate after the attention op
was 1000 · layer and `cut.py` no longer accepts their plan record. `cut_tables.py collect` writes a run's row from its
folder: the summary, and per step the wall time, the forward rows, whether a challenge fell in it, and FA3's tile
counts computed from the private step records.

The [pilot](../results/live/pilot) ran two shorter comparisons per role without a group barrier. The first prefill
pair exceeded the target at 19.90% overhead. A 9,790 ms reply overlapped other process setup on the same host. The
second pair measured 2.31%, giving a median of 11.11%. Pilot decode overhead was 3.82–4.21%. These results remain
separate because launch and teardown overlapped other timed runs. The overlap is a possible contributor to the long
stall. The measurements do not identify its cause conclusively. The stalls in the filler comparison are discussed
above.

The pilot and early live [integration checks](../results/live/tests) used an in-process setup authority, admitted the
decode queue in a burst, used the residual and gate/up projection as a conservative activation estimate, and omitted
the extra diagnostic interval file and per-request hashes. The earlier chosen-challenge tests predate the final
whole-ledger comparison after rebuilding the image and the independent scheduler-count comparison. The sustained runs
use the separate CPU authority, staggered decode admission, the activation estimate described above and synchronized
measurement windows. The old emulation, its rows and the protocol specification remain available in the parent
directory.
