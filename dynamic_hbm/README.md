# Can we account for changing GPU memory during Qwen3-32B inference?

**The prototype can record where KV came from and check memory replies for a selected interval. Continuous physical residence remains open.** In a controlled experiment the service moved KV to host memory, occupied the freed GPU space with a separate buffer and still met almost every deadline at smaller sizes. These measurements cannot rule out an undeclared batch element.

[Full report](q32/REPORT.md) · [Offline charts](q32/explorer.html) · [Standalone archive](dist/qwen3-hbm.tar.gz) · [Protocol commands](q32/standalone/README.md) · [Reproduction guide](q32/README.md)

## Run the public example

From the repository root, use Bash on Linux with Python 3.12 or later and either a C compiler or the Python `blake3` package. The example runs offline without a model or GPU.

```bash
cd dynamic_hbm
python3 tables.py --check
sha256sum --check --quiet q32/SHA256SUMS
(cd dist && sha256sum --check qwen3-hbm.tar.gz.sha256)
tar -xzf dist/qwen3-hbm.tar.gz -C dist
./dist/qwen3-hbm/hbm demo
```

The demo checks message order, commitments linking pause points to replies, and the witness receipt against the supplied example. An independent auditor would have to obtain the receipt directly from the witness. Run `python3 tables.py` to print the tables below.

## What the experiment checks

- **During inference** a separate local witness sees commitments, timing, pause positions and response digests. The prover commits to the schedule and writes. The witness chooses unpredictable challenge times and sends a fresh nonce after a pause. The agreed recipe determines the inputs for bulk and parallel sparse reads. Workload plaintext stays with the prover. Timing and positions remain visible.
- **After inference** a private GPU replay checks the complete recording. A [private CPU check](q32/docs/layer-window.md) can instead start at a pinned boundary and recompute the writes' commitments and the replies in one interval. Preparing that opening still required replay from startup. The check assumes a valid opening state and correctly computed tensors. Static model and issuer inputs are additional to the interval sizes below.
- **For physical coverage** the accounting distinguishes active KV, retained older writes, issuer fill, padding and unassigned capacity. Matching a reply does not tell the witness which device supplied every byte. The experiment leaves formal zero knowledge, compression and a bound on usable spare memory open.

## Measurements

<!-- results:start -->
Each recording used one NVIDIA H100 NVL capped at 400 W. The layer trial served 512 synthetic long-context requests. Active KV averaged **79.18%** of non-weight CUDA capacity over the first 30 minutes, including the initial ramp.

| Layer trial | Measured result |
| --- | ---: |
| Bare serving | 341.10 output tokens/s |
| Serving with commitments and challenges | 336.13 output tokens/s |
| Throughput loss during serving | 1.46% |
| Outside the assigned image, CUDA capacity | 956.9 MB |
| Outside the assigned image, total board capacity | 1,490.2 MB |
| Full replay, steps and replies | 53,081 and 2,424 |
| Private CPU interval, steps / writes / replies | 128 / 9,324 / 5 |
| Interval packet / private opening | 42,771 bytes / 35.97 GB |

Time from the scheduled arrival to the digest, including the wait to pause, over the first 30 minutes of each run.

| Pause opportunity | Replies | Median (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| End of step | 1,808 | 27.05 | 56.58 | 104.20 |
| Every 4 layers | 1,850 | 4.85 | 7.34 | 62.90 |

A separate serving run moved KV pages to host memory in 12 balanced blocks. Each deadline ran from nonce issuance to reply. The last column gives pointwise 95% paired block bootstrap intervals for the change in late rate relative to all-local service.

| KV on host (MiB) | Late / total | Late rate | Interval (percentage points) |
| ---: | ---: | ---: | ---: |
| 0 | 2 / 325 | 0.62% | Reference |
| 100 | 4 / 328 | 1.22% | [-0.90, +1.93] |
| 250 | 7 / 347 | 2.02% | [+0.34, +2.50] |
| 500 | 3 / 327 | 0.92% | [-0.92, +1.42] |
| 1,024 | 139 / 396 | 35.10% | [+31.31, +37.48] |
| 2,048 | 362 / 515 | 70.29% | [+66.43, +73.36] |
<!-- results:end -->

The gaps use different capacity denominators and overlap. The board figure includes the driver reserve. The throughput comparison ran the instrumented service first and the bare service second with identical generated tokens. This single pair excludes setup, final checks and private verification. The pause comparison used separate runs with additional implementation differences. Its tail includes bulk challenges. The placement intervals describe one interleaved trial with fixed deadlines, so a change in late rate cannot be read as a general detection guarantee.

## Files and reproduction

| Path | Contents |
| --- | --- |
| [q32/results/](q32/results/) | Public records, witness logs, timing summaries and [incomplete trials](q32/results/failures.json) |
| [q32/results/extended/](q32/results/extended/) · [q32/results/layers/](q32/results/layers/) | Step and layer pause records, original hardware settings and receipts |
| [q32/results/live_sizes.json](q32/results/live_sizes.json) · [design](q32/docs/live-sizes.md) | Paired placement estimates and sampling schedule |
| [q32/src/hbm32/](q32/src/hbm32/) · [src/kvproof/](src/kvproof/) | Memory image, witness, kernels, inference adapter and private checks |
| [q32/scripts/](q32/scripts/) · [q32/tests/](q32/tests/) | Experiment drivers, public consistency checks and tests |
| [q32/standalone/](q32/standalone/) · [archive builder](q32/scripts/package.py) | CLI, portable BLAKE3 and explicit distribution file list |
| [q32/docs/](q32/docs/) · [study log](q32/docs/progress.md) | Protocol assumptions, experiment designs and chronology |

Run the [public consistency checks](q32/README.md#read-the-evidence) with the research dependencies to recompute the report inputs. For fresh GPU measurements follow the [setup instructions](q32/README.md#reproduce-the-main-trace) in an exclusive scheduled job and use a separate working copy. The study omits private keys, model weights, tensor openings and private journals.

## Differences from the measured code

The publication adds portable environment settings, this overview and its table script, and includes the referenced [licence notices](LICENSES.md) in the distribution. The model path and interpreter now come from the environment. Without an assigned CUDA device the research setup defaults to CPU. A source comment now credits the related HBM study without referring to a local directory. The kernel instructions, challenge recipes, example data and recorded rows are unchanged.

The measurements predate import into this repository. These local runs have no scheduler job IDs. Use each run's `record.json`, witness receipt and [study log](q32/docs/progress.md) for provenance. Board indices in those files are historical labels.
