# Qwen3-32B memory accounting on one H100 NVL

**Start here for the standalone prototype.** [Download the archive](../dist/qwen3-hbm.tar.gz) · [Run the example and the protocol](standalone/README.md) · [What a private interval checks](docs/layer-window.md). The public CPU demo requires Python and either a C compiler or the BLAKE3 package. Extract to a new directory under the project and run `./hbm demo` there. To rebuild the archive without including private files, use `python q32/scripts/package.py`.

[Findings](REPORT.md) · [Interactive measurements](explorer.html) · [Experiment log](docs/progress.md) · [Storage assumptions](docs/storage.md) · [Original design](docs/argument.md)

The main workload is [512 long-context requests](docs/extended.md). The first 30 minutes include the initial ramp. The [live placement experiment](docs/serving-kv.md) moves actual KV pages between GPU and host while inference is running. The [scope comparison](docs/scope.md) measures the same high-demand image with and without the weight reads. The earlier mixed-length workloads are controls.

## Read the evidence

Open `q32/explorer.html` in a browser. The charts and calculations are embedded and require no network connection. The [results directory](results/) contains timing logs, sealed local witness transcripts and aggregate measurements. The private development replay is a cross-check on a controlled system. A verifier in production would need independently authenticated evidence. Private model state, KV snapshots, token histories and unsealed read-control outputs are excluded from the report. Earlier proof experiments remain archived separately and are outside the current evaluation.

Run commands from `dynamic_hbm/` in Bash. For these research scripts, activate a Python 3.12 environment or set `POE_VLLM_VENV` to its root before sourcing the environment. See the [package versions](standalone/tested-versions.txt) and add pytest for the tests. The demo has [lighter requirements](standalone/README.md). Build products and scratch files stay inside the study directory. The measured configuration was PyTorch 2.13.0+cu129, vLLM 0.28.1rc1.dev472+gd9105ea80.cu129, CUDA 12.9 and driver 595.112.07. The hardware-specific code checks for SM90 and the expected vLLM layout.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/check_results.py --serving
python -m pytest q32/tests/{test_active,test_analysis,test_engine,test_state,test_evidence,test_layers,test_rolling,test_layer_hits,test_layer_window}.py \
  -k 'not relying_party_rebuild' -q --basetemp="$POE_DIR/scratch/q32/test-accounting"
```

The first command after environment setup recomputes integrity checks, deadline statistics, comparisons, time budgets and the interactive report inputs. It does not rerun inference. Unit tests for kernels skip without CUDA. To rerun them on an assigned NVL set `CUDA_VISIBLE_DEVICES` to that board. The manifest covers the study sources, documentation, measured rows, table script, archive and package settings. It excludes itself, private files, caches and the archived proof binaries. It records file contents for reproducibility. It conveys no external authentication.

```bash
sha256sum --check --quiet q32/SHA256SUMS
```

## Source map

| Component | Where to start |
| --- | --- |
| Model, workload and call into vLLM | [Profile](src/hbm32/runner.py), [serving adapter](../src/kvproof/serve.py), [record or replay](scripts/serve.py) |
| What each row contains and who owns it | [Image](src/hbm32/image.py), [journal and directory](src/hbm32/state.py), [GPU row hashing](src/hbm32/rows.cu) |
| Random arrival, cut, nonce, answer, deadline | [Witness](src/hbm32/witness.py), [service](src/hbm32/online.py), [timing](src/hbm32/service.py) |
| Joint bulk and parallel sparse challenges | [Recipe](src/hbm32/engine.py), [kernel](src/hbm32/kernels.cu), [CPU reference](src/hbm32/host.cpp) |
| Active, stale, unwritten, transitions and age | [Physical accounting](src/hbm32/coverage.py), [age](scripts/age.py), [output-only check](scripts/outputs.py) |
| Persistence of inactive KV blocks | [Assumptions](docs/inactive.md), [binding history](scripts/idle.py), [window calculation](src/hbm32/idle.py) |
| Memory placement tests | [CUDA mappings](src/hbm32/placement.py), [live service](scripts/serve_kv.py), [snapshot comparison](scripts/scope.py) |
| Distinct sparse bytes and affected lanes | [Private tracing](scripts/measure_footprint.py), [aggregate data checks](scripts/analyze_footprint.py) |
| Witness choice between two challenge scopes | [Live experiment](docs/live-scope.md), [nonce rule](src/hbm32/routing.py), [paired measurements](src/hbm32/paired_clocks.py) |
| All five sizes during inference | [Live design](docs/live-sizes.md), [balanced order](src/hbm32/scale.py), [placement and replay](scripts/serve_sizes.py) |
| Confidence and uncertainty | [Intervals](src/hbm32/intervals.py), [balanced assignments](src/hbm32/randomization.py), [timing ranks](docs/rank-windows.md), [conditional budget](src/hbm32/budget.py) |
| Timing overlap | [Best separation with hindsight](docs/deadline-overlap.md), [clock breakdown](docs/clock-portability.md) |
| Witness messages and retained state | [Comparison with Claude](docs/claude-comparison.md), [rolling checkpoints](docs/retention.md), [CPU implementation](src/hbm32/rolling.py) |
| Mid-step challenges | [Experiment design](docs/layer-pause.md), [worker](src/hbm32/layer_gate.cu), [witness](src/hbm32/layer_clock.py), [real layer hooks](src/hbm32/layer_service.py) |
| Did the challenge read a particular write? | [Replay-only experiment](docs/layer-reach.md), [read masks](src/hbm32/layer_hits.py), [counts](scripts/analyze_layer_hits.py) |

## Reproduce the main trace

Use a scheduled job with exclusive access to an H100 NVL. The profile uses almost all of the device. Set `POE_GPU` to the assigned CUDA device identifier in that job. Run a later replay on the same board or use another scheduled job with its own assignment. Historical numbers in filenames and records identify the original trials. When changing a kernel, first run a reduced case under Compute Sanitizer.

Set `POE_SCRATCH` to a local directory outside the study and `POE_MODEL_CACHE` to the Hugging Face hub cache containing the pinned Qwen3-32B revision. Alternatively, `POE_MODEL_32` can point directly at that snapshot with its original symlinks to the blobs. The model stays offline. The packed image and issuer corpus alone use about 100 GB. The issuer samples a new corpus for each setup. Keep it fixed across comparisons.

Make a fresh working copy without the published rows before generating any inputs. Continue the measurement commands in that copy. The scripts write relative to the copy and some expect specific run names.

```bash
: "${POE_SCRATCH:?choose a local scratch directory outside this study}"
trial=$(mktemp -d "$POE_SCRATCH/dynamic-hbm.XXXXXXXX") || exit 1
tar --exclude='./q32/results' --exclude='./dist/qwen3-hbm' \
  --exclude='./scratch' --exclude='./cache' --exclude='./private' \
  --exclude='./logs' --exclude='./build' -cf - . | tar -xf - -C "$trial"
cd "$trial" || exit 1
mkdir -p q32/results
source q32/env.sh
: "${POE_MODEL:?set POE_MODEL_CACHE or POE_MODEL_32 before sourcing q32/env.sh}"
: "${POE_GPU:?set POE_GPU to the device assigned to this job}"
python q32/scripts/model_image.py private/q32/weights.bin q32/results/model.json
python q32/scripts/provision.py private/q32/corpus.bin q32/results/issuer.json --gib 32
```

With those inputs available, use a fresh name for each run. Never replace a measured trace. The receipt law is one random arrival per second on average. Three fixed startup requests exercise the recipes in the development recording. Timing analysis separates them.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES="$POE_GPU"
name=repeat_extended
python q32/scripts/serve.py record "$name" --workload extended --seed 8350 --reps 32 \
  --batch 16 --tokens 128 --context 8192 --blocks 7968 --eager --prefix \
  --window 128 --pad 48 --weights --random
python q32/scripts/serve.py replay "$name"
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/coverage_report.py "$name" --seconds 1800
python q32/scripts/age.py "$name"
python q32/scripts/outputs.py "$name"
```

`coverage_report.py` validates the private transition log, row ownership, directories, original issuer bytes and terminal evidence. `age.py` rechecks the integral by timing lifetimes. `outputs.py` ignores KV placements and counts only histories between first and last accepted outputs. These reference calculations are private diagnostics. Durations use the monotonic clock of the separate local witness.

## Compare serving costs

On clean result paths the large mixed runs used `--workload compact --seed 8123 --reps 72`. The higher-pressure comparison uses the following parameters. The reverse-order comparison substitutes the other board identifier and `--order base`. The name suffix identifies the physical GPU. Each pair resets prefix state and rejects a difference in any generated token.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES="$POE_GPU"
python q32/scripts/pairs.py repeat_long_0 --workload extended --seed 8350 --reps 32 \
  --order online --pairs 1 --window 128 --pad 48 --blocks 7968 --eager --bare --prefix
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/coverage_report.py repeat_long_0/0 --seconds 1800
python q32/scripts/age.py repeat_long_0/0
python q32/scripts/outputs.py repeat_long_0/0
```

## Controlled placement

The scripts operate only on allocations created by the experiment. The surrounding vLLM adapter is specific to this build. The additional controlled buffer is initialized before measurement and receives no credit as prescribed inference data. A second board is needed only for a peer placement, not for the host comparison.

For a fresh campaign use a clean copy of the experiment with the primary run named `extended`. Freeze the calibration with `python q32/scripts/transfer.py --extended` before collecting the placement run. The saved calibration here is pinned below. Its digest should change on a new campaign. All downstream reports refer to the specific run names and calibration hashes from this study.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES="$POE_GPU"
calibration=a38f776f99ac9bfd28737c24e9c56116b6098a08190748d0c1cf321230cd1c64
python q32/scripts/serve_kv.py --calibration "$calibration"
shot=$(python -c 'from pathlib import Path; from hbm32.selection import first_boundary; print(first_boundary(Path("q32/results/kv_service/witness.jsonl")))')
python q32/scripts/serve.py replay kv_service --snapshot "$shot"
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/coverage_report.py kv_service --seconds 1800
python q32/scripts/age.py kv_service
python q32/scripts/outputs.py kv_service
python q32/scripts/analyze_kv.py --sha "$calibration"
```

The private snapshot adds about 33.4 GB of disk. The recorded directory, original nonce and digest, authorized model, and every row hash must agree before the comparison. The following commands target a fresh output directory with no existing `scope.jsonl`.

```bash
export CUDA_VISIBLE_DEVICES="$POE_GPU"
receipt=$(python -c 'import json; print(json.load(open("q32/results/kv_service/record.json"))["evidence"]["receipt"])')
python q32/scripts/scope.py --receipt "$receipt"
python q32/scripts/measure_footprint.py
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/analyze_scope.py
python q32/scripts/analyze_footprint.py
```

The earlier [92 GiB timing campaign](docs/timing.md) used `scripts/displace.py` with `--layout rates`, `--layout tail` and `--layout dispersed`. The [short Qwen snapshot](docs/real-timing.md) used `scripts/real_displace.py` with `--target host` and `--target peer`. Those programs and their settings are pinned by the trial logs. The serving calibration, isolated calibration and low-demand snapshots answer different questions.

## Randomly choosing a scope during service

The [live comparison](docs/live-scope.md) uses the same witness law with one additional choice encoded by the nonce. Reference and placement must both run on the same board. The independent replays may use another unloaded NVL. Use new result paths on a fresh copy. The calibration file is created once.

The [calibration used here](results/routed_limits.json) has SHA-256 `120d99497aa306857786808255750ec79449a7d68d72627c527b0fe198cd6f43`. The [public consistency check](scripts/check_results.py) pins it separately from the whole-image and mixed-workload limits.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES="$POE_GPU"
python q32/scripts/serve_scopes.py reference
python q32/scripts/analyze_live_scope.py
routed_pin=$(sha256sum q32/results/routed_limits.json | cut -d' ' -f1)
python q32/scripts/serve_scopes.py placement --calibration "$routed_pin"
for kind in reference placement
do
  CUDA_VISIBLE_DEVICES="$POE_GPU" python q32/scripts/serve_scopes.py "$kind" --replay
  CUDA_VISIBLE_DEVICES="" python q32/scripts/coverage_report.py "routed_$kind" --seconds 1800
  CUDA_VISIBLE_DEVICES="" python q32/scripts/age.py "routed_$kind"
  CUDA_VISIBLE_DEVICES="" python q32/scripts/outputs.py "routed_$kind"
done
CUDA_VISIBLE_DEVICES="" python q32/scripts/analyze_live_scope.py --sha "$routed_pin"
CUDA_VISIBLE_DEVICES="" python q32/scripts/audit_overlap.py
```

## All five shortfalls in a single serving run

The [supplementary comparison](docs/live-sizes.md) uses the frozen limits from the same two-scope reference on the same board. Run the separate short allocation test first. The commands assume fresh paths for both new recordings. They leave the original calibration in place.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES="$POE_GPU"
python q32/scripts/serve_sizes.py --pilot
python q32/scripts/serve_sizes.py --pilot --replay
CUDA_VISIBLE_DEVICES="" python q32/scripts/coverage_report.py sizes_pilot
CUDA_VISIBLE_DEVICES="" python q32/scripts/analyze_sizes.py --pilot-only
routed_pin=$(sha256sum q32/results/routed_limits.json | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES="$POE_GPU" python q32/scripts/serve_sizes.py --calibration "$routed_pin"
CUDA_VISIBLE_DEVICES="$POE_GPU" python q32/scripts/serve_sizes.py --replay
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/coverage_report.py sizes --seconds 1800
python q32/scripts/age.py sizes
python q32/scripts/outputs.py sizes
python q32/scripts/analyze_sizes.py --sha "$routed_pin"
```

For concurrent validation, start the replay command with `--follow` on a separate available board after the recording has begun producing steps. The reader waits for complete events, rechecks both final file hashes and runs the ordinary sealed-transcript checks before accepting any result. Only the original recording supplies clocks.

## Pauses during the real forward and history retention

The [four-layer trial](docs/layer-pause.md) uses the identical 512-request workload and native KV layout. It needs the portable C sources from BLAKE3 1.8.7. The project environment selects the bundled portable C sources under `q32/standalone/vendor/blake3`. Run on a fresh output path. The bare leg starts after the primary recording closes. A separate GPU can start replay after `record.json` exists. The CPU retention experiment reads the private plan, corpus and journals locally.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES="$POE_GPU"
python -m pytest q32/tests/test_layers.py -q --basetemp="$POE_DIR/scratch/q32/test-layers"
python q32/scripts/serve_layers.py --pilot
python q32/scripts/serve_layers.py --pilot --replay
CUDA_VISIBLE_DEVICES="" python q32/scripts/analyze_layers.py --pilot
CUDA_VISIBLE_DEVICES="$POE_GPU" python q32/scripts/serve_layers.py
CUDA_VISIBLE_DEVICES="$POE_GPU" python -m pytest q32/tests/test_layer_hits.py -q --basetemp="$POE_DIR/scratch/q32/test-device"
CUDA_VISIBLE_DEVICES="$POE_GPU" python q32/scripts/serve_layers.py --pilot --replay --reach --window-start 384
CUDA_VISIBLE_DEVICES="$POE_GPU" python q32/scripts/serve_layers.py --replay --reach --window-start 4096
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/analyze_layers.py
python q32/scripts/analyze_layer_hits.py --pilot
python q32/scripts/analyze_layer_hits.py
python q32/scripts/rolling.py extended
python q32/scripts/rolling.py layers_pilot
python q32/scripts/rolling.py layers
```

The `--reach` option only runs in a private replay. It uses alternate copies of four pages for the fixed 16 KiB test. The pilot repeats the replay and requires the original row checks to match before saving the new measurements. The per-reply layer counts in the diagnostic files are synthetic workload measurements. The witness receives neither these counts nor any raw KV bytes.

The optional `--window-start` captures the private opening for the next 128 forwards. In a separate witness process, use `python q32/scripts/interval.py --pilot --start 384 --receipt "$RECEIPT"` and retain the resulting packet hash. In the private CPU environment use `CUDA_VISIBLE_DEVICES="" MKL_NUM_THREADS=20 OMP_NUM_THREADS=20 python q32/scripts/interval.py --pilot --start 384 --pin "$PIN"`. Omit `--pilot` for the main trace and select a complete interval with replies. Choose the interval and retain its pin independently before running the CPU check. The [method and costs](docs/layer-window.md) distinguish the raw openings from the much smaller bookkeeping state.

## Rebuild summaries from existing recordings

Use these commands only on a separate working copy with the corresponding inputs. Some of them write summaries. For read-only validation of the shipped results run `python q32/scripts/check_results.py --serving` as shown above.

```bash
source q32/env.sh
export CUDA_VISIBLE_DEVICES=""
python q32/scripts/analyze_map.py
python q32/scripts/analyze_timing.py rates tail dispersed real_host real_peer
python q32/scripts/analyze_service.py
python q32/scripts/idle.py
python q32/scripts/thresholds.py
python q32/scripts/transfer.py --sha cfa7f8460746e1cae1dd78b500e2638ee6d0d790bb605beaf6ad4b492b575c46
python q32/scripts/budget.py
python q32/scripts/budget.py --extended
python q32/scripts/analyze_long.py --sha a38f776f99ac9bfd28737c24e9c56116b6098a08190748d0c1cf321230cd1c64 long_0 long_2
python q32/scripts/analyze_kv.py --sha a38f776f99ac9bfd28737c24e9c56116b6098a08190748d0c1cf321230cd1c64
python q32/scripts/analyze_scope.py
python q32/scripts/analyze_footprint.py
python q32/scripts/score_windows.py
python q32/scripts/audit_clocks.py
python q32/scripts/analyze_live_scope.py --sha 120d99497aa306857786808255750ec79449a7d68d72627c527b0fe198cd6f43
python q32/scripts/audit_overlap.py
python q32/scripts/analyze_sizes.py --sha 120d99497aa306857786808255750ec79449a7d68d72627c527b0fe198cd6f43
python q32/scripts/render.py
python q32/scripts/check_results.py --serving
```

The three live placement analyses need the private journals to recompute active membership within the moved pages. The public consistency check independently reconstructs treatment schedules, response clocks, paired uncertainty and timing outcomes from saved records. It cannot reconstruct private model state.
