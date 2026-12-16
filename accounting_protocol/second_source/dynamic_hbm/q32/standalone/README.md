# Qwen3-32B HBM protocol

This research prototype pauses real Qwen3-32B inference on one H100 NVL. An independent local CPU process records commitments and asks for unpredictable memory computations. There are three separate checks. Each answers a different question.

| Command | What it checks | What it needs |
| --- | --- | --- |
| `demo` or `inspect` | Was the visible exchange in order, and does it match the specified witness receipt? | CPU and the public log |
| `replay` | Do another execution's tokens, placements, changed-row hashes, memory replies and final image match? | Private inputs, a GPU and the whole run |
| `window` | Do the committed writes and memory computation agree within 128 forwards, including partial layer updates? | CPU, the pinned interval and private tensor openings |

**No command establishes continuous physical residence or excludes an extra batch element.** A digest can be correct even if some data is served from host memory. The CPU interval check trusts its opening checkpoint and verifies the committed memory transitions. It does not recompute the model's arithmetic. The public log alone cannot prove a private answer correct.

## Start with the short example

On Linux with Python 3.12 or later and a C compiler, run these commands from the extracted directory. The demo works offline. It compiles the bundled portable BLAKE3 implementation if the Python package is absent.

```bash
sha256sum --check --quiet SHA256SUMS
./hbm demo
```

With a prepared environment, set `HBM_PYTHON` to that interpreter. Without a compiler, install the package in `requirements-demo.txt`. The example is a real synthetic pilot with 1,005 forwards, 40 replies and 34 pauses inside a forward. The program parses the log, checks bindings, compares the recorded summaries and prints latency medians. The digest pinned in the example comes in the same archive. In an independent audit, use a receipt obtained directly from the witness. A checksum stored next to a file is only an integrity check.

```bash
./hbm inspect example/witness.jsonl \
  --receipt 013dde8b5e00e290d4c98ec93d38f9776138eb48fd451e85712b366b85375cb5
```

## Run on a GPU

Use a separate Python environment with the measured software in `tested-versions.txt`. The demo environment alone cannot run vLLM. The measured vLLM is a development build. This prototype hooks its eager worker and checks the native KV layout. Compatibility with other builds is untested. The GPU path requires an otherwise idle H100 NVL, the CUDA 12.9 toolchain including `nvcc`, a C/C++17 compiler and the cached Hugging Face model snapshot. The GPU driver used was 595.112.07. No weights or private corpus are distributed. Use an isolated machine or a trusted research account. The witness runs as a separate process under the same account.

Set the variables below to the GPU interpreter, the Hugging Face snapshot directory and the assigned PCI-ordered CUDA index. Each installation keeps one short and one long run. Use a fresh extraction for another independent trial. The local protocol generates a new private key for each recording.

```bash
export HBM_PYTHON=/path/to/gpu/environment/bin/python
export MODEL=/path/to/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137
export GPU=0
./hbm init --model "$MODEL"
./hbm run --gpu "$GPU"
```

Initialization checks 17 symlinked shards in the Hugging Face cache, packs a separate 65.52 GB weight image and generates a 32 GiB random issuer corpus. Reserve 96 GiB of disk in addition to the cached model and build space. Researchers with the original study's prepared files can instead use `./hbm init --model "$MODEL" --reuse /path/to/private/q32` once. This creates read-only-use symlinks to the original `weights.bin` and `corpus.bin`. It expects the exact original issuer manifest. The service validates the corpus and compares the packed weights with every GPU parameter before serving.

The witness digest is the `receipt` printed at the end of a run. Keep a copy directly from the witness. Here the local researcher plays both roles. Synthetic requests are reproducible, so this demonstration cannot establish input secrecy for a real deployment.

```bash
export RECEIPT=...   # 64 hex digits from the witness
./hbm inspect q32/results/layers_pilot/witness.jsonl --receipt "$RECEIPT"
./hbm replay --gpu "$GPU" --receipt "$RECEIPT"
```

Once a short replay resolves an interior pause, `./hbm run --long --gpu "$GPU"` selects 512 long-context requests followed by the same workload without instrumentation. It writes the comparison to `q32/results/layers/comparison.json`. Use the new receipt and add `--long` to `replay`, `export` and `window` for this recording. Use the short example for integration and the long workload for the high-occupancy benchmark.

## Recompute memory responses on a CPU

Choose an interval beginning at a multiple of 128, ending before the final release, with at least one challenge in those 128 steps. The first step checked is one greater than the boundary. The example uses 384. A fresh random recording can place its questions elsewhere. The witness exports the packet and retains its printed SHA-256 separately. The private replay may capture one interval as part of the initial replay or on a later pass.

```bash
./hbm export --start 384 --receipt "$RECEIPT"
export PIN=...   # SHA-256 printed by export
./hbm replay --gpu "$GPU" --receipt "$RECEIPT" --window-start 384
./hbm window --start 384 --pin "$PIN"
```

The last command hides CUDA and uses the Python GPU environment for imports. It needs a C++ compiler with OpenMP. It holds a 98.99 GB logical image in host memory. Allow at least 128 GiB of available host RAM and 38 GiB of additional disk for the private capture. The CPU checks the opening directory against every KV row, hashes updated KV and hidden rows, checks all 128 announcements and state transitions, and reconstructs the paused image at each named layer. An independent integer implementation recomputes the memory replies. Static inputs and the fixed synthetic plan are also needed. Preparing this evidence through replay still reads the original history. Once captured, the CPU checker uses only the chosen interval and fixed inputs.

The interval checker uses 16 CPU threads by default. Change this with `HBM_CPU_THREADS` if needed. The service and full GPU replay use their original thread settings.

## What crosses the witness connection

Before each forward the prover commits to its schedule. After each it sends a step commitment, with a directory commitment every 128 steps. The witness draws exponential delays with a one-second mean. It requests a pause, receives the proposed step and layer, then supplies a fresh nonce and recipe. Gates occur at layer zero and after every four decoder layers. The response is a 32-byte digest plus timing counters. The witness can see timing, step and layer indices. No token IDs, prompts, addresses, weight bytes or KV bytes are sent to it.

Files under `private/` contain secrets or plaintext. Keep them with the prover. The separate processes provide no OS-level isolation or authenticated remote channel. The experiment assumes an honest local recorder and clock. It neither proves zero knowledge nor addresses compression. All requests are synthetic. Do not treat acceptance as authorization of a workload or proof of the time at which physical storage was occupied.

The portable BLAKE3 C code is from version 1.8.7. Its licenses are in `vendor/blake3/`. The rest of the environment and the model must be supplied separately.
