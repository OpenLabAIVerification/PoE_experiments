# The second source: `dynamic_hbm/` of branch `codex/dynamic-hbm-qwen3-32b` (archived)

`dynamic_hbm/` here is the folder of that name on branch `codex/dynamic-hbm-qwen3-32b` at commit `ac2b665`
(2026-12-14), copied unchanged, so that this study does not depend on that branch. `SPEC.md` calls it **the second
source**. Nothing in this folder is run by this study's scripts or table scripts, and nothing in it was edited.

**Left out:** the JSONL logs over 1 MB (the witness logs and the per-trial logs), listed in `OMITTED.txt` with their
sizes and git blob hashes. They stay in commit `ac2b665`, which the repository's pull request #5 keeps reachable.
`dynamic_hbm/q32/SHA256SUMS` still lists them, and some report links point to them.

## What this study takes from it
- **Copied and adapted** (SPEC section 2): the per-step scheduler recorder, the slot-state replay and the coverage
  accounting (`../src/vllm_obs/`), the enumeration and layout checks of vLLM's tensors, the memory meter around
  startup, the weight digests in vLLM's fused layout, and the separate witness process and its sealed log.
- **Cited, not rerun here** (a measurement of the second source, on its own challenge and KV hash): the replay of a
  whole recording on a second GPU, every KV write and reply matching bit for bit: section 8 of
  `dynamic_hbm/q32/REPORT.md`, "What the private replay actually established", and the rows
  `dynamic_hbm/q32/results/*/replay.json` (SPEC section 8.4).
- **Not reused, kept with their rows** (measurements of the second source, not rerun here):
  - the placement attack, live KV served from host memory while the GPU used the freed space: section 4 of the
    report, "During inference with 500 MiB displaced";
  - deadlines fitted on one board and used on another: section 6 of the report, "Can one set of time limits be used
    across runs?".
- **Kept for later work:** the hooks into vLLM's forward pass (pause gates between layers, a page table over vLLM's
  live tensors) in `dynamic_hbm/q32/src/hbm32/`.

## Known gaps (from the review of 2026-12-14), stated, not fixed
- Its rows record no job id, script hash or command (rule 2 of `AGENTS.md`).
- Its CUDA kernels have no compute-sanitizer record (rule 4).
- `dynamic_hbm/q32/results/failures.json` records a GPU fault (a cuBLAS execution failure) followed by reruns (rule 4).
- Modules in `dynamic_hbm/src/kvproof/` import a package `poc` that the branch does not ship, so the proof path cannot
  run, and many of those modules are not reachable from `q32/`.
- Its serving runs use vLLM in eager mode with 128 tokens per step, 16 sequences, a closed plan of random token ids
  and no preemption; its coverage, waits and overheads hold for that configuration.
- Its replies come from its own challenge and KV hash, not this study's: the replay shows that vLLM's KV can be
  recomputed bit for bit (eager mode, steps repeated exactly), not that this study's protocol was checked.
- `dynamic_hbm/q32/standalone/vendor/blake3/` is third-party code under its own licences (`../../THIRD_PARTY.md`).
