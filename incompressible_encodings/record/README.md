# The 7 Dec record: the first round of incompressible-encoding designs (7 Dec 2026)

The first round of this study, from 7 Dec 2026. It holds the design rounds for weights and KV, with their cost
models and refutations, and the phase-2 measurements on one H100 SXM 80 GB.

- **Use.** The rest of the study cites these files for:
  - the designs it re-judged (`../kv2/`);
  - the wide Sloth and TBK-64 figures in the cost model (`../synthesis/`).
- **Not rerun.** The SXM figures here were measured on 7 Dec and were not rerun for this study. The code these notes
  describe is not part of this folder, except the workflow script `kv1_workflow_7dec.js`.
- **Versions.** Each Markdown file's first line gives the time of the version kept. For the phase-2 notes, later edits
  are not included.
- **Names.** File names inside the texts are the original ones, for example `PHASE1_BRIEF.md` for
  `PHASE1_BRIEF_7dec.md`. Paths in the original repository are written `<private-repo>`.

| File | What |
|---|---|
| `PHASE1_BRIEF_7dec.md` | Weights, phase 1 (theory): the task, threat model, measured H100 constants, prior designs and rules |
| `PHASE1B_BRIEF_7dec.md` | Phase 1b: per-activation encodings with an additive sparse mask (CPU numerics and theory) |
| `weights_phase1_journal.json` | Phase 1's design cards from four angles, the refutation of each angle's cards, and the ranking |
| `phase1b_journal.json` | Phase 1b's cards (with CPU numerics on Qwen3-8B MLP weights) and their refutation |
| `weights_phase1_synthesis.md` | Phase 1's ranking: the wide Sloth layer (WS-1L) first, TBK-64 (SASH-type butterfly keystream) cheapest, C' demoted |
| `PHASE2_CONTRACT_7dec.md` | Phase 2 (GPU): the microbenchmarks and smoke tests to run, with pass criteria |
| `weights_phase2_notes/enc_pipe_notes.md` | Phase 2, step 0: integer pipe rates, energy per operation, clock and read rate under integer load (SXM) |
| `weights_phase2_notes/enc_check_pipe.md` | An independent check of `enc_pipe_notes.md` |
| `weights_phase2_notes/enc_chain_notes.md` | Phase 2, step 0: a lane chain over any bytes, and a harness for cheater slack (SXM) |
| `weights_phase2_notes/enc_check_chain.md` | An independent check of `enc_chain_notes.md` |
| `weights_phase2_notes/enc_tbk64_notes.md` | Phase 2, step 1: the TBK-64 butterfly keystream (SXM) |
| `weights_phase2_notes/enc_ws_notes.md` | Phase 2, step 2: one wide Sloth layer per 128-byte row, n = 256 and 512: decode, encode, hint rebuild, GEMV (SXM) |
| `KV1_BRIEF_7dec_original.md` | KV round 1 (theory): the task |
| `kv1_workflow_7dec.js` | KV round 1: the script that ran the round (idea cards from four angles, one referee per angle, a synthesis) |
| `kv_round1_journal.json` | KV round 1's cards from four angles and their refutation; the designs `../kv2/` re-judges come from here |
