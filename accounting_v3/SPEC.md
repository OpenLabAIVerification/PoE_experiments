# Serving Accounting Protocol: Specification (v3)

**Status:** Frozen v3 Normative Specification (2026-12-21).
**Design principle:** Separate **online memory binding** from **offline verification**, keeping every offline proof **history-free** (anchored directly to witness-logged roots with zero ledger transition proofs) so plaintext re-execution today and zero-knowledge proofs in future work (M5) share one exact witness contract.

---

## 1. Objectives, Scope, and V4 Deferrals

A **prover** serves one model replica on **one GPU** (the accounting unit). An online, verifier-owned **witness** timestamps and seals compact prover commitments and sends unpredictable, timed memory challenges. An offline **verifier** checks that virtually all GPU HBM holds committed model weights, KV cache from declared verifiable inference, or incompressible deterministic filler — with **zero tolerance for any failed verification check**.

### Core Requirements
- **R1 (Complete memory accounting):** Every byte of the GPU belongs to one of three challenged regions (`w`, `kv`, `pad`) or the account-checked remainder.
- **R2 (No prover selection):** The prover cannot choose challenge times, nonces, read addresses, or offline audit samples.
- **R3 (History-free offline verification):** Check 1 (memory binding) and Check 2 (inference/output provenance) anchor directly to witness-logged roots with **no step-to-step ledger transition proofs** ($\Lambda_0 \to \dots \to \Lambda_T$).
- **R4 (Low online overhead & zero online checkpoint retention):** Minimal serving overhead; temporary challenge checkpoints `ck` are discarded/reused immediately after answering (no host checkpoint ring, no HBM snapshots).
- **R5 (Single round-trip timed path & stateless witness):** The timed exchange is strictly one `nonce` followed by one `reply`; the witness checks framing/lengths only and never inspects tensor contents.

### Explicit V3 Scope Boundaries & V4 Deferrals
- **In V3:** Single GPU per accounting unit; compatible prefill→decode handoffs sharing the authenticated model commitment `W` and canonical KV encoding; `aligned` (`lane128_v3`) as the sole V3 reference challenge; relaxed privacy model (§2); plaintext re-execution stand-in for Check 1 & Check 2 over ZKP-ready witness boundaries.
- **Deferred to V4:** Per-token additive watermarks; finalized `sparse` (16×128 B) variant and mixed-variant witness selection; general cross-worker interoperability across differing weight/KV encodings; multi-GPU / NVLink-domain accounting; slot-keyed incompressible KV masking against cross-slot deduplication; external third-party workload attestation; crash recovery / terminal abort.
- **Deferred implementation milestone (M5):** Replacing plaintext Check 1 / Check 2 stand-ins with real STARK circuits.
- **Profile parameters left free:** Challenge rate, deadline bands (`D₁ < D₂`), hard close `H`, late-reply count caps, checkpoint stride `C`, and offline sample counts/fractions.

---

## 2. Parties, Privacy Model (Relaxed A6), Memory Classes, and Layout

### Parties
- **Prover:** Serves inference on one GPU, maintains KV ledger root $\Lambda_t$, pauses execution at local fine-grained GPU gates to answer timed challenges, and retains ordinary private inference inputs/metadata for offline selected-image replay through audit closure.
- **Witness (online, verifier-owned):** Monotonic clock + fresh randomness; logs every message with arrival timestamp, issues unpredictable nonces, and seals the log with a trusted closing `receipt`.
- **Verifier (offline):** Authenticates each session log against its witness receipt, runs public checks in the clear, draws offline audit samples after sealing, and verifies Check 1 and Check 2.

### Privacy Model (Relaxed A6)
- **Private:** Model parameters (weights), input/output token IDs, KV cache bytes, hidden/activation tensors, secret prover keys (`K_w`, `K_rec`, `K_resp`), blinding values, challenge lane states (`ck`), and derived challenge read addresses.
- **Permitted public / inferable metadata:** Model architecture, overall memory layout, worker GPU allocation, software/execution profile, `filler_seed` and public filler root `F`, per-step local forward token count `n_t`, prefill/decode role provenance (including authenticated cross-unit handoff references between compatible workers), witness logs, commitments, nonces, replies, and timestamps. The protocol does not require the prover to publish an explicit full-session placement map.

### Memory Classes (3 Challenged + 1 Remainder)

| Class | Region | Challenged? | Rule |
|---|---|---|---|
| **Weights** | `w` | Yes | Static; bound under weights root $W$ at setup. |
| **KV pool** | `kv` | Yes | Dynamic; $N_{\text{slots}}$ slots bound under per-step Merkle root $\Lambda_t$. Leaf `0^32` = filler; non-zero leaf = typed KV record `rec`. |
| **Pad** | `pad` | Yes | Static incompressible `bf512` filler exhausting free VRAM down to the profile margin. |
| **Remainder** | none | No | CUDA/driver reserve, CUDA graph pool, PyTorch allocator reserve, activation workspace (declared in the clear from `n_t`, without double counting), KV ledger buffer `led`, temporary checkpoint buffer `ck`, weight tails outside whole pages. Bounded by the setup account check (§7). |

Direct challenges to activation workspaces (`act`/`stair`), ledger buffers (`led`), and hidden-row buffers (`hid`) are retired.

### Layout
- Challenged space is an ordered list of regions `[w | kv | pad]` in whole 2-MiB pages (`npages = w_pages + kv_pages + pad_pages`, divisible by slice count $G$, default $G = 16$).
- The KV pool is layer-major `[L, N_slots, slot_bytes]` with `slot_bytes % 1024 == 0` and `L * N_slots * slot_bytes == kv_pages * 2 MiB`.
- A device-resident page table maps logical page `0 .. npages - 1` to its GPU virtual address. Layout is fixed at setup.

---

## 3. Cryptographic Primitives and Commitments

### 3.1 Single Hash Function and Leaf-Only Hiding (K5)
- **One hash function `H` everywhere:** BLAKE3 (32-byte digests, level-by-level odd-carry Merkle trees over 1-KiB chunks, explicit domain tags, fixed little-endian binary encodings). No SHA-256 JSON and no BLAKE2b.
- **Leaf-only hiding (K5):** All internal Merkle parents use **unkeyed** BLAKE3 (`cv = IV`, `flags = PARENT [| ROOT]`). Secret prover keys `(K_w, K_rec, K_resp)` (committed at setup via unkeyed `K_commit = BLAKE3("PoE/v3/keys\0" || K_w || K_rec || K_resp)`) are applied only to private leaves:
  - Weight 1-KiB chunks: keyed with `K_w` (shared across compatible workers serving the same model commitment `W`).
  - KV record leaves `rec`: keyed with per-unit `K_rec`.
  - Challenge checkpoint `ck` 1-KiB chunks: keyed with per-unit `K_resp`.

### 3.2 Weights Root $W$ and Compatible Worker Key Scope
- $W$ is the `K_w`-leaf-keyed, unkeyed-parent BLAKE3 Merkle root over all challenged weight pages.
- Compatible prefill and decode workers participating in V3 handoffs share the authenticated model commitment `(W, K_w)` and canonical KV encoding (`kv_encoding_tag`). Each unit keeps independent `K_rec` and `K_resp`.

### 3.3 Deterministic Filler (`bf512`) and Public Filler Root $F$
- Witness/authority supplies a fresh, unpredictable, **public** 32-byte `filler_seed` at setup.
- Filler bytes for `pad` and `kv` are defined deterministically by `bf512` (32-KiB blocks aligned to 128-KiB KV slots so individual slots regenerate on GPU without host copies).
- Prover and verifier both compute unkeyed public Merkle roots `F_kv` (over layer-major `kv` filler) and `F_pad` (over linear `pad` filler) outside any proof, combined as `F = parent_unkeyed(F_kv, F_pad, root=True)`.

### 3.4 Typed KV Records and Ledger Root $\Lambda_t$
Each slot $s \in [0, N_{\text{slots}})$ has a 32-byte ledger entry `led[s]`:
- `0^32`: slot holds deterministic KV filler (`F_kv` at slot $s$).
- Non-zero: **typed 104-byte (2-compression) keyed KV record** `rec = chunk_cv(kv_dig || aux_dig || hdr, counter=0, key=K_rec, root=True)`:
  - `kv_dig` (32 B): **canonical unkeyed** BLAKE3 Merkle root over slot $s$'s `[L, slot_bytes]` KV bytes (1-KiB chunks, counter = `layer * cpl + sub`, unkeyed internal parents). Because `kv_dig` never appears publicly (only keyed `rec` enters $\Lambda_t$), canonical unkeyed `kv_dig` gives exact equality `producer_kv_dig == consumer_kv_dig` across compatible units without sharing `K_rec` or re-hashing.
  - `aux_dig` (32 B), typed by `hdr.origin_kind`:
    - `0` (`LOCAL_FWD`): **`hid_dig`** — 32-byte unkeyed BLAKE3 digest of the pre-`lm_head` hidden row at this forward write (computed on the fly, no challenged `hid` buffer).
    - `1` (`IMPORT`): **`prod_rec_ref`** — 32-byte binding to the source record on producer `P`:
      ```
      prod_rec_ref = BLAKE3("PoE/v3/import\0" || producer_session_id(32B)
                            || le32(producer_step) || le32(producer_slot)
                            || W(32B) || prefix_ref(32B) || le32(pos) || le32(kv_encoding_tag))
      ```
  - `hdr` (40 B LE fixed struct): `(origin_kind: u32, write_step: u32, slot: u32, batch_row_ord: u32, req_id: u64, pos: u32, tok: u32, batch_tag: u64)`.
- **Ledger root:** $\Lambda_t = \text{MerkleRoot}_{\text{unkeyed}}(\text{led}[0 \dots N_{\text{slots}}-1])$.

### 3.5 Selectively Openable Completion Commitment `M_t` and Running Chain `R_t`
- **`M_t` (32 B, private, selectively openable):**
  `M_t = BLAKE3("PoE/v3/step_meta\0" || hdr_digest || rows_root || imps_root || outs_root)` binding:
  1. `hdr_digest`: session ID, step `t`, execution profile hash, plan `S_t`, `batch_tag`, separated counts `(n_reset, n_import, n_write, n_outputs)`.
  2. `rows_root`: Merkle root over `n_write` local forward rows (`ord`, `req_id`, `pos`, `tok`, incremental `prefix_ref` & `prefix_len`, `slot`, optional generated-token feedback `(prev_gen_session_id, prev_gen_step, prev_gen_out_ord)`, `rec`).
  3. `imps_root`: Merkle root over `n_import` import rows (`import_ord`, `slot`, `req_id`, `prod_rec_ref`, `rec`).
  4. `outs_root`: Merkle root over `n_outputs` emitted tokens (`out_ord`, `producing_row_ord`, `req_id`, `pred_pos`, `emitted_tok`, `gen_settings_tag`, `is_final`, `hid_dig`), capturing final tokens even when a request stops.
- **`R_t` (32 B):** `R_0 = BLAKE3("PoE/v3/chain0\0" || setup_hash || Λ_0)`; `R_t = BLAKE3("PoE/v3/chain\0" || R_{t-1} || le32(t) || le32(n_t) || Λ_t || M_t || S_t)` (`S_t = 0^32` if unannounced).

---

## 4. Setup and Online Protocol

### 4.1 Setup
Allocate all fixed buffers (weights, KV pool, `led`, temporary `ck`, CUDA graphs, warmup) before sizing `pad`. Fill `kv` and `pad` with `bf512` from witness-supplied `filler_seed`, compute `W`, `F_kv`, `F_pad`, `F`, and empty $\Lambda_0$, form `setup_record` (session ID, role, profile hash, layout geometry, GPU total bytes, profile expected remainder & tolerance, aligned challenge parameters `(nlanes, S, C)`, `K_commit`, `filler_seed`, `W`, `F_kv`, `F_pad`, `kv_encoding_tag`), and send `genesis(Λ_0, H(setup_record))`.

### 4.2 Online Step Loop (One Ordered Channel, No Acknowledgements)
For each step $t = 1, 2, \dots$:
1. **Local post-release KV resets (engine policy):** Active KV never expires by age (no `MAX_AGE_STEPS` cap). The prover may reset released/inactive slots back to `bf512` filler and zero `led[s]` on its local engine schedule (e.g., deterministic `r + kv_age + 1` after release at `r`). No `E_t`, `AgePolicy`, or `restores` appear on the wire.
2. **Pre-step announcement (interruptible steps):** Before mutating any challenged KV bytes, send `announce(t, S_t)` where
   `S_t = BLAKE3("PoE/v3/announce\0" || le32(n_reset) || reset_slots || le32(n_import) || incoming_slots || le32(n_write) || written_slots)`.
3. **Step commit:** After forward completion, update `led`, compute $\Lambda_t$, `M_t`, and `R_t`, and send `commit(t, Λ_t, n_t, M_t, R_t)` with `n_t = n_write` (local forward rows only).
4. **Reply-time ordering & strict successor closure:** Replies resolve against commits/announcements logged by reply arrival time (ordinary in-flight crossings permitted). Every mid-step reply referencing pending step `T+1` **requires** `commit(T+1)` in the sealed log before audit closure; a missing successor fails independently of lateness.

### 4.3 Wire Messages (Excluding Framing)

| Direction | Message | Payload | Size | Timed |
|---|---|---|---|---|
| prover → witness | `genesis` | `Λ_0`, `setup_hash` | 64 B | no |
| prover → witness | `announce` | `t`, `S_t` *(interruptible steps)* | 36 B | no |
| prover → witness | `commit` | `t`, `Λ_t`, `n_t`, `M_t`, `R_t` | 104 B | no |
| witness → prover | **`nonce`** | `cid`, `nonce` | 36 B | **start clock** |
| prover → witness | **`reply`** | `cid`, `T`, `l`, `r_done`, `i_done`, `response_root` | 56 B | **stop clock** |

---

## 5. Challenge and Pausing Semantics (`aligned` / `lane128_v3`)

### 5.1 Witness Behavior
Stateless, independent of prover traffic; at most one challenge open at a time; fresh unpredictable 32-byte `nonce`; monotonic clock; sealed append-only log ending in closing `receipt`. Timing bands, issued count, replied count, late counts, and missing/invalid responses are tracked strictly separately.

### 5.2 Local Pause Gates vs. Protocol Progress State
Fine-grained GPU pause gates (resets, imports, QKV, attention groups, O-proj, MLP, vocab, commit) remain strictly local. The reply reports only challenged-memory mutation progress:
- **Idle:** `T` = latest commit logged by reply time; **`l = -1`, `r_done = 0`, `i_done = 0`**.
- **Mid-step (pending step `T+1` announced by reply time):** `r_done ∈ [0..n_reset]`, `i_done ∈ [0..n_import]`, `l ∈ [0..L]` (completed layers across **all** `written_slots`), satisfying the execution profile's reachable phase order (for sequential reset → import → forward engines: `i_done > 0 ⇒ r_done == n_reset` and `l > 0 ⇒ (r_done, i_done) == (n_reset, n_import)`).
- **Effective nonce (fixed aligned tag `0`):**
  `eff_nonce = BLAKE3("PoE/v3/eff_nonce\0" || nonce(32B) || le32(0) || le64(T) || le32(l) || le32(r_done) || le32(i_done))`.

### 5.3 Reference Challenge (`lane128_v3`, Aligned 8 × 1-KiB)
- **Geometry:** `npages` 2-MiB pages partitioned into `G` equal contiguous slices (default `G = 16`, `nchunks_slice = (npages / G) * 2048`), `nlanes` lanes (default `4,224`), `S` sequential rounds (default `150`), `B = 8` full 1-KiB Merkle chunks per round (`5.190 GB` read), checkpoint stride `C` dividing `S` fixed at setup (`C = 1` → 10.14 MB temp `ck`; `C = S` → 67.6 KB temp `ck`).
- **Setup from `eff_nonce`:**
  - Fold keys `K[0..2175]` in `[0, 2^30)`: `raw = BLAKE3_keyed(eff_nonce, "PoE/v3/fold_keys\0").digest(8704)`; `K[i] = le32(raw[4i:4i+4]) & 0x3FFFFFFF`.
  - Initial 128-bit state: `(x0, x1) = le64x2(BLAKE3_keyed(eff_nonce, "PoE/v3/lane_x0\0\0" || le32(lane)).digest(16))`.
- **Round `r` from `(x0, x1)` (lane in slice `g = lane mod G`):**
  1. **Addresses (`b = 0..7`):** `m_b = mix64(x0 + (b+1)*GOLD) ^ mix64(x1 + (b+1)*GOLD2)`, `idx_b = (m_b * nchunks_slice) >> 64`, `page_b = (idx_b >> 11) + g*(npages/G)`, `chunk_b = idx_b & 2047`.
  2. **Toeplitz Native Goldilocks fold ($p = 2^{64} - 2^{32} + 1$):** View the 8 chunks as `2,048` unsigned LE `u32` words `w[0..2047]`:
     `h0 = (sum w[i] * K[i]) mod p`, `h1 = (sum w[i] * K[i + 128]) mod p` (exact $\le 2^{-60}$ per-round universal-hash collision bound).
  3. **128-bit PHT + parallel Davies-Meyer `mix64` update:**
     `u0 = x0 ^ h0; u1r = rotl32(x1 ^ h1); a = u0 + u1r; b = a + u1r; t0 = mix64(a) ^ h0; t1 = mix64(b) ^ h1; x0_out = t0 + t1; x1_out = x0_out + t1` (adds mod $2^{64}$).
- **Response root:** Store `(x0, x1)` after rounds `C-1, 2C-1, ..., S-1` in lane-major array `ck` (`nlanes * (S/C) * 16` B); compute `response_root = MerkleRoot(ck, leaf_key=K_resp, unkeyed_parents)`, then immediately release/reuse `ck` after replying.

---

## 6. Offline Verification

### 6.1 Public Log Checks (In the Clear)
For each session log in the audit domain:
1. Verify log seal against trusted witness `receipt`, monotonic timestamps, `genesis` (`setup_hash`, empty $\Lambda_0$), setup account check (§7), and verifier-recomputed public filler root `F`.
2. Verify strict commit ordering `t = 1, 2, ...` and running chain `R_t`.
3. Verify at most one open challenge at a time; every issued nonce has a valid reply (unanswered or malformed replies fail independently of lateness).
4. Verify reply-time ordering (`T == latest_commit_by_reply`; mid-step replies have `announce(T+1)` logged by reply time), idle sentinel `(-1, 0, 0)`, progress monotonicity `(r_done, i_done, l)` across **all** replies for each pending step in sealed witness order, and **strict successor closure** (`commit(T+1)` present before audit closure).
5. Evaluate latency against predeclared deadline band(s) (`D₁` or `D₁ < D₂`, hard close `H`), count caps, and continuous coverage span `B_k = max_{0 <= i <= n-k}(r_{i+k+1} - s_i)` over independent period boundaries `[start, end]`.

### 6.2 Shared Paused-Image Contract & `S_{T+1}` Validation
Both Check 1 and Check 2 resolve any KV coordinate `(slot s, layer h)` at `(T, l, r_done, i_done)` with the exact same rule:
- Idle (`l = -1`) → `Λ_T` (`0^32` → `F_kv`).
- Mid-step (`l >= 0`, validated `S_{T+1}`, closed `Λ_{T+1}`):
  1. `s` in `reset_slots[0 .. r_done - 1]` → `F_kv`,
  2. else `s` in `incoming_slots[0 .. i_done - 1]` → `Λ_{T+1}` (`IMPORT`, `write_step == T+1`, `batch_row_ord == ord`),
  3. else `s` in `written_slots` **and** `h < l` → `Λ_{T+1}` (`LOCAL_FWD`, `write_step == T+1`, `batch_row_ord == ord`),
  4. else → `Λ_T` (`0^32` → `F_kv`).

Once per distinct audited paused step `T+1`, validate `S_{T+1}`: exact commitment match, all slots in `[0, N_slots)`, globally unique and pairwise disjoint across the three lists, `n_write == n_{T+1}`, bijection to lookup maps, and every logged reply for step `T+1` satisfies the engine profile's reachable phase order.

### 6.3 Offline Sampling After Sealing
1. **Check 1 selection:** Over all `N` issued challenges in the window (including late replies), sample `m` distinct replies uniformly without replacement (fixed count `min(m₀, N)` or guaranteed fraction `ceil(f N)`). Within each selected reply, sample `1 <= s <= M = nlanes * (S/C)` distinct `(lane, ck_idx)` intervals (uniform or balanced `s/G` per slice; `s = M` for full check).
2. **Check 2 — Three distinct sources:**
   - **Coupled read positions:** From the `R` read occurrences inside selected Check 1 work, sample `D` distinct read positions `(obs_id, lane, ck_idx, r_off, pick_ord)` uniformly without replacement **before learning their type** (no redraws; repeats count separately; optional declared scope excluding publicly `kv`-disjoint slices). Each draw authenticates its branch: `NON_KV_OR_FILLER` completes at Check 1; `LOCAL_FWD` requires matching local Check 2 inference; `IMPORT` requires transfer verification plus producer `LOCAL_FWD` inference closure.
   - **Independent byte-weighted KV residency draws:** Uniform physical `(slot, layer)` draws from the same paused image (filler counts in denominator with zero inference obligation).
   - **Separate output draws:** Sample emitted outputs from `M_u` (including final tokens of stopped requests) independently of residency.

### 6.4 Check 1 — Memory-Binding Statement
Public inputs: `W`, `F_kv`, `F_pad`, `F`, `K_commit`, layout/challenge geometry, `nonce`, `eff_nonce`, `T`, `l`, `r_done`, `i_done`, `Λ_T`, (if mid-step: `Λ_{T+1}`, `S_{T+1}`, `n_{T+1}`), `response_root`, `(lane, ck_idx)`, and designated coupled read positions.
Verifies: `eff_nonce` derivation, `K_commit` match, input checkpoint (`lane_x0` if `ck_idx == 0`, else opened `(lane, ck_idx-1)`), `C` sequential rounds of address derivation + 1-KiB chunk openings (`w`→`W`, `pad`→`F_pad`, `kv`→paused-image resolver over `F_kv`/`Λ_T`/`Λ_{T+1}` with typed `rec`, canonical `kv_dig`, `hdr.slot == s`, and exact pending phase/ordinal linkage), fold & state update matching opened `(lane, ck_idx)` under `response_root`, and authenticated branch/coupling output for every designated read position.

### 6.5 Check 2 — Standalone Inference & Output Statements
- **`LOCAL_FWD`:** Open `M_u` (`u = hdr.write_step`) at `batch_row_ord`, verify `(req_id, pos, tok, slot, batch_tag, rec)`, declared `prefix_ref`/`prefix_len`, and generated-token feedback (against the emitting session's authenticated `M_{prev_step}` when applicable); verify model `W` forward pass produces `(kv_dig, hid_dig == aux_dig)`.
- **`IMPORT`:** Open consumer `M_u` at `import_ord`, verify `aux_dig == prod_rec_ref`, open producer `P`'s witness-logged `Λ_{producer_step}` at `producer_slot` under the same model `W` and encoding with `producer_kv_dig == kv_dig` and matching `(pos, tok)`. Remains **Pending** until producer `P`'s `LOCAL_FWD` claim for that source record is accepted.
- **Output / final-token draw:** Open sampled `out_ord` in `M_u`, link to producing `LOCAL_FWD` row in `M_u` and `Λ_u` (`hid_dig == aux_dig`), reconstruct/verify the pre-`lm_head` hidden row matching `hid_dig`, and verify `emitted_tok` under `W` and `gen_settings_tag`.

### 6.6 Offline Reconstruction & Audit Closure
Offline, reconstruct each selected paused image from retained ordinary inference inputs (V2 §8.2 style selective replay), rerun `lane128_v3` to rebuild temporary `ck` and openings, and run Check 1 & Check 2.
- **Reject** on any failed public check, exceeded latency cap, failed Check 1/2 check (zero tolerance), or missing evidence/producer proof at closure.
- **Pending** while required delegated producer checks remain outstanding prior to closure.
- **Insufficient evidence** if all executed checks pass but the window has zero challenges or misses its declared statistical assurance target.
- **Accept** only when every selected obligation is discharged and all policy requirements are met.

---

## 7. Account Check and Coverage Accounting

Setup account check (public):
```
GPU_total_bytes - challenged_bytes <= profile_expected_remainder + remainder_tolerance
```
Coverage reports non-weight VRAM share as: committed KV (audited via Check 1 + Check 2), declared activations (from `n_t` and public architecture, excluded from unchallenged remainder to avoid double counting), filler (`pad` + `kv` filler), and unchallenged remainder.

---

## 8. Versioned Profiles and Informative References

Concrete hardware/engine profiles (FP8 Qwen3-32B prefill/decode remainder budgets, reachable phase rules, deadline thresholds) live in versioned profile files outside normative SPEC text. Statistical bounds (hypergeometric inner/outer miss risk `choose(R-F, D)/choose(R, D)`, Maclaurin sealed-log bound `(1 - mean(d_i))^m`, and adaptive `B(g, k, f)` / `B_k` temporal bounds) are informative verifier-policy interpretations over fixed sealed logs and predeclared parameters.
