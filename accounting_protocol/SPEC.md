# Serving Accounting Protocol — Specification (v3)

**Goal:** Ensure that nearly all HBM on a serving GPU holds either committed model weights, KV cache produced by declared verifiable inference, or incompressible deterministic filler — with **zero tolerance for any failed verification check**.

**Design principle:** Separate **online memory binding** from **offline verification**, keeping every offline proof **history-free** (anchored directly to witness-logged roots, with no step-to-step ledger transition proofs) so plaintext re-execution today and zero-knowledge proofs later share one witness contract.

Concrete hash encodings, binary wire structs, and challenge arithmetic live in [CRYPTO_AND_WIRE.md](CRYPTO_AND_WIRE.md). Hardware/engine profiles and benchmarks live in [README.md](README.md).

---

## 1. Parties, Scope, and Privacy

- **Prover:** Serves one model replica on one GPU (the accounting unit), pauses execution locally to answer timed memory challenges, and retains ordinary inference inputs/metadata through audit closure.
- **Witness (online, verifier-owned):** Monotonic clock + fresh randomness. Logs every prover message with its arrival timestamp, sends unpredictable timed challenges, checks framing only, and seals the log with a closing receipt.
- **Verifier (offline):** Authenticates the sealed log against the witness receipt, runs public checks in the clear, draws post-seal audit samples, and verifies Check 1 (memory binding) and Check 2 (inference and output provenance).

**Scope boundaries:** Single GPU per accounting unit; compatible prefill→decode handoffs sharing one model commitment and KV encoding; single aligned challenge family; plaintext re-execution as a stand-in for offline ZKPs. Multi-GPU domains, preventing duplicate KV across slots (where an operator who chooses or repeats prompts can fill multiple KV slots with identical prefixes, store one physical copy, and pass every check), third-party workload attestation, sparse challenge variants, and crash recovery are out of scope. A passing audit alone does not establish a numerical memory-residency bound; any residency estimate belongs to a deployment profile specifying the challenge family, data representation/encoding, and assumed adversary resources.

**Privacy boundary:**
- *Private:* Model weights, input/output tokens, KV cache bytes, activations/hidden states, prover secret keys, challenge checkpoints, and derived read addresses.
- *Public / permitted metadata:* Model architecture, memory layout, execution profile, filler seed and filler root `F`, per-step local forward token count `n_t`, cross-unit handoff provenance between compatible workers, witness logs, commitments, nonces, replies, and timestamps.

---

## 2. Memory Model and Account Check

Challenged HBM is an ordered, fixed-at-setup list of whole-page regions `[w | kv | pad]` mapped by a device page table:

| Class | Challenged? | Rule |
|---|---|---|
| **Weights (`w`)** | Yes | Static whole pages of model parameters, bound under weights root `W` at setup. |
| **KV pool (`kv`)** | Yes | Dynamic `N_slots` slots, bound under per-step ledger root `Λ_t`. Zero leaf = deterministic filler; non-zero leaf = typed KV record. |
| **Pad (`pad`)** | Yes | Static deterministic incompressible filler filling remaining free VRAM down to the profile margin. |
| **Remainder** | No | Driver/runtime reserves, CUDA graphs, activation workspace (declared in the clear from `n_t` without double counting), ledger buffer `led`, temporary checkpoint buffer `ck`, and unaligned weight tails outside whole pages. |

Activations, `led`, and hidden rows are not directly challenged. At setup, the public **account check** requires:
```
GPU_total_bytes - challenged_bytes <= profile_expected_remainder + remainder_tolerance
```

---

## 3. Commitments

All commitments use one hash function with **leaf-only hiding**: private leaves are keyed with secret prover keys (`K_w`, `K_rec`, `K_resp`, committed at setup via `K_commit`), while all internal Merkle parents and public roots remain unkeyed. Compatible prefill/decode workers share `(W, K_w)` and KV encoding, but keep strictly independent per-unit `K_rec` and `K_resp`.

- **Weights root (`W`):** Keyed-leaf Merkle root over whole challenged weight pages (sliced in physical storage order; unaligned tails sit in the remainder outside timed `W`).
- **Filler root (`F`):** Public unkeyed Merkle root over deterministic `kv` (`F_kv`) and `pad` (`F_pad`) filler derived from a fresh witness/authority-supplied `filler_seed`. Both prover and verifier compute `F` in the clear.
- **KV ledger root (`Λ_t`):** Unkeyed Merkle root over `led[0 .. N_slots - 1]`. Each occupied slot holds a keyed typed record binding:
  1. `kv_dig`: canonical unkeyed digest of the slot's KV bytes (so `producer_kv_dig == consumer_kv_dig` across compatible workers without sharing `K_rec`).
  2. `aux_dig`: either `hid_dig` (pre-head hidden-row digest on `LOCAL_FWD`) or `prod_rec_ref` (binding to producer session, per-row step and slot, `W`, inclusive token prefix, position, and KV encoding on `IMPORT`).
  3. Header fields: origin type, write step, slot, batch ordinal, secretly allocated private `req_id`, token position, token ID, and batch tag.
- **Completion commitment (`M_t`):** Selectively openable root committing step header & counts (`n_reset`, `n_import`, `n_write`, `n_outputs`), local forward rows (including incremental inclusive prefix commitment and optional generated-token feedback), import rows, and all emitted outputs (including final tokens of stopped requests).
- **Running chain (`R_t`):** Sequential hash chain over `(setup_hash, Λ_0)` and each step's `(t, n_t, Λ_t, M_t, S_t)`.

---

## 4. Online Protocol

1. **Setup & readiness:** Allocate fixed runtime buffers before sizing `pad`. Fill `kv` and `pad` from `filler_seed`, compute `W`, `F`, and empty `Λ_0`, commit `setup_record`, and complete witness readiness (`genesis`) before opening the timed observation window `[start_ns, end_ns]`.
2. **Per-step loop (`t = 1, 2, ...`):**
   - *Local resets:* Active KV never expires by age. The engine may reset released slots back to filler on its own schedule without wire expiry policies.
   - *Announce (interruptible steps):* Before mutating challenged KV bytes, send `announce(t, S_t)` committing disjoint `(reset_slots, incoming_slots, written_slots)`.
   - *Commit:* After forward completion, update `led` and send `commit(t, Λ_t, n_t, M_t, R_t)` where `n_t = n_write`.
3. **Timed challenges (single round trip):** On a skip-while-busy Poisson schedule (at most one open challenge, no backlog queue, non-starvable open deadline), the witness sends `(cid, nonce)` and starts its clock. The prover pauses locally, runs the memory-hard sequential challenge over the challenged regions, discards/reuses temporary checkpoints `ck` immediately, and replies with `(cid, T, l, r_done, i_done, response_root)`:
   - *Idle:* `l = -1, r_done = 0, i_done = 0` against latest logged commit `T`.
   - *Mid-step:* `r_done in [0..n_reset]`, `i_done in [0..n_import]`, `l in [0..L]` against announced step `T+1` in valid engine phase order.
   - *Strict successor closure:* Every mid-step reply referencing `T+1` requires `commit(T+1)` in the sealed log before audit closure.
4. **Close:** At end of serving, drain any in-flight reply, seal `[start_ns, end_ns]`, and emit the witness receipt.

---

## 5. Offline Verification and Audit Closure

### 5.1 Public Log Checks (In the Clear)
Verify the witness receipt, monotonic timestamps, `genesis`, setup account check, recomputed public filler root `F`, strict commit ordering and chain `R_t`, single-open-challenge rule, reply-time ordering, monotonic progress `(r_done, i_done, l)` per pending step, strict successor closure, nonce-crossing reply count (`commit(T)` or `announce(T+1)` logged between `nonce` and `reply`, capped in its own policy band), and latency/coverage bounds (`D_1`, `D_2`, hard close `H`, continuous span `B_k`).

### 5.2 Shared Paused-Image Contract
Both Check 1 and Check 2 resolve KV coordinate `(slot s, layer h)` at `(T, l, r_done, i_done)` identically:
- Idle (`l = -1`) → `Λ_T` (`0` → `F_kv`).
- Mid-step (`l >= 0`, with validated `S_{T+1}` and closed `Λ_{T+1}`):
  1. `s` in `reset_slots[0..r_done-1]` → `F_kv`,
  2. else `s` in `incoming_slots[0..i_done-1]` → `Λ_{T+1}` (`IMPORT`, matching ordinal),
  3. else `s` in `written_slots` and `h < l` → `Λ_{T+1}` (`LOCAL_FWD`, matching ordinal),
  4. else → `Λ_T` (`0` → `F_kv`).

### 5.3 Post-Seal Sampling and Checks
Using fresh post-seal verifier randomness:
- **Check 1 (Memory Binding):** Sample `m` replies and `s` checkpoint intervals `(lane, ck_idx)` per reply (with stride `C` fixed at setup). Re-derive read addresses from the effective nonce, open each read chunk against `W`, `F_pad`, or the paused-image resolver (`F_kv`/`Λ_T`/`Λ_{T+1}`), verify state transitions against `response_root`, and authenticate branch outputs for designated coupled reads.
- **Check 2 (Standalone Inference & Outputs):** Drawn from three sources — (a) coupled read positions inside Check 1 (sampled before learning read type), (b) independent uniform physical `(slot, layer)` residency draws, and (c) separate output draws from authenticated `M_u` (after authenticating every step's header and `S_u` against logged `M_u` and `announce`).
  - `LOCAL_FWD`: Open `M_u`, verify row metadata, inclusive prefix, and any generated-token feedback (including cross-session `W` and KV encoding match), and verify forward execution under `W` produces `(kv_dig, hid_dig)`.
  - `IMPORT`: Open consumer `M_u`, match `prod_rec_ref` and `kv_dig` against producer `Λ_{producer_step}`, and require producer `LOCAL_FWD` closure with matching prefix commitment.
  - *Output draw:* Open `M_u`, link to producing `LOCAL_FWD` row and `hid_dig`, and verify the emitted token under `W` and declared sampling settings.

### 5.4 Audit Verdict
- **Reject** on any failed public check, exceeded latency or nonce-crossing cap, failed Check 1/Check 2 check (zero tolerance), or missing evidence/producer proof at closure.
- **Pending** while delegated producer checks remain outstanding prior to closure.
- **Insufficient evidence** if all checks pass but the window fails its minimum challenge / statistical target.
- **Accept** only when every obligation is discharged and all policy requirements pass.
