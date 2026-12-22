# Accounting Protocol v3 — Cryptographic Instantiation & Wire Format

Normative byte-level instantiation for [SPEC.md](SPEC.md). All multi-byte integers are little-endian (`le32`, `le64`).

---

## 1. Hash Function and Merkle Trees

- **Primitive:** BLAKE3 (32-byte digests) everywhere. No SHA-256 JSON and no BLAKE2b.
- **Tree rule:** Level-by-level binary Merkle tree over 1-KiB data chunks (or 32-byte leaf CVs), odd-node carry-up, unkeyed `PARENT [| ROOT]` chaining (`cv = IV`) on every internal node.
- **Leaf-only hiding:** Secret 32-byte prover keys `(K_w, K_rec, K_resp)` are committed at setup via:
  ```
  K_commit = BLAKE3("PoE/v3/keys\0" || K_w || K_rec || K_resp)
  ```
  - Weight 1-KiB chunks: `KEYED_HASH` with `K_w` (shared across compatible workers serving the same `W`).
  - KV record leaves `rec`: `KEYED_HASH` with per-unit `K_rec`.
  - Challenge checkpoint `ck` 1-KiB chunks: `KEYED_HASH` with per-unit `K_resp`.
  - Compatible producer/consumer units must satisfy `K_rec_P != K_rec_C` and `K_resp_P != K_resp_C`.

---

## 2. Geometry, Weights, and Filler (`bf512`)

- **Pages:** Challenged regions `[w | kv | pad]` consist of whole 2-MiB pages (`npages = w_pages + kv_pages + pad_pages`, divisible by slice count `G`, default `G = 16`).
- **Weights (`W`) and tails:** Each parameter tensor's backing storage is flattened in physical stride-1 storage order (`[0, nbytes)`) and split into whole 2-MiB challenged pages `[0, npages_t * 2 MiB)` (hashed into `W`) and unaligned tail `[npages_t * 2 MiB, nbytes)` (excluded from timed `W`, separately hashed into `weight_tails_digest` for offline consistency).
- **KV pool:** Layer-major `[L, N_slots, slot_bytes]` with `slot_bytes % 1024 == 0` and `L * N_slots * slot_bytes == kv_pages * 2 MiB`.
- **Filler (`bf512`):** Derived deterministically from the public 32-byte `filler_seed` in 32-KiB blocks aligned to KV slots so individual slots regenerate on GPU without host copies. Public roots `F_kv` (layer-major `kv` filler) and `F_pad` (linear `pad` filler) combine as `F = parent_unkeyed(F_kv, F_pad, root=True)`.

---

## 3. Records and Step Commitments

### Typed KV Record `rec` (104-byte keyed leaf)
For slot `s in [0, N_slots)`, `led[s] = 0^32` for filler, else:
```
rec = chunk_cv(kv_dig(32B) || aux_dig(32B) || hdr(40B), counter=0, key=K_rec, root=True)
```
- `kv_dig`: canonical **unkeyed** BLAKE3 Merkle root over slot `s`'s `[L, slot_bytes]` KV bytes (1-KiB chunks, `counter = layer * cpl + sub`).
- `aux_dig`:
  - `origin_kind = 0` (`LOCAL_FWD`): `hid_dig = BLAKE3(hidden_row_bytes)` (unkeyed).
  - `origin_kind = 1` (`IMPORT`):
    ```
    prod_rec_ref = BLAKE3("PoE/v3/import\0" || producer_session_id(32B)
                          || le32(producer_step) || le32(producer_slot)
                          || W(32B) || prefix_ref(32B) || le32(pos) || le32(kv_encoding_tag))
    ```
- `hdr` (40 B LE): `(origin_kind: u32, write_step: u32, slot: u32, batch_row_ord: u32, req_id: u64, pos: u32, tok: u32, batch_tag: u64)`.
- **`req_id`:** Secretly allocated unsigned 64-bit private ID (never dense engine-local indices). Inherited across generated-token handoffs; freshly allocated for prompt continuations.
- **Inclusive `prefix_ref` (`prefix_len = pos + 1`):**
  `prefix_ref_0 = BLAKE3("PoE/v3/prefix\0" || 0^32 || le32(0) || le32(tok_0))`;
  `prefix_ref_p = BLAKE3("PoE/v3/prefix\0" || prefix_ref_{p-1} || le32(p) || le32(tok_p))`.
- **Ledger root:** `Λ_t = MerkleRoot_unkeyed(led[0 .. N_slots - 1])`.

### Step Announcement `S_t`, Completion `M_t`, and Chain `R_t`
- `S_t = BLAKE3("PoE/v3/announce\0" || le32(n_reset) || reset_slots || le32(n_import) || incoming_slots || le32(n_write) || written_slots)`.
- `M_t = BLAKE3("PoE/v3/step_meta\0" || hdr_digest || rows_root || imps_root || outs_root)`:
  - `hdr_digest`: session ID, step `t`, execution profile hash, `S_t`, `batch_tag`, `(n_reset, n_import, n_write, n_outputs)`.
  - `rows_root`: Merkle root over `n_write` local rows (`ord`, `req_id`, `pos`, `tok`, `prefix_ref`, `prefix_len`, `slot`, `prev_gen_session_id`, `prev_gen_step`, `prev_gen_out_ord`, `rec`).
  - `imps_root`: Merkle root over `n_import` import rows (`import_ord`, `slot`, `req_id`, `prod_rec_ref`, `rec`).
  - `outs_root`: Merkle root over `n_outputs` emitted outputs (`out_ord`, `producing_row_ord`, `req_id`, `pred_pos`, `emitted_tok`, `gen_settings_tag`, `is_final`, `hid_dig`).
- `R_0 = BLAKE3("PoE/v3/chain0\0" || setup_hash || Λ_0)`;
  `R_t = BLAKE3("PoE/v3/chain\0" || R_{t-1} || le32(t) || le32(n_t) || Λ_t || M_t || S_t)` (`S_t = 0^32` if unannounced).

---

## 4. Wire Payloads (Excluding Framing)

| Direction | Message | Payload | Size | Timed |
|---|---|---|---|---|
| prover → witness | `genesis` | `Λ_0`, `setup_hash` | 64 B | no |
| prover → witness | `announce` | `t`, `S_t` *(interruptible steps)* | 36 B | no |
| prover → witness | `commit` | `t`, `Λ_t`, `n_t`, `M_t`, `R_t` | 104 B | no |
| witness → prover | `nonce` | `cid`, `nonce` | 36 B | **start clock** |
| prover → witness | `reply` | `cid`, `T`, `l`, `r_done`, `i_done`, `response_root` | 56 B | **stop clock** |

---

## 5. Reference Challenge (`lane128_v3`, Aligned 8 × 1-KiB)

- **Effective nonce (aligned tag `0`):**
  ```
  eff_nonce = BLAKE3("PoE/v3/eff_nonce\0" || nonce(32B) || le32(0) || le64(T)
                     || le32(l) || le32(r_done) || le32(i_done))
  ```
- **Geometry:** `nlanes` lanes (default `4,224`), `S` sequential rounds (default `150`), `B = 8` full 1-KiB chunks per round (`5.190 GB` read), `G = 16` slices (`nchunks_slice = (npages / G) * 2048`), checkpoint stride `C | S` fixed at setup (`C = 1` interval-testable default; `C = S` whole-lane profile).
- **Per-challenge setup:**
  - Fold keys `K[0..2175]` in `[0, 2^30)`: `raw = BLAKE3_keyed(eff_nonce, "PoE/v3/fold_keys\0").digest(8704)`; `K[i] = le32(raw[4i:4i+4]) & 0x3FFFFFFF`.
  - Initial 128-bit state per lane: `(x0, x1) = le64x2(BLAKE3_keyed(eff_nonce, "PoE/v3/lane_x0\0\0" || le32(lane)).digest(16))`.
- **Round `r` in slice `g = lane mod G`:**
  1. **Addresses (`b = 0..7`):** `m_b = mix64(x0 + (b+1)*GOLD) ^ mix64(x1 + (b+1)*GOLD2)`, `idx_b = (m_b * nchunks_slice) >> 64`, `page_b = (idx_b >> 11) + g*(npages/G)`, `chunk_b = idx_b & 2047`.
  2. **Toeplitz Goldilocks fold (`p = 2^64 - 2^32 + 1`):** View the 8 chunks as `2,048` LE `u32` words `w[0..2047]`:
     `h0 = (sum w[i] * K[i]) mod p`, `h1 = (sum w[i] * K[i + 128]) mod p` (`<= 2^-60` per-round collision bound).
  3. **128-bit PHT + parallel Davies-Meyer `mix64`:**
     `u0 = x0 ^ h0; u1r = rotl32(x1 ^ h1); a = u0 + u1r; b = a + u1r; t0 = mix64(a) ^ h0; t1 = mix64(b) ^ h1; x0_out = t0 + t1; x1_out = x0_out + t1` (adds mod `2^64`).
- **Response root:** Write `(x0, x1)` after rounds `C-1, 2C-1, ..., S-1` into lane-major `ck` (`nlanes * (S/C) * 16` B); compute `response_root = MerkleRoot(ck, leaf_key=K_resp, unkeyed_parents)`, then immediately release/reuse `ck`.
