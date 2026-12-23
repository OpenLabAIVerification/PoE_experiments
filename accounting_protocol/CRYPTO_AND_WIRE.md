# Accounting Protocol v3 — Cryptographic Instantiation & Wire Format (v3.0)

Normative byte-level instantiation for [SPEC.md](SPEC.md). All multi-byte integers are little-endian (`le32`, `le64`, signed `i32`).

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
- **Filler (`bf512`)** is generated on the GPU from the public 32-byte `filler_seed` in deterministic 32-KiB blocks aligned to KV slots. Each slot can be regenerated independently. Public roots `F_kv` (layer-major `kv` filler) and `F_pad` (linear `pad` filler) combine as `F = parent_unkeyed(F_kv, F_pad, root=True)`.
- **Unchallenged remainder and physical floor:** User-space memory challenges cannot cover 100% of physical GPU HBM. The unchallenged remainder holds:
  1. Hardware/driver reserve outside CUDA-visible memory (`NVML_total - CUDA_visible`, e.g. ~0.5% on H100 NVL), which is inaccessible to both honest code and attackers.
  2. Opaque CUDA driver context, loaded kernel code (cubins/PTX), and any captured CUDA graph pools, which have no verifier-reconstructible user pointers.
  3. Transient mid-step activations and serving-engine allocator/scratch buffers, plus unaligned sub-2-MiB weight tails and protocol buffers (`led`, temporary `ck`).

  Because an attacker is not restricted to a heavy framework runtime and can run a minimal C++/CUDA binary (~300–500 MiB context/runtime floor) to pocket excess allowed headroom ("lean-stack arbitrage"), deployment profiles should size `profile_expected_remainder` separately per worker role (`prefill` vs. `decode`) and tighten runtime overhead (lazy CUDA module loading, disabling unused CUDA graphs on prefill, bounding graph capture sizes and chunked batch tokens) as tightly as practical.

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
  ```
  prefix_empty = BLAKE3("PoE/v3/prefix0\0")
  prefix_ext(prev_ref, tok) = BLAKE3("PoE/v3/prefix_ext\0" || prev_ref(32B) || le32(tok))
  ```
  Starting from `cur = prefix_empty`, fold `tok[0..pos]` in order via `cur = prefix_ext(cur, tok_i)`. Token count is bound separately by `prefix_len = pos + 1` and `hdr.pos`.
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

## 4. Setup Record, Wire Payloads, and Log Seal

### Setup Record Digest (`setup_hash`)
`profile_hash = BLAKE3(canonical_json(profile_dict))` (sorted-key compact UTF-8 JSON with `,` / `:` separators; hex-encoded bytes). `setup_hash` hashes the exact binary encoding:
```
setup_hash = BLAKE3(
    "PoE/v3/setup\0" || session_id(32B)
    || le32(len(role)) || ascii(role)
    || profile_hash(32B)
    || le32(w_pages) || le32(kv_pages) || le32(pad_pages) || le32(L)
    || le32(n_slots) || le32(slot_bytes) || le32(G)
    || le64(gpu_total_bytes) || le64(profile_expected_remainder) || le64(remainder_tolerance)
    || le32(nlanes) || le32(S) || le32(C) || le32(kv_encoding_tag)
    || le32(len(phase_order)) || ascii(phase_order)
    || k_commit(32B) || filler_seed(32B) || w_root(32B) || f_kv_root(32B) || f_pad_root(32B)
)
```

### Wire Payloads (Excluding Framing)

| Direction | Message | Payload | Size | Timed |
|---|---|---|---|---|
| prover → witness | `genesis` | `Λ_0`, `setup_hash` | 64 B | no |
| prover → witness | `announce` | `t`, `S_t` *(interruptible steps)* | 36 B | no |
| prover → witness | `commit` | `t`, `Λ_t`, `n_t`, `M_t`, `R_t` | 104 B | no |
| witness → prover | `nonce` | `cid`, `nonce` | 36 B | **start clock** |
| prover → witness | `reply` | `cid`, `T`, `l`, `r_done`, `i_done`, `response_root` | 56 B | **stop clock** |

### Sealed Witness Log Receipt (`seal_log`)
Logged entry encodings (`kind`, `payload`):
- `1` (`genesis`): `le64(ts_ns) || lam0(32B) || setup_hash(32B)`
- `2` (`announce`): `le64(ts_ns) || le32(t) || s_t(32B)`
- `3` (`commit`): `le64(ts_ns) || le32(t) || le32(n_t) || lam_t(32B) || m_t(32B) || r_t(32B)`
- `4` (`nonce`): `le64(ts_ns) || le64(cid) || nonce(32B)`
- `5` (`reply`): `le64(ts_ns) || le64(cid) || le64(T) || i32(l) || i32(r_done) || i32(i_done) || response_root(32B)`

Receipt chaining over `(setup_hash, start_ns, end_ns, entries[0..k-1])`:
```
cur = BLAKE3("PoE/v3/log_line\0" || setup_hash(32B) || le64(start_ns) || le64(end_ns))
for seq, (kind, payload) in enumerate(entries):
    cur = BLAKE3("PoE/v3/log_line\0" || cur || le64(seq) || le32(kind) || payload)
receipt = cur
```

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

---

## 6. Reference Test Vectors (`v3.0`)

Pinned in `tests/test_core_and_audit.py` (`test_reference_vectors_v3`):
- Inputs: `tokens = [7, 42]`, `prod_sid = 0x11*32`, `w_root = 0x22*32`, `prod_step = 3`, `prod_slot = 19`, `pos = 1`, `kv_encoding_tag = 0`; `layout = (w=2, kv=2, pad=0, L=2, n_slots=1024, slot_bytes=2048, G=4)`, `session_id = 0x01*32`, `role = "decode"`, `profile = {"unit": "decode", "weight_tails_digest": "99"*32}`, `gpu_total_bytes = challenged + 4 MiB`, `expected_rem = 4 MiB`, `tol = 1 MiB`, `(nlanes=16, S=10, C=1)`, `k_commit = 0x33*32`, `filler_seed = 0x44*32`, `f_kv = 0x55*32`, `f_pad = 0x66*32`, `lam0 = 0x77*32`, log `[Genesis(1000), Nonce(2000, cid=1, 0x88*32), Reply(3000, cid=1, T=0, l=-1, r=0, i=0, 0xaa*32)]`, `[start_ns=1000, end_ns=4000]`.

| Vector | Expected BLAKE3 Digest (hex) |
|---|---|
| `prefix_root_empty()` | `e9583bedba239eb94e65ebadb02de02de6db0cb4a3927999ac11962511119ae2` |
| `prefix_hash([7])` | `0934a79423fde189649396f613fceb19e78d4aad380a4bb7fce76a6354692743` |
| `prefix_hash([7, 42])` | `9bc9b63c75038291ae71eda141c9e8e614fe6393ecdc2c642ebae429ef41d202` |
| `prod_rec_ref(...)` | `355c113b359cad87cbd8bd97ed546843d507cb9a4d7ef9bcebfd3f4d2cbd3f92` |
| `profile_digest(profile)` | `f5e95dcd9652edd1324119d3e12f135d335e43f9b76c9395ae330614e2a853e4` |
| `setup.setup_hash()` | `caab42aac119aafd3d89713a8e4858c60146c97485e1d984d52e63ef4c08134a` |
| `seal_log(...)` | `53fc2e76f023ab735b8f3f0e24474812d665c491e05609e3f78905f2743078f1` |
