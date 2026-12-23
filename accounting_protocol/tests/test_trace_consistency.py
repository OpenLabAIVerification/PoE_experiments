"""M3 Prover Self-Test & Full-Trace Consistency Harness (STRICTLY IN tests/, NOT the V3 protocol verifier!).

Per Round 08 settlement (06-codex.md & 07-gemini.md):
  - The V3 protocol verifier (`verifier/audit_v3.py`) is history-free and sample-based.
  - This test script is an exhaustive development/regression self-check over persisted live M3 runs:
      1. Reopens persisted `setup.json`, `profile.json`, `keys.bin`, `requests.json`, `witness_v3.log`,
         and external `witness.receipt` (optionally pinning `--receipt HEX`).
      2. Recomputes public filler roots F_kv / F_pad from `setup.filler_seed` (GPU when `--check-filler-gpu`).
      3. Verifies the sealed witness log via `log_v3.verify_public_log(..., strict_single_socket=True)`.
      4. Reconstructs every step's `S_t`, `release`/`bind`/`expiry`, physical slot placement, canonical `kv_dig` +
         keyed 104 B typed KV record with full 64-bit private `req_id` (including high-bit-set values),
         incremental `Λ_t` odd-carry Merkle tree, selectively openable `M_t`, running chain `R_t`,
         same-session and cross-session generated-token feedback, and final client output hashes.
      5. When `--producer <dir>` is supplied: verifies shared `(W, K_w)` & `weight_tails_digest`,
         strictly INDEPENDENT `K_rec_P != K_rec_C` and `K_resp_P != K_resp_C`, every imported row's
         `prod_rec_ref`, `kv_dig`, `prefix_ref`, `tok`, `pos`, and real producer `(step, slot)` provenance,
         plus cross-session generated-token feedback (where `source_is_generated=True`) AND prompt continuation
         (where `source_is_generated=False`, independent fresh `req_id`).
      6. Includes `--run-tamper-tests` to verify damaged copies of a saved live run are rejected.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import blake3
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.live import engine_v3 as e
from accounting_protocol.live.image_v3 import read_setup_json
from accounting_protocol.verifier import audit_v3, layout_v3 as lay3, log_v3 as log3
from accounting_protocol.witness.witness_v3 import read_witness_log


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


class CpuLedgerTree:
    """Incremental CPU odd-carry K5 unkeyed BLAKE3 Merkle tree for M3 regression self-testing."""

    def __init__(self, n: int):
        self.levels: List[List[bytes]] = [[c3.ZERO32] * n]
        parent = lru_cache(128)(c3.parent_cv_unkeyed)
        while n > 1:
            src = self.levels[-1]
            dst = [parent(src[i], src[i + 1], n == 2) for i in range(0, n - 1, 2)]
            if n % 2:
                dst.append(src[-1])
            self.levels.append(dst)
            n = len(dst)

    def root(self) -> bytes:
        return self.levels[-1][0]

    def update(self, slots: List[int], values: List[bytes]) -> bytes:
        for slot, v in zip(slots, values, strict=True):
            self.levels[0][slot] = v
        changed = set(slots)
        for src, dst in zip(self.levels, self.levels[1:]):
            changed = {i // 2 for i in changed}
            for i in changed:
                a = i * 2
                dst[i] = (
                    src[a]
                    if a + 1 == len(src)
                    else c3.parent_cv_unkeyed(src[a], src[a + 1], root=(len(src) == 2))
                )
        return self.levels[-1][0]


def verify_saved_trace(
    run_dir: Path,
    *,
    producer_result: Optional[dict] = None,
    expected_receipt: Optional[bytes] = None,
    check_filler_gpu: bool = False,
) -> dict:
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "summary_v3.json").read_text())
    setup = read_setup_json(run_dir / "setup.json")
    profile_bytes = (run_dir / "profile.json").read_bytes()
    check(blake3.blake3(profile_bytes).digest() == setup.profile_hash, "profile_hash mismatch")
    prof = json.loads(profile_bytes)
    age = prof["age"]
    check(type(age) is int and age >= 0, "invalid inactive age")
    check(prof["engine"] in (e.PROFILE, e.unit_profile(prof["unit"])) and prof["version"] == e.VLLM and prof["unit"] == info["unit"], "profile mismatch")
    lay = setup.layout
    check((lay.G, lay.n_slots, lay.L, lay.slot_bytes) == (16, s3.N_SLOTS, s3.LAYERS, s3.SLOT), "KV geometry mismatch")
    check(sum(v[5] for v in prof["weights"]) == lay.w_pages * c3.PAGE_BYTES, "weight page sum mismatch")
    check(sum(v[4] - v[5] for v in prof["weights"]) == prof["weight_tails_bytes"], "weight tail sum mismatch")

    keys = (run_dir / "keys.bin").read_bytes()
    check(len(keys) == 96, "keys.bin must be 96 bytes")
    k_w, k_rec, k_resp = keys[:32], keys[32:64], keys[64:96]
    check(c3.key_commitment(k_w, k_rec, k_resp) == setup.k_commit, "K_commit mismatch")

    seal = (run_dir / "witness.receipt").read_bytes()
    check(len(seal) == 32, "witness.receipt must be 32 bytes")
    check(expected_receipt is None or seal == expected_receipt, "external witness receipt mismatch")
    check(seal.hex() == info["protocol"]["receipt"], "receipt differs from summary_v3.json")

    exp_f_kv = exp_f_pad = None
    if check_filler_gpu:
        exp_f_kv, exp_f_pad = audit_v3.recompute_filler_roots(setup, use_gpu=True)

    wlog = read_witness_log(run_dir / "witness_v3.log", setup)
    timing = log3.TimingPolicy(
        d1_ns=15_000_000, d2_ns=50_000_000, hard_close_ns=500_000_000,
        max_slightly_late=1000, max_very_late=1000,
    )
    pub = log3.verify_public_log(
        wlog,
        timing,
        expected_f_kv=exp_f_kv,
        expected_f_pad=exp_f_pad,
        expected_receipt=seal,
        strict_single_socket=True,
    )
    check(pub.ok, f"public log verification failed: {pub.errors}")
    check(len(pub.commits_by_step) == info["work"]["steps"], "step count mismatch")

    # Cross-worker key & model isolation check when producer is supplied
    if producer_result is not None:
        psetup = producer_result["setup"]
        pprof = producer_result["profile"]
        check(setup.w_root == psetup.w_root, "producer/consumer W root mismatch")
        check(setup.kv_encoding_tag == psetup.kv_encoding_tag, "producer/consumer kv_encoding_tag mismatch")
        check(prof["weight_tails_digest"] == pprof["weight_tails_digest"], "producer/consumer weight_tails_digest mismatch")
        check(k_w == producer_result["k_w"], "compatible handoff expects shared K_w")
        check(k_rec != producer_result["k_rec"], "producer and consumer MUST have independent K_rec")
        check(k_resp != producer_result["k_resp"], "producer and consumer MUST have independent K_resp")

    requests = json.loads((run_dir / "requests.json").read_text())
    req_uids = [int(r["req_id"]) for r in requests]
    check(len(set(req_uids)) == len(req_uids), "duplicate private req_id in requests.json")
    has_high_bit_req_id = any(uid >= (1 << 63) for uid in req_uids)

    ledger = CpuLedgerTree(lay.n_slots)
    check(ledger.root() == pub.lam0, "genesis Lambda_0 mismatch")

    active: set[int] = set()
    tables: Dict[int, List[int]] = defaultdict(list)
    owners: Dict[int, int] = {}
    slots_by_q: Dict[int, List[int]] = defaultdict(list)
    expired: Dict[int, int] = {}
    prefix_by_q: Dict[int, bytes] = {q: c3.prefix_root_empty() for q in range(len(requests))}
    next_pos_by_q: Dict[int, int] = {q: 0 for q in range(len(requests))}
    emitted_by_q: List[List[int]] = [[] for _ in requests]
    # Strict expected feedback: local_q -> (emit_sid, emit_step, emit_out_ord, pred_pos, tok, req_uid)
    expected_fb: Dict[int, Tuple[bytes, int, int, int, int, int]] = {}
    # Indexed producer output rows for cross-session feedback check: (sid, step, out_ord) -> StepOutputRow
    all_outputs_index: Dict[Tuple[bytes, int, int], c3.StepOutputRow] = {}
    if producer_result is not None:
        all_outputs_index.update(producer_result["outputs_index"])

    positions: Dict[Tuple[int, int], Tuple[bytes, bytes, bytes, int, int, int]] = {}
    plans: Dict[int, lay3.ValidatedStepPlan] = {}
    writes = imports = resets = finals = cross_session_fb_verified = continuations_verified = 0
    non_identity_import_slots = 0
    multi_step_import_sources: set[int] = set()

    for t in sorted(pub.commits_by_step.keys()):
        cm = pub.commits_by_step[t]
        ann = pub.announces_by_step.get(t)
        check(ann is not None, f"missing announce for step {t}")
        with np.load(run_dir / "steps" / f"{t}.npz", allow_pickle=False) as d:
            rows = d["rows"]
            row_req_ids = d["req_ids"].astype(np.uint64)
            release = d["release"]
            bind = d["bind"]
            inject = d["inject"]
            rs = d["rs"]
            recs = d["records"]
            kvds = d["kv_dig"]
            aux = d["aux"]
            emitted_arr = d["emitted"]
            pg_sids = d["prev_gen_sids"]
            pg_steps = d["prev_gen_steps"]
            pg_ords = d["prev_gen_ords"]
            batch_tag = int(d["batch_tag"][0])

        ni = int(inject[:, 2].sum()) if len(inject) else 0
        nw = len(rows) - ni
        check(nw == cm.n_t and nw > 0, f"step {t} write count mismatch")
        plan = lay3.StepPlan(
            reset_slots=tuple(int(x) for x in rs.tolist()),
            incoming_slots=tuple(int(x) for x in rows[:ni, 3].tolist()),
            written_slots=tuple(int(x) for x in rows[ni:, 3].tolist()),
        )
        plans[t] = lay3.validate_step_plan(plan, ann.s_t, cm.n_t, lay.n_slots)

        # Deterministic release & expiry check
        expected_rel = {q for q in active if len(emitted_by_q[q]) == requests[q]["output"]}
        check(set(release.tolist()) == expected_rel, f"step {t} release mismatch")
        for q in release.tolist():
            check(q not in expected_fb, f"step {t} released q={q} with unconsumed feedback")
            active.remove(q)
            for blk in tables.pop(q):
                del owners[blk]
            expired.update(dict.fromkeys(slots_by_q.pop(q), t + age + 1))

        for q, logical, blk in bind.tolist():
            check(
                0 <= q < len(requests) and logical == len(tables[q]) and 0 < blk < s3.BLOCKS and blk not in owners,
                f"step {t} invalid block binding",
            )
            owners[blk] = q
            tables[q].append(blk)

        check(len(rows) == len(row_req_ids) == len(recs) == len(kvds) == len(aux), f"step {t} array length mismatch")

        # Validate import descriptors
        start = 0
        for q, pos, cnt in inject.tolist():
            check(
                0 <= q < len(requests)
                and pos == 0
                and cnt == requests[q]["prior"]
                and cnt > 0
                and (rows[start:start + cnt, 0] == q).all(),
                f"step {t} invalid import descriptor",
            )
            start += cnt
        check(start == ni, f"step {t} import descriptor sum mismatch")

        changes: Dict[int, bytes] = {}
        local_rows_meta: List[c3.StepLocalRow] = []
        import_rows_meta: List[c3.StepImportRow] = []
        last_ord_by_q: Dict[int, int] = {}

        for i, (q, pos, tok, slot) in enumerate(rows.tolist()):
            uid = int(row_req_ids[i])
            req = requests[q]
            check(uid == int(req["req_id"]), f"step {t} row {i} req_id mismatch")
            check(pos == next_pos_by_q[q], f"step {t} row {i} non-consecutive pos")
            check(slot == tables[q][pos // s3.BS] * s3.BS + pos % s3.BS, f"step {t} row {i} physical slot mismatch")
            active.add(q)
            slots_by_q[q].append(slot)
            expired.pop(slot, None)

            is_imp = i < ni
            check(is_imp == (pos < req["prior"]), f"step {t} row {i} origin mismatch")
            ordinal = i if is_imp else (i - ni)
            origin_kind = c3.ORIGIN_IMPORT if is_imp else c3.ORIGIN_LOCAL_FWD

            hdr = c3.pack_kv_header(origin_kind, t, slot, ordinal, uid, pos, tok, batch_tag)
            rec_exp = c3.kv_record(k_rec, bytes(kvds[i]), bytes(aux[i]), hdr)
            check(rec_exp == bytes(recs[i]), f"record at step {t}, row {i}")
            changes[slot] = rec_exp

            # Inclusive prefix_ref (length == pos + 1, last token == tok)
            new_pref = c3.prefix_extend(prefix_by_q[q], tok)
            prefix_by_q[q] = new_pref
            next_pos_by_q[q] += 1

            if is_imp:
                check(int(req["tokens"][pos]) == tok, f"step {t} import token mismatch")
                if producer_result is not None:
                    entries = producer_result["entries"]
                    src = req["source"]
                    ent = entries[src]
                    pq = int(ent["q"])
                    pref_p, ref_p, pkv, ptok, pstep, pslot = producer_result["positions"][pq, pos]
                    check(pref_p == new_pref, f"step {t} import prefix_ref mismatch against producer")
                    check(ref_p == bytes(aux[i]), f"step {t} import prod_rec_ref mismatch against producer")
                    check(pkv == bytes(kvds[i]), f"step {t} import canonical kv_dig mismatch against producer")
                    check(ptok == tok, f"step {t} import token mismatch against producer")
                    if pslot != pos:
                        non_identity_import_slots += 1
                    multi_step_import_sources.add((src, pstep))
                    if pos == req["prior"] - 1:
                        if req["source_is_generated"]:
                            expected_fb[q] = (
                                producer_result["setup"].session_id,
                                int(ent["first_step"]),
                                int(ent["first_out_ord"]),
                                req["prior"],
                                int(ent["first"]),
                                int(ent["req_id"]),
                            )
                        else:
                            check(uid != int(ent["req_id"]), "prompt continuation should not inherit producer req_id")
                            continuations_verified += 1
                import_rows_meta.append(c3.StepImportRow(ordinal, slot, uid, bytes(aux[i]), rec_exp))
            else:
                w_idx = ordinal
                pg_sid = bytes(pg_sids[w_idx])
                pg_step = int(pg_steps[w_idx])
                pg_ord = int(pg_ords[w_idx])
                prompt_len = len(req["tokens"])
                if pos < prompt_len:
                    check(int(req["tokens"][pos]) == tok, f"step {t} prompt token mismatch")
                    if pos == req["prior"] and req["source_is_generated"] and producer_result is not None:
                        exp_sid, exp_step, exp_ord, exp_pos, exp_tok, exp_uid = expected_fb.pop(q)
                        check(
                            (pg_sid, pg_step, pg_ord, pos, tok, uid) == (exp_sid, exp_step, exp_ord, exp_pos, exp_tok, exp_uid),
                            f"step {t} cross-session generated-token handoff feedback mismatch",
                        )
                        prod_out = all_outputs_index[(pg_sid, pg_step, pg_ord)]
                        check(
                            prod_out.req_id == uid and prod_out.pred_pos == pos and prod_out.emitted_tok == tok,
                            f"step {t} cross-session StepOutputRow mismatch",
                        )
                        cross_session_fb_verified += 1
                    else:
                        check(pg_step == c3.NO_PREV_GEN and pg_ord == c3.NO_PREV_GEN, f"step {t} unexpected prev_gen on prompt")
                else:
                    check(q in expected_fb, f"step {t} missing generated-token feedback for q={q}")
                    exp_sid, exp_step, exp_ord, exp_pos, exp_tok, exp_uid = expected_fb.pop(q)
                    check(
                        (pg_sid, pg_step, pg_ord, pos, tok, uid) == (exp_sid, exp_step, exp_ord, exp_pos, exp_tok, exp_uid),
                        f"step {t} same-session feedback mismatch",
                    )
                    prev_out = all_outputs_index[(pg_sid, pg_step, pg_ord)]
                    check(
                        prev_out.req_id == uid and prev_out.pred_pos == pos and prev_out.emitted_tok == tok,
                        f"step {t} same-session StepOutputRow mismatch",
                    )

                lrow = c3.StepLocalRow(
                    batch_row_ord=w_idx,
                    req_id=uid,
                    pos=pos,
                    tok=tok,
                    prefix_ref=new_pref,
                    prefix_len=pos + 1,
                    slot=slot,
                    rec=rec_exp,
                    prev_gen_session_id=pg_sid,
                    prev_gen_step=pg_step,
                    prev_gen_out_ord=pg_ord,
                )
                local_rows_meta.append(lrow)
                last_ord_by_q[q] = w_idx
                ref_here = c3.prod_rec_ref(
                    setup.session_id, t, slot, setup.w_root, new_pref, pos, setup.kv_encoding_tag
                )
                positions[q, pos] = (new_pref, ref_here, bytes(kvds[i]), tok, t, slot)

        check(set(rows[ni:, 0].tolist()) == active == set(tables), f"step {t} active set mismatch")
        due = {s for s, dl in expired.items() if dl == t}
        check(rs.tolist() == sorted(due), f"step {t} inactive slot expiry mismatch")
        for s in due:
            changes[s] = c3.ZERO32
            del expired[s]

        check(ledger.update(list(changes.keys()), list(changes.values())) == cm.lam_t, f"ledger at step {t}")

        # Verify emitted outputs & M_t
        due_outputs = {q for q in last_ord_by_q if next_pos_by_q[q] >= len(requests[q]["tokens"])}
        out_rows_meta: List[c3.StepOutputRow] = []
        seen_emit_q: set[int] = set()
        for q, etok, eord, pord, is_fin in emitted_arr.tolist():
            check(q not in seen_emit_q and pord == last_ord_by_q[q] and eord == len(out_rows_meta), f"step {t} bad emit row")
            seen_emit_q.add(q)
            uid = int(requests[q]["req_id"])
            emitted_by_q[q].append(etok)
            exp_fin = int(len(emitted_by_q[q]) == requests[q]["output"])
            check(is_fin == exp_fin, f"step {t} is_final mismatch")
            if not is_fin:
                expected_fb[q] = (setup.session_id, t, eord, next_pos_by_q[q], etok, uid)
            orow = c3.StepOutputRow(
                out_ord=eord,
                producing_row_ord=pord,
                req_id=uid,
                pred_pos=next_pos_by_q[q],
                emitted_tok=etok,
                gen_settings_tag=0,
                is_final=is_fin,
                hid_dig=bytes(aux[ni + pord]),
            )
            out_rows_meta.append(orow)
            all_outputs_index[(setup.session_id, t, eord)] = orow
        check(seen_emit_q == due_outputs, f"step {t} emitted request set mismatch")

        meta = c3.StepCompletionMeta(
            session_id=setup.session_id,
            step=t,
            profile_hash=setup.profile_hash,
            s_t=ann.s_t,
            batch_tag=batch_tag,
            n_reset=len(rs),
            n_import=ni,
            n_write=nw,
            local_rows=tuple(local_rows_meta),
            import_rows=tuple(import_rows_meta),
            outputs=tuple(out_rows_meta),
        )
        check(meta.commitment() == cm.m_t, f"completion M_t at step {t}")

        writes += nw
        imports += ni
        resets += len(rs)
        finals += sum(o.is_final for o in out_rows_meta)

    # Check every reply's progress against validated plans
    for ch in pub.challenges:
        if ch.l < 0:
            continue
        vp = plans[ch.T + 1]
        ok_p, why_p = lay3.validate_reachable_progress(
            ch.l, ch.r_done, ch.i_done, vp.n_reset, vp.n_import, lay.L, setup.phase_order
        )
        check(ok_p, f"reply cid={ch.cid} invalid progress: {why_p}")

    # Check client output hashes & totals
    client_hashes = [blake3.blake3(np.asarray(row, "<i4").tobytes()).hexdigest() for row in emitted_by_q]
    check(not expected_fb, "unconsumed expected feedback at end of run")
    check(client_hashes == info["work"]["output_hashes"], "committed outputs differ from client output_hashes")
    check(finals == len(requests), "final output count mismatch")
    check(writes == info["work"]["forward_tokens"] and imports == info["work"]["injected_tokens"], "token totals mismatch")

    entries = (
        json.loads((run_dir / "manifest.json").read_text())["entries"]
        if (run_dir / "manifest.json").exists()
        else []
    )
    summary = dict(
        path=str(run_dir),
        steps=len(plans),
        writes=writes,
        imports=imports,
        resets=resets,
        emitted=sum(map(len, emitted_by_q)),
        finals=finals,
        replies=len(pub.challenges),
        has_high_bit_req_id=has_high_bit_req_id,
        non_identity_import_slots=non_identity_import_slots,
        distinct_import_source_steps=len(multi_step_import_sources),
        cross_session_fb_verified=cross_session_fb_verified,
        continuations_verified=continuations_verified,
        filler_recomputed=check_filler_gpu,
        receipt=seal.hex(),
    )
    print(json.dumps(summary), flush=True)
    return dict(
        setup=setup,
        profile=prof,
        k_w=k_w,
        k_rec=k_rec,
        k_resp=k_resp,
        positions=positions,
        outputs_index=all_outputs_index,
        entries=entries,
        summary=summary,
    )


def run_saved_tamper_tests(run_dir: Path, producer_result: Optional[dict] = None) -> None:
    """Verify damaged copies of a saved live run are rejected (codex test_saved.py coverage)."""
    run_dir = Path(run_dir).resolve()

    def expect_reject(label: str, copy_dir: Path, expected_substr: str) -> None:
        try:
            verify_saved_trace(copy_dir, producer_result=producer_result, check_filler_gpu=False)
        except ValueError as exc:
            if expected_substr not in str(exc):
                raise AssertionError(f"{label}: expected {expected_substr!r}, got {exc!r}") from exc
            print(f"PASS tamper rejected: {label} ({exc})", flush=True)
            return
        raise AssertionError(f"TAMPER NOT REJECTED: {label}")

    with tempfile.TemporaryDirectory(dir=run_dir.parent) as tmp:
        copy_dir = Path(tmp)
        for fname in ("setup.json", "profile.json", "summary_v3.json", "requests.json", "keys.bin", "witness.receipt"):
            (copy_dir / fname).symlink_to(run_dir / fname)
        (copy_dir / "steps").mkdir()
        for p in (run_dir / "steps").glob("*.npz"):
            if p.name != "1.npz":
                (copy_dir / "steps" / p.name).symlink_to(p)

        wire = (run_dir / "witness_v3.log").read_bytes()
        (copy_dir / "witness_v3.log").write_bytes(wire[:-1] + bytes([wire[-1] ^ 1]))
        (copy_dir / "steps" / "1.npz").symlink_to(run_dir / "steps" / "1.npz")
        expect_reject("edited witness log", copy_dir, "receipt")

        (copy_dir / "witness_v3.log").write_bytes(wire)
        (copy_dir / "steps" / "1.npz").unlink()
        with np.load(run_dir / "steps" / "1.npz", allow_pickle=False) as npz:
            orig = {k: npz[k].copy() for k in npz.files}

        def mutate_step1(field: str, label: str, expected: str) -> None:
            v = orig[field].copy()
            v.view(np.uint8).reshape(-1)[-1] ^= 1
            np.savez(copy_dir / "steps" / "1.npz", **{**orig, field: v})
            expect_reject(label, copy_dir, expected)

        mutate_step1("kv_dig", "tampered kv_dig", "record at step 1")
        mutate_step1("aux", "tampered aux/hid_dig", "record at step 1")
        mutate_step1("req_ids", "tampered 64-bit req_id", "req_id mismatch")
        if len(orig["emitted"]) > 0:
            mutate_step1("emitted", "tampered emitted output", "step 1")
        mutate_step1("rows", "tampered physical slot", "StepPlan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--producer", type=Path, default=None)
    p.add_argument("--receipt", type=bytes.fromhex, default=None)
    p.add_argument("--check-filler-gpu", action="store_true")
    p.add_argument("--run-tamper-tests", action="store_true")
    a = p.parse_args()
    prod = (
        verify_saved_trace(a.producer, check_filler_gpu=a.check_filler_gpu)
        if a.producer is not None
        else None
    )
    verify_saved_trace(
        a.path,
        producer_result=prod,
        expected_receipt=a.receipt,
        check_filler_gpu=a.check_filler_gpu,
    )
    if a.run_tamper_tests:
        run_saved_tamper_tests(a.path, producer_result=prod)


if __name__ == "__main__":
    main()
