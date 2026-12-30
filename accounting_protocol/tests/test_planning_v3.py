"""CPU-only correctness, fail-closed, and optional trace bit-exactness tests for ScheduleV3 & ingress_v3.validate."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.kernels import ingress_v3 as ing3
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.live import placement_v3 as pl3


@dataclass
class _MockSession:
    req_id: int
    source: int | None
    prior: int
    output: int
    source_is_generated: bool
    prompt: np.ndarray


def _load_ref_placement(ref_path: Path):
    """Load an external placement_v3.py file in isolation for optional trace regression comparisons."""
    if not ref_path.is_file():
        raise FileNotFoundError(f"reference placement module not found: {ref_path}")
    spec = importlib.util.spec_from_file_location("_ref_placement_v3", ref_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_step_equal(a: pl3.StepV3, b) -> None:
    assert a.t == b.t
    assert a.ni == b.ni and a.nw == b.nw
    assert a.s_t == b.s_t
    assert a.batch_tag == b.batch_tag
    assert np.array_equal(a.release, b.release)
    assert np.array_equal(a.bind, b.bind)
    assert np.array_equal(a.inject, b.inject)
    assert np.array_equal(a.rs, b.rs)
    assert np.array_equal(a.rows, b.rows)
    assert np.array_equal(a.row_req_ids, b.row_req_ids)
    assert np.array_equal(a.import_prod_refs, b.import_prod_refs)
    assert np.array_equal(a.write_prefix_refs, b.write_prefix_refs)
    assert np.array_equal(a.write_prefix_lens, b.write_prefix_lens)
    assert np.array_equal(a.write_prev_gen_sids, b.write_prev_gen_sids)
    assert np.array_equal(a.write_prev_gen_steps, b.write_prev_gen_steps)
    assert np.array_equal(a.write_prev_gen_ords, b.write_prev_gen_ords)
    assert a.expected_import_kv_digs == b.expected_import_kv_digs
    assert a.last_row_ord_by_req == b.last_row_ord_by_req
    assert a.last_pos_by_req == b.last_pos_by_req
    assert a.req_finished_on_emit == b.req_finished_on_emit
    assert a.expected_due_local_qs == b.expected_due_local_qs


def test_fail_closed_validation() -> None:
    sid = b"\x01" * 32
    wr = b"\x02" * 32
    prompt = np.array([10, 20, 30, 40], dtype=np.int32)
    sess = [_MockSession(req_id=999, source=None, prior=0, output=2, source_is_generated=False, prompt=prompt)]

    # 1. Prefill vectorized prompt mismatch MUST fail closed with exact error
    sched = pl3.ScheduleV3(sid, "prefill", wr, kv_age=0)
    ev = dict(step=1, release=[], bind=[[0, 0, 1]], write=[[0, 0, 4]], obs=dict(finished=[], preempted=[], hit=[], fill=[]))
    bad_toks = np.array([10, 20, 999, 40], dtype=np.int32)
    try:
        sched.make(ev, sess, bad_toks)
        raise AssertionError("expected prompt mismatch error")
    except ValueError as ex:
        assert "pos=2" in str(ex), f"unexpected error: {ex}"

    # 2. Decode single-token feedback mismatch MUST fail closed
    sched = pl3.ScheduleV3(sid, "prefill", wr, kv_age=0)
    sched.make(ev, sess, prompt)
    sched.record_emissions(1, [c3.StepOutputRow(0, 3, 999, 4, 777, 0, 0, c3.ZERO32)], {999: 0})
    ev2 = dict(step=2, release=[], bind=[], write=[[0, 4, 1]], obs=dict(finished=[], preempted=[], hit=[], fill=[]))
    try:
        sched.make(ev2, sess, np.array([778], dtype=np.int32))
        raise AssertionError("expected generated-token feedback mismatch")
    except ValueError as ex:
        assert "generated-token feedback mismatch" in str(ex), f"unexpected error: {ex}"

    # 3. Missing feedback MUST fail closed
    sched = pl3.ScheduleV3(sid, "prefill", wr, kv_age=0)
    sched.make(ev, sess, prompt)
    try:
        sched.make(ev2, sess, np.array([777], dtype=np.int32))
        raise AssertionError("expected missing feedback error")
    except ValueError as ex:
        assert "missing generated-token feedback" in str(ex), f"unexpected error: {ex}"

    # 4. ingress_v3.validate negative cases (bad alignment, non-contiguous, out-of-bounds, overlap)
    lengths = {0: 32, 1: 16}
    good0 = np.concatenate([np.arange(16, 32, dtype=np.int64), np.arange(64, 80, dtype=np.int64)])
    good1 = np.arange(96, 112, dtype=np.int64)
    res = ing3.validate([(0, good0), (1, good1)], lengths, 1024)
    assert np.array_equal(res, np.concatenate([good0, good1]))
    assert np.array_equal(ing3.validate([(0, good0)], lengths, 1024), good0)

    bad_cases = [
        [(0, np.arange(17, 49, dtype=np.int64))],                              # unaligned start
        [(0, np.concatenate([np.arange(16, 31, dtype=np.int64), [33], np.arange(64, 80, dtype=np.int64)]))],  # gap inside block
        [(0, np.arange(0, 32, dtype=np.int64))],                               # < BS (block 0 forbidden)
        [(0, np.arange(1008, 1040, dtype=np.int64))],                          # >= capacity
        [(0, good0), (1, np.arange(16, 32, dtype=np.int64))],                  # overlapping block
    ]
    for bc in bad_cases:
        try:
            ing3.validate(bc, lengths, 1024)
            raise AssertionError(f"validate accepted invalid case {bc}")
        except ValueError:
            pass
    print("[PASS] fail-closed validation (prefill prompt, decode feedback, ingress_v3.validate)")


def test_self_contained_positive_planning() -> None:
    """Self-contained positive-path checks for ScheduleV3 (imports, all-single decode fast path, grace/reset cancellation)."""
    sid = bytes(range(32))
    prod_sid = bytes(reversed(range(32)))
    wr = bytes((i * 7) & 0xFF for i in range(32))
    uid0 = (1 << 63) | 0x10101010
    uid1 = (1 << 63) | 0x20202020
    sessions = [
        _MockSession(req_id=uid0, source=0, prior=2, output=3, source_is_generated=True,
                     prompt=np.array([101, 102, 103], dtype=np.int32)),
        _MockSession(req_id=uid1, source=None, prior=0, output=2, source_is_generated=False,
                     prompt=np.array([201, 202, 203], dtype=np.int32)),
    ]
    uid_to_q = {uid0: 0, uid1: 1}
    kv_digs_0 = bytes(range(64))
    prod_sources = {
        0: dict(
            prod_sid=prod_sid, prod_steps=[1, 2], prod_slots=[40, 41],
            kv_digs=kv_digs_0, first_step=2, first_out_ord=0, first_tok=103,
        ),
    }

    # kv_age=1 -> release at step t sets deadline t + 2; overwrite before deadline cancels reset, untouched slots reset on time.
    sched = pl3.ScheduleV3(sid, "decode", wr, blocks=8, kv_age=1, producer_sources=prod_sources)

    # Step 1: q=0 imports 2 slots in block 1 (slots 16, 17) and writes pos=2 (slot 18); q=1 prefills 3 tokens in block 2 (slots 32..34).
    ev1 = dict(
        step=1, release=[], bind=[[0, 0, 1], [1, 0, 2]],
        write=[[0, 2, 1], [1, 0, 3]],
        obs=dict(finished=[], preempted=[], hit=[], fill=[[0, 0, 2]]),
    )
    st1 = sched.make(ev1, sessions, np.array([103, 201, 202, 203], dtype=np.int32))
    assert st1.t == 1 and st1.ni == 2 and st1.nw == 4 and len(st1.rs) == 0
    assert st1.rows[:, 3].tolist() == [16, 17, 18, 32, 33, 34]
    assert st1.row_req_ids.tolist() == [uid0, uid0, uid0, uid1, uid1, uid1]
    assert st1.expected_import_kv_digs == kv_digs_0
    exp_imp0 = c3.prod_rec_ref(prod_sid, 1, 40, wr, c3.prefix_hash([101]), 0, 0)
    exp_imp1 = c3.prod_rec_ref(prod_sid, 2, 41, wr, c3.prefix_hash([101, 102]), 1, 0)
    assert st1.import_prod_refs.tobytes() == exp_imp0 + exp_imp1
    assert st1.write_prefix_refs[0].tobytes() == c3.prefix_hash([101, 102, 103])
    assert st1.write_prefix_refs[3].tobytes() == c3.prefix_hash([201, 202, 203])
    assert st1.write_prev_gen_sids[0].tobytes() == prod_sid
    assert st1.write_prev_gen_steps[0] == 2 and st1.write_prev_gen_ords[0] == 0
    assert st1.s_t == c3.announce_commitment(np.empty(0, np.int32), np.array([16, 17], np.int32), np.array([18, 32, 33, 34], np.int32))
    assert st1.expected_due_local_qs == {0, 1}

    sched.record_emissions(1, [
        c3.StepOutputRow(0, 0, uid0, 3, 104, 0, 0, c3.ZERO32),
        c3.StepOutputRow(1, 3, uid1, 3, 204, 0, 0, c3.ZERO32),
    ], uid_to_q)

    # Step 2: all-single fast decode path (both q=0 and q=1 write 1 generated token each, exercising prefix_extend_batch_fast).
    ev2 = dict(
        step=2, release=[], bind=[],
        write=[[0, 3, 1], [1, 3, 1]],
        obs=dict(finished=[], preempted=[], hit=[], fill=[]),
    )
    st2 = sched.make(ev2, sessions, np.array([104, 204], dtype=np.int32))
    assert st2.ni == 0 and st2.nw == 2 and len(st2.rs) == 0
    assert st2.rows[:, 3].tolist() == [19, 35]
    assert st2.write_prefix_refs[0].tobytes() == c3.prefix_hash([101, 102, 103, 104])
    assert st2.write_prefix_refs[1].tobytes() == c3.prefix_hash([201, 202, 203, 204])
    assert st2.write_prefix_lens.tolist() == [4, 4]
    assert st2.write_prev_gen_sids.tobytes() == sid + sid
    assert st2.write_prev_gen_steps.tolist() == [1, 1]
    assert st2.write_prev_gen_ords.tolist() == [0, 1]
    assert st2.req_finished_on_emit == {0: False, 1: True}
    assert st2.s_t == c3.announce_commitment(np.empty(0, np.int32), np.empty(0, np.int32), np.array([19, 35], np.int32))

    sched.record_emissions(2, [
        c3.StepOutputRow(0, 0, uid0, 4, 105, 0, 0, c3.ZERO32),
        c3.StepOutputRow(1, 1, uid1, 4, 205, 0, 1, c3.ZERO32),
    ], uid_to_q)

    # Step 3: release q=1 (slots 32..35 get deadline = 3 + 1 + 1 = 5); q=0 decodes pos=4 (slot 20).
    ev3 = dict(
        step=3, release=[1], bind=[], write=[[0, 4, 1]],
        obs=dict(finished=[1], preempted=[], hit=[], fill=[]),
    )
    st3 = sched.make(ev3, sessions, np.array([105], dtype=np.int32))
    assert len(st3.rs) == 0 and st3.rows[:, 3].tolist() == [20]
    assert st3.req_finished_on_emit == {0: True}
    sched.record_emissions(3, [c3.StepOutputRow(0, 0, uid0, 5, 106, 0, 1, c3.ZERO32)], uid_to_q)

    # Step 4: release finished q=0; new request q=2 reuses block 2 (overwrites slot 32 before deadline 5, cancelling its pending reset).
    sessions.append(
        _MockSession(req_id=303, source=None, prior=0, output=1, source_is_generated=False,
                     prompt=np.array([301], dtype=np.int32))
    )
    ev4 = dict(
        step=4, release=[0], bind=[[2, 0, 2]], write=[[2, 0, 1]],
        obs=dict(finished=[0], preempted=[], hit=[], fill=[]),
    )
    st4 = sched.make(ev4, sessions, np.array([301], dtype=np.int32))
    assert len(st4.rs) == 0 and st4.rows[:, 3].tolist() == [32]
    sched.record_emissions(4, [c3.StepOutputRow(0, 0, 303, 1, 302, 0, 1, c3.ZERO32)], {**uid_to_q, 303: 2})

    # Step 5: release finished q=2; deadline 5 fires -> slots 33, 34, 35 reset while overwritten slot 32 does NOT reset!
    ev5 = dict(
        step=5, release=[2], bind=[], write=[],
        obs=dict(finished=[2], preempted=[], hit=[], fill=[]),
    )
    st5 = sched.make(ev5, sessions, np.empty(0, dtype=np.int32))
    assert st5.rs.tolist() == [33, 34, 35], f"expected cancelled slot 32 & due resets [33,34,35], got {st5.rs.tolist()}"
    assert st5.s_t == c3.announce_commitment(np.array([33, 34, 35], np.int32), np.empty(0, np.int32), np.empty(0, np.int32))
    print("[PASS] self-contained positive planning (imports, all-single batch prefix_extend, grace/reset cancellation)")


def verify_trace(run_dir: Path, unit: str, kv_age: int, ref_mod) -> None:
    reqs = json.loads((run_dir / "requests.json").read_text())
    setup = json.loads((run_dir / "setup.json").read_text())
    sessions = [
        _MockSession(
            int(r["req_id"]), r["source"], int(r["prior"]), int(r["output"]),
            bool(r["source_is_generated"]), np.asarray(r["tokens"], dtype=np.int32),
        )
        for r in reqs
    ]
    uid_to_q = {s.req_id: q for q, s in enumerate(sessions)}
    sid = bytes.fromhex(setup["session_id"])
    wr = bytes.fromhex(setup["w_root"])
    sched_ref = ref_mod.ScheduleV3(sid, unit, wr, kv_age=kv_age)
    sched_opt = pl3.ScheduleV3(sid, unit, wr, kv_age=kv_age)

    steps = sorted((run_dir / "steps").glob("*.npz"), key=lambda x: int(x.stem))
    for sp in steps:
        t = int(sp.stem)
        with np.load(sp) as a:
            rows = a["rows"]
            inject = a["inject"]
            release = a["release"].tolist()
            bind = a["bind"].tolist()
            ni = int(inject[:, 2].sum()) if len(inject) else 0
            w_rows = rows[ni:]
            writes = []
            i = 0
            while i < len(w_rows):
                q = int(w_rows[i, 0]); p0 = int(w_rows[i, 1]); j = i + 1
                while j < len(w_rows) and int(w_rows[j, 0]) == q:
                    j += 1
                writes.append([q, p0, j - i])
                i = j
            ev = dict(
                step=t, release=release, bind=bind, write=writes,
                obs=dict(finished=release, preempted=[], hit=[], fill=inject.tolist()),
            )
            toks = np.ascontiguousarray(w_rows[:, 2], dtype=np.int32)
            em = a["emitted"]
            em_rows = [
                c3.StepOutputRow(
                    int(em[k, 2]), int(em[k, 3]), sessions[int(em[k, 0])].req_id,
                    int(w_rows[int(em[k, 3]), 1]) + 1, int(em[k, 1]), 0, int(em[k, 4]), c3.ZERO32,
                )
                for k in range(len(em))
            ]
        st_ref = sched_ref.make(ev, sessions, toks)
        st_opt = sched_opt.make(ev, sessions, toks)
        _assert_step_equal(st_opt, st_ref)
        sched_ref.record_emissions(t, em_rows, uid_to_q)
        sched_opt.record_emissions(t, em_rows, uid_to_q)
    assert sched_opt.active == sched_ref.active
    assert sched_opt.inactive == sched_ref.inactive
    assert sched_opt.reset == sched_ref.reset
    assert np.array_equal(sched_opt.deadline, sched_ref.deadline)
    print(f"[PASS] {unit} trace ({len(steps)} steps) 100% bit-exact against external reference!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-run", type=Path, default=None)
    ap.add_argument("--prefill-run", type=Path, default=None)
    ap.add_argument("--ref-placement", type=Path, default=None,
                    help="Explicit path to a reference placement_v3.py when running --decode-run / --prefill-run")
    args = ap.parse_args()
    test_fail_closed_validation()
    test_self_contained_positive_planning()
    if args.decode_run is not None or args.prefill_run is not None:
        if args.ref_placement is None:
            ap.error("--ref-placement PATH is required when --decode-run or --prefill-run is given")
        ref_mod = _load_ref_placement(args.ref_placement)
        if args.decode_run is not None:
            verify_trace(args.decode_run, "decode", 256, ref_mod)
        if args.prefill_run is not None:
            verify_trace(args.prefill_run, "prefill", 0, ref_mod)


if __name__ == "__main__":
    main()
