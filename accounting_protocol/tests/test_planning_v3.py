"""CPU-only correctness, fail-closed, and trace bit-exactness tests for ScheduleV3 & ingress_v3.validate."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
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


def _load_ref_placement(repo_root: Path):
    """Load unmodified ade81f1 placement_v3.py in isolation as bit-exact reference."""
    src = subprocess.check_output(
        ["git", "-C", str(repo_root), "show", "ade81f1:accounting_protocol/live/placement_v3.py"]
    )
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tf:
        tf.write(src)
        path = Path(tf.name)
    try:
        spec = importlib.util.spec_from_file_location("_ref_placement_v3", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        path.unlink(missing_ok=True)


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
    print(f"[PASS] {unit} trace ({len(steps)} steps) 100% bit-exact against ade81f1 reference!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode-run", type=Path, default=None)
    ap.add_argument("--prefill-run", type=Path, default=None)
    args = ap.parse_args()
    test_fail_closed_validation()
    repo_root = Path(__file__).resolve().parents[2]
    ref_mod = _load_ref_placement(repo_root)
    if args.decode_run is not None:
        verify_trace(args.decode_run, "decode", 256, ref_mod)
    if args.prefill_run is not None:
        verify_trace(args.prefill_run, "prefill", 0, ref_mod)


if __name__ == "__main__":
    main()
