"""Accounting Protocol v3 — Private step archival, live producer KV export, and handoff metadata loader."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import blake3
import numpy as np
import torch

from accounting_protocol.core import crypto_v3 as c3
from . import engine_v3 as e
from .image_v3 import read_setup_json
from .placement_v3 import StepV3

DIGEST = np.dtype("V32")


def save_sessions(out_dir: Path, sessions) -> None:
    """Persist private request list including stable 64-bit private req_id and source_is_generated."""
    data = [
        dict(
            local_q=q,
            req_id=int(s.req_id),
            source=s.source,
            prior=int(s.prior),
            output=int(s.output),
            source_is_generated=bool(s.source_is_generated),
            tokens=s.prompt.tolist(),
        )
        for q, s in enumerate(sessions)
    ]
    (Path(out_dir) / "requests.json").write_text(json.dumps(data))


def load_producer_sources(producer_dir: str | Path, sessions) -> Dict[int, dict]:
    """Load real V3 producer metadata (per-row step, physical slot, kv_dig, first emission) for each imported session."""
    pdir = Path(producer_dir)
    psetup = read_setup_json(pdir / "setup.json")
    manifest = json.loads((pdir / "manifest.json").read_text())
    entries = manifest["entries"]
    if manifest.get("session_id") != psetup.session_id.hex():
        raise ValueError("producer manifest session_id disagrees with producer setup.json")
    if manifest.get("w_root") != psetup.w_root.hex():
        raise ValueError("producer manifest w_root disagrees with producer setup.json")

    sources: Dict[int, dict] = {}
    for q, sess in enumerate(sessions):
        if sess.source is None or sess.prior == 0:
            continue
        ent = entries[sess.source]
        with np.load(pdir / f"{sess.source}.npz", allow_pickle=False) as meta:
            psteps = np.ascontiguousarray(meta["t"], dtype=np.uint32)
            pslots = np.ascontiguousarray(meta["slot"], dtype=np.uint32)
            pkv = bytes(meta["kv_dig"].tobytes())
        if len(psteps) != sess.prior or len(pslots) != sess.prior or len(pkv) != sess.prior * 32:
            raise ValueError(f"producer metadata length mismatch for source {sess.source}")
        if sess.source_is_generated:
            if len(sess.prompt) != sess.prior + 1 or int(sess.prompt[sess.prior]) != int(ent["first"]):
                raise ValueError(f"generated handoff first token mismatch for source {sess.source}")
            if int(sess.req_id) != int(ent["req_id"]):
                raise ValueError(f"generated handoff req_id mismatch for source {sess.source}")
        sources[q] = dict(
            prod_sid=psetup.session_id,
            prod_w_root=psetup.w_root,
            prod_steps=psteps,
            prod_slots=pslots,
            kv_digs=pkv,
            first_step=int(ent["first_step"]),
            first_out_ord=int(ent["first_out_ord"]),
            first_tok=int(ent["first"]),
            prod_req_id=int(ent["req_id"]),
            prod_local_q=int(ent["q"]),
        )
    return sources


def save_step_archive(
    steps_dir: Path,
    step: StepV3,
    recs_u8: np.ndarray,
    kvds_u8: np.ndarray,
    aux_u8: np.ndarray,
    out_rows: List[c3.StepOutputRow],
    uid_to_local_q: Dict[int, int],
) -> None:
    """Persist private per-step evidence for post-exit consistency self-test and M4 replay."""
    emitted_arr = np.asarray(
        [[uid_to_local_q[o.req_id], o.emitted_tok, o.out_ord, o.producing_row_ord, o.is_final] for o in out_rows],
        dtype=np.int32,
    ).reshape(-1, 5)
    np.savez(
        steps_dir / f"{step.t}.npz",
        rows=step.rows,
        req_ids=step.row_req_ids,
        release=step.release,
        bind=step.bind,
        inject=step.inject,
        rs=step.rs,
        records=recs_u8.view(DIGEST).reshape(-1),
        kv_dig=kvds_u8.view(DIGEST).reshape(-1),
        aux=aux_u8.view(DIGEST).reshape(-1),
        emitted=emitted_arr,
        prev_gen_sids=step.write_prev_gen_sids,
        prev_gen_steps=step.write_prev_gen_steps,
        prev_gen_ords=step.write_prev_gen_ords,
        batch_tag=np.asarray([step.batch_tag], dtype=np.uint64),
    )


def export_producer_bank(
    out_dir: Path,
    image,
    sessions,
    step_records: List[Tuple[StepV3, np.ndarray, np.ndarray, np.ndarray, List[c3.StepOutputRow]]],
    uid_to_local_q: Dict[int, int],
) -> List[dict]:
    """Export intact, still-resident complete prompts after timed serving and witness closure."""
    out_dir = Path(out_dir)
    rows_by_q: List[List[Tuple[int, int, bytes]]] = [[] for _ in sessions]
    first_emit_by_q: Dict[int, Tuple[int, int, int]] = {}  # local_q -> (first_step, first_out_ord, first_tok)
    owner: Dict[int, Tuple[int, int]] = {}

    for step, _rec, kvd_u8, _aux, out_rows in step_records:
        for slot in step.rs.tolist():
            owner.pop(slot, None)
        for i, (q, pos, _tok, slot) in enumerate(step.rows.tolist()):
            owner[slot] = (q, pos)
            rows_by_q[q].append((step.t, slot, kvd_u8[i].tobytes()))
        for o in out_rows:
            q = uid_to_local_q[o.req_id]
            if q not in first_emit_by_q:
                first_emit_by_q[q] = (step.t, o.out_ord, o.emitted_tok)

    entries: List[dict] = []
    off = 0
    with (out_dir / "prompts.i32").open("xb") as f:
        for q, sess in enumerate(sessions):
            n = len(sess.prompt)
            if (
                n % e.BS
                or len(rows_by_q[q]) != n
                or q not in first_emit_by_q
                or any(owner.get(slot) != (q, idx) for idx, (_, slot, _) in enumerate(rows_by_q[q]))
            ):
                continue
            j = len(entries)
            ts, slots, kds = zip(*rows_by_q[q])
            host = torch.empty((e.LAYERS, n, e.SLOT), dtype=torch.uint8, pin_memory=True)
            for idx_r, phys, count in e.runs(np.array(slots, dtype=np.int64)):
                e.copy_slots(host, idx_r, image.kv, phys, count)
            torch.cuda.current_stream().synchronize()
            host.numpy().tofile(out_dir / f"{j}.kv")
            np.savez(
                out_dir / f"{j}.npz",
                t=np.array(ts, dtype=np.uint32),
                slot=np.array(slots, dtype=np.uint32),
                kv_dig=np.frombuffer(b"".join(kds), DIGEST),
            )
            sess.prompt.tofile(f)
            fstep, ford, ftok = first_emit_by_q[q]
            entries.append(
                dict(
                    q=q,
                    req_id=int(sess.req_id),
                    n=n,
                    offset=off,
                    first=int(ftok),
                    first_step=int(fstep),
                    first_out_ord=int(ford),
                    prompt=blake3.blake3(sess.prompt.tobytes()).hexdigest(),
                    digest=blake3.blake3(host.numpy(), max_threads=8).hexdigest(),
                )
            )
            off += n
            del host

    manifest = dict(
        profile=e.PROFILE,
        session_id=image.session_id.hex(),
        w_root=image.w_root.hex(),
        entries=entries,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[V3] Exported {len(entries)} live resident prompts ({off} KV positions) to {out_dir}", flush=True)
    return entries
