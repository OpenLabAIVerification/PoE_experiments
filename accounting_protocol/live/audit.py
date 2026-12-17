"""Fresh-worker plaintext verification of selected live challenges (SPEC §8)."""
import argparse
import json
import os
from pathlib import Path
import secrets
import time

import blake3
import numpy as np
import torch

from cut import Cut, legal_gates
import combined
import engine as e
from evidence import Window, read_witness, require
from image import FIXED_PROFILE, Image, N, STRIDE
from recompute import Recompute
import rowmeta
import verify as spec
from vllm_obs.serve import runner_of, close_llm


class Prefixes:
    """The other unit's KV is an input. Either fetch it or regenerate it from logged tokens.

    The bank, if used, is an untrusted cache. Every injection has to reproduce its
    own committed record, including the zero-output digest, in either mode.
    """
    def __init__(self, path, llm):
        self.path = path
        if path is not None:
            import transfer
            self.corpus = e.corpus(llm)
            self.lookup = {(m["n"], m["prompt"]): i for i, m in enumerate(transfer.read_manifest(path))}

    def inject(self, image, model, batch, q, table):
        n = len(batch)
        if self.path is None:
            # prepare.py ran one isolated, chunked prefill per incoming context.
            for offset in range(0, n, e.STEP):
                model.forward(batch[offset:offset+e.STEP], {q: table})
        else:
            import transfer
            digest = blake3.blake3(batch[:, 2].tobytes()).hexdigest()
            require((n, digest) in self.lookup, "incoming prefix unavailable")
            i = self.lookup[n, digest]
            transfer.load_bank(self.path, {i}, self.corpus)
            transfer.receive(image.kv, i, table[:n // e.BS])


def save_tail(kv, rows, layers):
    """The layers from `layers` on of the rows' slots (layers 0: all of them).
    forward slots are split at a layer gate; at an incoming-KV gate the received rows from its chunk on and every
    forward slot still hold what they held."""
    if layers == e.LAYERS:
        return None
    tail = kv[layers:]
    old = torch.empty((len(tail), len(rows), e.SLOT), dtype=torch.uint8, pin_memory=True)
    for i, sl, n in e.runs(rows[:, 3]):
        e.copy_slots(old, i, tail, sl, n, len(tail))
    return old


def restore(kv, rows, old, layers):
    if old is not None:
        for i, sl, n in e.runs(rows[:, 3]):
            e.copy_slots(kv[layers:], sl, old, i, n, len(old))


def rebuild(image, model, prefixes, c, window):
    tables = {}
    keep = window.keep
    selected = inert = supplied = forwards = 0
    for s in window.steps:
        for q, logical, block, _ in s.bind.tolist():
            if q in keep:
                blocks = tables.setdefault(q, [])
                require(logical == len(blocks), "incomplete replay table")
                blocks.append(block)
        pending = s.t > c["T"]
        # A combined gate can also interrupt the resets before any prefix is loaded.
        image.reset(s.rs[:window.resets_done] if pending else s.rs)
        if not pending:
            image.meta_reset(s.rs)
        # Rebuild just the requests whose records can still contribute to the image.
        mask = np.isin(s.rows[:, 0], list(keep))
        if not mask.any():
            continue
        ni = s.ni
        n_in = int(mask[:ni].sum())
        supplied += n_in
        if pending:
            # Window decoded the exact prefix visible at a reset, ingress or model gate.
            done = window.incoming_done
            old_in = save_tail(image.kv, s.rows[done:ni], 0) if done < ni else None
        cursor = 0
        for q, _, n in s.inject.tolist():
            if q in keep:
                prefixes.inject(image, model, s.rows[cursor:cursor+n], q, tables[q])
            cursor += n
        fw, take = s.rows[ni:], mask[ni:]
        require(take.any(), "injection without a forward")
        if pending:
            layers = combined.layers_written(c["gate"])
            old = save_tail(image.kv, fw, layers)
            ledger, hid = image.led.clone(), image.hid.clone()
        output = model.forward(fw, tables, keep)
        if not take.all():
            indices = torch.tensor(np.flatnonzero(take), device=output.device)
            output = torch.index_select(output, 0, indices)
        forwards += 1
        selected += len(output)
        inert += len(fw)-len(output)
        rows = s.rows[mask]
        image.records(rows, n_in, output)
        torch.cuda.current_stream().synchronize()
        rec = image.rec_host[:len(rows)].numpy().view(np.uint8)
        expected = np.frombuffer(s.records, np.uint8).reshape(-1, 32)[mask]
        diff = np.flatnonzero((rec != expected).any(axis=1))
        if len(diff):
            part = "injection" if diff[0] < n_in else "forward"
            raise spec.Reject(f"step {s.t}: {len(diff)} differing records, first in {part} at row {diff[0]}")
        if pending:
            # Check even the running step against its eventual commit, but challenge
            # the old metadata and only the layers it had actually written.
            image.led.copy_(ledger)
            image.hid.copy_(hid)
            restore(image.kv, fw, old, layers)
            restore(image.kv, s.rows[done:ni], old_in, 0)
    # Check every ledger slot, including filler and entries that were stale at T.
    image.ext.root(image.led.data_ptr(), image.led.nbytes, image.kt["led"], image.ld_scratch, image.ld_root)
    want = window.ledger_root or spec.ledger_root0(dict(keys=image.keys, nled=N))
    require(image.ld_root.cpu().numpy().tobytes() == want, "reconstructed ledger differs from commit")
    torch.cuda.current_stream().synchronize()
    answer = image.answer(c["nonce"], c["gate"])
    require(answer == c["response"], "rebuilt challenge response differs from the witness")
    return dict(cid=c["cid"], T=c["T"], gate=c["gate"], reply_ms=c["response_ms"],
                metadata_from=window.lo, first_replayed=window.first, last_replayed=window.end,
                requests=len(keep), forwards=forwards, forward_rows=selected, shape_only_rows=inert,
                injected=supplied, records=selected+supplied, active=window.active, inactive=window.stale,
                headroom=N-window.active-window.stale, response_match=True)


def choose(challenges, cids, samples):
    if cids is None:
        require(0 < samples <= len(challenges), "too few challenges for sample")
        return secrets.SystemRandom().sample(challenges, samples)
    require(cids and all(0 <= i < len(challenges) for i in cids), "unknown challenge")
    return [challenges[i] for i in cids]


@torch.inference_mode()
def run(a):
    # The run's decode attention cut, a dispatch setting of its setup record: installed before the engine starts, so
    # the replay's graphs cut as the run's did. The opened record is checked against the logged commitment below.
    engine_record = json.loads((a.run / "layout.json").read_bytes())["engine"]
    plan = engine_record.get("decode_attention_cut")
    if combined.enabled(plan):
        combined.validate(plan, a.unit)
        combined.check_ingress(plan, engine_record.get("ingress_chunk"))
    cutter = None if plan is None else Cut(plan).install()
    st = read_witness(a.run / "witness.log", a.receipt,
                      None if plan is None else legal_gates(plan, e.LAYERS, e.BATCH, STRIDE))
    challenges = choose(st["challenges"], a.cid, a.sample)
    random_ids = [c["cid"] for c in challenges] if not a.cid else []
    if a.cover:
        require(combined.enabled(plan) and not a.cid, "coverage requires a combined random audit")
        for group in a.cover:
            if group == "slowest":
                slow = max(st["challenges"], key=lambda c: c["response_ms"])
                if all(c["cid"] != slow["cid"] for c in challenges):
                    challenges.append(slow)
                continue
            # Add the first eligible reply for each requested type absent from the random sample.
            if not any(combined.label(c["gate"]) == group for c in challenges):
                eligible = [c for c in st["challenges"] if combined.label(c["gate"]) == group]
                require(eligible, "no replies at " + group)
                challenges.append(eligible[0])
    llm = e.open_engine(connector=False)
    if cutter is not None:
        cutter.validate()
    model = Recompute(runner_of(llm))
    prefixes = Prefixes(a.bank, llm)
    here = Path(__file__).parent
    files = rowmeta.src_files() + [here / "job.sh", here / "seedfill.cu", here.parent / "reset_lab" / "fill.cu"]
    if combined.enabled(plan):
        files += combined.sources(plan)
    argv = ["<RUN>", "<RESULT>", "--unit", a.unit, "--receipt", "<RECEIPT>"]
    if a.calibration:
        argv += ["--calibration", "<CALIBRATION>"]
    if a.bank:
        argv += ["--bank", "<BANK>"]
    argv += ["--cid", *map(str, a.cid)] if a.cid else ["--sample", str(a.sample)]
    if a.cover:
        argv += ["--cover", *a.cover]
    meta = rowmeta.meta(__file__, argv=argv, extra_files=files)
    meta["job_id"] = os.environ["POE_JOB_ID"]
    meta["board"] = os.environ.get("POE_BOARD_LABEL")
    if a.calibration:
        meta["calibration_sha256"] = rowmeta.sha256(a.calibration)
    start = time.perf_counter()
    # Local simulation of the setup authority. Rebuild the canonical layout from
    # actual independent weights, verifier profile and original setup openings.
    # The filler's source is named in the opened record; with bf512 the authority's
    # key file holds the session's seed, and the filler is regenerated from it.
    opened = json.loads((a.run / "layout.json").read_bytes())
    filler = "bf512" if isinstance(opened["filler"], dict) else "host"
    method = "fixed" if opened["account_profile"] == FIXED_PROFILE else "profile"
    # The incoming-KV chunk the run states (absent: 0); the layout check below holds it to the commitment.
    chunk = opened["engine"].get("ingress_chunk", 0)
    require(type(chunk) is int and chunk >= 0 and chunk % e.BS == 0, "setup opening")
    image = Image(llm, a.unit, (a.run / "setup.key").read_bytes(), (a.run / "authority.key").read_bytes(),
                  cut=plan, filler=filler, account=method, opened=opened if method == "profile" else None,
                  ingress_chunk=chunk, calibration=a.calibration)
    require(image.genesis == st["chain"][0] and image.layout == st["layout"]
            and spec.canonical(image.public) == (a.run / "layout.json").read_bytes(), "setup opening")
    out = dict(unit=a.unit, receipt=a.receipt, setup_seconds=time.perf_counter()-start, filler=filler,
               account=image.account, decode_attention_cut=plan,
               input_source="bank" if a.bank else "regenerated", commitments=st["T"],
               challenges=len(st["challenges"]), selection="chosen" if a.cid else "random", verified=[])
    if a.cover:
        out.update(selection="random plus coverage", random_ids=random_ids, cover=a.cover)
    print("Setup and receipt accepted, checking", [c["cid"] for c in challenges], flush=True)
    for i, c in enumerate(challenges):
        start = time.perf_counter()
        if i:
            image.fresh()
        window = Window(a.run, st, c, image.kp, a.unit, image.ingress_chunk, plan)
        middle = time.perf_counter()
        row = rebuild(image, model, prefixes, c, window)
        row.update(window_seconds=middle-start, rebuild_seconds=time.perf_counter()-middle)
        if combined.enabled(plan) and c["pending"]:
            step = window.steps[-1]
            row["pending_step"] = dict(resets=len(step.rs), resets_done=window.resets_done,
                                       incoming=step.ni, incoming_done=window.incoming_done,
                                       layers_written=combined.layers_written(c["gate"]))
        intervals = a.run / "coverage.bin"
        if intervals.exists() and window.end:
            sample = np.fromfile(intervals, "<i8", count=5, offset=(window.end-1)*40)
            require(sample.shape == (5,) and (row["active"], row["inactive"]) == tuple(sample[1:3]),
                    "occupancy differs from the scheduler measurement")
            row["scheduler_labels_match"] = True
        out["verified"].append(row)
        print("Verified", row, flush=True)
    if combined.enabled(plan):
        out["dispatch"] = cutter.report()
    out["meta"] = rowmeta.recheck(meta, __file__, files)
    with a.out.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    close_llm(llm)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cover", nargs="+", help="add a challenge per gate type or the slowest reply to the random draw")
    p.add_argument("--calibration", type=Path, help="trusted fixed-budget reference from the verifier")
    p.add_argument("--receipt", required=True, help="trusted SHA-256 from the witness")
    p.add_argument("--unit", required=True, choices=["prefill", "decode"])
    p.add_argument("--bank", type=Path, help="use prepared incoming KV instead of recomputing its prefill")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--sample", type=int, default=1)
    group.add_argument("--cid", type=int, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        p.error("output already exists")
    run(a)
