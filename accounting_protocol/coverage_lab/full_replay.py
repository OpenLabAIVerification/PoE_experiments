"""Recompute the complete serving transcript in a fresh V1 worker.

This is an additional plaintext diagnostic for the existing live protocol.
It checks each response against the reference challenge implementation.
The selective verifier in live/audit.py can still audit one reply in isolation.
Run through live/job.sh, with a receipt retained at witness shutdown.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

import blake3
import numpy as np
import torch

import audit
import combined
from cut import Cut, legal_gates
import engine as e
from evidence import Occupancy, read_witness, require, window_files
from image import FIXED_PROFILE, Image, N, STRIDE
from recompute import Recompute
import rowmeta
import verify as spec
from vllm_obs.serve import runner_of, close_llm
import workload


def partition(st):
    """Bucket a reply by the image it saw, including genesis and the final idle interval."""
    groups = defaultdict(list)
    for i, c in enumerate(st["challenges"]):
        t, pending = c["T"], c["pending"]
        require(i == c["cid"] and pending in (0, 1) and 0 <= t <= st["T"]-pending
                and (c["gate"] is not None) == bool(pending), "invalid challenge state")
        groups[t, pending].append(c)
    return groups


def checkpoints(step, challenges, width):
    """Unpack the gate into visible reset, imported-row and layer counts."""
    previous = (0, 0, 0)
    for c in challenges:
        g = c["gate"]
        try:
            r, i = combined.before_layer(g, len(step.rs), step.ni, width)
        except ValueError as exc:
            raise spec.Reject("out-of-range prefix in pending reply") from exc
        depth = combined.layers_written(g)
        require(0 <= depth <= e.LAYERS and (r, i, depth) >= previous, "inconsistent order of visible writes")
        previous = r, i, depth
        yield c, r, i, depth


def transfer_slice(dst, parts, start, stop):
    """Use the verifier's pinned source and strided copy, including cuts across requests."""
    cursor = copied = 0
    for src, slots in parts:
        a, b = max(0, start-cursor), min(len(slots), stop-cursor)
        if b > a:
            for i, sl, n in e.runs(slots[a:b]):
                e.copy_slots(dst, sl, src, a+i, n)
                copied += n
        cursor += len(slots)
    require(0 <= start <= stop <= cursor and copied == stop-start, "short incoming prefix")


def replay_step(image, model, s, tables, parts, challenges, answer):
    """One full forward regardless of the number of pending requests.

    Only KV is visible before commit. Resets and imports take effect in
    prefix order. For an interior layer reply, save both versions of the
    affected tail, then expose the necessary layers in order. The standard
    commit path subsequently consumes the complete, restored forward.
    """
    r = i = 0
    layers = []
    for c, nr, ni, depth in checkpoints(s, challenges, image.ingress_chunk):
        if depth:
            layers.append((c, depth))
            continue
        if nr > r:
            image.reset(s.rs[r:nr])
        if ni > i:
            transfer_slice(image.kv, parts, i, ni)
        r, i = nr, ni
        answer(c, r, i, depth)
    if r < len(s.rs):
        image.reset(s.rs[r:])
    if i < s.ni:
        transfer_slice(image.kv, parts, i, s.ni)
    fw = s.rows[s.ni:]
    low = layers[0][1] if layers else e.LAYERS
    before = audit.save_tail(image.kv, fw, low)
    hidden = model.forward(fw, tables)
    if low < e.LAYERS:
        after = audit.save_tail(image.kv, fw, low)
        audit.restore(image.kv, fw, before, low)
    shown = low
    for c, depth in layers:
        if depth > shown:
            audit.restore(image.kv[:depth], fw, after[shown-low:depth-low], shown)
        shown = depth
        answer(c, len(s.rs), s.ni, depth)
    if shown < e.LAYERS:
        audit.restore(image.kv, fw, after[shown-low:], shown)
        # copy_slots uses raw pointers. Finish before either pinned buffer can be reused.
        torch.cuda.current_stream().synchronize()
    return hidden


class Replies:
    def __init__(self, image):
        self.image = image
        self.rows = []

    def __call__(self, c, reset=None, incoming=None, layers=None):
        torch.cuda.current_stream().synchronize()
        response = self.image.answer(c["nonce"], c["gate"])
        require(c["cid"] == len(self.rows), "out-of-order response")
        require(response == c["response"], f"challenge {c['cid']}: response differs")
        self.rows.append(dict(cid=c["cid"], T=c["T"], gate=c["gate"], resets_done=reset,
                              incoming_done=incoming, layers_written=layers, response_match=True))


def token_hash(values):
    return blake3.blake3(np.asarray(values, dtype="<i4").tobytes()).hexdigest()


class Outputs:
    """Check the workload independently of the reported scheduling and token digests."""
    def __init__(self, bank, llm, unit, work):
        import transfer
        corpus = e.corpus(llm)
        sessions = workload.workload(unit, work["requests"], transfer.read_manifest(bank), corpus)
        self.work, self.sessions = work, sessions
        inputs = blake3.blake3()
        for s in sessions:
            inputs.update(np.asarray((s.prior, len(s.prompt), s.output), "<i4").tobytes())
            inputs.update(s.prompt.tobytes())
        require(inputs.hexdigest() == work["inputs_digest"], "workload mismatch")
        needed = {s.source for s in sessions if s.source is not None}
        transfer.load_bank(bank, needed, corpus)
        self.bank = {k: transfer.host[k] for k in needed}
        self.produced = [[] for _ in sessions]
        self.model = runner_of(llm).get_model()
        self.processed = np.zeros(len(sessions), np.int64)
        self.forward = self.imported = self.inputs_checked = 0

    def inputs(self, step):
        parts = []
        cursor = 0
        for q, _, n in step.inject.tolist():
            require(0 <= q < len(self.sessions), "invalid imported request")
            session = self.sessions[q]
            require(n == session.prior and self.processed[q] == 0 and session.source in self.bank,
                    "invalid imported prefix")
            rows = step.rows[cursor:cursor+n]
            require(np.array_equal(rows[:, 2], session.prompt[:n]), "injected token mismatch")
            src = self.bank[session.source]
            require(src.shape[1] == n, "wrong incoming bank size")
            parts.append((src, rows[:, 3]))
            self.processed[q] = n
            cursor += n
        fw = step.rows[step.ni:]
        ends = np.r_[0, np.flatnonzero(np.diff(fw[:, 0]))+1, len(fw)].tolist()
        for start, end in zip(ends, ends[1:]):
            q, pos = map(int, fw[start, :2])
            require(0 <= q < len(self.sessions) and self.processed[q] == pos, "incorrect request position")
            session = self.sessions[q]
            if pos < len(session.prompt):
                require(pos >= session.prior and
                        np.array_equal(fw[start:end, 2], session.prompt[pos:pos+end-start]), "prompt mismatch")
            else:
                tokens = self.produced[q]
                require(end == start+1 and tokens and int(fw[start, 2]) == tokens[-1], "feedback mismatch")
                self.inputs_checked += 1
            self.processed[q] += end-start
        self.forward += len(fw)
        self.imported += cursor
        return parts, np.asarray(ends[1:], np.int64)-1

    def predict(self, step, hidden, last):
        # The full batch also includes prefill chunks whose sampled logits
        # are discarded. Match that shape before selecting completed prompts.
        idx = torch.from_numpy(last).to(hidden.device)
        logits = self.model.compute_logits(hidden[idx])
        require(logits is not None and logits.shape == (len(last), 151936), "bad logits shape")
        sampled = logits.argmax(dim=1).tolist()
        for q, tok in zip(step.rows[step.ni:][last, 0].tolist(), sampled, strict=True):
            if self.processed[q] >= len(self.sessions[q].prompt):
                require(len(self.produced[q]) < self.sessions[q].output, "excess sampled tokens")
                self.produced[q].append(tok)

    def verify(self):
        w = self.work
        require(all(len(s.prompt)+s.output-1 == p and len(seq) == s.output
                    for s, p, seq in zip(self.sessions, self.processed, self.produced, strict=True)),
                "incomplete request")
        require([token_hash(row) for row in self.produced] == w["output_hashes"], "per-request digest mismatch")
        seq = [tok for out in self.produced for tok in out]
        require(token_hash(seq) == w["outputs_digest"] and len(seq) == w["generated_tokens"]
                and self.inputs_checked == len(seq)-len(self.sessions)
                and self.forward == w["forward_tokens"] and self.imported == w["injected_tokens"],
                "inconsistent workload counts")
        return dict(requests=len(self.produced), generated=len(seq), feedback=self.inputs_checked,
                    forward=self.forward, imported=self.imported, outputs_digest=w["outputs_digest"])


def replay(path, st, image, model, outputs, unit):
    groups = partition(st)
    replies = Replies(image)
    history = Occupancy(unit, 1)
    coverage = np.fromfile(path/"coverage.bin", dtype="<i8").reshape(-1, 5)
    require(len(coverage) == st["T"] > 0, "missing scheduler observations")
    offsets = np.fromfile(path/"index.bin", dtype="<u8")
    require(len(offsets) == st["T"]+1 and offsets[0] == 0
            and offsets[-1] == (path/"steps.bin").stat().st_size, "inconsistent evidence offsets")
    modes = Counter()
    begin = time.perf_counter()
    for c in groups[0, 0]:
        replies(c)
    for s, root in window_files(path, 1, st["T"], st["T"]):
        t = s.t
        prev = st["chain"][t-1]
        require(s.announcement(image.kp, prev) == st["sched"][t, 0], f"step {t}: announcement")
        require(s.commit(image.kp, prev, root) == st["chain"][t], f"step {t}: commitment")
        history.update(s, anchored=True)
        active = sum(history.ends[q] for q in history.tables)
        stale = int(np.count_nonzero(history.until))
        require(active+stale == np.count_nonzero(history.last >= 0), "inconsistent ownership")
        require((active, stale) == tuple(coverage[t-1, 1:3])
                and len(s.rows)-s.ni == coverage[t-1, 4], "incorrect scheduler observations")
        cpu_root = blake3.blake3(history.ledger, key=image.keys["led"], max_threads=4).digest()
        require(cpu_root == root, f"step {t}: CPU ledger")
        parts, last = outputs.inputs(s)
        hidden = replay_step(image, model, s, history.tables, parts, groups[t-1, 1], replies)
        modes[model.last_dispatch["mode"]] += 1
        outputs.predict(s, hidden, last)
        expected = s.records
        # The verifier uses the existing unsplit record and ledger kernels.
        # Neither the staged worker's private scratch nor its fast step
        # digest is a verifier input.
        actual = image.commit(s, hidden)
        if expected != s.records:
            bad = np.flatnonzero(np.frombuffer(expected, "V32") != np.frombuffer(s.records, "V32"))
            raise spec.Reject(f"step {t}: {len(bad)} differing records, first at row {int(bad[0])}")
        require(actual == root and s.commit(image.kp, prev, actual) == st["chain"][t],
                f"step {t}: rebuilt root or chain")
        for c in groups[t, 0]:
            replies(c)
        if t % (10 if unit == "prefill" else 250) == 0 or t == st["T"]:
            print("Verified", t, "of", st["T"], "steps,", len(replies.rows), "replies", flush=True)
    require(len(replies.rows) == len(st["challenges"]), "skipped replies")
    result = outputs.verify()
    return dict(verified=replies.rows, counts=result, modes=modes, steps=st["T"],
                replay_seconds=time.perf_counter()-begin, commitments_match=True, records_match=True,
                cpu_and_gpu_ledgers_match=True, occupancy_match=True, scheduler_labels_match=True)


@torch.inference_mode()
def run(a):
    config = json.loads((a.run/"summary.json").read_bytes())
    raw = (a.run/"layout.json").read_bytes()
    opened = json.loads(raw)
    unit = a.unit
    plan = opened["engine"]["decode_attention_cut"]
    combined.validate(plan, unit)
    require(plan == combined.COVERAGE[unit], "unexpected coverage schedule")
    chunk = opened["engine"]["ingress_chunk"]
    combined.check_ingress(plan, chunk)
    require(config["unit"] == unit and config["mode"] == "live" and not config["quick"]
            and config["profile"] == e.PROFILE and config["decode_attention_cut"] == plan
            and config["bank"] == rowmeta.sha256(a.bank/"manifest.json")
            and config["protocol"]["receipt"] == a.receipt and config["protocol"]["setup_memory"]["ok"]
            and not config["meta"]["files_changed_during_run"], "inconsistent serving record")
    method = "fixed" if opened["account_profile"] == FIXED_PROFILE else "profile"
    require(method == config["account"] and (a.calibration is not None) == (method == "profile"),
            "wrong calibration mode")
    if a.calibration:
        require(config["meta"]["calibration_sha256"] == rowmeta.sha256(a.calibration), "different calibration")
    allowed = legal_gates(plan, e.LAYERS, e.BATCH, STRIDE)
    st = read_witness(a.run/"witness.log", a.receipt, allowed)
    require(st["T"] == config["protocol"]["commitments"] == config["work"]["steps"]
            and len(st["challenges"]) == config["protocol"]["challenges"] > 0
            and st["plan"]["rate_hz"] == config["protocol"]["rate_hz"], "incomplete transcript")
    print("Receipt accepted for", st["T"], "steps and", len(st["challenges"]), "replies", flush=True)
    cutter = Cut(plan).install()
    llm = e.open_engine(connector=False)
    try:
        cutter.validate()
        import transfer
        live = Path(audit.__file__).parent
        files = rowmeta.src_files()+combined.sources(plan)+[transfer.__file__, live/"job.sh",
                    live/"seedfill.cu", live.parent/"reset_lab/fill.cu"]
        argv = ["<RUN>", "<RESULT>", "--unit", unit, "--receipt", "<RECEIPT>", "--bank", "<BANK>"]
        if a.calibration:
            argv += ["--calibration", "<CALIBRATION>"]
        meta = rowmeta.meta(__file__, argv=argv, extra_files=files)
        meta.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
                    command="numactl --membind=<NODE> python -u "+meta["command"])
        if a.calibration:
            meta["calibration_sha256"] = rowmeta.sha256(a.calibration)
        begin = time.perf_counter()
        model = Recompute(runner_of(llm))
        outputs = Outputs(a.bank, llm, unit, config["work"])
        image = Image(llm, unit, (a.run/"setup.key").read_bytes(), (a.run/"authority.key").read_bytes(),
                      cut=plan, filler="bf512", account=method, ingress_chunk=chunk,
                      opened=opened if method == "profile" else None, calibration=a.calibration)
        require(image.genesis == st["chain"][0] and image.layout == st["layout"]
                and spec.canonical(image.public) == raw, "invalid setup opening")
        print("Setup accepted", flush=True)
        result = dict(unit=unit, receipt=a.receipt, serving_job=config["meta"]["job_id"], plan=plan,
                      account=image.account, setup_seconds=time.perf_counter()-begin, bank=config["bank"],
                      selection="all", input_source="bank", summary_sha256=rowmeta.sha256(a.run/"summary.json"))
        result.update(replay(a.run, st, image, model, outputs, unit))
        result["dispatch"] = cutter.report()
        result["meta"] = rowmeta.recheck(meta, __file__, files)
        require(not result["meta"]["files_changed_during_run"], "verifier source changed")
        with a.out.open("x") as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        print("All checks passed", meta["job_id"], round(result["replay_seconds"], 3), flush=True)
    finally:
        close_llm(llm)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--unit", required=True, choices=["prefill", "decode"])
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    if args.out.exists() or not os.environ.get("POE_JOB_ID"):
        parser.error("use a new path and a scheduled job")
    run(args)
