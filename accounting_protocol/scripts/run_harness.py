"""End to end on one GPU: image, vLLM trace replay with per-step commitments, challenges, evidence, verification,
cheating provers.

  python run_harness.py OUT [--trace runs/trace_graphs] [--workspace-gib 1.45] [--elements 16] [--quick]
"""
import argparse
import json
import os
import pickle          # sizes only (evidence_bytes, transition_bytes: as in the earlier rows); files are JSON
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import account  # noqa: E402
import b3k  # noqa: E402
import chal  # noqa: E402
import devmem  # noqa: E402
import prover  # noqa: E402
import verify  # noqa: E402
import verify_offline  # noqa: E402
import rowmeta  # noqa: E402
import witness  # noqa: E402
import witness_log  # noqa: E402

GiB = 2 ** 30
WORKLOADS = ["single_decode", "long_prefill", "batch_decode", "continuous", "pressure"]


def load_trace(d, w):
    z = np.load(f"{d}/trace_{w}.npz")
    lens, writes = z["lens"], z["writes"]
    off = np.concatenate([[0], np.cumsum(lens)])
    steps = [json.loads(l) for l in open(f"{d}/steps_{w}.jsonl")]
    return [(writes[off[i]:off[i + 1]], steps[i]["exec_ms"], steps[i]["step_ms"], steps[i].get("prefill_tokens", 1) == 0)
            for i in range(len(lens))]


def mid_steps(wname, tr):
    """Steps that get a challenge while their forward writes KV: index -> cheat (None, "zero", "layers")."""
    n = [w.shape[0] for w, _, _, _ in tr]
    half = len(tr) // 2
    out = {}
    if wname == "long_prefill":
        out[1] = None                                             # the second 8,192-token chunk
        out[3] = "layers"                                         # runs as if 4 layers further, states that
        out[5] = "reply"                                          # runs with the true gate, states another one
    if wname in ("continuous", "pressure"):
        dec = next(i for i in range(half, len(tr)) if tr[i][3])
        out[dec] = None                                           # a decode step
        big = next((i for i in range(half, len(tr)) if n[i] >= 1024 and i != dec), None)
        if big is not None:
            out[big] = "zero" if wname == "pressure" else None    # a prefill step; in pressure, the cheat
    return out


def pieces_for(n):
    """GEMMs cut so that no kernel between two gates runs much over ~0.1 ms (measured in runs/pause_graph)."""
    return prover.act_pieces(n)


class ActOracle:
    """Replays a commit's stand-in forward (up to a gate) for workspace attribution; stands in for the inference
    replay inside a ZK proof. Uses the start of the pad as scratch and gives the pad its filler back afterwards."""

    def __init__(self, img):
        self.img, self.cache, self.dirty = img, {}, 0

    def __call__(self, t, n, stop):
        key = (t, n, stop)
        if key not in self.cache:
            end = prover.act_layout(n, prover.act_pieces(n))["end"]
            if len(self.cache) >= 3:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = self.img.act_replay(t, n, stop, self.img.pad[:end])
            self.dirty = max(self.dirty, end)
        return self.cache[key]

    def restore(self):
        if self.dirty:
            img = self.img
            b3k.ext().fill(img.pad.data_ptr(), self.dirty, 0, img.kt["pad"], b3k.TAG_BUF)
            torch.cuda.synchronize()
            self.dirty = 0
        self.cache = {}


META = ("led", "hid", "ckp")


def meta_targets(img):
    """Byte ranges of the prover's own buffers (option meta_chain) to aim elements at: entries and page tail of each."""
    P, mp = chal.PAGE, img.meta_pages
    return [("led", 0, img.led_bytes), ("led", img.led_bytes, mp["led"] * P),
            ("hid", 0, img.hid_bytes), ("hid", img.hid_bytes, mp["hid"] * P),
            ("ckp", 0, img.ck_bytes), ("ckp", img.ck_bytes, mp["ck"] * P)]


def read_payload(rd):
    """Bytes a read's opening carries: the chunk, paths, the ledger chunk, (KV digest, header) per opened slot,
    a record opening's output digest and header (the step message an element carries is counted apart)."""
    n = len(rd.get("chunk") or b"") + len(rd.get("ledger_chunk", b""))
    for k in ("path", "ledger_path", "record_path"):
        n += sum(len(x) for x in (rd.get(k) or []) if x is not None)
    n += 48 * len(rd.get("open", {}))
    if "hiddig" in rd:
        n += 32 + 16
    return n


def read_class(img, rd):
    if rd["kind"] not in META:
        return rd["kind"]
    body = dict(led=img.led_bytes, hid=img.hid_bytes, ckp=img.ck_bytes)[rd["kind"]]
    return rd["kind"] + ("" if rd["o"] < body else "_tail")


def targeted_evidence(img, ch, snap, targets, per_target):
    """Elements aimed at byte ranges of the new regions (random sampling reaches a 4 MiB region about once in 10
    challenges of 128 elements): found from the prover's checkpoints, opened like any other element. Built right after
    the random elements' evidence, before any verification (the replay oracle uses the pad as scratch)."""
    found = img.find_elements(ch, targets, per_target, seed=len(img.replies))
    picks = sorted({p for v in found.values() for p in v})
    ev = img.evidence(ch, b"", 0, snap, picks=picks) if picks else None
    return dict(targets=targets, found=found, picks=picks, ev=ev)


def verify_elements(pub, chrec, fkeys, elements, labinfo, inflight):
    """Every element against the challenge record built from the witness's log and the witness's chain."""
    stats, ok, bad = {}, 0, []
    for el in elements:
        try:
            verify.verify_element(pub, chrec, fkeys, el, stats, WIT.chain, labinfo, inflight, act_oracle=ORACLE)
            ok += 1
        except verify.Reject as e:
            bad.append((el["lane"], el["seg"], str(e)))
    if ORACLE is not None:
        ORACLE.restore()
    return ok, bad, stats


def witness_view(img, cid, ch, ev, log, tag):
    """What the verifier does before any element: the witness's record of the challenge, the sample check (the
    elements must be the witness's draw), the challenge record (witness fields; slot lists checked against the
    schedule commitments), the labels. Returns (wrec, chrec, labinfo, info)."""
    pub = img.proof_view()
    wrec = WIT.record(cid)
    info = dict(cid=cid, witness_response_ms=round(wrec["response_ms"], 3), sample_ok=True)
    try:
        verify.check_sample(pub, wrec, ev["elements"])
    except verify.Reject as e:
        info.update(sample_ok=False, sample_error=str(e))
        log(f"  challenge {tag}: SAMPLE REJECTED: {e}")
    # the commits the witness drew: each one's ledger and last-writer-map update, checked on its own
    t1 = time.time()
    ops = [img.transition_opening(u) for u in witness.draw_commits(wrec["t_prev"], wrec["t"])]
    tr_bad = []
    try:
        verify.check_transitions(pub, wrec, ops)
        for op in ops:
            try:
                verify.verify_transition(pub, op, WIT.chain, WIT.sched)
            except verify.Reject as e:
                tr_bad.append((op["t"], str(e)))
    except verify.Reject as e:
        tr_bad.append((None, str(e)))
    info.update(transitions=len(ops), transitions_rejected=tr_bad, transitions_s=round(time.time() - t1, 2),
                transition_bytes=len(pickle.dumps(ops)), transition_tokens=int(sum(op["n"] for op in ops)))
    LAST_OPS.clear()
    LAST_OPS[cid] = ops
    if tr_bad:
        log(f"  challenge {tag}: TRANSITIONS REJECTED: {tr_bad[:3]}")
    try:
        chrec = verify.challenge_record(pub, wrec, ch, WIT.chain, WIT.sched)
    except verify.Reject as e:                         # nothing in this challenge can be checked
        info.update(record_rejected=str(e))
        log(f"  challenge {tag}: CHALLENGE RECORD REJECTED: {e}")
        return wrec, None, None, info
    # the prover's own slot counts by label (its array, not sent: the verifier labels each sampled slot itself)
    info["prover_label_counts"] = [ch["labels"].count(bytes([v])) for v in (0, 1, 2)] if "labels" in ch else None
    try:
        labinfo = verify.active_requests(pub, chrec, WIT.chain)
    except verify.Reject as e:
        labinfo = None
        info.update(labels_rejected=str(e))
        log(f"  challenge {tag}: LAST COMMIT'S RECORDS REJECTED: {e}")
    if img.meta_chain:                                 # the prover's own idea of the previous root, for the log
        info["prev_response_ok"] = ch.get("prev_response") == wrec["prev_response"]
    return wrec, chrec, labinfo, info


def run_targeted(img, ch, tev, fkeys, labinfo, inflight, log, label):
    """Verification of the aimed elements (targeted_evidence). ch: the challenge record built from the witness's log.
    These elements are chosen on purpose (a test of the rules on small regions), not drawn: no sample check."""
    targets, found, picks, ev = tev["targets"], tev["found"], tev["picks"], tev["ev"]
    out = dict(targets=[list(t) for t in targets], found={i: len(v) for i, v in found.items()}, elements=len(picks))
    if not picks:
        log(f"    targeted ({label}): no element reads these ranges")
        return out
    pub = img.proof_view()
    ok, bad, stats = verify_elements(pub, ch, fkeys, ev["elements"], labinfo, inflight)
    reasons, sizes, hits = {}, {}, {}
    for _, _, r in bad:
        reasons[r] = reasons.get(r, 0) + 1
    for el in ev["elements"]:
        for rd in el["reads"]:
            k = read_class(img, rd)
            sizes.setdefault(k, []).append(read_payload(rd))
            if rd["kind"] in META:
                hits[k] = hits.get(k, 0) + 1
    out.update(accepted=ok, rejected=len(bad), reasons=reasons, reads=stats, hits=hits,
               bytes_per_read={k: round(float(np.mean(v)), 1) for k, v in sizes.items()},
               bytes_per_read_max={k: int(max(v)) for k, v in sizes.items()})
    log(f"    targeted ({label}): {ok}/{len(picks)} elements accepted; reads in the new regions {hits}; checks {stats}"
        + (f"; reasons {reasons}" if reasons else "") + f"; opening bytes per read {out['bytes_per_read']}")
    return out


def run_mid(img, writes, tag, m, fkeys, log, cheat=None, dec=False):
    """A challenge during a step whose forward writes KV layer by layer: the forward parks at its next gate, the
    challenge runs alone, the reply states how many layers the step had written. dec: a decode step, which joins the
    pending batch (the batch's earlier steps are announced steps that have finished)."""
    n = writes.shape[0]
    est_ms = (0.059 * n + 10.6) * (1.0 if pieces_for(n) == 1 else 1.2)      # gated forward, runs/pause_graph
    ch, snap = img.step_with_pause(writes, None, delay_s=float(np.random.default_rng(n).uniform(0.2, 0.7)) *
                                   est_ms / 1e3, pieces=pieces_for(n), cheat_zero=cheat == "zero",
                                   cheat_gate=4000 if cheat == "layers" else 0, cheat_reply=4000 if cheat == "reply" else 0,
                                   kind=KIND, issue=WIT.issue, reply=WIT.reply, decode_only=dec)
    mark(f"{tag}: step with challenge")
    ev = img.evidence(ch, ch["nonce2"], m, snap)
    mark(f"{tag}: evidence")
    tev = targeted_evidence(img, ch, snap, meta_targets(img), TARGETED) if img.meta_chain else None
    pub = img.proof_view()
    t0 = time.time()
    wrec, chrec, labinfo, info = witness_view(img, ch["cid"], ch, ev, log, tag)
    inflight = chrec.get("inflight_set", set()) if chrec else set()
    ok, bad, stats = verify_elements(pub, chrec, fkeys, ev["elements"], labinfo, inflight) if chrec else \
        (0, [(el["lane"], el["seg"], info["record_rejected"]) for el in ev["elements"]], {})
    mark(f"{tag}: verification")
    reasons = {}
    for _, _, r in bad:
        reasons[r] = reasons.get(r, 0) + 1
    out = dict(tokens=n, announced=len(ch["announced"]), pieces=pieces_for(n), parked_gate=ch["parked_gate"],
               paused_layers=ch["paused_layers"],
               pause_ms=ch["pause_ms"], response_ms=ch["response_ms"], ms_chain=ch["ms_chain"], ms_step=ch["ms_step"],
               ms_records=ch["ms_records"], frozen=ch["frozen"], elements=m, accepted=ok, reasons=reasons, reads=stats,
               cheat=cheat, verify_s=round(time.time() - t0, 2), evidence_s=round(ev["seconds"], 2), **info)
    what = {None: "", "zero": " (CHEAT: slots zeroed before the forward)",
            "layers": " (CHEAT: challenge run and reply as if parked 4 layers later)",
            "reply": " (CHEAT: reply states a gate 4 layers later than the challenge used)"}[cheat]
    log(f"  challenge during step {tag}{what}: {n} tokens, step {len(ch['announced'])} of {len(ch['announced'])} announced "
        f"for commit {ch['t'] + 1}, GEMMs in {pieces_for(n)} piece(s); forward parked at gate "
        f"{ch['parked_gate']}, reply states gate {ch['gate']} ({ch['paused_layers']} layers) after {1e3 * ch['pause_ms']:.0f} µs, frozen {ch['frozen']}; "
        f"response {ch['response_ms']:.3f} ms (chain {ch['ms_chain']:.3f}; witness clock {info['witness_response_ms']:.3f}); "
        f"sample {'= draw' if info['sample_ok'] else 'REJECTED'}; commit updates "
        f"{info['transitions'] - len(info['transitions_rejected'])}/{info['transitions']} ok; {ok}/{m} elements accepted {stats}"
        + (f"; reasons {reasons}" if reasons else ""))
    if img.meta_chain and chrec:
        out["targeted"] = run_targeted(img, chrec, tev, fkeys, labinfo, inflight, log, f"new regions, during step {tag}")
    after_challenge(img, ch["t"], out, log)
    return out


KIND = "lane128"
LAST_OPS = {}         # the last challenge's commit-update openings (reused for the evidence file)
ORACLE = None
WIT = None            # the witness: created after the micro benchmark, from then on every protocol challenge goes through it
TARGETED = 3          # meta_chain: elements aimed at each byte range of the new regions, per challenge
WATCH = None                 # --watch: device memory after setup (devmem.Watch)


def mark(tag):
    if WATCH is not None:
        WATCH.mark(tag)


def after_challenge(img, T, out, log):
    """Every commit checked (v1): the prover drops what no later proof needs, and reports what it keeps."""
    before = img.history_bytes()
    img.prune(T)
    after = img.history_bytes()
    out["history"] = dict(before_prune=before, after_prune=after)
    log(f"    prover's history: {before['bytes'] / 1e6:.1f} MB ({before['commits_kept']} commits) before pruning, "
        f"{after['bytes'] / 1e6:.1f} MB ({after['commits_kept']} commits) after; of it the per-slot table "
        f"{after['slot_table'] / 1e6:.1f} MB")


def run_challenge(img, tag, m, fkeys, log, targets=None, pre_final=None):
    """Time read-only and full challenges, then evidence for m elements and their verification.
    meta_chain: also elements aimed at the new regions (targets: byte ranges; default all of them); pre_final: a
    cheat applied right before the final challenge (the checkpoint buffers swap at every challenge)."""
    out = {}
    for mode in (0, 1):
        ts = []
        for i in range(5):
            torch.cuda.synchronize()
            time.sleep(0.01)
            c = img.challenge(f"{tag}-{mode}-{i}".encode(), mode, KIND, protocol=False)   # timing only
            ts.append(c["ms_chain"])
        out[f"ms_mode{mode}"] = sorted(ts)[2]
    if pre_final is not None:
        pre_final()
    cid, nonce = WIT.issue()                                   # the protocol challenge: nonce from the witness
    ch = img.challenge(nonce, 1, KIND, cid=cid, reply=WIT.reply)   # the reply is bound, then the witness draws
    nonce2 = ch["nonce2"]
    out.update(ms_chain=ch["ms_chain"], ms_response=ch["ms_response"], announced=len(ch["announced"]))
    mark(f"{tag}: challenges")
    ev = img.evidence(ch, nonce2, m)
    mark(f"{tag}: evidence")
    tev = targeted_evidence(img, ch, None, targets or meta_targets(img), TARGETED) if img.meta_chain else None
    pub = img.proof_view()
    verify.verify_setup(pub)
    t0 = time.time()
    wrec, chrec, labinfo, info = witness_view(img, cid, ch, ev, log, tag)
    out.update(info)
    inflight = chrec.get("inflight_set", frozenset()) if chrec else frozenset()
    ok, bad, stats = verify_elements(pub, chrec, fkeys, ev["elements"], labinfo, inflight) if chrec else \
        (0, [(el["lane"], el["seg"], info["record_rejected"]) for el in ev["elements"]], {})
    mark(f"{tag}: verification")
    out.update(elements=m, accepted=ok, rejected=bad, reads=stats, evidence_s=round(ev["seconds"], 2),
               verify_s=round(time.time() - t0, 2), evidence_bytes=len(pickle.dumps(ev["elements"])),
               bytes_read=img.chal.bytes_read())
    gb = img.chal.bytes_read() / 1e9
    log(f"  challenge {tag}" + (f" ({out['announced']} batched steps announced, gate -1)" if out["announced"] else "") +
        f": read-only {out['ms_mode0']:.3f} ms ({100 * gb / out['ms_mode0'] / 3.9:.1f}% of 3.9 TB/s), "
        f"full {out['ms_mode1']:.3f} ms ({100 * gb / out['ms_mode1'] / 3.9:.1f}%), response hash {ch['ms_response']:.3f} ms; "
        f"witness clock {info['witness_response_ms']:.3f} ms; sample {'= draw' if info['sample_ok'] else 'REJECTED'}; "
        f"commit updates {info['transitions'] - len(info['transitions_rejected'])}/{info['transitions']} ok "
        f"({info['transition_tokens']} tokens, {info['transition_bytes'] / 1e6:.2f} MB, {info['transitions_s']} s); "
        f"{ok}/{m} elements accepted {stats}; prover's own KV slot count headroom/active/inactive (not verified) {out['prover_label_counts']}; evidence {out['evidence_s']} s, {out['evidence_bytes'] / 1e6:.1f} MB; verify {out['verify_s']} s"
        + (f"; REJECTED {bad[:3]}" if bad else ""))
    if img.meta_chain and chrec:
        out["targeted"] = run_targeted(img, chrec, tev, fkeys, labinfo, inflight, log,
                                       "new regions" if targets is None else "cheated ranges")
    after_challenge(img, ch["t"], out, log)
    return out, ch, ev, dict(cid=cid, wrec=wrec, chrec=chrec, labinfo=labinfo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--trace", default=None, help="vLLM trace folder (default results/vllm_trace)")
    ap.add_argument("--workspace-gib", type=float, default=1.45)
    ap.add_argument("--elements", type=int, default=16)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-weights", action="store_true")
    ap.add_argument("--C", type=int, default=1)
    ap.add_argument("--mid", type=int, default=0, help="challenges during steps that write KV (long prefill, continuous, pressure)")
    ap.add_argument("--batch", type=int, default=0, help="commit decode steps k at a time")
    ap.add_argument("--kind", default="lane128", choices=["lane128", "kb"], help="challenge: 128-byte reads or 1 KiB reads")
    ap.add_argument("--ws-chain", action="store_true", help="challenge the activation workspace as it is; attribute reads offline")
    ap.add_argument("--meta-chain", action="store_true", help="challenge the ledger, the output-digest array and the "
                    "previous challenge's checkpoints (double-buffered)")
    ap.add_argument("--targeted", type=int, default=3, help="meta-chain: elements aimed at each part of the new regions")
    ap.add_argument("--margin-mib", type=float, default=160, help="free memory the pad leaves (MiB; default 160 as before)")
    ap.add_argument("--watch", action="store_true", help="record every device allocation after setup (alloc_report.json)")
    ap.add_argument("--prealloc", action="store_true", help="allocation-free serving: everything allocated or loaded before "
                    "the pad is sized (prover.Image(prealloc=True)); without --batch no staging buffer")
    ap.add_argument("--limits", action="store_true", help="set the stack / printf FIFO / malloc heap limits explicitly first")
    ap.add_argument("--stack-bytes", type=int, default=0, help="with --limits: this per-thread stack instead of 1 KiB")
    ap.add_argument("--cheat-ctx", default=None, help="CHEAT: inflate the CUDA context before the pad is sized: "
                    "devarray:MiB (module with a __device__ array) or stack:MiB (larger stack limit)")
    ap.add_argument("--account-profile", default="auto", help="account check: a profile in account.PROFILES; auto "
                    "(default): the one measured for this run's configuration (account.select); none: no check. A named "
                    "profile must have been measured for this run's configuration (account.mismatch), or the run stops")
    ap.add_argument("--profile-mismatch-test", action="store_true", help="a test of the account check: allow a named "
                    "profile measured for another configuration (the row records the differences)")
    ap.add_argument("--expect-remainder-mib", type=float, default=None, help="account check: expected remainder (overrides the profile)")
    ap.add_argument("--account-tol-mib", type=float, default=None, help="account check: tolerance (overrides the profile)")
    ap.add_argument("--setup-only", action="store_true", help="stop after setup and the account check")
    ap.add_argument("--evidence-window", type=int, default=0, metavar="K", help="the evidence file is of a challenge "
                    "after K more pressure steps (default: of the pressure challenge itself)")
    a = ap.parse_args()
    if a.trace is None:
        import paths
        a.trace = paths.trace_dir()
    global KIND, ORACLE, TARGETED, WIT, WATCH
    KIND = a.kind
    TARGETED = a.targeted
    os.makedirs(a.out, exist_ok=True)
    logf = open(f"{a.out}/log.txt", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    st = json.load(open(f"{a.trace}/startup.json"))
    nblocks = st["kv"]["num_blocks"]
    keys = prover.Keys(b"prover secret (harness)", b"verifier secret (harness)")
    fkeys = dict(kvfill=keys.kvfill, pad=keys.pad)
    limits = None
    if a.limits:
        limits = dict(devmem.FIXED_LIMITS)
        if a.stack_bytes:
            limits[devmem.CU_LIMIT_STACK_SIZE] = a.stack_bytes
    hook = None
    if a.cheat_ctx:
        import cheat_ctx
        hook = cheat_ctx.hook(a.cheat_ctx)
    stage_rows = 0 if (a.prealloc and not a.batch) else 2048
    # the account check's profile, fixed before setup: the one measured for this run's own configuration (a named one
    # must match it; the final run of results/harness/final was checked against a profile without its staging buffer
    # and meta-chain buffers)
    cfg = account.config_of(rowmeta.gpu().get("gpu"), nblocks, int(a.workspace_gib * GiB), not a.no_weights, a.C,
                            a.prealloc, a.stack_bytes if (a.limits and a.stack_bytes) else
                            devmem.FIXED_LIMITS[devmem.CU_LIMIT_STACK_SIZE], int(a.margin_mib * 2 ** 20),
                            a.ws_chain and a.workspace_gib > 0, stage_rows > 0, a.meta_chain)
    prof_name, prof_mm = None, {}
    if a.account_profile == "auto":
        prof_name = account.select(cfg)
        if prof_name is None and a.expect_remainder_mib is None:
            log(f"account check: no profile measured for this configuration {cfg}; no check")
    elif a.account_profile not in (None, "none"):
        if a.account_profile not in account.PROFILES:
            sys.exit(f"account check: no profile {a.account_profile!r} in account.PROFILES")
        prof_name, prof_mm = a.account_profile, account.mismatch(a.account_profile, cfg)
        if prof_mm and not a.profile_mismatch_test:
            sys.exit(f"account check: profile {prof_name} was measured for another configuration (profile's, this "
                     f"run's): {prof_mm}. Use --account-profile auto (here: {account.select(cfg)}), or "
                     f"--profile-mismatch-test for a test of the check itself")
    img = prover.Image(nblocks, keys, int(a.workspace_gib * GiB), margin_bytes=int(a.margin_mib * 2 ** 20),
                       load_weights=not a.no_weights, C=a.C, ws_chain=a.ws_chain, meta_chain=a.meta_chain,
                       prealloc=a.prealloc, limits=limits, stage_rows=stage_rows, pre_pad_hook=hook)
    ORACLE = ActOracle(img) if img.ws_chain else None
    acc = img.account()
    if a.watch:
        WATCH = devmem.Watch(history=True)
        prover.WATCH = WATCH
        base = WATCH.start("setup end")
        log(f"watch: setup end: CUDA free {base['cuda_free'] / 2**20:.1f} MiB, PyTorch reserved {base['torch_reserved'] / 2**20:.1f} MiB "
            f"(allocated {base['torch_allocated'] / 2**20:.1f}), outside PyTorch {base['nontorch'] / 2**20:.1f} MiB, "
            f"cudaMalloc calls so far {base['device_allocs']}; module loading {devmem.module_loading()}, limits {devmem.get_limits()}")
    log(f"image: setup {img.t_setup:.0f} s (weights {img.t_weights:.0f} s); {len(img.weights)} weight tensors; "
        f"KV {nblocks} blocks = {img.kv.numel() / GiB:.2f} GiB; pad {img.pad.numel() / GiB:.2f} GiB; covered "
        f"{acc['covered'] / GiB:.2f} GiB of {acc['cuda_total'] / GiB:.2f} (CUDA) / {acc['nvml_total'] / GiB:.2f} (NVML)")
    log(f"  account (bytes): covered {acc['covered']}, pad {acc['covered_pad']}, CUDA free {acc['cuda_free']}, NVML used "
        f"{acc['nvml_used']}, torch reserved {acc['torch_reserved']}, allocated {acc['torch_allocated']}, pages {img.npages}"
        + (f"; meta regions: ledger {acc['covered_led']}, digests {acc['covered_hid']}, previous checkpoints "
           f"{acc['covered_ckp']}; checkpoint buffer being written (not challenged) {acc['ck_cur_uncovered']}; "
           f"meta allocation {acc['meta_alloc_bytes']} (alignment waste {acc['meta_align_waste']})" if img.meta_chain else ""))
    res = dict(batch=a.batch, account=acc, nblocks=nblocks, workspace=int(a.workspace_gib * GiB), workloads={}, challenges={})
    # memory at the end of setup, and the account check (public inputs only: NVML total, layout pages, expected)
    ss, ps = img.setup_state, img.pre_pad_state
    covered = img.npages * chal.PAGE
    mem = dict(module_loading=devmem.module_loading(), limits=devmem.get_limits(), prealloc=img.prealloc,
               margin=img.margin_bytes, pad_rounding=img.pad_rounding, pad=img.pad.numel(), covered=covered,
               nvml_total=ss["nvml_total"], cuda_total=ss["cuda_total"], nvml_reserve=ss["nvml_reserve"],
               context=ss["nontorch"], torch_reserved=ss["torch_reserved"], torch_allocated=ss["torch_allocated"],
               torch_outside_layout=ss["torch_reserved"] - covered, allocator_slack=ss["torch_reserved"] - ss["torch_allocated"],
               free=ss["cuda_free"], remainder=ss["nvml_total"] - covered, cudamalloc_setup=ss["device_allocs"],
               before_pad=dict(free=ps["cuda_free"], context=ps["nontorch"], torch_reserved=ps["torch_reserved"]),
               warm=getattr(img, "warm", None), cheat_ctx=getattr(img, "cheat_ctx", None))
    res["memory"] = mem
    M_ = 2 ** 20
    log(f"memory at setup end (MiB): NVML total {mem['nvml_total'] / M_:.1f} = challenged {covered / M_:.1f} (pad {mem['pad'] / M_:.1f}) "
        f"+ remainder {mem['remainder'] / M_:.1f}: NVML reserve {mem['nvml_reserve'] / M_:.1f}, CUDA context and libraries "
        f"{mem['context'] / M_:.1f}, PyTorch outside the layout {mem['torch_outside_layout'] / M_:.1f} (of it allocator slack "
        f"{mem['allocator_slack'] / M_:.1f}), free {mem['free'] / M_:.1f} (margin {mem['margin'] / M_:.1f} + pad rounding "
        f"{mem['pad_rounding'] / M_:.1f}); module loading {mem['module_loading']}, limits {mem['limits']}, prealloc {img.prealloc}"
        + (f"; CHEAT {mem['cheat_ctx']}" if mem["cheat_ctx"] else ""))
    prof = account.PROFILES[prof_name] if prof_name else None
    if prof is not None or a.expect_remainder_mib is not None:
        if a.expect_remainder_mib is not None:
            exp = int(a.expect_remainder_mib * M_)
        else:
            exp = account.expected_remainder(prof["nvml_reserve"], prof["context_floor"], prof["declared"], prof["margin"],
                                             G=img.G, rounding=prof.get("rounding", "worst"))
        tol = int(a.account_tol_mib * M_) if a.account_tol_mib is not None else int(prof["tolerance"])
        pub = img.proof_view()
        chk = account.check_account(mem["nvml_total"], account.challenged_bytes(pub), exp, tol)
        chk.update(profile=prof_name, config=cfg)
        if prof_mm:
            chk["profile_mismatch"] = {k: list(v) for k, v in prof_mm.items()}      # --profile-mismatch-test
        res["account_check"] = chk
        log(account.describe(chk) + (f" [profile {prof_name}" + (f", MEASURED FOR ANOTHER CONFIGURATION {prof_mm}"
                                                                if prof_mm else "") + "]" if prof_name else ""))
    if a.setup_only:
        res["meta"] = rowmeta.meta(__file__, extra_files=rowmeta.src_files())
        json.dump(res, open(f"{a.out}/results.json", "w"), indent=1, default=lambda o: o.hex() if isinstance(o, bytes) else str(o))
        log("done (setup only)")
        return
    # micro: commit cost by step size (records kernel), median of 20
    micro = {}
    for n in (1, 8, 32, 128, 512, 2048, 8192):
        slots = np.random.default_rng(n).choice(img.nslots, n, replace=False)
        w = np.stack([np.zeros(n, np.int64), np.arange(n), slots], 1)
        ts = [img.step(w) for _ in range(20)]
        micro[n] = sorted(ts)[10]
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(20):
        e0.record(); img.ledger_root_now(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    micro["ledger_root_only"] = sorted(ts)[10]
    res["micro_commit_ms"] = micro
    log(f"commit per step (GPU records kernel), ms by tokens: {micro}")
    mark("micro steps")
    # restart from the setup state: the micro steps wrote random slots
    img.reset_online()
    img.set_batching(a.batch)
    b3k.ext().fill(img.kv.data_ptr(), img.kv.numel(), 0, img.kt["kvfill"], b3k.TAG_KV)
    WIT = witness.Witness(b"witness secret (harness)", img.chainlog[0], m=a.elements, kind=KIND)   # every commit checked
    img.link = WIT                                            # from here on: R_t and S_{t,j} go to the witness
    mark("reset after micro steps")
    for wname in WORKLOADS:
        tr = load_trace(a.trace, wname)
        if a.quick:
            tr = tr[:200]
        cm, ex, sm = [], [], []
        t0 = time.time()
        img.host_s = 0.0
        mids = mid_steps(wname, tr) if a.mid else {}
        for k_, (writes, exec_ms, step_ms, dec) in enumerate(tr):
            if k_ in mids:
                o_ = run_mid(img, writes, f"{wname}_step{k_}", a.elements, fkeys, log, cheat=mids[k_], dec=dec)
                res["challenges"][f"{wname}_step{k_}" + (f"_cheat_{mids[k_]}" if mids[k_] else "")] = o_
                cm.append(o_["ms_records"])
                ex.append(exec_ms)
                sm.append(step_ms)
                continue
            cm.append(img.step(writes, dec))
            ex.append(exec_ms)
            sm.append(step_ms)
        tok = int(sum(w.shape[0] for w, _, _, _ in tr))
        h_s = img.host_s
        r = dict(steps=len(tr), tokens=tok, commit_ms=float(sum(cm)), vllm_exec_ms=float(sum(ex)), vllm_step_ms=float(sum(sm)),
                 host_ms=1e3 * h_s,
                 overhead_vs_exec=float(sum(cm) / sum(ex)), overhead_vs_step=float(sum(cm) / sum(sm)),
                 commit_ms_max=float(max(cm)), replay_s=time.time() - t0)
        res["workloads"][wname] = r
        mark(f"{wname}: replay")
        log(f"{wname}: {len(tr)} steps, {tok} tokens: commitments {r['commit_ms']:.1f} ms = {100 * r['overhead_vs_exec']:.3f}% "
            f"of vLLM's execute time ({r['vllm_exec_ms'] / 1e3:.1f} s), {100 * r['overhead_vs_step']:.3f}% of its step time; "
            f"max {r['commit_ms_max']:.3f} ms per step; host side (digests to host, step hash, chain, logs) {r['host_ms']:.1f} ms")
        nz = int(np.count_nonzero(img.ledger.cpu().numpy().any(1))) if img.prealloc else int((img.ledger != 0).any(1).sum())
        log(f"  ledger: {nz} of {img.nslots} slots hold records, {img.nslots - nz} filler")
        out, ch, ev, v = run_challenge(img, wname, a.elements, fkeys, log)
        res["challenges"][wname] = out
        if wname == "pressure" and a.evidence_window:
            # the evidence file's challenge: K more steps of the trace on the now full KV pool, then a challenge (a
            # window of K steps, as in serving with about one challenge a second, not the replay's 200 or more)
            full = load_trace(a.trace, wname)
            for writes, _, _, dec in full[len(tr):len(tr) + a.evidence_window]:
                img.step(writes, dec)
            out, ch, ev, v = run_challenge(img, f"{wname}_window", a.elements, fkeys, log)
            res["challenges"][f"{wname}_window"] = out
        if wname == "pressure":
            # everything the offline verifier needs (verify_offline.py): the public record, the witness's log sealed
            # as witness_proc.worker seals its file (its receipt in a file apart: the verifier gets it from the
            # witness), which challenge, the prover's openings behind the witness's commitments, the elements (the
            # verifier's own filler keys are stored alongside for this test). JSON with hex bytes, gzip; no pickle
            extras = {k: ch[k] for k in ("last_step", "inflight_slots", "announced", "head") if k in ch}
            ops = LAST_OPS[v["cid"]]
            # public: what an untrusted verifier sees; private: the proof's inputs (keys, openings, every byte read)
            verify.check_public(img.public(), WIT.log())
            sealed, receipt = witness_log.seal(WIT.entries)
            efile = f"{a.out}/evidence_{wname}.json.gz"
            raw = verify_offline.save(efile, v["cid"], img.public(), sealed,
                                      dict(img.private_inputs(), openings=extras, transitions=ops, evidence=ev), fkeys)
            with open(f"{a.out}/evidence_{wname}.receipt", "w") as f:
                f.write(receipt + "\n")
            res["evidence_file"] = dict(file=os.path.basename(efile), bytes=os.path.getsize(efile), json_bytes=raw,
                                        cid=v["cid"], receipt=receipt, log_lines=len(WIT.entries) + 1)
            log(f"  evidence file {os.path.basename(efile)}: {os.path.getsize(efile) / 1e6:.2f} MB (JSON "
                f"{raw / 1e6:.2f} MB), challenge {v['cid']}, witness log {len(WIT.entries) + 1} lines, receipt {receipt}")
    # cheating provers: each touches its own memory, gives the best evidence it can, and is undone afterwards
    res["cheats"] = {}
    kv3 = img.kv.view(prover.L, img.nslots, prover.SLOT)

    def cheat(name, tag, targets=None, pre_final=None):
        out, ch, ev, v = run_challenge(img, tag, a.elements, fkeys, log, targets=targets, pre_final=pre_final)
        reasons = {}
        for _, _, r in out["rejected"]:
            reasons[r] = reasons.get(r, 0) + 1
        out["reasons"] = reasons
        tg = out.get("targeted")
        if out.get("transitions_rejected"):
            out["challenge_rejected"] = "commit update: " + out["transitions_rejected"][0][1]
        log(f"    {name}: " + (f"CHALLENGE REJECTED ({out['challenge_rejected']}); " if out.get("challenge_rejected") else "")
            + f"rejected {len(out['rejected'])}/{a.elements}, reasons {reasons}"
            + (f"; aimed at the {'cheated ranges' if targets else 'new regions'}: rejected {tg.get('rejected', 0)}/"
               f"{tg['elements']}, reasons {tg.get('reasons', {})}" if tg else ""))
        res["cheats"][name] = out
        mark(f"cheat {name}")
        return ch, ev, v

    def sample_cheats(ch, ev, v):
        """The prover chooses what gets checked, under a real cheat (the pad's first quarter overwritten): it drops
        the drawn elements that fail, swaps them for elements that pass, or opens a sample of its own draw. Each
        version's elements pass one by one; only the sample check can catch it."""
        pub, inf = img.proof_view(), v["chrec"].get("inflight_set", frozenset())
        # the cheater's spare elements, opened while memory still holds what the challenge read (verification replays
        # use the pad's start as scratch)
        alt = img.evidence(ch, b"a draw the prover chose", 4 * a.elements)
        _, bad, _ = verify_elements(pub, v["chrec"], fkeys, ev["elements"], v["labinfo"], inf)
        badset = {(l_, s_) for l_, s_, _ in bad}
        _, abad, _ = verify_elements(pub, v["chrec"], fkeys, alt["elements"], v["labinfo"], inf)
        abadset = {(l_, s_) for l_, s_, _ in abad}
        good = [el for el in alt["elements"] if (el["lane"], el["seg"]) not in abadset]
        it = iter(good)
        versions = dict(failing_elements_dropped=[el for el in ev["elements"] if (el["lane"], el["seg"]) not in badset],
                        failing_elements_swapped_for_passing=[next(it) if (el["lane"], el["seg"]) in badset else el
                                                             for el in ev["elements"]],
                        own_draw=good[len(badset):len(badset) + a.elements])
        res["sample_cheats"] = dict(drawn_rejected=len(bad))
        for name, els in versions.items():
            ok_, bad_, _ = verify_elements(pub, v["chrec"], fkeys, els, v["labinfo"], inf)
            try:
                verify.check_sample(pub, v["wrec"], els)
                verdict = "accepted"
            except verify.Reject as e:
                verdict = f"rejected ({e})"
            res["sample_cheats"][name] = dict(elements=len(els), elements_accepted=ok_, sample_check=verdict)
            log(f"    sample cheat {name}: {ok_}/{len(els)} elements accepted one by one; sample check {verdict}")

        mark(f"cheat {name}")

    # with --prealloc the cheats allocate nothing either: index tensors in the prover's per-step buffers (idle between
    # steps), gathers through 16 MiB of scratch in the step output rows (idle as well), saved data on the host
    def idx(slots, region):
        if not img.prealloc:
            return torch.from_numpy(slots).cuda()
        t = img.pw.view(-1)[region * 2048:region * 2048 + len(slots)]
        t.copy_(torch.from_numpy(np.ascontiguousarray(slots, dtype=np.int64)))
        return t

    def scr_kv():
        return img._scratch(0, prover.L * 64 * prover.SLOT).view(prover.L, 64, prover.SLOT)

    def scr_rows(k):
        return img._scratch(16 << 20, k * 32).view(torch.int32).view(k, 8)

    def gather_rows(t, st):
        if not img.prealloc:
            return t[st].clone()
        return torch.index_select(t, 0, st, out=scr_rows(len(st))).cpu()

    def put_rows(t, st, rows):
        if not img.prealloc:
            t[st] = rows
            return
        sc = scr_rows(len(st))
        sc.copy_(rows)
        t.index_copy_(0, st, sc)

    def save(slots):
        st = idx(slots, 0)
        if img.prealloc:
            kv = torch.cat([torch.index_select(kv3, 1, st[c:c + 64], out=scr_kv()[:, :len(st[c:c + 64])]).cpu()
                            for c in range(0, len(slots), 64)], 1)
        else:
            kv = torch.cat([kv3[:, st[c:c + 64]].cpu() for c in range(0, len(slots), 64)], 1)
        return dict(st=st, kv=kv, led=gather_rows(img.ledger, st), hid=gather_rows(img.hiddig, st),
                    lt=img.last_t[slots].copy(), li=img.last_i[slots].copy(), slots=slots,
                    tab=(img.slot_kvd[slots].copy(), img.slot_hid[slots].copy(), img.slot_rp[slots].copy(),
                         img.slot_step[slots].copy()))

    def restore(sv):
        st = sv["st"]
        for c in range(0, len(st), 64):
            if img.prealloc:
                sc = scr_kv()[:, :len(st[c:c + 64])]
                sc.copy_(sv["kv"][:, c:c + 64])
                kv3.index_copy_(1, st[c:c + 64], sc)
            else:
                kv3[:, st[c:c + 64]] = sv["kv"][:, c:c + 64].cuda()
        put_rows(img.ledger, st, sv["led"]); put_rows(img.hiddig, st, sv["hid"])
        img.last_t[sv["slots"]] = sv["lt"]; img.last_i[sv["slots"]] = sv["li"]
        img.slot_kvd[sv["slots"]], img.slot_hid[sv["slots"]], img.slot_rp[sv["slots"]], img.slot_step[sv["slots"]] = sv["tab"]
    perm = np.random.default_rng(7).permutation(img.nslots)
    # (1) KV rewritten in 2,048 slots and fresh records put into the ledger, but never chained online. Best evidence:
    #     the true new header, the record spliced into the step list it claims (that list's chained hash then differs)
    # it leaves alone the step logs later proofs open: from the last challenge's T (the next commit update's previous
    # state) on
    sl = np.array([s_ for s_ in perm if img.last_t[s_] < img.pruned_to][:2048])
    sv = save(sl)
    dm_save = {}
    st_t = idx(sl, 1)
    b3k.ext().fill_rows(img.kv.data_ptr(), img.layer_bytes, prover.L, prover.SLOT, st_t, img.kt["sim"], 0xBAD2, 0)
    if img.prealloc:
        hdr_req = img.preq[:2048].fill_(7)
        img.commit(hdr_req, torch.arange(2048, out=img.ppos[:2048]), hdr_req, st_t, 2048)
    else:
        hdr_req = torch.full((2048,), 7, dtype=torch.int32, device="cuda")
        img.commit(hdr_req, torch.arange(2048, device="cuda"), hdr_req, st_t, 2048)
    newrec = img.rec[:2048].cpu().numpy().tobytes()
    # the record contents a read opens: the new KV digest, output digest and header (slot table)
    img.slot_kvd[sl] = img.kvd[:2048].cpu().numpy().view(np.uint8).reshape(-1, 32)
    img.slot_hid[sl] = gather_rows(img.hiddig, st_t).cpu().numpy().view(np.uint8).reshape(-1, 32)
    img.slot_rp[sl] = np.stack([np.full(len(sl), 7), np.arange(len(sl))], 1)
    for j, s_ in enumerate(sl):
        t_, i_ = int(img.last_t[s_]), int(img.last_i[s_])
        if t_ == 0 or t_ not in img.dmsg:              # (every commit checked: older step lists are gone)
            continue
        if t_ not in dm_save:
            dm_save[t_] = (img.dmsg[t_], img.wlog[t_].copy())
        m_ = bytearray(img.dmsg[t_]); m_[32 * i_:32 * i_ + 32] = newrec[32 * j:32 * j + 32]; img.dmsg[t_] = bytes(m_)
        w_ = img.wlog[t_].copy(); w_[i_] = (7, j, s_); img.wlog[t_] = w_
    tok_save = prover.TOKEN_OVERRIDE.copy()
    for j, s_ in enumerate(sl):
        prover.TOKEN_OVERRIDE[(7, j)] = 7
    torch.cuda.synchronize()
    cheat("records_not_chained_2048_slots", "cheat_unchained")
    restore(sv)
    for t_, (m_, w_) in dm_save.items():
        img.dmsg[t_], img.wlog[t_] = m_, w_
    prover.TOKEN_OVERRIDE.clear(); prover.TOKEN_OVERRIDE.update(tok_save)
    # (2) one record claimed in two slots: 2,048 slots get another slot's KV rows, ledger entry and output digest;
    #     best evidence: the copied record's true write (its header names the source slot)
    rest = np.setdiff1d(perm, sl, assume_unique=True)
    src, dst = rest[:2048], rest[2048:4096]
    sv = save(dst)
    s_t, d_t = idx(src, 1), idx(dst, 2)
    for c in range(0, 2048, 64):
        if img.prealloc:
            kv3.index_copy_(1, d_t[c:c + 64], torch.index_select(kv3, 1, s_t[c:c + 64], out=scr_kv()))
        else:
            kv3[:, d_t[c:c + 64]] = kv3[:, s_t[c:c + 64]]
    if img.prealloc:
        img.ledger.index_copy_(0, d_t, torch.index_select(img.ledger, 0, s_t, out=scr_rows(2048)))
        img.hiddig.index_copy_(0, d_t, torch.index_select(img.hiddig, 0, s_t, out=scr_rows(2048)))
    else:
        img.ledger[d_t] = img.ledger[s_t]; img.hiddig[d_t] = img.hiddig[s_t]
    img.last_t[dst] = img.last_t[src]; img.last_i[dst] = img.last_i[src]
    img.slot_kvd[dst], img.slot_hid[dst], img.slot_rp[dst], img.slot_step[dst] = \
        img.slot_kvd[src], img.slot_hid[src], img.slot_rp[src], img.slot_step[src]
    cheat("record_in_two_slots_2048", "cheat_duplicate")
    restore(sv)
    # (3) KV rewritten in 2,048 slots without new records (the ledger still names the old ones)
    sl = rest[4096:6144]
    sv = save(sl)
    b3k.ext().fill_rows(img.kv.data_ptr(), img.layer_bytes, prover.L, prover.SLOT, idx(sl, 1), img.kt["sim"], 0xBAD, 0)
    cheat("uncommitted_2048_slots", "cheat_uncommitted")
    restore(sv)
    # (4) a quarter of the pad holds other data
    q = img.pad.numel() // 4
    img.pad[:q].zero_()
    ch_p, ev_p, v_p = cheat("pad_quarter_overwritten", "cheat_pad")
    img.pad[:q].zero_()                                        # the replay oracle's scratch gave part of it filler back
    sample_cheats(ch_p, ev_p, v_p)
    b3k.ext().fill(img.pad.data_ptr(), img.pad.numel(), 0, img.kt["pad"], b3k.TAG_BUF)
    # (5b) data hidden in the never-written part of the activation workspace (800 MB: ~3,200 tokens of KV)
    # (5c) data hidden over stale activations of earlier steps (200 MB)
    if img.ws_chain:
        ws = img.workspace
        lo, hi = 600 << 20, 1400 << 20
        assert prover.act_layout(8192, prover.act_pieces(8192))["end"] <= lo and hi <= ws.numel()
        b3k.ext().fill(ws.data_ptr() + lo, hi - lo, 0, img.kt["sim"], 0xBAD)
        cheat("workspace_hidden_800MB_unused_part", "cheat_act_unused")
        b3k.ext().fill(ws.data_ptr() + lo, hi - lo, lo, img.kt["pad"] if img.prealloc else b3k.key_tensor(img.keys.pad), b3k.TAG_ACT)
        lo2, hi2 = 100 << 20, 300 << 20
        keep = ws[lo2:hi2].cpu()
        b3k.ext().fill(ws.data_ptr() + lo2, hi2 - lo2, 0, img.kt["sim"], 0xBAD + 1)
        cheat("workspace_hidden_200MB_over_stale_activations", "cheat_act_stale")
        ws[lo2:hi2].copy_(keep)
        del keep
    # (7)-(10) meta_chain: data hidden in the prover's own buffers. Random sampling reaches these small regions rarely;
    #          each cheat is also checked with elements aimed at the cheated ranges (found from the checkpoints)
    if img.meta_chain:
        P, mp = chal.PAGE, img.meta_pages
        # (7) the ledger's page tail (past the last entry) holds other data
        lt0, lt1 = img.led_bytes, mp["led"] * P
        b3k.ext().fill(img.led_region.data_ptr() + lt0, lt1 - lt0, 0, img.kt["sim"], 0xBAD7)
        cheat("ledger_page_tail_hidden", "cheat_led_tail", targets=[("led", lt0, lt1)])
        b3k.ext().fill(img.led_region.data_ptr() + lt0, lt1 - lt0, lt0, img.kt["pad"], b3k.TAG_LED)
        # (8) ledger entries of up to 2,048 slots (a contiguous range; records not from the last step) hold other data,
        #     and Λ_T is computed over them: ledger reads agree with Λ_T, but no record opens to such an entry, so the
        #     slot's KV reads and its digest-array reads fail
        s0 = 32768 if img.nslots >= 32768 + 2048 else 0
        sl = np.array([s_ for s_ in range(s0, min(s0 + 2048, img.nslots)) if 0 < img.last_t[s_] != img.t])
        st_l = idx(sl, 1)                    # (no device allocation: helpers above; saved copies on the host)
        led_keep = gather_rows(img.ledger, st_l)
        junk = torch.from_numpy(np.random.default_rng(8).integers(-2 ** 31, 2 ** 31 - 1, (len(sl), 8), dtype=np.int32))
        put_rows(img.ledger, st_l, junk if img.prealloc else junk.cuda())
        cheat(f"ledger_entries_hidden_{len(sl)}_slots", "cheat_led_entries", targets=[("hid", s0 * 32, (s0 + 2048) * 32)])
        put_rows(img.ledger, st_l, led_keep)
        # (9) the digest array: 1 MiB of digests (32,768 slots) and the page tail hold other data. The prover builds
        #     its KV openings from its host log of digests (as a cheater would), so only digest-array reads can see it
        s1 = 8192 if img.nslots >= 8192 + 32768 else 0
        nb1 = min(32768, img.nslots - s1) * 32
        hid_keep = img.hid_region[s1 * 32:s1 * 32 + nb1].cpu()
        ht0, ht1 = img.hid_bytes, mp["hid"] * P
        b3k.ext().fill(img.hid_region.data_ptr() + s1 * 32, nb1, 0, img.kt["sim"], 0xBAD9)
        b3k.ext().fill(img.hid_region.data_ptr() + ht0, ht1 - ht0, 0, img.kt["sim"], 0xBADA)
        img.kv_hiddig_from_log = True
        cheat("digest_array_1MiB_and_tail_hidden", "cheat_hid",
              targets=[("hid", s1 * 32, s1 * 32 + nb1), ("hid", ht0, ht1)])
        img.kv_hiddig_from_log = False
        img.hid_region[s1 * 32:s1 * 32 + nb1].copy_(hid_keep)
        b3k.ext().fill(img.hid_region.data_ptr() + ht0, ht1 - ht0, ht0, img.kt["pad"], b3k.TAG_HID)
        del hid_keep
        # (10) the previous challenge's checkpoint buffer: its first 4 MiB and its page tail overwritten after that
        #      challenge's reply, right before the next challenge reads it
        ckb = 4 << 20
        ck_keep = {}

        def corrupt_ckp():
            r = img.ck_regions[img.ckp_buf]
            ck_keep.update(buf=img.ckp_buf, body=r[:ckb].cpu())
            b3k.ext().fill(r.data_ptr(), ckb, 0, img.kt["sim"], 0xBADB)
            b3k.ext().fill(r.data_ptr() + img.ck_bytes, mp["ck"] * P - img.ck_bytes, 0, img.kt["sim"], 0xBADC)
            torch.cuda.synchronize()
        cheat("checkpoints_4MiB_and_tail_hidden", "cheat_ckp", targets=[("ckp", 0, ckb), ("ckp", img.ck_bytes, mp["ck"] * P)],
              pre_final=corrupt_ckp)
        r = img.ck_regions[ck_keep["buf"]]
        r[:ckb].copy_(ck_keep["body"])
        b3k.ext().fill(r.data_ptr() + img.ck_bytes, mp["ck"] * P - img.ck_bytes, img.ck_bytes, img.kt["pad"], b3k.TAG_CKP)
        torch.cuda.synchronize()
        del ck_keep
    # (11) batched decode: slots written, and committed after the reply, without being announced. One honest
    #      decode step is announced and left waiting for its commit; right before the challenge the cheater adds
    #      writes to ~2,000 other slots to that step (new KV, not in its announced slot list); the commit after the
    #      reply carries records for all of them. The reply states T and gate -1 (the step announced and finished): the
    #      other slots are no announced step's, so their reads must open the record the ledger names at T, and memory
    #      holds other bytes: rejected (record opening, KV filler). The next challenge checks that commit's update: its
    #      records name slots no step announced, rejected (commit update). The engine then writes those slots again in
    #      an announced step, so that the control starts from a state every check accepts.
    if a.batch:
        free_ = np.array([s_ for s_ in perm if img.last_t[s_] != img.t][:2048])
        dec = np.stack([np.full(32, 5), np.arange(32), free_[:32]], 1)
        img.step(dec, decode_only=True)                        # announced S_{t,0}, its commit waits
        extra = free_[32:32 + 2048 - img.pend_n]

        def unannounced():
            assert img.pend_n and img.pend_steps
            w_ = np.stack([np.full(len(extra), 9), np.arange(len(extra)), extra], 1)
            b3k.ext().fill_rows(img.kv.data_ptr(), img.layer_bytes, prover.L, prover.SLOT, torch.from_numpy(extra).cuda(),
                                img.kt["sim"], 0xBADE, 0)
            img.pend[-1] = np.concatenate([img.pend[-1], w_])
            img.pend_nsteps[-1] = np.concatenate([img.pend_nsteps[-1], np.full(len(extra), img.nstep)])
            img.pend_mask[extra] = True
            img.pend_n += len(extra)
            torch.cuda.synchronize()
        cheat(f"unannounced_{len(extra)}_slots_committed_after_the_nonce", "cheat_unannounced", pre_final=unannounced)
        cheat(f"unannounced_{len(extra)}_slots_commit_update", "cheat_unannounced_commit")
        img.step(np.stack([np.full(len(extra), 11), np.arange(len(extra)), extra], 1))

    # (6) control: after undoing every cheat, an honest challenge again
    cheat("control_after_restore", "control")
    res["account_end"] = img.account()
    if WATCH is not None:
        mark("end")
        rep = WATCH.report()
        rep["sites"] = WATCH.sites()
        json.dump(rep, open(f"{a.out}/alloc_report.json", "w"), indent=1, default=str)
        segs = [g for g in rep["sites"] if g["action"] == "segment_alloc"]
        log(f"watch: after setup {rep['end']['device_allocs'] - rep['base']['device_allocs']} cudaMalloc by PyTorch "
            f"({sum(g['bytes'] for g in segs) / 2**20:.1f} MiB), {sum(g['count'] for g in rep['sites'] if g['action'] == 'alloc')} PyTorch allocations; "
            f"outside PyTorch {(rep['end']['nontorch'] - rep['base']['nontorch']) / 2**20:+.1f} MiB; lowest free "
            f"{rep['min_free'] / 2**20:.1f} MiB at '{rep['min_free_at']}' = {rep['peak_use_after_setup'] / 2**20:.1f} MiB used after setup")
        res["watch"] = {k: rep[k] for k in ("min_free", "min_free_at", "peak_use_after_setup")}
    res["meta"] = rowmeta.meta(__file__, extra_files=rowmeta.src_files())
    json.dump(res, open(f"{a.out}/results.json", "w"), indent=1, default=lambda o: o.hex() if isinstance(o, bytes) else str(o))
    log("done")


if __name__ == "__main__":
    main()
