"""The revision of 2026-12-15 (night), emulated on one GPU: a prover serving one unit's trace under the age limit, with
the witness as a separate process, then (a separate run) the verifier rebuilding the image of each chosen challenge by
replay and rerunning the challenge (SPEC 3.2, 5, 6.4, 8.2). Emulation: stand-in KV and forward (src/prover.py), the
schedule recorded from vLLM (scripts/vllm_trace_v1.py --unit).

  python scripts/run_replay.py prove OUT --trace results/vllm_trace_v1_w30_decode --workload mixed --kv-age 256
  python scripts/run_replay.py verify OUT [--sample K]

prove: setup (image, the verifier's filler, the layout commitment with the replay fields), the witness process
(Poisson schedule, no draw: m = 0), then every step of the workload: the age-limit rule (src/agelimit.py) gives the
step's resets and restores, a decode unit's injected prompt KV comes first, and the step runs gated
(prover.step_with_pause): a challenge parks the forward at its next gate, or is answered between steps. Writes OUT:
witness.log (sealed by the witness), receipt, public_record.json (the record and salt the C_L commits), private.json
(the proof's private inputs: keys, weight digests; the stand-in forward's key), kept.npz (rows, records, events per
commit: what the prover keeps for the replay), prove.json (per step costs, per challenge times).
verify: the verifier's own image (the record's sizes and pad, its own filler and weights), then src/verify_replay.py
over the chosen challenges (all, or a random sample drawn now). Writes OUT/verify.json.

The account check (SPEC 9): prove declares the profile measured for its configuration in the record (--account-profile)
and records device memory at setup end, when ready to serve and at the end (the board's total = the challenged pages +
the remainder's parts); verify checks the record against its profile before anything else. prove --setup-only stops
after setup, the memory record and the check (no witness, no steps).

Cheats (prove --cheat NAME --cheat-at STEP; one per run): keep (a step's resets are announced, their ledger entries
zeroed, but the KV is not scrubbed: the old KV stays), unannounced (the resets are neither announced nor done), hide
(after the step, other bytes go into a slot that holds filler), garbage (after the step's forward, one of its rows'
KV is replaced before the commit: the record covers other bytes than the forward wrote). Each must be rejected by
verify at a challenge after the cheat (run them with a high --rate).
"""
import argparse
import collections
import json
import os
import secrets
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import account  # noqa: E402
import agelimit  # noqa: E402
import b3k  # noqa: E402
import devmem  # noqa: E402
import prover  # noqa: E402
import rowmeta  # noqa: E402
import verify  # noqa: E402
import verify_replay  # noqa: E402
import witness_log  # noqa: E402
from run_harness import study_rel  # noqa: E402
from verify_offline import decode  # noqa: E402

GiB = 2 ** 30
KIND = "lane128"
CHEATS = ("keep", "unannounced", "hide", "garbage")


def split(z, a, lens):
    off = np.concatenate([[0], np.cumsum(z[lens])])
    A = z[a]
    return [A[off[i]:off[i + 1]] for i in range(len(z[lens]))]


def load_unit(d, w):
    """One workload of a unit's trace: per step the forward's rows, releases, binds, fills; the step rows."""
    z = np.load(f"{d}/trace_{w}.npz")
    import gzip
    f = f"{d}/steps_{w}.jsonl"
    steps = [json.loads(ln) for ln in (open(f) if os.path.exists(f) else gzip.open(f + ".gz", "rt"))]
    return dict(writes=split(z, "writes", "lens"), release=split(z, "release", "release_lens"),
                bind=split(z, "bind", "bind_lens"), fill=split(z, "fill", "fill_lens"), steps=steps)


def memory_parts(img, st):
    """One device-memory snapshot (devmem.state) as scripts/run_harness.py records it at setup end: the board's NVML
    total is the challenged pages plus the remainder, and the remainder is the NVML reserve, the CUDA context and
    libraries, PyTorch memory outside the layout, and free memory (margin and pad rounding)."""
    covered = img.npages * prover.chal.PAGE
    return dict(tag=st["tag"], nvml_total=st["nvml_total"], covered=covered, pad=img.pad.numel(),
                remainder=st["nvml_total"] - covered, nvml_reserve=st["nvml_reserve"], context=st["nontorch"],
                torch_reserved=st["torch_reserved"], torch_allocated=st["torch_allocated"],
                torch_outside_layout=st["torch_reserved"] - covered,
                allocator_slack=st["torch_reserved"] - st["torch_allocated"], free=st["cuda_free"],
                margin=img.margin_bytes, pad_rounding=img.pad_rounding, cudamalloc=st["device_allocs"],
                module_loading=devmem.module_loading(), limits=devmem.get_limits())


def log_memory(m, log):
    M_ = 2 ** 20
    log(f"memory, {m['tag']} (MiB): NVML total {m['nvml_total'] / M_:.1f} = challenged {m['covered'] / M_:.1f} (pad "
        f"{m['pad'] / M_:.1f}) + remainder {m['remainder'] / M_:.1f}: NVML reserve {m['nvml_reserve'] / M_:.1f}, CUDA "
        f"context and libraries {m['context'] / M_:.1f}, PyTorch outside the layout {m['torch_outside_layout'] / M_:.1f} "
        f"(of it allocator slack {m['allocator_slack'] / M_:.1f}), free {m['free'] / M_:.1f} (margin "
        f"{m['margin'] / M_:.1f} + pad rounding {m['pad_rounding'] / M_:.1f}); module loading {m['module_loading']}, "
        f"limits {m['limits']}")


def account_check(public, log):
    """The account check on a public record alone (account.check_public, SPEC 9), if it declares a profile: None if
    it declares none, else check_public's result, or dict(ok=False, reason) if it rejects."""
    if public.get("account_profile") is None:
        log("account check: the record declares no profile; no check")
        return None
    try:
        res = account.check_public(public)
    except verify.Reject as e:
        log(f"account check: REJECTED: {e}")
        return dict(ok=False, profile=public["account_profile"], reason=str(e))
    log(account.describe(res) + f" [profile {res['profile']}]")
    return res


def prove(a, log):
    st = json.load(open(f"{a.trace}/startup.json"))
    sm = json.load(open(f"{a.trace}/summary.json"))
    unit = sm.get("unit", "colocated")
    nblocks = st["kv"]["num_blocks"]
    tr = load_unit(a.trace, a.workload)
    K = len(tr["writes"]) if a.steps is None else min(a.steps, len(tr["writes"]))
    keys = prover.Keys(b"prover secret (harness)", b"verifier secret (harness)")
    replay = dict(unit=unit, kv_age=a.kv_age, ws_age=a.ws_age)
    # the account check's profile (SPEC 9), fixed before setup as in scripts/run_harness.py: the one measured for this
    # run's configuration (auto), a named one that must have been measured for it, or none
    cfg = account.config_of(rowmeta.gpu().get("gpu"), nblocks, int(a.workspace_gib * GiB), True, 1, True,
                            devmem.FIXED_LIMITS[devmem.CU_LIMIT_STACK_SIZE], int(a.margin_mib * 2 ** 20), True, False,
                            True)
    prof_name = None
    if a.account_profile == "auto":
        prof_name = account.select(cfg)
    elif a.account_profile != "none":
        if a.account_profile not in account.PROFILES:
            sys.exit(f"account check: no profile {a.account_profile!r} in account.PROFILES")
        if account.mismatch(a.account_profile, cfg):
            sys.exit(f"account check: profile {a.account_profile} was measured for another configuration (profile's, "
                     f"this run's): {account.mismatch(a.account_profile, cfg)}")
        prof_name = a.account_profile
    img = prover.Image(nblocks, keys, int(a.workspace_gib * GiB), margin_bytes=int(a.margin_mib * 2 ** 20),
                       load_weights=True, C=1, ws_chain=True, meta_chain=True, prealloc=True, stage_rows=0,
                       account_profile=prof_name, replay=replay)
    img.reset_online()
    b3k.ext().fill(img.kv.data_ptr(), img.kv.numel(), 0, img.kt["kvfill"], b3k.TAG_KV)
    fc = img.filler_copies()
    log(f"setup: {img.t_setup:.0f} s; KV {nblocks} blocks = {img.kv.numel() / GiB:.2f} GiB, pad "
        f"{img.pad.numel() / GiB:.2f} GiB, {img.npages} pages; record {replay}; filler host copies {fc}")
    json.dump(dict(public=verify.encode(img.public()), salt=verify.encode(img.keys.salt),
                   layout_commitment=img.layout_commitment.hex()), open(f"{a.out}/public_record.json", "w"), indent=1)
    json.dump(verify.encode(dict(img.private_inputs(), sim=keys.sim)), open(f"{a.out}/private.json", "w"))
    # device memory: the board's total = the challenged pages + the remainder, and the remainder's parts, at the
    # image's setup end and once the prover is ready to serve (after its filler host copies); the account check on
    # the record (public inputs only)
    memory = dict(setup_end=memory_parts(img, img.setup_state), ready=memory_parts(img, devmem.state("ready to serve")))
    acct = account_check(img.public(), log)
    log_memory(memory["ready"], log)
    if a.setup_only:
        return dict(setup_only=True, trace=study_rel(a.trace), workload=a.workload, unit=unit, replay=replay,
                    config=cfg, account_profile=prof_name, account_check=acct, memory=memory,
                    setup_s=round(img.t_setup, 1), layout_commitment=img.layout_commitment.hex())
    pol = agelimit.AgePolicy(nblocks, a.kv_age)

    # ---- the witness as a separate process (as scripts/run_harness.py's stall run, without draw and openings) ----
    import witness_proc
    rx, queue_, armed, lock = {}, collections.deque(), [None], threading.Lock()

    def on_nonce(cid, nonce, kind):
        with lock:
            rx[cid] = (time.monotonic_ns(), armed[0] is not None)
            queue_.append((cid, nonce))
            if armed[0] is not None:
                armed[0][0] = 1          # the receiving thread writes the control word: the forward parks at its next gate

    def listen(c):
        with lock:
            armed[0] = c
            if c is not None and queue_:
                c[0] = 1

    def arrival():
        time.sleep(0)
        return queue_.popleft() if queue_ else None

    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    wpath = f"{a.out}/witness.log"
    p0 = time.monotonic_ns()
    link = witness_proc.Link(wpath, img.chainlog[0], layout=img.layout_commitment, m=0, kind=KIND, rate_hz=a.rate,
                             on_nonce=on_nonce)
    img.link = link

    def reply(cid, T, gate, resp):
        link.reply(cid, T, gate, resp)                       # one-way; nothing follows (no draw)

    digests = {}
    if a.digests:
        img.region_digests()                                 # its scratch made now, not while a forward is parked

    def hold(cid, part):                                     # --digests: the image as the challenge read it (parked)
        digests[cid] = img.region_digests()

    recs, per = [], dict(commit_ms=[], policy_ms=[], step_wall_ms=[], n=[], resets=[], restores=[], inject=[])
    cheat_done = None
    log(f"witness process: Poisson schedule, mean rate {a.rate} Hz, no draw; {K} steps of {a.workload}"
        + (f"; CHEAT {a.cheat} at step {a.cheat_at}" if a.cheat else ""))
    t_run = time.time()
    for k in range(K):
        while (got := arrival()) is not None:                  # arrived since the last step's forward ended
            ch = img.challenge(got[1], 1, KIND, cid=got[0], reply=reply, hold=hold if a.digests else None)
            s_ = ch["stamps"]
            recs.append(dict(cid=got[0], step=k, where="between steps", t=ch["t"], gate=None,
                             prover_ns=dict(received=rx[got[0]][0] - p0, start=s_["start"] - p0, reply=s_["reply"] - p0)))
        h0 = time.perf_counter()
        t = img.t + 1
        fw = tr["writes"][k]
        inj = agelimit.injected_rows(tr["fill"][k], tr["bind"][k], pol.tables())
        rows = np.concatenate([inj, fw]) if len(inj) else np.ascontiguousarray(fw, dtype=np.int64)
        rs, rst = pol.step(t, tr["release"][k], tr["bind"][k], rows)
        ops = dict(resets=rs, restores=rst, n_inj=len(inj),
                   events=dict(release=tr["release"][k], bind=tr["bind"][k], inject=tr["fill"][k]))
        if a.cheat in ("keep", "unannounced") and k == a.cheat_at:
            assert len(rs), f"--cheat-at {k}: the step resets nothing"
            if a.cheat == "keep":                              # announced (and ledger entries zeroed), KV not scrubbed
                ops["cheat"] = "keep"
            else:                                              # neither announced nor done
                ops["resets"] = np.zeros(0, dtype=np.int64)
            cheat_done = dict(step=k, t=t, slots=int(len(rs)))
        if a.cheat == "garbage" and k == a.cheat_at:           # one forward row's KV replaced before its record
            img.cheat_garbage_slot = int(fw[len(fw) // 2, 2])
            cheat_done = dict(step=k, t=t, slot=img.cheat_garbage_slot)
        per["policy_ms"].append(1e3 * (time.perf_counter() - h0))
        dec = tr["steps"][k].get("prefill_tokens", 1) == 0
        n = fw.shape[0]
        w0 = time.perf_counter()
        ch, _ = img.step_with_pause(rows, None, 0.0, pieces=prover.act_pieces(n), kind=KIND, reply=reply, decode_only=dec,
                                    arrival=arrival, listen=listen, ops=ops, hold=hold if a.digests else None)
        per["step_wall_ms"].append(1e3 * (time.perf_counter() - w0))
        per["n"].append(int(rows.shape[0]))
        per["resets"].append(int(len(rs)))
        per["restores"].append(int(len(rst)))
        per["inject"].append(int(len(inj)))
        if ch is not None:
            s_ = ch["stamps"]
            r_ = rx[ch["cid"]][0]
            recs.append(dict(cid=ch["cid"], step=k, t=ch["t"], gate=ch["gate"], parked_gate=ch["parked_gate"],
                             where="during a forward, parked at its next gate" if ch["parked_gate"] >= 0 else
                             "during a step, its forward already done (gate -1)", tokens=int(n),
                             ms_step=round(ch["ms_step"], 3), ms_records=round(ch["ms_records"], 3),
                             prover_ns=dict(received=r_ - p0, launch=s_["launch"] - p0, start=s_["start"] - p0,
                                            park=s_["park"] - p0, reply=s_["reply"] - p0, end=s_["end"] - p0)))
        per["commit_ms"].append(float(img.last_commit_ms))
        if a.cheat == "hide" and k == a.cheat_at:
            cheat_done = cheat_after(img, a.cheat, rows, len(inj), k, t)
        if (k + 1) % 200 == 0:
            log(f"  step {k + 1}/{K}: commit {img.t}, challenges {len(recs)}, {time.time() - t_run:.0f} s; age limit "
                f"{ {x: img.scrub[x] for x in ('kv_slots', 'restore_slots', 'inject_slots', 'ws_bytes')} }")
    while (got := arrival()) is not None:                     # nonces received by now; one sent later stays open
        ch = img.challenge(got[1], 1, KIND, cid=got[0], reply=reply)
        recs.append(dict(cid=got[0], step=K, where="between steps (end)", t=ch["t"], gate=None))
    link.close()
    sys.setswitchinterval(switch)
    replay_s = time.time() - t_run
    sealed = open(wpath, "rb").read()
    receipt = json.loads(sealed.splitlines()[-1])["sha256"]
    open(f"{a.out}/receipt", "w").write(receipt + "\n")
    E = witness_log.read(sealed)
    wt = {}
    for e in E:
        if e["type"] in ("nonce", "reply", "missed"):
            wt.setdefault(e["cid"], {})[e["type"]] = e["t_ns"]
    for r in recs:
        w_ = wt.get(r["cid"], {})
        if "reply" in w_:
            r["witness_response_ms"] = round((w_["reply"] - w_["nonce"]) / 1e6, 4)
    km = img.kept_metadata()
    np.savez(f"{a.out}/kept.npz", **km)
    kept_bytes = {k_: int(v.nbytes) for k_, v in km.items()}
    rt = np.array([r["witness_response_ms"] for r in recs if "witness_response_ms" in r])
    memory["end"] = memory_parts(img, devmem.state("end of serving"))
    out = dict(trace=study_rel(a.trace), workload=a.workload, unit=unit, steps=K, commits=img.t, replay=replay,
               config=cfg, account_profile=prof_name, account_check=acct, memory=memory,
               rate_hz=a.rate, challenges=recs, replay_s=round(replay_s, 1), scrub=img.scrub,
               policy=dict(pol.stats, host_ms_total=round(sum(per["policy_ms"]), 1),
                           host_ms_median=round(float(np.median(per["policy_ms"])), 3)),
               per_step={k_: dict(total=round(float(np.sum(v)), 3), median=round(float(np.median(v)), 3),
                                  max=round(float(np.max(v)), 3)) for k_, v in per.items() if len(v)},
               kept_bytes=kept_bytes, kept_bytes_total=int(sum(kept_bytes.values())), receipt=receipt,
               log_lines=witness_log.commitments_only(sealed), layout_commitment=img.layout_commitment.hex(),
               witness_response_ms=dict(n=int(len(rt)), median=float(np.median(rt)) if len(rt) else None,
                                        p99=float(np.percentile(rt, 99)) if len(rt) else None,
                                        max=float(rt.max()) if len(rt) else None),
               cheat=dict(name=a.cheat, **cheat_done) if a.cheat else None, setup_s=round(img.t_setup, 1),
               **({"digests": digests} if a.digests else {}))
    log(f"prover: {K} steps, {img.t} commits, {len(recs)} challenges in {replay_s:.0f} s; age limit {img.scrub}; "
        f"rule {pol.stats}; kept {out['kept_bytes_total'] / 1e6:.1f} MB; witness response ms {out['witness_response_ms']}")
    return out


def cheat_after(img, name, rows, ni, k, t):
    """hide: after the step's commit, other bytes into the KV of a slot that holds filler (its ledger entry zero)."""
    torch.cuda.synchronize()
    free = np.nonzero(img.last_t == 0)[0]
    s = int(free[len(free) // 2])
    b3k.ext().fill_rows(img.kv.data_ptr(), img.layer_bytes, prover.L, prover.SLOT,
                        torch.tensor([s], dtype=torch.int64, device="cuda"), img.kt["sim"], 0xC0FFEE, 0)
    torch.cuda.synchronize()
    return dict(step=k, t=t, slot=s)


def verify_run(a, log):
    d = json.load(open(f"{a.out}/public_record.json"))
    public, salt = decode(d["public"]), decode(d["salt"])
    priv = decode(json.load(open(f"{a.out}/private.json")))
    fkeys = verify.filler_keys(b"verifier secret (harness)")       # the verifier's own
    acct = account_check(public, log)                     # SPEC 9, from the record alone (if it declares a profile)
    if acct is not None and not acct["ok"]:
        return dict(accepted=False, reason="account check: " + acct["reason"], account_check=acct)
    pub = verify.statement(public, priv)                  # keys against the commitment, weight digests, layout form
    keys = prover.Keys.opened(priv["keys"], priv["sim"], salt, fkeys)
    regs = {r["kind"]: r for r in public["regions"] if r["kind"] != "w"}
    nblocks = public["nslots"] // agelimit.BS
    # the prover's image, built the way the prover built it (same code path and allocations, the record's pad); the
    # verifier's own scratch lives in buffers that only serving uses (src/verify_replay.py)
    img = prover.Image(nblocks, keys, regs["act"]["pages"] * prover.chal.PAGE, margin_bytes=int(a.margin_mib * 2 ** 20),
                       load_weights=True, max_tokens=public["engine"]["max_tokens"], C=public["C"], G=public["G"],
                       ws_chain=True, meta_chain="led" in regs, prealloc=True, stage_rows=0,
                       account_profile=public["account_profile"], replay=public["replay"], pad_pages=regs["pad"]["pages"])
    img.reset_online()
    b3k.ext().fill(img.kv.data_ptr(), img.kv.numel(), 0, img.kt["kvfill"], b3k.TAG_KV)
    fc = img.filler_copies()
    log(f"verifier image: setup {img.t_setup:.0f} s, {img.npages} pages (record: {public['npages']}); filler host "
        f"copies {fc}; free after setup {torch.cuda.mem_get_info()[0] / 2**20:.0f} MiB")
    wl = open(f"{a.out}/witness.log", "rb").read()
    receipt = open(f"{a.out}/receipt").read().strip()
    z = np.load(f"{a.out}/kept.npz")
    ver = verify_replay.ReplayVerifier(img, public, salt, wl, receipt, z, priv["sim"], log=log)
    pj = json.load(open(f"{a.out}/prove.json"))
    if a.digests and "digests" in pj:                     # debugging: the prover's own digests of each challenge's image
        ver.debug_digests = {int(k): v for k, v in pj["digests"].items()}
    ncid = len(ver.challenges)
    seed = a.seed if a.seed is not None else secrets.randbits(32)
    cids = None
    if a.sample is not None and a.sample < ncid:
        cids = sorted(np.random.default_rng(seed).choice(ncid, a.sample, replace=False).tolist())
    log(f"verifying {ncid if cids is None else len(cids)} of {ncid} challenges"
        + (f" (random sample, seed {seed})" if cids is not None else ""))
    t0 = time.time()
    try:
        r = ver.run(cids)
        verdict = dict(accepted=True)
    except verify.Reject as e:
        r, verdict = {}, dict(accepted=False, reason=str(e))
    out = dict(verdict, seconds=round(time.time() - t0, 1), challenges_logged=ncid, chosen=cids, seed=seed,
               log_lines=ver.lines, account_check=acct, **r)
    log(f"verdict: {'ACCEPTED' if verdict['accepted'] else 'REJECTED: ' + verdict['reason']} ({out['seconds']} s)")
    if r.get("challenges"):
        cs = r["challenges"]
        for k_ in ("window", "replay_set", "replay_rows", "records"):
            v = [c[k_] for c in cs]
            log(f"  {k_}: median {np.median(v):.0f}, max {max(v)}")
        for k_ in cs[0]["seconds"]:
            v = [c["seconds"][k_] for c in cs]
            log(f"  seconds {k_}: median {np.median(v):.4f}, max {max(v):.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prove", "verify"])
    ap.add_argument("out")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--workload", default="mixed")
    ap.add_argument("--kv-age", type=int, default=None, help="default: the unit's (prefill 0, decode 256)")
    ap.add_argument("--ws-age", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="only the first K steps")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--workspace-gib", type=float, default=1.45)
    ap.add_argument("--margin-mib", type=float, default=4, help="free memory the prover's pad leaves (as the full "
                    "harness runs: 4 MiB)")
    ap.add_argument("--account-profile", default="auto", help="prove: the account check's profile the record declares: "
                    "auto (default): the one measured for this run's configuration (account.select); none; or a name in "
                    "account.PROFILES measured for it")
    ap.add_argument("--setup-only", action="store_true", help="prove: stop after setup, the memory record and the "
                    "account check (no witness, no steps)")
    ap.add_argument("--cheat", choices=CHEATS, default=None)
    ap.add_argument("--cheat-at", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None, help="verify: a random sample of K challenges")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--digests", action="store_true", help="debugging: prove records per-region digests of the image "
                    "at each challenge (while parked; adds to the stall); verify compares its rebuilt image with them")
    a = ap.parse_args()
    FILES = rowmeta.src_files()
    M0 = rowmeta.meta(__file__, extra_files=FILES)
    os.makedirs(a.out, exist_ok=True)
    logf = open(f"{a.out}/{a.mode}.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    if a.mode == "prove":
        if a.trace is None:
            sys.exit("prove needs --trace")
        if a.kv_age is None:
            unit = json.load(open(f"{a.trace}/summary.json")).get("unit")
            a.kv_age = dict(prefill=0, decode=256).get(unit)
            if a.kv_age is None:
                sys.exit("--kv-age: no default for this trace's unit")
        out = prove(a, log)
    else:
        out = verify_run(a, log)
    out["meta"] = rowmeta.recheck(M0, __file__, FILES)
    json.dump(out, open(f"{a.out}/{a.mode}.json", "w"), indent=1,
              default=lambda o: o.hex() if isinstance(o, bytes) else int(o) if isinstance(o, np.integer) else str(o))
    log("done")


if __name__ == "__main__":
    main()
