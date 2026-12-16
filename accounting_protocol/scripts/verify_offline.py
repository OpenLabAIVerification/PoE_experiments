"""Offline verification from a saved evidence file only (no prover state). The public part (layout, weights root,
key commitment, the witness's sealed log) is checked to hold nothing else; the rest is what a proof would take as
private inputs: keys (against the commitment), the drawn commit updates, the challenge record's openings, the sample
(the witness's draw), every element, each sampled KV read labelled by the verifier.
  python verify_offline.py EVIDENCE.json.gz [ROW.json] (--verifier-secret TEXT | --filler-keys FILE) [--receipt HEX]
                           [--cid N] [--no-account] [--no-filler] [--workers N]
Workspace reads attributed to a forward need that forward's replay (a GPU here, an inference proof in deployment):
without it they are counted as not checked offline, and their elements are not counted as accepted.

The public record (layout, geometry, sizes, engine settings, weights root, key commitment, where the verifier's filler
lies with digests of its bytes, the declared account profile) is the prover's: it holds it and committed to it at setup
(SPEC 4), C_L = verify.layout_commitment(public, salt) in its genesis message, which the witness logged as opaque bytes.
The file opens it (the public record and the salt); the opening must give the C_L of the witness's log. In this
emulation the verifier then sees the record in the clear and checks its properties itself, a stand-in for
zero-knowledge proofs of them: the layout is well formed (verify.check_layout), the account check from the record
alone (account.check_public; --no-account waives it), and the filler digests against the filler regenerated from the
verifier's own keys (--no-filler skips that; about 30 GB of filler, --workers processes). The verifier's filler keys
are its own (--verifier-secret: derived as the harness derives them, verify.filler_keys; --filler-keys: a JSON file
{"kvfill": hex, "pad": hex}); the file never carries them. --cid: the challenge the verifier checks; a file of another
challenge is rejected.

The evidence file (run_harness.py writes it; save, load): gzip-compressed JSON, format FORMAT. Bytes are
{"$hex": lowercase hex}, a dict whose keys are not all plain strings is {"$items": [[key, value], ...]}, tuples are
lists; the witness's log is its sealed file's text, byte for byte (witness_log.read checks the seal and, with
--receipt, that it is the file of the receipt the witness gave). JSON, not pickle: loading a shipped file runs no code,
and anything malformed in it (size, compression, JSON, format, a field of the wrong type) is a verify.Reject. The
receipt comes from the witness, not from the file. Exit status 0: accepted (elements that need a workspace replay
aside); 1: rejected."""
import gzip
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import account  # noqa: E402
import verify  # noqa: E402
import witness_log  # noqa: E402

FORMAT = "accounting-evidence/2"      # 2: the public record opens the layout commitment (salt); no filler keys
MAX_BYTES = 256 << 20                 # decompressed size an evidence file may have (a few MB expected)


class NeedsReplay(Exception):
    pass


def no_replay(t, n, stop):
    raise NeedsReplay()


# ---------------- the file: safe serialisation (JSON with hex bytes) ----------------
encode = verify.encode          # the layout commitment hashes the same encoding (verify.canonical)


def decode(o):
    """The inverse of encode; anything else (another $-key, hex that is not lowercase, a list as a dict key that does
    not make a tuple) is a Reject."""
    if isinstance(o, dict):
        if any(k.startswith("$") for k in o):
            if set(o) == {"$hex"} and isinstance(o["$hex"], str):
                b = bytes.fromhex(o["$hex"])
                if b.hex() != o["$hex"]:
                    raise verify.Reject("evidence file: bytes not in lowercase hex")
                return b
            if set(o) == {"$items"} and isinstance(o["$items"], list):
                out = {}
                for kv in o["$items"]:
                    if not isinstance(kv, list) or len(kv) != 2:
                        raise verify.Reject("evidence file: an item is not a (key, value) pair")
                    k = decode(kv[0])
                    out[tuple(k) if isinstance(k, list) else k] = decode(kv[1])
                return out
            raise verify.Reject(f"evidence file: unknown tag {sorted(o)[:3]}")
        return {k: decode(v) for k, v in o.items()}
    if isinstance(o, list):
        return [decode(x) for x in o]
    return o


def save(path, cid, public, salt, witness_log_bytes, private):
    """Write an evidence file (gzip with no name and no time in its header: the same content gives the same bytes).
    public, salt: the opening of the prover's layout commitment; witness_log_bytes: the witness's sealed file, as the
    witness wrote it."""
    d = dict(format=FORMAT, cid=cid, public=encode(public), salt=encode(salt), witness_log=witness_log_bytes.decode("ascii"),
             private=encode(private))
    raw = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("ascii")
    with open(path, "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
            z.write(raw)
    return len(raw)


def load(path):
    """Read an evidence file; anything malformed is a Reject."""
    try:
        with gzip.open(path, "rb") as z:
            raw = z.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise verify.Reject("evidence file: larger than MAX_BYTES")
        d = json.loads(raw.decode("ascii"))
    except verify.Reject:
        raise
    except (OSError, EOFError, zlib.error, ValueError, RecursionError, UnicodeDecodeError) as e:   # gzip, JSON, ASCII
        raise verify.Reject(f"evidence file: unreadable ({type(e).__name__}: {e})") from None
    if not isinstance(d, dict) or d.get("format") != FORMAT or \
            set(d) != {"format", "cid", "public", "salt", "witness_log", "private"}:
        raise verify.Reject("evidence file: not of format " + FORMAT)
    if not isinstance(d["witness_log"], str) or type(d["cid"]) is not int:
        raise verify.Reject("evidence file: witness log or challenge id")
    try:
        return dict(cid=d["cid"], witness_log=d["witness_log"].encode("ascii"),
                    **{k: decode(d[k]) for k in ("public", "salt", "private")})
    except (ValueError, TypeError, RecursionError, UnicodeEncodeError, AttributeError) as e:
        raise verify.Reject(f"evidence file: malformed ({type(e).__name__}: {e})") from None


# ---------------- the verifier's checks of the committed public record (stand-ins for ZK proofs of its properties) --
def filler_check(public, fkeys, workers=None):
    """Every filler digest of the public record against the filler regenerated from the verifier's own keys (CPU;
    workers processes, spawned). Raises Reject; returns (bytes regenerated, seconds)."""
    t0 = time.time()
    jobs, idx = [], []
    for i, e in enumerate(public["filler"]):
        if e["key"] not in fkeys:
            raise verify.Reject(f"filler: no verifier key {e['key']!r}")
        for a, b in verify.filler_segments(e["lo"], e["hi"]):
            jobs.append((fkeys[e["key"]], e["tag"], a, b))
            idx.append(i)
    workers = workers or min(16, os.cpu_count() or 1)
    if workers > 1 and len(jobs) > 1:
        import concurrent.futures
        import multiprocessing
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            segs = list(ex.map(verify.filler_segment_digest, jobs, chunksize=4))
    else:
        segs = [verify.filler_segment_digest(j) for j in jobs]
    for i, e in enumerate(public["filler"]):
        if verify.filler_digest([s_ for s_, k in zip(segs, idx) if k == i]) != e["digest"]:
            raise verify.Reject(f"filler: the digest of region {e['kind']} {e['idx']} [{e['lo']}, {e['hi']}) is not "
                                f"that of the verifier's filler")
    return sum(b - a for _, _, a, b in jobs), round(time.time() - t0, 1)


# ---------------- the check ----------------
@verify._malformed
def check(d, fkeys, receipt=None, act_oracle=no_replay, cid=None, account_check=True, filler=True, workers=None):
    """The whole statement on what the file holds (load's result). fkeys: the verifier's own filler keys
    (verify.filler_keys). Raises Reject at the first failure of the witness's log (seal, receipt, C5, order and reply
    rules), the layout opening (against the C_L the witness logged), the public part, the keys, the layout's form, the
    account check (account_check False: waived), the filler digests (filler False: not checked), the sample, the
    commit updates or the challenge record. Elements are checked one by one; returns the counts (rejected elements
    included: the challenge is then rejected, verdict). cid: the challenge the verifier checks (the file's must be
    it)."""
    t0 = time.time()
    if cid is not None and d["cid"] != cid:
        raise verify.Reject(f"the file holds challenge {d['cid']}, not challenge {cid}")
    wl_bytes, cid = d["witness_log"], d["cid"]
    E = witness_log.read(wl_bytes, receipt)              # the seal (and the receipt the witness gave)
    lines = witness_log.commitments_only(wl_bytes)       # C5: commitments, indices, times and the plan only
    st = witness_log.state(E)                            # the order rules of SPEC 8.1: chain values, announcements
    if not 0 <= cid < len(st["challenges"]):
        raise verify.Reject(f"no challenge {cid} in the witness's log")
    if st["layout"] is None or verify.layout_commitment(d["public"], d["salt"]) != st["layout"]:
        raise verify.Reject("layout opening: the public record and salt do not give the layout commitment the "
                            "witness logged")
    wrec = witness_log.challenge_record(E, cid)          # the witness's view of this challenge and the reply rules
    wl = dict(chain=st["chain"], sched=st["sched"], challenges=[wrec])
    verify.check_public(d["public"], wl)                 # nothing but commitments and sizes in what is public
    pv = d["private"]
    pub = verify.statement(d["public"], pv)              # keys against the commitment, digests against the weights
    #                                                      root, the layout's form (check_layout)
    acc = account.check_public(d["public"]) if account_check else None
    fill = filler_check(d["public"], fkeys, workers) if filler else None
    ex, ev, ops = pv["openings"], pv["evidence"], pv["transitions"]
    verify.check_sample(pub, wrec, ev["elements"])
    verify.check_transitions(pub, wrec, ops)
    for op in ops:
        verify.verify_transition(pub, op, wl["chain"], wl["sched"])
    chrec = verify.challenge_record(pub, wrec, ex, wl["chain"], wl["sched"])
    active = verify.active_requests(pub, chrec, wl["chain"])
    stats, ok, bad, replay = {}, 0, [], 0
    for el in ev["elements"]:
        try:
            verify.verify_element(pub, chrec, fkeys, el, stats, wl["chain"], active, chrec.get("inflight_set", set()),
                                  act_oracle=act_oracle)
            ok += 1
        except NeedsReplay:
            replay += 1
        except verify.Reject as e:
            bad.append((el["lane"], el["seg"], str(e)))
    return dict(cid=cid, every_commit=wrec["mt"] == 0, window=[wrec["t_prev"] + 1, wrec["t"]], commit_updates=len(ops),
                elements=len(ev["elements"]), accepted=ok, rejected=len(bad), need_replay=replay, reads=stats,
                rejected_first=bad[:5], log_lines=lines, gate=wrec["gate"], announced=wrec["pending"],
                account=None if acc is None else {k: acc[k] for k in ("profile", "remainder", "limit", "slack")},
                filler=None if fill is None else dict(bytes=fill[0], seconds=fill[1]),
                seconds=round(time.time() - t0, 1))


def verdict(path, fkeys, receipt=None, act_oracle=no_replay, cid=None, account_check=True, filler=True, workers=None):
    """(accepted, result or reason): the file loaded and checked; a challenge with a rejected element is rejected. Only
    a Reject is caught: any other exception is a bug in the verifier."""
    try:
        r = check(load(path), fkeys, receipt, act_oracle=act_oracle, cid=cid, account_check=account_check,
                  filler=filler, workers=workers)
    except verify.Reject as e:
        return False, dict(reason=str(e))
    if r["rejected"]:
        return False, dict(r, reason=f"{r['rejected']} of {r['elements']} elements rejected: {r['rejected_first'][0][2]}")
    return True, r


def main():
    import rowmeta
    files = rowmeta.src_files()
    m0 = rowmeta.meta(__file__, extra_files=files)        # hashes at the start; checked again when the row is written
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence")
    ap.add_argument("row", nargs="?")
    k_ = ap.add_mutually_exclusive_group(required=True)
    k_.add_argument("--verifier-secret", help="the verifier's secret its filler keys derive from (verify.filler_keys)")
    k_.add_argument("--filler-keys", help='a JSON file {"kvfill": hex, "pad": hex}: the verifier\'s filler keys')
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--cid", type=int, default=None)
    ap.add_argument("--no-account", action="store_true", help="waive the account check")
    ap.add_argument("--no-filler", action="store_true", help="do not regenerate the filler to check its digests")
    ap.add_argument("--workers", type=int, default=None, help="processes for the filler check (default up to 16)")
    a = ap.parse_args()
    if a.verifier_secret is not None:
        fkeys = verify.filler_keys(a.verifier_secret.encode())
    else:
        fkeys = {k: bytes.fromhex(v) for k, v in json.load(open(a.filler_keys)).items()}
    receipt, cid = a.receipt, a.cid
    ok, r = verdict(a.evidence, fkeys, receipt, cid=cid, account_check=not a.no_account, filler=not a.no_filler,
                    workers=a.workers)
    if "elements" in r:
        acc, fl = r["account"], r["filler"]
        print("public record: opens the layout commitment the witness logged; "
              + (f"account check PASS (profile {acc['profile']}, {acc['slack'] / 2 ** 20:.1f} MiB room); " if acc
                 else "account check WAIVED (--no-account); ")
              + (f"filler digests = the verifier's filler ({fl['bytes'] / 1e9:.1f} GB, {fl['seconds']} s); " if fl
                 else "filler digests NOT CHECKED (--no-filler); ") +
              f"public part: commitments and sizes only; the witness's log sealed"
              + (" (the receipt's file)" if receipt else "") + f", lines {r['log_lines']}; keys match the commitment; "
              f"sample = the witness's draw ({r['elements']} elements); every commit's update since the previous "
              f"challenge ok (commits {r['window'][0]}..{r['window'][1]}, {r['commit_updates']}; the ledger root before them "
              f"was established by the previous challenge's check); {r['accepted']} accepted, {r['rejected']} rejected, "
              f"{r['need_replay']} need a workspace replay; reads (labels as the verifier derived them) {r['reads']}; "
              f"{r['seconds']} s; rejected {r['rejected_first']}")
    print(("ACCEPTED" if ok else f"REJECTED: {r['reason']}"))
    if a.row:                                 # result row
        json.dump(dict(evidence=os.path.basename(a.evidence), verdict="accept" if ok else "reject", receipt_checked=receipt
                       is not None, **{k: v for k, v in r.items() if k != "log_lines"}, cid_required=cid,
                       account_waived=a.no_account, filler_checked=not a.no_filler,
                       meta=rowmeta.recheck(m0, __file__, files)), open(a.row, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
