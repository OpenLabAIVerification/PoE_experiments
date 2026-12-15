"""Offline verification from a saved evidence file only (no prover state). The public part (layout, weights root,
key commitment, the witness's sealed log) is checked to hold nothing else; the rest is what a proof would take as
private inputs: keys (against the commitment), the drawn commit updates, the challenge record's openings, the sample
(the witness's draw), every element, each sampled KV read labelled by the verifier.
  python verify_offline.py EVIDENCE.json.gz [ROW.json] [--receipt HEX] [--setup HEX] [--cid N]
Workspace reads attributed to a forward need that forward's replay (a GPU here, an inference proof in deployment):
without it they are counted as not checked offline, and their elements are not counted as accepted.

The public record (layout, geometry, sizes, weights root, key commitment) and the verifier's filler keys come from
setup and the verifier holds them (SPEC 3, 4). The file carries a copy of both; --setup gives the SHA-256 of the
verifier's own (setup_hash, which run_harness.py computes at setup and writes beside the evidence file as .setup),
and a file whose copy differs is rejected. Without --setup they are taken from the file, unbound: the result says so.
--cid: the challenge the verifier checks; a file of another challenge is rejected.

The evidence file (run_harness.py writes it; save, load): gzip-compressed JSON, format FORMAT. Bytes are
{"$hex": lowercase hex}, a dict whose keys are not all plain strings is {"$items": [[key, value], ...]}, tuples are
lists; the witness's log is its sealed file's text, byte for byte (witness_log.read checks the seal and, with
--receipt, that it is the file of the receipt the witness gave). JSON, not pickle: loading a shipped file runs no code,
and anything malformed in it (size, compression, JSON, format, a field of the wrong type) is a verify.Reject. The
receipt comes from the witness, not from the file. Exit status 0: accepted (elements that need a workspace replay
aside); 1: rejected."""
import gzip
import hashlib
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import verify  # noqa: E402
import witness_log  # noqa: E402

FORMAT = "accounting-evidence/1"
MAX_BYTES = 256 << 20                 # decompressed size an evidence file may have (a few MB expected)


class NeedsReplay(Exception):
    pass


def no_replay(t, n, stop):
    raise NeedsReplay()


# ---------------- the file: safe serialisation (JSON with hex bytes) ----------------
def encode(o):
    """o (dicts, lists, tuples, bytes, ints, floats, str, bool, None; numpy scalars as numbers) as plain JSON values."""
    import numpy as np
    if isinstance(o, (bytes, bytearray)):
        return {"$hex": bytes(o).hex()}
    if isinstance(o, dict):
        if all(isinstance(k, str) and not k.startswith("$") for k in o):
            return {k: encode(v) for k, v in o.items()}
        return {"$items": [[encode(k), encode(v)] for k, v in o.items()]}
    if isinstance(o, (list, tuple)):
        return [encode(x) for x in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o)
    if o is None or isinstance(o, str):
        return o
    raise TypeError(f"evidence: cannot encode a {type(o).__name__}")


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


SETUP_TAG = b"accounting-setup/1\n"


def setup_hash(public, verifier_keys):
    """The verifier's setup record as it keeps it: SHA-256 (hex) over SETUP_TAG and the canonical JSON (sorted keys, no
    spaces, ASCII; bytes as encode gives them) of the public record (verify.PUBLIC_FIELDS: layout, geometry G, S, C,
    nlanes, sizes, weights root, key commitment) and the verifier's filler keys. Both are fixed at setup (SPEC 3, 4)."""
    raw = json.dumps(encode(dict(public=public, verifier_keys=verifier_keys)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(SETUP_TAG + raw.encode("ascii")).hexdigest()


def save(path, cid, public, witness_log_bytes, private, verifier_keys):
    """Write an evidence file (gzip with no name and no time in its header: the same content gives the same bytes).
    witness_log_bytes: the witness's sealed file, as the witness wrote it."""
    d = dict(format=FORMAT, cid=cid, public=encode(public), witness_log=witness_log_bytes.decode("ascii"),
             private=encode(private), verifier_keys=encode(verifier_keys))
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
            set(d) != {"format", "cid", "public", "witness_log", "private", "verifier_keys"}:
        raise verify.Reject("evidence file: not of format " + FORMAT)
    if not isinstance(d["witness_log"], str) or type(d["cid"]) is not int:
        raise verify.Reject("evidence file: witness log or challenge id")
    try:
        return dict(cid=d["cid"], witness_log=d["witness_log"].encode("ascii"),
                    **{k: decode(d[k]) for k in ("public", "private", "verifier_keys")})
    except (ValueError, TypeError, RecursionError, UnicodeEncodeError, AttributeError) as e:
        raise verify.Reject(f"evidence file: malformed ({type(e).__name__}: {e})") from None


# ---------------- the check ----------------
@verify._malformed
def check(d, receipt=None, act_oracle=no_replay, setup=None, cid=None):
    """The whole statement on what the file holds (load's result). Raises Reject at the first failure of the setup
    record (setup: setup_hash of the verifier's public record and filler keys; the file's must equal it), the
    witness's log (seal, receipt, C5, order and reply rules), the public part, the keys, the sample, the commit updates
    or the challenge record. Elements are checked one by one; returns the counts (rejected elements included: the
    challenge is then rejected, verdict). Without setup the layout and filler keys are the file's, unbound
    (setup_checked False). cid: the challenge the verifier checks (the file's must be it)."""
    t0 = time.time()
    if cid is not None and d["cid"] != cid:
        raise verify.Reject(f"the file holds challenge {d['cid']}, not challenge {cid}")
    if setup is not None and setup_hash(d["public"], d["verifier_keys"]) != setup:
        raise verify.Reject("setup: the file's public record or filler keys are not the verifier's setup record")
    wl_bytes, cid = d["witness_log"], d["cid"]
    E = witness_log.read(wl_bytes, receipt)              # the seal (and the receipt the witness gave)
    lines = witness_log.commitments_only(wl_bytes)       # C5: commitments, indices, times and the plan only
    st = witness_log.state(E)                            # the order rules of SPEC 8.1: chain values, announcements
    if not 0 <= cid < len(st["challenges"]):
        raise verify.Reject(f"no challenge {cid} in the witness's log")
    wrec = witness_log.challenge_record(E, cid)          # the witness's view of this challenge and the reply rules
    wl = dict(chain=st["chain"], sched=st["sched"], challenges=[wrec])
    verify.check_public(d["public"], wl)                 # nothing but commitments and sizes in what is public
    pv, fkeys = d["private"], d["verifier_keys"]
    pub = verify.statement(d["public"], pv)              # keys against the commitment, digests against the weights root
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
                setup_checked=setup is not None, seconds=round(time.time() - t0, 1))


def verdict(path, receipt=None, setup=None, act_oracle=no_replay, cid=None):
    """(accepted, result or reason): the file loaded and checked; a challenge with a rejected element is rejected. Only
    a Reject is caught: any other exception is a bug in the verifier."""
    try:
        r = check(load(path), receipt, act_oracle=act_oracle, setup=setup, cid=cid)
    except verify.Reject as e:
        return False, dict(reason=str(e))
    if r["rejected"]:
        return False, dict(r, reason=f"{r['rejected']} of {r['elements']} elements rejected: {r['rejected_first'][0][2]}")
    return True, r


def main():
    import rowmeta
    files = rowmeta.src_files()
    m0 = rowmeta.meta(__file__, extra_files=files)        # hashes at the start; checked again when the row is written
    args = sys.argv[1:]
    receipt = setup = cid = None
    if "--receipt" in args:
        i = args.index("--receipt")
        receipt = args[i + 1]
        del args[i:i + 2]
    if "--setup" in args:
        i = args.index("--setup")
        setup = args[i + 1].lower()
        del args[i:i + 2]
        if len(setup) != 64 or any(ch not in "0123456789abcdef" for ch in setup):
            sys.exit("--setup: the SHA-256 of the verifier's setup record, 64 hex digits")
    if "--cid" in args:
        i = args.index("--cid")
        cid = int(args[i + 1])
        del args[i:i + 2]
    ok, r = verdict(args[0], receipt, setup, cid=cid)
    if "elements" in r:
        print(("layout and filler keys: the verifier's setup record (--setup); " if setup else
               "layout and filler keys: TAKEN FROM THE FILE, UNBOUND (no --setup); ") +
              f"public part: commitments and sizes only; the witness's log sealed"
              + (" (the receipt's file)" if receipt else "") + f", lines {r['log_lines']}; keys match the commitment; "
              f"sample = the witness's draw ({r['elements']} elements); every commit's update since the previous "
              f"challenge ok (commits {r['window'][0]}..{r['window'][1]}, {r['commit_updates']}; the ledger root before them "
              f"was established by the previous challenge's check); {r['accepted']} accepted, {r['rejected']} rejected, "
              f"{r['need_replay']} need a workspace replay; reads (labels as the verifier derived them) {r['reads']}; "
              f"{r['seconds']} s; rejected {r['rejected_first']}")
    print(("ACCEPTED" if ok else f"REJECTED: {r['reason']}"))
    if len(args) > 1:                         # result row
        json.dump(dict(evidence=os.path.basename(args[0]), verdict="accept" if ok else "reject", receipt_checked=receipt
                       is not None, **{k: v for k, v in r.items() if k not in ("log_lines", "setup_checked")},
                       setup_checked=setup is not None, cid_required=cid,
                       meta=rowmeta.recheck(m0, __file__, files)), open(args[1], "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
