"""CPU test of offline verification (R3) on the shipped evidence file results/offline_evidence_layout/ (a harness
run's challenge, verify_offline.py's format 2): the file is accepted with the receipt its provenance gives and the
verifier's own filler keys (the harness's verifier secret); tampered copies are rejected with a verify.Reject
(verify_offline.verdict catches nothing else, so any other exception fails the test): one byte of one opened chunk,
one line of the witness's log (as shipped, under the receipt, and resealed without it), malformed files (truncated,
not gzip, not JSON, wrong format, a bad tag); a public record other than the one the prover committed (resp_bytes,
nslots, nled, a region's kind, the salt, the logged commitment itself), which the layout opening catches; a layout
of the prover's choosing that it committed itself, answered against a real witness (rejected by the layout's form,
the account check and the filler digests); filler other than the verifier's (another KV filler key). With the
committed public record of a full image (results/setup/meta_honest_1/public_record.json, a setup-only run), the
account check from that record alone: accepted, and rejected for a smaller pad, another profile, another KV pool, no
profile.
  CUDA_VISIBLE_DEVICES= python scripts/offline_test.py [EVIDENCE.json.gz RECEIPT] [ROW.json]
ROW.json: a result row (every check, how it was made); without EVIDENCE and RECEIPT, the shipped file."""
import gzip
import hashlib
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(1, HERE)
import blake3  # noqa: E402
import b3k  # noqa: E402
import chal  # noqa: E402
import chal_kb  # noqa: E402
import account  # noqa: E402
import verify  # noqa: E402
import verify_offline as vo  # noqa: E402
import witness as W  # noqa: E402
import witness_log  # noqa: E402
import rowmeta  # noqa: E402

FILES = rowmeta.src_files()                 # src/*.py and the scripts imported (verify_offline.py)
M0 = rowmeta.meta(__file__, extra_files=FILES)      # hashes at the start; checked again when the row is written
D = os.path.join(HERE, "..", "results", "offline_evidence_layout")
FULL = os.path.join(HERE, "..", "results", "setup", "meta_honest_1", "public_record.json")   # a full image's record
VERIFIER_SECRET = b"verifier secret (harness)"         # the harness's (an emulation's fixed string)


def forged_layout():
    """A challenge answered over a layout, geometry and filler the prover chose itself (16 pages of pad, 32 MiB, its
    own pad filler key; 128 lanes of one segment), with its own keys, committed by the prover in its genesis message to
    a genuine witness (secret unknown to the prover), whose sealed log and receipt are real. Returns (cid, public,
    salt, sealed log, private, receipt). Every element checks out against that public record, and the record opens the
    logged commitment: the layout's form, the account check and the filler digests reject it."""
    keys = {k: hashlib.sha256(b"cheater " + k.encode()).digest() for k in verify.KEY_NAMES}
    fk = dict(pad=hashlib.sha256(b"cheater pad").digest(), kvfill=hashlib.sha256(b"cheater kvfill").digest())
    G, npages, nlanes, S, C, m, nled = 16, 16, 128, 1, 1, 8, 32
    NCK = S // C
    public = dict(wroot=blake3.blake3(b"", key=keys["w"]).digest(), wnames=[], wbytes=[],
                  regions=[dict(kind="pad", idx=0, pages=npages, first=0)], npages=npages, nslots=32, ws_chain=False,
                  layer_bytes=32 * 4096, G=G, S=S, C=C, nlanes=nlanes, resp_bytes=nlanes * NCK * 8, nled=nled,
                  key_commitment=verify.key_commitment(keys), engine=dict(verify.ENGINE, max_tokens=8192),
                  account_profile=None)
    fl = verify.filler_map(public)[0]
    public["filler"] = [dict(fl, digest=verify.filler_digest([verify.filler_segment_digest((fk["pad"], fl["tag"], a, b))
                                                               for a, b in verify.filler_segments(fl["lo"], fl["hi"])]))]
    salt = os.urandom(32)
    wit = W.Witness(os.urandom(32), hashlib.sha256(b"R0").digest(), m=m, kind="lane128",
                    layout=verify.layout_commitment(public, salt))
    cid, nonce = wit.issue()
    cm = chal_kb.kind("lane128")
    n0, n1 = chal.nonce_words(nonce)
    K = cm.fold_keys(n1)

    def read(page, blk):                         # every read: the prover's own pad filler, computed on the fly
        off = page * chal.PAGE + blk * cm.RB
        c = off // 1024
        return off, c, b3k.fill_ref(fk["pad"], b3k.TAG_BUF, c * 1024, 1024)
    ck = [[0] * NCK for _ in range(nlanes)]
    for L_ in range(nlanes):
        x = chal.lane_x0(n0, L_)
        for k in range(NCK):
            for _ in range(C):
                blocks = []
                for page, blk in cm.round_addrs(x, L_ % G, G, npages, 1):
                    off, c, ch = read(page, blk)
                    blocks.append(ch[off % 1024:off % 1024 + cm.RB])
                x = cm.round_fold(x, blocks, K)
            ck[L_][k] = x
    ck_bytes = b"".join(struct.pack("<Q", ck[L_][k]) for L_ in range(nlanes) for k in range(NCK))
    resp = b3k.root_from_path(keys["resp"], b3k.chunk_cv_ref(keys["resp"], ck_bytes, 0), 0, [])     # one chunk
    nonce2 = wit.reply(cid, 0, None, resp)                                    # T = 0, no step announced
    elements = []
    for L_, k in W.draw(nonce2, m, nlanes, G, NCK):
        x = chal.lane_x0(n0, L_)
        reads = []
        for page, blk in cm.round_addrs(x, L_ % G, G, npages, 1):
            off, c, ch = read(page, blk)
            reads.append(dict(page=page, blk=blk, kind="pad", idx=0, c=c, chunk=ch))
        elements.append(dict(lane=L_, seg=k, x_in=x, reads=reads, steps={}, open_in=None,
                             open_out=dict(c=0, chunk=ck_bytes, path=[])))
    head = dict(n=0, D=bytes(32), L=blake3.blake3(bytes(nled * 32), key=keys["led"]).digest(),
                W=verify.stair_hash(dict(keys=keys), []), stair=[])
    private = dict(keys=keys, wdig=[], openings=dict(head=head, last_step=[]), transitions=[],
                   evidence=dict(elements=elements))
    sealed, receipt = witness_log.seal(wit.entries)
    return cid, public, salt, sealed, private, receipt


def account_cases(path):
    """The account check from a full image's committed record alone (account.check_public): the record as committed is
    accepted; a smaller pad, another declared profile, another KV pool and no profile are rejected. Returns (notes,
    cases)."""
    rec = json.load(open(path))
    pub, salt = vo.decode(rec["public"]), vo.decode(rec["salt"])
    assert verify.layout_commitment(pub, salt).hex() == rec["layout_commitment"], "the record opens its commitment"
    verify.check_layout(pub)
    ok = account.check_public(pub)
    notes = [f"full image's committed record ({os.path.relpath(path, os.path.join(HERE, '..'))}): opens its layout "
             f"commitment, well formed; account check PASS (profile {ok['profile']}, remainder "
             f"{ok['remainder'] / 2 ** 20:.1f} MiB, limit {ok['limit'] / 2 ** 20:.1f} MiB, room {ok['slack'] / 2 ** 20:.1f} MiB)"]
    pad = next(i for i, r in enumerate(pub["regions"]) if r["kind"] == "pad")
    cut = -(-(ok["slack"] + 1) // (chal.PAGE * pub["G"])) * pub["G"]        # whole G-page slices, one granule past the room
    regs = [dict(r) for r in pub["regions"]]
    regs[pad]["pages"] -= cut
    for r in regs[pad + 1:]:
        r["first"] -= cut
    small = dict(pub, regions=regs, npages=pub["npages"] - cut)
    small["filler"] = [dict(e, hi=e["hi"] - cut * chal.PAGE) if e["kind"] == "pad" else e for e in pub["filler"]]
    other = next(n for n in account.PROFILES if n != pub["account_profile"])
    cases = []
    for what, p_, want in ((f"pad {cut} pages ({cut * 2} MiB) smaller", small, "account check: account check FAIL"),
                           (f"profile {other} declared", dict(pub, account_profile=other), "not the configuration"),
                           ("KV pool 16 blocks larger", dict(pub, nslots=pub["nslots"] + 256), "not the configuration"),
                           ("no profile declared", dict(pub, account_profile=None), "no declared profile")):
        try:
            account.check_public(p_)
            raise AssertionError(f"account: {what}: accepted")
        except verify.Reject as e:
            assert want in str(e), (what, str(e))
            cases.append((f"account check of the full image's record, {what}", str(e)))
    return notes, cases


def main():
    args = sys.argv[1:]
    row = args.pop() if len(args) in (1, 3) else None
    if args:
        path, receipt, cid = args[0], args[1], None
    else:
        prov = json.load(open(os.path.join(D, "provenance.json")))
        path, receipt, cid = os.path.join(D, prov["file"]), prov["receipt"], prov["cid"]
    fkeys = verify.filler_keys(VERIFIER_SECRET)          # the verifier's own; the file does not carry them
    d = vo.load(path)
    acct = d["public"]["account_profile"] is not None    # the small image declares no profile: the check is waived
    ok, r = vo.verdict(path, fkeys, receipt, cid=cid, account_check=acct)
    assert ok and r["rejected"] == 0 and r["need_replay"] == 0 and r["accepted"] == r["elements"] > 0, r
    notes = [f"shipped file: ACCEPTED with its receipt and the verifier's own filler keys; the public record opens the "
             f"layout commitment the witness logged; filler digests = the verifier's filler ({r['filler']['bytes'] / 1e9:.2f} "
             f"GB, {r['filler']['seconds']} s); account check "
             + (f"PASS (profile {r['account']['profile']})" if acct else "waived (no profile declared: a small image)")
             + f"; {r['accepted']}/{r['elements']} elements, reads {r['reads']}, {r['commit_updates']} commit updates, "
             f"log lines {r['log_lines']}, {r['seconds']} s"]
    print(notes[0])
    tmpd = tempfile.TemporaryDirectory()          # the tampered copies, removed at exit
    tmp = tmpd.name
    cases = []

    def rejected(name, d_=None, raw=None, receipt_=receipt, want=None, cid_=None, fkeys_=fkeys, acct_=acct, filler=False):
        """A tampered copy is rejected. The filler digests are regenerated only where the case is about them (each
        regeneration reads the whole filler)."""
        p = os.path.join(tmp, f"case{len(cases)}.json.gz")
        if raw is not None:
            open(p, "wb").write(raw)
        else:
            vo.save(p, d_["cid"], d_["public"], d_["salt"], d_["witness_log"], d_["private"])
        ok_, r_ = vo.verdict(p, fkeys_, receipt_, cid=cid_, account_check=acct_, filler=filler)
        assert not ok_, f"{name}: accepted"
        assert want is None or want in r_["reason"], f"{name}: {r_['reason']}"
        cases.append((name, r_["reason"]))
        return p

    # the verifier checks another challenge than the file's (--cid)
    rejected(f"the file's challenge {d['cid']}, the verifier checks challenge {d['cid'] + 1}", d, cid_=d["cid"] + 1,
             want="not challenge")
    # one byte of one opened chunk (the first read that carries one)
    e = vo.load(path)
    el, rd = next((el, rd) for el in e["private"]["evidence"]["elements"] for rd in el["reads"] if rd.get("chunk"))
    rd["chunk"] = bytes([rd["chunk"][0] ^ 1]) + rd["chunk"][1:]
    rejected(f"one byte of an opened chunk (element ({el['lane']}, {el['seg']}), a {rd['kind']} read)", e,
             want="elements rejected")
    # a request id + 2**32 in a header: b3k.header keeps 32 bits of each field, so the record is the same, and the
    # verifier's label would follow the changed id (KV reads' headers: active -> inactive; the last commit's records:
    # the active set)
    e = vo.load(path)
    kvh = [rd["hdr"] for el in e["private"]["evidence"]["elements"] for rd in el["reads"]
           if rd["kind"] == "kv" and "hdr" in rd and not rd.get("inflight")]
    for h in kvh:
        h["req"] += 1 << 32
    rejected(f"request id + 2**32 in {len(kvh)} KV reads' headers (the same records)", e, want="32-bit range")
    e = vo.load(path)
    for r_ in e["private"]["openings"]["last_step"]:
        r_["hdr"]["req"] += 1 << 32
    rejected("request id + 2**32 in the last commit's records (the active set)", e, want="32-bit range")
    # one line of the witness's log: the chain value of the challenge's last commit T, one hex digit
    lines = d["witness_log"].splitlines(keepends=True)

    def line_of(ty, t=None):
        return next(i for i, ln in enumerate(lines) if json.loads(ln)["type"] == ty and
                    (t is None or json.loads(ln)["t"] == t))

    def flipped(k, field="R"):
        ent = json.loads(lines[k])
        ent[field] = ("0" if ent[field][0] != "0" else "1") + ent[field][1:]
        return lines[:k] + [W.encoded(ent)] + lines[k + 1:]

    lines2 = flipped(line_of("commit", r["window"][1]))
    e = dict(d, witness_log=b"".join(lines2))
    rejected(f"commit {r['window'][1]}'s line of the witness's log, as shipped (seal unchanged)", e,
             want="witness log: seal")
    resealed, _ = witness_log.seal([json.loads(ln) for ln in lines2[:-1]])
    e = dict(d, witness_log=resealed)
    rejected("the same line, log resealed, checked against the witness's receipt", e, want="receipt")
    rejected("the same line, log resealed, no receipt (the chain no longer matches)", e, receipt_=None)
    # a line outside this challenge's window (commit 1), resealed: only the receipt catches it (the earlier windows
    # were checked by the earlier challenges' verifications, which this file does not carry)
    resealed, _ = witness_log.seal([json.loads(ln) for ln in flipped(line_of("commit", 1))[:-1]])
    e = dict(d, witness_log=resealed)
    rejected("commit 1's line (outside the window), log resealed, checked against the receipt", e, want="receipt")
    p = os.path.join(tmp, "outside.json.gz")
    vo.save(p, e["cid"], e["public"], e["salt"], e["witness_log"], e["private"])
    assert vo.verdict(p, fkeys, None, account_check=acct, filler=False)[0], "a line outside the window, no receipt"
    notes.append("note: commit 1's line changed and the log resealed is ACCEPTED without the receipt (outside the "
                 "verified challenge's window, bound only by the receipt)")
    print("  " + notes[-1])
    # a forbidden field in a log line, resealed (C5)
    k = line_of("commit", r["window"][1])
    ent = json.loads(lines[k])
    ent["slots"] = "00" * 32
    resealed, _ = witness_log.seal([json.loads(ln) for ln in lines[:k]] + [ent] +
                                   [json.loads(ln) for ln in lines[k + 1:-1]])
    rejected("a field added to a log line, resealed, no receipt (C5)", dict(d, witness_log=resealed), receipt_=None)
    # the public record: the one the prover committed at setup (C_L in the genesis line), not another one
    regs = d["public"]["regions"]
    ri = next(i for i, rg in enumerate(regs) if rg["kind"] == "hid")
    for what, pub_, salt_ in (
            ("resp_bytes doubled", dict(d["public"], resp_bytes=2 * d["public"]["resp_bytes"]), d["salt"]),
            ("nslots + 32", dict(d["public"], nslots=d["public"]["nslots"] + 32), d["salt"]),
            ("nled + 32", dict(d["public"], nled=d["public"]["nled"] + 32), d["salt"]),
            (f"region {ri}'s kind hid -> pad", dict(d["public"], regions=regs[:ri] + [dict(regs[ri], kind="pad")]
                                                    + regs[ri + 1:]), d["salt"]),
            ("a filler digest", dict(d["public"], filler=[dict(d["public"]["filler"][0], digest=bytes(32))]
                                     + d["public"]["filler"][1:]), d["salt"]),
            ("the declared profile", dict(d["public"], account_profile=next(iter(account.PROFILES))), d["salt"]),
            ("the salt", d["public"], hashlib.sha256(b"another salt").digest())):
        rejected(f"the public record or its opening changed: {what}", dict(d, public=pub_, salt=salt_),
                 want="layout opening")
    # the commitment the witness logged: changed and resealed, under the receipt; without it the opening fails
    resealed, _ = witness_log.seal([json.loads(ln) for ln in flipped(line_of("genesis"), "L")[:-1]])
    e = dict(d, witness_log=resealed)
    rejected("the logged layout commitment, log resealed, checked against the receipt", e, want="receipt")
    rejected("the logged layout commitment, log resealed, no receipt", e, receipt_=None, want="layout opening")
    # a layout of the prover's choosing, committed by the prover itself to a real witness: the record opens the
    # logged commitment, and every element checks out against it; the layout's form rejects it, and so would the
    # account check and the filler digests (each checked on its own below)
    fcid, fpub, fsalt, fsealed, fpriv, frc = forged_layout()
    f_ = dict(cid=fcid, public=fpub, salt=fsalt, witness_log=fsealed, private=fpriv)
    rejected("a layout, geometry and filler of the prover's choosing (16 pages of pad), committed by the prover, with "
             "a real witness's log and receipt", f_, receipt_=frc, want="layout: the KV region", acct_=False)
    for what, f in (("account check", lambda: account.check_public(fpub)),
                    ("account check (declaring a profile)", lambda: account.check_public(
                        dict(fpub, account_profile=next(iter(account.PROFILES))))),
                    ("filler digests", lambda: vo.filler_check(fpub, fkeys, workers=1))):
        try:
            f()
            raise AssertionError(f"forged layout: {what}: accepted")
        except verify.Reject as e_:
            cases.append((f"the same forged layout, {what} alone", str(e_)))
    # filler other than the verifier's: the prover's memory held another KV filler than the verifier sent (here: the
    # verifier checks with another KV filler key), caught by the filler digests
    rejected("the KV filler key other than the verifier's (filler digests regenerated)", d,
             fkeys_=dict(fkeys, kvfill=hashlib.sha256(b"other").digest()), filler=True, want="filler")
    # the account check from a full run's committed record
    if os.path.exists(FULL):
        n_, c_ = account_cases(FULL)
        notes += n_
        cases += c_
        print("  " + n_[0])
    # malformed files
    raw = open(path, "rb").read()
    rejected("truncated file", raw=raw[:len(raw) // 2], want="evidence file")
    rejected("not gzip", raw=b"\x00" * 64, want="evidence file")
    mid = len(raw) // 2
    rejected("one byte of the compressed stream", raw=raw[:mid] + bytes([raw[mid] ^ 0x55]) + raw[mid + 1:],
             want="evidence file")
    rejected("not JSON", raw=gzip.compress(b"{not json"), want="evidence file")
    body = json.loads(gzip.decompress(raw))
    rejected("another format", raw=gzip.compress(json.dumps(dict(body, format="x")).encode()), want="format")
    rejected("format 1 (with the verifier's keys in the file)", raw=gzip.compress(json.dumps(
        dict(body, format="accounting-evidence/1", verifier_keys={})).encode()), want="format")
    b2 = json.loads(gzip.decompress(raw))
    b2["public"]["wroot"] = {"$hex": "zz"}
    rejected("bad hex", raw=gzip.compress(json.dumps(b2).encode()), want="evidence file")
    b2 = json.loads(gzip.decompress(raw))
    b2["private"]["keys"] = {"$pickle": "00"}
    rejected("unknown tag", raw=gzip.compress(json.dumps(b2).encode()), want="unknown tag")
    b2 = json.loads(gzip.decompress(raw))
    del b2["private"]["evidence"]
    rejected("a part missing", raw=gzip.compress(json.dumps(b2).encode()), want="malformed")
    for name, why in cases:
        print(f"  REJECTED {name}: {why[:150]}")
    print(f"offline test: shipped file accepted; {len(cases)} tampered, forged or malformed cases rejected (Reject only)")
    if row:                            # result file (every assert above passed)
        json.dump(dict(passed=True, evidence=os.path.relpath(path, os.path.join(HERE, "..")), cid=d["cid"],
                       verifier_secret=VERIFIER_SECRET.decode(), full_record=os.path.relpath(FULL, os.path.join(HERE, ".."))
                       if os.path.exists(FULL) else None, notes=notes,
                       checks=[dict(ok=True, what=f"REJECTED {n}: {w}") for n, w in cases],
                       meta=rowmeta.recheck(M0, __file__, FILES)), open(row, "w"), indent=1)


if __name__ == "__main__":
    main()
