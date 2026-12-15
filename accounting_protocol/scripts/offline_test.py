"""CPU test of offline verification (R3) on the shipped evidence file results/offline_evidence/ (a harness run's
challenge, verify_offline.py's format): the file is accepted with the receipt its provenance gives and the verifier's
setup record; tampered copies are rejected with a verify.Reject (verify_offline.verdict catches nothing else, so any
other exception fails the test): one byte of one opened chunk, one line of the witness's log (as shipped, under the
receipt, and resealed without it), malformed files (truncated, not gzip, not JSON, wrong format, a bad tag), and a
public record or filler keys other than the setup's (a whole layout of the prover's choosing, answered against a real
witness; resp_bytes, nslots, nled, a region's kind, the KV filler key), which only the setup record catches.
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
import verify  # noqa: E402
import verify_offline as vo  # noqa: E402
import witness as W  # noqa: E402
import witness_log  # noqa: E402
import rowmeta  # noqa: E402

FILES = rowmeta.src_files()                 # src/*.py and the scripts imported (verify_offline.py)
M0 = rowmeta.meta(__file__, extra_files=FILES)      # hashes at the start; checked again when the row is written
D = os.path.join(HERE, "..", "results", "offline_evidence")


def forged_layout():
    """A challenge answered over a layout, geometry and filler key the prover chose itself (16 pages of pad, 32 MiB;
    128 lanes of one segment), with its own keys and a genuine witness (secret unknown to the prover), whose sealed
    log and receipt are real. Returns (cid, public, sealed log, private, filler keys, receipt). Every element checks
    out against that public record: only the verifier's setup record can tell it is not the setup's."""
    keys = {k: hashlib.sha256(b"cheater " + k.encode()).digest() for k in verify.KEY_NAMES}
    fk = dict(pad=hashlib.sha256(b"cheater pad").digest(), kvfill=hashlib.sha256(b"cheater kvfill").digest())
    G, npages, nlanes, S, C, m, nled = 16, 16, 128, 1, 1, 8, 32
    NCK = S // C
    public = dict(wroot=blake3.blake3(b"", key=keys["w"]).digest(), wnames=[], wbytes=[],
                  regions=[dict(kind="pad", idx=0, pages=npages, first=0)], npages=npages, nslots=32, ws_chain=False,
                  layer_bytes=32 * 4096, G=G, S=S, C=C, nlanes=nlanes, resp_bytes=nlanes * NCK * 8, nled=nled,
                  key_commitment=verify.key_commitment(keys))
    wit = W.Witness(os.urandom(32), hashlib.sha256(b"R0").digest(), m=m, kind="lane128")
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
    return cid, public, sealed, private, fk, receipt


def main():
    args = sys.argv[1:]
    row = args.pop() if len(args) in (1, 3) else None
    if args:
        path, receipt, cid = args[0], args[1], None
    else:
        prov = json.load(open(os.path.join(D, "provenance.json")))
        path, receipt, cid = os.path.join(D, prov["file"]), prov["receipt"], prov["cid"]
    d = vo.load(path)
    # the verifier's setup record (SPEC 3, 4: the public record and its filler keys, fixed at setup); in this test
    # taken from the honest file: the shipped row predates the setup hash (run_harness.py now writes it at setup)
    setup = vo.setup_hash(d["public"], d["verifier_keys"])
    ok, r = vo.verdict(path, receipt, setup, cid=cid)
    assert ok and r["rejected"] == 0 and r["need_replay"] == 0 and r["accepted"] == r["elements"] > 0, r
    assert r["setup_checked"]
    notes = [f"shipped file: ACCEPTED with its receipt and the setup record {setup[:16]}...: {r['accepted']}/"
             f"{r['elements']} elements, reads {r['reads']}, {r['commit_updates']} commit updates, log lines "
             f"{r['log_lines']}, {r['seconds']} s"]
    print(notes[0])
    tmpd = tempfile.TemporaryDirectory()          # the tampered copies (about 13 MB), removed at exit
    tmp = tmpd.name
    cases = []

    def rejected(name, d_=None, raw=None, receipt_=receipt, want=None, setup_=setup, cid_=None):
        p = os.path.join(tmp, f"case{len(cases)}.json.gz")
        if raw is not None:
            open(p, "wb").write(raw)
        else:
            vo.save(p, d_["cid"], d_["public"], d_["witness_log"], d_["private"], d_["verifier_keys"])
        ok_, r_ = vo.verdict(p, receipt_, setup_, cid=cid_)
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

    def commit_line(t):
        return next(i for i, ln in enumerate(lines) if json.loads(ln)["type"] == "commit" and json.loads(ln)["t"] == t)

    def flipped(k):
        ent = json.loads(lines[k])
        ent["R"] = ("0" if ent["R"][0] != "0" else "1") + ent["R"][1:]
        return lines[:k] + [W.encoded(ent)] + lines[k + 1:]

    lines2 = flipped(commit_line(r["window"][1]))
    e = dict(d, witness_log=b"".join(lines2))
    rejected(f"commit {r['window'][1]}'s line of the witness's log, as shipped (seal unchanged)", e,
             want="witness log: seal")
    resealed, _ = witness_log.seal([json.loads(ln) for ln in lines2[:-1]])
    e = dict(d, witness_log=resealed)
    rejected("the same line, log resealed, checked against the witness's receipt", e, want="receipt")
    rejected("the same line, log resealed, no receipt (the chain no longer matches)", e, receipt_=None)
    # a line outside this challenge's window (commit 1), resealed: only the receipt catches it (the earlier windows
    # were checked by the earlier challenges' verifications, which this file does not carry)
    resealed, _ = witness_log.seal([json.loads(ln) for ln in flipped(commit_line(1))[:-1]])
    e = dict(d, witness_log=resealed)
    rejected("commit 1's line (outside the window), log resealed, checked against the receipt", e, want="receipt")
    p = os.path.join(tmp, "outside.json.gz")
    vo.save(p, e["cid"], e["public"], e["witness_log"], e["private"], e["verifier_keys"])
    assert vo.verdict(p, None, setup)[0], "a line outside the window, without the receipt"
    notes.append("note: commit 1's line changed and the log resealed is ACCEPTED without the receipt (outside the "
                 "verified challenge's window, bound only by the receipt)")
    print("  " + notes[-1])
    # a forbidden field in a log line, resealed (C5)
    k = commit_line(r["window"][1])
    ent = json.loads(lines[k])
    ent["slots"] = "00" * 32
    resealed, _ = witness_log.seal([json.loads(ln) for ln in lines[:k]] + [ent] +
                                   [json.loads(ln) for ln in lines[k + 1:-1]])
    rejected("a field added to a log line, resealed, no receipt (C5)", dict(d, witness_log=resealed), receipt_=None)
    # the public record and the filler keys: the setup's, not the file's. A whole layout of the prover's choosing,
    # answered against a real witness with its receipt; then one field at a time in the shipped file. Each one is
    # accepted without --setup (the file's copy is self-consistent); only the setup record rejects it.
    unbound = []
    fcid, fpub, fsealed, fpriv, ffk, frc = forged_layout()
    f_ = dict(cid=fcid, public=fpub, witness_log=fsealed, private=fpriv, verifier_keys=ffk)
    p = rejected("a layout, geometry and filler keys of the prover's choosing (16 pages of pad), with a real witness's "
                 "log and receipt", f_, receipt_=frc, want="setup")
    ok_, r_ = vo.verdict(p, frc)
    assert ok_ and r_["accepted"] == r_["elements"] > 0 and not r_["setup_checked"], r_
    unbound.append(f"the forged layout ({r_['accepted']}/{r_['elements']} elements, reads {r_['reads']}, "
                   f"{fpub['npages'] * chal.PAGE >> 20} MiB claimed)")
    regs = d["public"]["regions"]
    ri = next(i for i, rg in enumerate(regs) if rg["kind"] == "hid")
    for what, pub_, fk_ in (
            ("resp_bytes doubled", dict(d["public"], resp_bytes=2 * d["public"]["resp_bytes"]), d["verifier_keys"]),
            ("nslots + 32", dict(d["public"], nslots=d["public"]["nslots"] + 32), d["verifier_keys"]),
            ("nled + 32", dict(d["public"], nled=d["public"]["nled"] + 32), d["verifier_keys"]),
            (f"region {ri}'s kind hid -> pad", dict(d["public"], regions=regs[:ri] + [dict(regs[ri], kind="pad")]
                                                    + regs[ri + 1:]), d["verifier_keys"]),
            ("the KV filler key", d["public"], dict(d["verifier_keys"], kvfill=hashlib.sha256(b"other").digest()))):
        e = dict(d, public=pub_, verifier_keys=fk_)
        p = rejected(f"{what}, with the setup record", e, want="setup")
        ok_, r_ = vo.verdict(p, receipt)
        assert ok_ and not r_["setup_checked"], (what, r_.get("reason"))
        unbound.append(what)
    notes.append(f"note: without --setup these are ACCEPTED (the layout and filler keys then come from the file, "
                 f"unbound): {'; '.join(unbound)}")
    print("  " + notes[-1])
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
    print(f"offline test: shipped file accepted; {len(cases)} tampered or malformed copies rejected (Reject only); "
          f"{len(unbound)} of them accepted without the setup record")
    if row:                            # result file (every assert above passed)
        json.dump(dict(passed=True, evidence=os.path.basename(path), cid=d["cid"], setup_sha256=setup,
                       setup_from="the evidence file itself (the shipped row predates the setup hash)", notes=notes,
                       checks=[dict(ok=True, what=f"REJECTED {n}: {w}") for n, w in cases],
                       unbound_without_setup=unbound, meta=rowmeta.recheck(M0, __file__, FILES)),
                  open(row, "w"), indent=1)


if __name__ == "__main__":
    main()
