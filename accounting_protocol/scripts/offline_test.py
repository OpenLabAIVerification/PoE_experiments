"""CPU test of offline verification (R3) on the shipped evidence file results/offline_evidence/ (a harness run's
challenge, verify_offline.py's format): the file is accepted with the receipt its provenance gives; tampered copies are
rejected with a verify.Reject (verify_offline.verdict catches nothing else, so any other exception fails the test):
one byte of one opened chunk, one line of the witness's log (as shipped, under the receipt, and resealed without it),
and malformed files (truncated, not gzip, not JSON, wrong format, a bad tag).
  CUDA_VISIBLE_DEVICES= python scripts/offline_test.py [EVIDENCE.json.gz RECEIPT]"""
import gzip
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(1, HERE)
import verify_offline as vo  # noqa: E402
import witness as W  # noqa: E402
import witness_log  # noqa: E402

D = os.path.join(HERE, "..", "results", "offline_evidence")


def main():
    if len(sys.argv) > 2:
        path, receipt = sys.argv[1], sys.argv[2]
    else:
        prov = json.load(open(os.path.join(D, "provenance.json")))
        path, receipt = os.path.join(D, prov["file"]), prov["receipt"]
    ok, r = vo.verdict(path, receipt)
    assert ok and r["rejected"] == 0 and r["need_replay"] == 0 and r["accepted"] == r["elements"] > 0, r
    print(f"shipped file: ACCEPTED: {r['accepted']}/{r['elements']} elements, reads {r['reads']}, {r['commit_updates']} "
          f"commit updates, log lines {r['log_lines']}, {r['seconds']} s")
    d = vo.load(path)
    tmpd = tempfile.TemporaryDirectory()          # the tampered copies (about 13 MB), removed at exit
    tmp = tmpd.name
    cases = []

    def rejected(name, d_=None, raw=None, receipt_=receipt, want=None):
        p = os.path.join(tmp, f"case{len(cases)}.json.gz")
        if raw is not None:
            open(p, "wb").write(raw)
        else:
            vo.save(p, d_["cid"], d_["public"], d_["witness_log"], d_["private"], d_["verifier_keys"])
        ok_, r_ = vo.verdict(p, receipt_)
        assert not ok_, f"{name}: accepted"
        assert want is None or want in r_["reason"], f"{name}: {r_['reason']}"
        cases.append((name, r_["reason"]))

    # one byte of one opened chunk (the first read that carries one)
    e = vo.load(path)
    el, rd = next((el, rd) for el in e["private"]["evidence"]["elements"] for rd in el["reads"] if rd.get("chunk"))
    rd["chunk"] = bytes([rd["chunk"][0] ^ 1]) + rd["chunk"][1:]
    rejected(f"one byte of an opened chunk (element ({el['lane']}, {el['seg']}), a {rd['kind']} read)", e,
             want="elements rejected")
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
    assert vo.verdict(p, None)[0], "a line outside the window, without the receipt"
    print("  note: commit 1's line changed and the log resealed is ACCEPTED without the receipt (outside the verified "
          "challenge's window, bound only by the receipt)")
    # a forbidden field in a log line, resealed (C5)
    k = commit_line(r["window"][1])
    ent = json.loads(lines[k])
    ent["slots"] = "00" * 32
    resealed, _ = witness_log.seal([json.loads(ln) for ln in lines[:k]] + [ent] +
                                   [json.loads(ln) for ln in lines[k + 1:-1]])
    rejected("a field added to a log line, resealed, no receipt (C5)", dict(d, witness_log=resealed), receipt_=None)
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
    print(f"offline test: shipped file accepted; {len(cases)} tampered or malformed copies rejected (Reject only)")


if __name__ == "__main__":
    main()
