"""CPU replay of the archived import records. The row contains counts only."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

import blake3
import numpy as np

import b3k
import engine as e
import rowmeta
import state
import verify
import witness_log


def check(ok, where):
    if not ok:
        raise ValueError(where)


def digest(k, x):
    return blake3.blake3(x, key=k).digest()


def build(bank, index, info, key):
    path = bank / f"{index}.kv"
    n = info["n"]
    check(path.stat().st_size == n*e.LAYERS*e.SLOT, "length")
    a = np.memmap(path, mode="r", dtype=np.uint8, shape=(e.LAYERS, n, e.SLOT))
    check(blake3.blake3(a, max_threads=4).hexdigest() == info["digest"], "bank digest")
    # Keep only keyed per-token digests, under this run's record key.
    out = []
    for j in range(0, n, 256):
        x = np.ascontiguousarray(a[:, j:j+256].transpose(1, 0, 2))
        out.extend(digest(key, row) for row in x)
    return out, a[:, 0].copy()


def counterexamples(row, kv, key, d, z, rec):
    hdr = row.tobytes()
    stream = blake3.blake3(key=key)
    for layer in kv:
        stream.update(layer)
    check(stream.digest() == d, "layer streaming")
    check(b3k.record_from_digests(key, d, z, hdr) == rec, "control")
    moved = row.copy()
    moved[3] ^= 1
    check(b3k.record_from_digests(key, d, z, moved.tobytes()) != rec, "slot binding")
    other = bytes([key[0] ^ 1]) + key[1:]
    check(digest(other, kv) != d, "key binding")
    check(digest(key, kv[::-1].copy()) != d, "ordering")
    # A cached digest still yields the published record if the transfer silently
    # changes one byte. Hashing the destination detects the change.
    changed = kv.copy()
    changed[-1, -1] ^= 1
    check(b3k.record_from_digests(key, digest(key, changed), z, hdr) != rec, "destination byte")


def replay(bank, archive, tag):
    run = archive / tag
    r = json.loads(Path(f"results/commit_time/{tag}.json").read_bytes())
    book = (bank / "manifest.json").read_bytes()
    check(hashlib.sha256(book).hexdigest() == r["bank"], "manifest")
    entries = json.loads(book)["entries"]
    src = {(o["n"], o["prompt"]): j for j, o in enumerate(entries)}
    check(len(src) == len(entries), "ambiguous prefix")
    secret = (run / "setup.key").read_bytes()
    kp = dict(keys={k: verify.derive(secret, k) for k in verify.KEY_NAMES})
    key = kp["keys"]["rec"]
    zero = digest(key, bytes(e.HIDDEN*2))
    log = witness_log.state(witness_log.read(run / "witness.log", r["receipt"]))
    roots = (run / "roots.bin").read_bytes()
    ix = np.fromfile(run / "index.bin", "<u8")
    check(len(ix) == log["T"]+1 == len(r["steps"]["step"])+1 and ix[0] == 0
          and (ix[1:] > ix[:-1]).all() and ix[-1] == (run / "steps.bin").stat().st_size
          and len(roots) == 32*log["T"], "index")
    ledger = np.zeros((e.BLOCKS*e.BS, 32), np.uint8)
    count = Counter()
    cache = {}
    with (run / "steps.bin").open("rb") as f:
        for i, size in enumerate(np.diff(ix)):
            s = state.Step.decode(i+1, f.read(int(size)))
            check(s.ni == r["steps"]["incoming"][i] and len(s.rows)-s.ni == r["steps"]["forward"][i],
                  "matching step")
            check(s.announcement(kp, log["chain"][i]) == log["sched"][i+1, 0], "announcement")
            rebuilt = bytearray(s.records)
            t = 0
            for q, pos, num in s.inject:
                n = int(num)
                rows = s.rows[t:t+n]
                check((rows[:, 0] == q).all() and (rows[:, 1] == np.arange(pos, pos+n)).all(), "sequence")
                h = blake3.blake3(rows[:, 2].tobytes()).hexdigest()
                k = src[n, h]
                count["injections"] += 1
                first = k not in cache
                if first:
                    dig, sample = build(bank, k, entries[k], key)
                    counterexamples(rows[0], sample, key, dig[0], zero, s.records[t*32:t*32+32])
                    count["controls"] += 1
                    cache[k] = (dig, rows.copy(), s.records[t*32:(t+n)*32])
                    count["cold"] += n
                else:
                    count["repeat"] += n
                dig, old, oldrec = cache[k]
                records = b"".join(b3k.record_from_digests(key, d, zero, row.tobytes())
                                   for d, row in zip(dig, rows, strict=True))
                check(records == s.records[t*32:(t+n)*32], "imported record")
                rebuilt[t*32:(t+n)*32] = records
                if not first:
                    count["moved"] += int(np.count_nonzero(old[:, 3] != rows[:, 3]))
                    count["identical_header"] += int((old == rows).all(axis=1).sum())
                    count["identical_record"] += int((np.frombuffer(records, "V32") ==
                                                      np.frombuffer(oldrec, "V32")).sum())
                t += n
            check(t == s.ni, "all imports")
            count["steps_with_imports"] += int(t > 0)
            count["imports"] += t
            count["forward"] += len(s.rows)-t
            s.records = bytes(rebuilt)
            ledger[s.rs] = 0
            ledger[s.rows[:, 3]] = np.frombuffer(s.records, np.uint8).reshape(-1, 32)
            root = blake3.blake3(ledger, key=kp["keys"]["led"], max_threads=4).digest()
            check(root == roots[32*i:32*(i+1)], "ledger")
            check(s.commit(kp, log["chain"][i], root) == log["chain"][i+1], "chain")
            count["commits"] += 1
    return dict(unit=r["unit"], source_job=r["meta"]["job_id"], **count)


def main():
    parser = ArgumentParser()
    for arg in ("bank", "archive", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    tags = ("p1", "d1")
    files = [m.__file__ for m in (b3k, e, rowmeta, state, verify, witness_log)]
    files += [f"results/commit_time/{a}.json" for a in tags]
    m = rowmeta.meta(__file__, ["<BANK>", "<ARCHIVE>", "<OUT>"], files)
    rows = []
    for tag in tags:
        rows.append(replay(args.bank, args.archive, tag))
        print(rows[-1], flush=True)
    with args.out.open("x") as f:
        json.dump(dict(meta=rowmeta.recheck(m, __file__, files), rows=rows), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
