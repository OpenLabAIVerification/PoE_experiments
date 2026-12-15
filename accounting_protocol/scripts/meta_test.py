"""Small functional test of option meta_chain without weights (a few GiB): the ledger, digest-array and previous-
checkpoint regions, their rules, the checkpoint-buffer swap, both challenge kinds, cheats in each region; and a smoke
test with the option off.   python meta_test.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import b3k  # noqa: E402
import chal  # noqa: E402
import prover  # noqa: E402
import rowmeta  # noqa: E402
import verify  # noqa: E402

FILES = rowmeta.src_files()
M0 = rowmeta.meta(__file__, extra_files=FILES)      # hashes at the start; checked again when the row is written
P = chal.PAGE
keys = prover.Keys(b"prover secret (meta test)", b"verifier secret (meta test)")
fkeys = dict(kvfill=keys.kvfill, pad=keys.pad)


def image(meta, nblocks=999):
    free0 = torch.cuda.mem_get_info()[0]
    kvb = nblocks * 16 * prover.L * prover.SLOT
    return prover.Image(nblocks, keys, 0, margin_bytes=free0 - kvb - (600 << 20), load_weights=False, meta_chain=meta)


def steps(img, n_steps, rng):
    for _ in range(n_steps):
        n = int(rng.choice([1, 7, 64, 300]))
        slots = rng.choice(img.nslots, n, replace=False)
        w = np.stack([rng.integers(0, 50, n), rng.integers(0, 30000, n), slots], 1).astype(np.int64)
        img.step(w)


def transitions(img, T):
    """Every commit's update up to T, each once: the verifier relies on it (a record the ledger names under Λ_T needs
    nothing more than its entry). The prover's chain and announcements stand in for the witness's log here."""
    pub = img.proof_view()
    for u in range(getattr(img, "checked_to", 0) + 1, T + 1):
        verify.verify_transition(pub, img.transition_opening(u), img.chainlog, img.schedlog)
    img.checked_to = max(getattr(img, "checked_to", 0), T)


def check(img, ch, picks=None, m=48, expect_reject=False, tag=""):
    transitions(img, ch["t"])
    ev = img.evidence(ch, f"{tag}-picks".encode(), m, picks=picks)
    pub = img.proof_view()
    # the challenge as the prover saw it (no witness in this test): Λ_T and the last-writer map from commit T's opening
    hd = ch["head"]
    chrec = dict(ch, ledger_root=hd["L"], W=hd["W"], stair=[tuple(x) for x in hd["stair"]])
    lab = verify.active_requests(pub, chrec, img.chainlog)
    stats, ok, bad = {}, 0, {}
    for el in ev["elements"]:
        try:
            verify.verify_element(pub, chrec, fkeys, el, stats, img.chainlog, lab)
            ok += 1
        except verify.Reject as e:
            bad[str(e)] = bad.get(str(e), 0) + 1
    n = len(ev["elements"])
    meta_reads = {k: v for k, v in stats.items() if k.split("_")[0] in ("led", "hid", "ckp")}
    print(f"  {tag}: {ok}/{n} accepted; meta checks {meta_reads}; rejected {bad}", flush=True)
    if not expect_reject:
        assert ok == n, (tag, bad)
    return ok, n, bad, stats


def targets(img):
    mp = img.meta_pages
    return [("led", 0, img.led_bytes), ("led", img.led_bytes, mp["led"] * P), ("hid", 0, img.hid_bytes),
            ("hid", img.hid_bytes, mp["hid"] * P), ("ckp", 0, img.ck_bytes), ("ckp", img.ck_bytes, mp["ck"] * P)]


def picks_for(img, ch, tg, k=6):
    f = img.find_elements(ch, tg, k)
    assert all(len(v) for v in f.values()), ("no element found", f)
    return sorted({p for v in f.values() for p in v})


def main():
    rng = np.random.default_rng(1)
    torch.manual_seed(1)               # the random ledger entries of the cheat below (torch.randint on the GPU)
    img = image(True)
    acc = img.account()
    print(f"meta image: npages {img.npages}, regions {[(r['kind'], r['pages']) for r in img.regions if r['kind'] != 'w']}, "
          f"nslots {img.nslots}, nled {img.nled}, align waste {acc['meta_align_waste']}", flush=True)
    # setup content: filler where it should be
    assert img.led_region[img.led_bytes:img.led_bytes + 1024].cpu().numpy().tobytes() == \
        b3k.fill_ref(keys.pad, b3k.TAG_LED, img.led_bytes, 1024)
    assert img.hid_region[:1024].cpu().numpy().tobytes() == b3k.fill_ref(keys.pad, b3k.TAG_HID, 0, 1024)
    for r in img.ck_regions:
        assert r[P - 1024:P].cpu().numpy().tobytes() == b3k.fill_ref(keys.pad, b3k.TAG_CKP, P - 1024, 1024)
    assert int(img.ledger.abs().sum()) == 0
    steps(img, 80, rng)
    for kind in ("lane128", "kb", "lane128"):
        for i in range(2):
            ch = img.challenge(f"{kind}-{i}".encode(), 1, kind)
            verify.check_prev_response(ch, img.replies)
            print(f"challenge {kind} #{ch['seq']}: prev root {'none (filler)' if ch['prev_response'] is None else 'set'}", flush=True)
            check(img, ch, tag=f"{kind}-{i} random")
            check(img, ch, picks=picks_for(img, ch, targets(img)), tag=f"{kind}-{i} targeted")
            steps(img, 5, rng)
    # a wrong previous root (e.g. the one before) is refused
    ch = img.challenge(b"prev", 1, "lane128")
    bad = dict(ch, prev_response=img.replies[-3])
    try:
        verify.check_prev_response(bad, img.replies)
        raise AssertionError("wrong previous root accepted")
    except verify.Reject as e:
        print(f"wrong previous root: rejected ({e})")
    # cheats, each undone
    mp = img.meta_pages
    for kind in ("lane128", "kb"):
        print(f"cheats ({kind}):")
        lt0, lt1 = img.led_bytes, mp["led"] * P
        b3k.ext().fill(img.led_region.data_ptr() + lt0, lt1 - lt0, 0, img.kt["sim"], 0xBAD7)
        ch = img.challenge(b"c7" + kind.encode(), 1, kind)
        ok, n, why, _ = check(img, ch, picks=picks_for(img, ch, [("led", lt0, lt1)]), expect_reject=True, tag="ledger tail")
        assert ok == 0 and set(why) == {"ledger tail filler"}
        b3k.ext().fill(img.led_region.data_ptr() + lt0, lt1 - lt0, lt0, img.kt["pad"], b3k.TAG_LED)
        # ledger entries of written slots hold other data: Λ_T is the chain's, so the openings of those entries fail
        # (before the ledger root went into the chain: digest-array reads of those slots failed on the record)
        s0 = 2048
        sl = np.array([s for s in range(s0, s0 + 1024) if 0 < img.last_t[s] != img.t])
        assert len(sl) > 100, len(sl)
        st = torch.from_numpy(sl).cuda()
        keep = img.ledger[st].clone()
        img.ledger[st] = torch.randint(-2 ** 31, 2 ** 31 - 1, (len(sl), 8), dtype=torch.int32, device="cuda")
        ch = img.challenge(b"c8" + kind.encode(), 1, kind)
        ok, n, why, _ = check(img, ch, picks=picks_for(img, ch, [("hid", s0 * 32, (s0 + 1024) * 32)]), expect_reject=True,
                              tag="ledger entries")
        assert ok < n and set(why) <= {"ledger opening", "ledger opening (digest array)", "digest array: record opening",
                                        "record opening"}, why
        img.ledger[st] = keep
        # digest array body and tail
        hk = img.hid_region[:img.hid_bytes].clone()
        b3k.ext().fill(img.hid_region.data_ptr(), img.hid_bytes, 0, img.kt["sim"], 0xBAD9)
        b3k.ext().fill(img.hid_region.data_ptr() + img.hid_bytes, mp["hid"] * P - img.hid_bytes, 0, img.kt["sim"], 0xBADA)
        img.kv_hiddig_from_log = True
        ch = img.challenge(b"c9" + kind.encode(), 1, kind)
        ok, n, why, _ = check(img, ch, picks=picks_for(img, ch, [("hid", 0, img.hid_bytes)]), expect_reject=True,
                              tag="digest array")
        assert ok == 0 and set(why) <= {"digest array: record opening", "digest array filler"}, why
        ok, n, why, _ = check(img, ch, picks=picks_for(img, ch, [("hid", img.hid_bytes, mp["hid"] * P)]),
                              expect_reject=True, tag="digest array tail")
        assert ok == 0 and set(why) <= {"digest array filler", "digest array: record opening"}, why
        ok, n, why, st_ = check(img, ch, m=48, expect_reject=True, tag="digest array (random; KV openings from the log)")
        assert not any(k.startswith("record") for k in why), why
        img.kv_hiddig_from_log = False
        img.hid_region[:img.hid_bytes].copy_(hk)
        b3k.ext().fill(img.hid_region.data_ptr() + img.hid_bytes, mp["hid"] * P - img.hid_bytes, img.hid_bytes, img.kt["pad"],
                       b3k.TAG_HID)
        # the previous checkpoints overwritten after their reply
        r = img.ck_regions[img.ckp_buf]
        b3k.ext().fill(r.data_ptr(), 4 << 20, 0, img.kt["sim"], 0xBADB)
        b3k.ext().fill(r.data_ptr() + img.ck_bytes, mp["ck"] * P - img.ck_bytes, 0, img.kt["sim"], 0xBADC)
        ch = img.challenge(b"c10" + kind.encode(), 1, kind)
        ok, n, why, _ = check(img, ch, picks=picks_for(img, ch, [("ckp", 0, 4 << 20)]), expect_reject=True, tag="checkpoints")
        # an element aimed at the body can also read the (equally overwritten) tail: either reason rejects the cheat
        assert ok == 0 and "previous checkpoints opening" in why and \
            set(why) <= {"previous checkpoints opening", "checkpoint buffer filler"}, why
        ok, n, why, _ = check(img, ch, picks=picks_for(img, ch, [("ckp", img.ck_bytes, mp["ck"] * P)]), expect_reject=True,
                              tag="checkpoints tail")
        assert ok == 0 and set(why) <= {"checkpoint buffer filler", "previous checkpoints opening"}, why
        b3k.ext().fill(r.data_ptr() + img.ck_bytes, mp["ck"] * P - img.ck_bytes, img.ck_bytes, img.kt["pad"], b3k.TAG_CKP)
        # control
        ch = img.challenge(b"ctl" + kind.encode(), 1, kind)
        check(img, ch, tag="control random")
        check(img, ch, picks=picks_for(img, ch, targets(img)), tag="control targeted")
    del img
    torch.cuda.empty_cache()
    print("option off (smoke):")
    img = image(False)
    steps(img, 20, rng)
    for kind in ("lane128", "kb"):
        ch = img.challenge(f"off-{kind}".encode(), 1, kind)
        assert "seq" not in ch
        check(img, ch, tag=f"off {kind}")
    print("meta_test: all checks passed")
    if len(sys.argv) > 1:              # result file (every assert above passed)
        import json
        json.dump(dict(passed=True, meta=rowmeta.recheck(M0, __file__, FILES)), open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
