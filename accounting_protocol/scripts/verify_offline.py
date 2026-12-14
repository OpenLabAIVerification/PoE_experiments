"""Offline verification from a saved evidence file only (no prover state). The public part (layout, weights root,
key commitment, the witness's log) is checked to hold nothing else; the rest is what a proof would take as private
inputs: keys (against the commitment), the drawn commit updates, the challenge record's openings, the sample (the
witness's draw), every element, each sampled KV read labelled by the verifier.
  python verify_offline.py EVIDENCE.pkl
Workspace reads attributed to a forward need that forward's replay (a GPU here, an inference proof in deployment):
without it they are counted as not checked offline, and their elements are not counted as accepted."""
import pickle
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import verify  # noqa: E402


class NeedsReplay(Exception):
    pass


def no_replay(t, n, stop):
    raise NeedsReplay()


d = pickle.load(open(sys.argv[1], "rb"))
wl, cid, pv, fkeys = d["witness"], d["cid"], d["private"], d["verifier_keys"]
if "witness_log" in d:                                # the witness's own log: its view and the rules of SPEC 8.1
    import witness_log
    wl = witness_log.log_view(d["witness_log"])
    wl["challenges"][cid] = witness_log.challenge_record(d["witness_log"], cid)
t0 = time.time()
verify.check_public(d["public"], wl)                  # nothing but commitments and sizes in what is public
pub = verify.statement(d["public"], pv)               # keys against the commitment, digests against the weights root
ex, ev, ops = pv["openings"], pv["evidence"], pv["transitions"]
wrec = wl["challenges"][cid]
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
                              act_oracle=no_replay)
        ok += 1
    except NeedsReplay:
        replay += 1
    except verify.Reject as e:
        bad.append((el["lane"], el["seg"], str(e)))
print(f"public part: commitments and sizes only; keys match the commitment; sample = the witness's draw "
      f"({len(ev['elements'])} elements); "
      + f"every commit's update since the previous challenge ok (commits {wrec['t_prev'] + 1}..{wrec['t']}, {len(ops)}; "
      f"the ledger root before them was established by the previous challenge's check); "
      + f"{ok} accepted, {len(bad)} rejected, {replay} "
      f"need a workspace replay; reads (labels as the verifier derived them) {stats}; {time.time() - t0:.1f} s; "
      f"rejected {bad[:5]}")
if len(sys.argv) > 2:                         # result row
    import json
    import rowmeta
    json.dump(dict(evidence=os.path.basename(sys.argv[1]), cid=cid, every_commit=wrec["mt"] == 0,
                   window=[wrec["t_prev"] + 1, wrec["t"]], commit_updates=len(ops), elements=len(ev["elements"]),
                   accepted=ok, rejected=len(bad), need_replay=replay, reads=stats, seconds=round(time.time() - t0, 1),
                   meta=rowmeta.meta(__file__, extra_files=rowmeta.src_files())), open(sys.argv[2], "w"), indent=1)
