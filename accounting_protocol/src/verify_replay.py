"""The offline statement by replay (SPEC 8.2; the revision of 2026-12-15, night), on a GPU: the verifier rebuilds the
image a challenge read from the committed history and reruns the whole challenge over it.

    v = ReplayVerifier(img, public, salt, witness_log_bytes, receipt, kept, sim_key)
    out = v.run(cids)          # every chosen challenge accepted, or Reject at the first failure

img is the verifier's own prover.Image: the public record's sizes (the prover's pad, pad_pages), the verifier's own
filler, the weights loaded by the verifier, the keys opened from the private inputs. Its record must equal the
committed one (canonical JSON, under the logged C_L).

One pass over the commits t = 1 .. T_max (the local checks, hashing only):
  - the age-limit rule (src/agelimit.py) on the committed events and rows gives each step's resets and restores;
    the injected rows must be what the inject events and the block tables give;
  - S_{t,0} recomputed (slot list, resets, restores) against the log: exactly one announcement per commit;
  - the ledger (the image's own ledger region) updated: resets to zero, restores to the record they restore, the
    commit's kept records; Λ_t its root; the workspace's last-writer map with the ws_age expiry, W_t; E_t from the
    events; D_t from the kept records; R_t against the log.
At each chosen challenge (when the pass reaches its T, or T+1 with a step in flight), the global part:
  1. the replay set (agelimit.AgePolicy.replay_set: the requests whose writes the memory holds, those that hold slots,
     the step in flight, closed under prefix-cache hit sources) and its first step u0;
  2. the window u0 .. T replayed for the replay set's rows only: the steps' resets, restores and injected KV, then
     the rows' stand-in KV (written in place, every layer) and output rows; their records recomputed (scratch ledger)
     and compared with the kept records: a record over other data is rejected here;
  3. the step in flight: its resets, restores and injected KV, its forward's KV below the gate's layer count;
  4. the rebuilt KV equals the committed state slot by slot (every slot holds the write its ledger entry names, or
     filler): a check of the closure (an unexplained entry is rejected);
  5. the digest array (output digests of the ledger's writes, filler elsewhere), the workspace (filler, the forwards
     the map names replayed, the step in flight up to its gate), the ledger at T: the image byte by byte (SPEC 8.3);
  6. the challenge rerun with the effective nonce; its response root must be the reply's.
Times per phase: the stand-in inference (KV rows, output rows, workspace forwards) apart from the protocol's own
work (records, roots, chain, the challenge).
"""
import time

import blake3
import numpy as np
import torch

import agelimit
import b3k
import chal_kb
import verify as vf
import witness_log
from prover import HID, L, SLOT, TAG_INJ, TAG_SIM, act_pieces, memcpy2d_h2d, runs_of
from verify import Reject


class Kept:
    """The prover's kept metadata (prover.Image.kept_metadata) as per-commit views; malformed: Reject."""

    def __init__(self, z):
        try:
            self.nstep, self.n, self.n_inj = (np.asarray(z[k], dtype=np.int64) for k in ("nstep", "n", "n_inj"))
            self.T = len(self.n)
            self.off = np.concatenate([[0], np.cumsum(self.n)])
            self.rows = np.asarray(z["rows"], dtype=np.int64).reshape(-1, 3)
            self.recs = np.asarray(z["recs"], dtype=np.uint8).reshape(-1, 32)
            self.ev = {}
            for f, w in (("release", 1), ("bind", 4), ("inject", 3), ("resets", 1), ("restores", 3)):
                lens = np.asarray(z[f + "_lens"], dtype=np.int64)
                a = np.asarray(z[f], dtype=np.int64)
                self.ev[f] = (a.reshape(-1, w) if w > 1 else a.reshape(-1), np.concatenate([[0], np.cumsum(lens)]))
                if len(lens) != self.T or self.ev[f][1][-1] != len(self.ev[f][0]):
                    raise ValueError(f)
        except (KeyError, ValueError, TypeError) as e:
            raise Reject(f"kept metadata malformed ({e})") from None
        if len(self.nstep) != self.T or len(self.n_inj) != self.T or self.rows.shape[0] != self.off[-1] or \
                self.recs.shape[0] != self.off[-1] or (self.n_inj < 0).any() or (self.n_inj > self.n).any():
            raise Reject("kept metadata malformed (lengths)")

    def rows_of(self, t):
        return self.rows[self.off[t - 1]:self.off[t]]

    def recs_of(self, t):
        return self.recs[self.off[t - 1]:self.off[t]]

    def get(self, f, t):
        a, o = self.ev[f]
        return a[o[t - 1]:o[t]]


class ReplayVerifier:
    def __init__(self, img, public, salt, wlog, receipt, kept, sim_key, log=print):
        self.img, self.log = img, log
        t0 = time.time()
        E = witness_log.read(wlog, receipt)                 # the seal (and the receipt the witness gave)
        self.lines = witness_log.commitments_only(wlog)     # C5: commitments, indices, times and the plan only
        st = witness_log.state(E)                           # the order rules (SPEC 8.1)
        if st["layout"] is None or vf.layout_commitment(public, salt) != st["layout"]:
            raise Reject("layout opening: the public record and salt do not give the layout commitment the witness logged")
        if vf.canonical(img.public()) != vf.canonical(public):
            raise Reject("the verifier's rebuilt image does not have the committed public record (layout, filler "
                         "digests, keys, weights)")
        if st["plan"]["m"] != 0:
            raise Reject("the witness's plan has a draw (m > 0): not the replay statement")
        if "replay" not in public:
            raise Reject("the public record has no replay fields (unit, kv_age, ws_age)")
        self.public, self.rp = public, public["replay"]
        self.pub = dict(public, keys=dict(chain=img.keys.chain, led=img.keys.led, dstep=img.keys.dstep))
        self.chain, self.sched = st["chain"], st["sched"]
        self.E = E
        self.challenges = st["challenges"]
        self.kept = kept if isinstance(kept, Kept) else Kept(kept)
        if self.kept.T != len(self.chain) - 1:
            raise Reject(f"kept metadata for {self.kept.T} commits; the witness logged {len(self.chain) - 1}")
        if sorted(self.sched) != [(t, 0) for t in range(1, len(self.chain) + (1 if st["pending"] else 0))]:
            raise Reject("announcements: not exactly one per commit (one commit per step)")
        self.sim = sim_key
        n = img.nslots
        # scratch for the replayed records and their output digests: in the checkpoint buffer, idle until the rerun
        # (the verifier's image is the prover's, allocation for allocation; nothing more is allocated)
        if img.meta_chain and img.ck_region.numel() >= 32 * (img.nled + n):
            v = img.ck_region[:32 * (img.nled + n)].view(torch.int32)
            self.sled, self.shid = v[:8 * img.nled].view(img.nled, 8), v[8 * img.nled:].view(n, 8)
        else:
            self.sled = torch.zeros(img.nled, 8, dtype=torch.int32, device="cuda")
            self.shid = torch.zeros(n, 8, dtype=torch.int32, device="cuda")
        self.vu = np.full(n, -1, dtype=np.int64)            # the rebuilt KV: per slot the write it holds (-1 filler,
        self.vi = np.full(n, -1, dtype=np.int64)            #   -2 a restore of content outside the replay set, -3 a
        #                                                     step in flight's lower layers over older content)
        self.resets, self.restores = {}, {}
        self.debug_digests = None                           # debugging: the prover's region digests per challenge
        self.t_setup = time.time() - t0

    # ---------------- helpers ----------------
    def _tag(self, u, i):
        K = self.kept
        return (TAG_INJ if i < K.n_inj[u - 1] else TAG_SIM) ^ int(K.nstep[u - 1])

    def _filler(self, slots):
        """KV rows of these slots back to the verifier's filler (its pinned host copy), one 2-D copy per run."""
        img = self.img
        s = torch.cuda.current_stream().cuda_stream
        for a, b in runs_of(np.sort(slots)):
            memcpy2d_h2d(img.kv.data_ptr() + a * SLOT, img.layer_bytes, img.fill_host["kv"].data_ptr() + a * SLOT,
                         img.layer_bytes, (b - a) * SLOT, L, s)

    def _pre(self, u, Rset, st):
        """Step u's work before its forward, on the rebuilt KV: resets, restores (content of the replay set only), the
        replay set's injected rows. Returns the injected rows' indices it wrote."""
        img, K = self.img, self.kept
        rs = self.resets[u]
        if len(rs):
            d = rs[self.vu[rs] != -1]
            self._filler(d)
            self.vu[rs], self.vi[rs] = -1, -1
            st["filler_slots"] += len(d)
        rst = self.restores[u]
        if len(rst):
            w = np.array([K.rows_of(uu)[ii, 0] for _, uu, ii in rst.tolist()], dtype=np.int64)
            inR = np.isin(w, Rset)
            tags = np.array([self._tag(uu, ii) for _, uu, ii in rst.tolist()], dtype=np.int64)
            for tg in np.unique(tags[inR]).tolist():
                img.fill_slots(rst[inR & (tags == tg), 0], tg)
            self.vu[rst[:, 0]] = np.where(inR, rst[:, 1], -2)
            self.vi[rst[:, 0]] = np.where(inR, rst[:, 2], -2)
            st["restored_slots"] += int(inR.sum())
        rows = K.rows_of(u)
        ni = int(K.n_inj[u - 1])
        idx = np.nonzero(np.isin(rows[:ni, 0], Rset) & (rows[:ni, 2] >= 0))[0]
        if len(idx):
            img.fill_slots(rows[idx, 2], TAG_INJ ^ int(K.nstep[u - 1]))
            self.vu[rows[idx, 2]], self.vi[rows[idx, 2]] = u, idx
        return idx

    def _records(self, u, idx, inj, st):
        """Records of rows idx of commit u, recomputed from the rebuilt KV (in place) and the stand-in output rows
        (injected rows: a zero row), against the kept records."""
        img, K = self.img, self.kept
        rows = K.rows_of(u)
        ni = int(K.n_inj[u - 1])
        T_ = img.hidden.shape[0]
        base = (int(K.nstep[u - 1]) % 4096) << 26             # the stand-in output rows (prover.forward_proxy's)
        RB = HID * 2
        got = []
        for a in range(0, len(idx), T_):
            ii = idx[a:a + T_]
            req_t, pos_t, slots_t, ids_t = img._rows_dev(rows[ii])
            if not inj:                                       # the chunk's output rows, in order, at the buffer's start
                d = 0
                for r0, r1 in runs_of(ii - ni):
                    b3k.ext().fill(img.hidden.data_ptr() + d * RB, (r1 - r0) * RB, base + r0 * RB, img.kt["sim"], TAG_SIM)
                    d += r1 - r0
            h = img.zrow.expand(len(ii), HID) if inj else img.hidden[:len(ii)]
            b3k.ext().records(img.kv.data_ptr(), img.layer_bytes, L, SLOT, h, ids_t, pos_t, slots_t, req_t, img.kt["rec"],
                              img.rec, self.sled, self.shid, img.kvd)
            got.append(img.rec[:len(ii)].cpu().numpy().view(np.uint8).reshape(-1, 32))
        if len(idx):
            got = np.concatenate(got)
            bad = np.nonzero((got != K.recs_of(u)[idx]).any(1))[0]
            if len(bad):
                i = int(idx[bad[0]])
                raise Reject(f"commit {u}: the record of row {i} (request {rows[i, 0]}, position {rows[i, 1]}, slot "
                             f"{rows[i, 2]}) is not what the replay gives ({len(bad)} such rows)")
            st["records"] += len(idx)

    # ---------------- the pass ----------------
    def run(self, cids=None):
        img, K, pub = self.img, self.kept, self.pub
        pol = agelimit.AgePolicy(img.nslots // agelimit.BS, self.rp["kv_age"])
        last = self.challenges[-1] if self.challenges else None      # open when the session closed: not answered
        self.open_at_end = [last["cid"]] if last is not None and last["reply"] is None and not last["missed"] else []
        want = set(range(len(self.challenges))) - set(self.open_at_end) if cids is None else set(cids)
        at, pend = {}, {}
        for c in self.challenges:
            if c["cid"] not in want:
                continue
            rec = witness_log.challenge_record(self.E, c["cid"])       # the reply rules (SPEC 8.1)
            (pend if rec["pending"] else at).setdefault(rec["t"], []).append(rec)
            if rec["pending"] > 1:
                raise Reject(f"challenge {c['cid']}: more than one announced step in flight (one commit per step)")
        out, stair, tm = [], [], dict(policy=0.0, ledger=0.0, chain=0.0)
        led = img.ledger
        ck = pub["keys"]["chain"]
        ws_age = int(self.rp["ws_age"])
        for t in range(1, K.T + 1):
            h0 = time.perf_counter()
            rows = K.rows_of(t)
            n, ni = rows.shape[0], int(K.n_inj[t - 1])
            snap = (pol.content_u.copy(), pol.content_i.copy()) if (t - 1) in pend else None
            binds = K.get("bind", t)
            if not np.array_equal(agelimit.injected_rows(K.get("inject", t), binds, pol.tables()), rows[:ni]):
                raise Reject(f"commit {t}: the injected rows are not what the inject events and block tables give")
            try:
                rs, rst = pol.step(t, K.get("release", t), binds, rows)
            except (AssertionError, ValueError) as e:              # vllm_obs.replay.TraceError is a ValueError
                raise Reject(f"commit {t}: the committed events do not replay ({e})") from None
            self.resets[t], self.restores[t] = rs, rst
            tm["policy"] += time.perf_counter() - h0
            h0 = time.perf_counter()
            S = vf.sched_commitment(ck, self.chain[t - 1], t, 0, rows[:, 2].astype("<i8").tobytes(),
                                    rs.astype("<i8").tobytes(), rst.astype("<i8").tobytes())
            if S != self.sched[(t, 0)]:
                why = "" if (np.array_equal(K.get("resets", t), rs) and np.array_equal(K.get("restores", t), rst)) else \
                    " (the prover's kept resets or restores differ from the rule's)"
                raise Reject(f"commit {t}: the announcement is not the step's slot list, resets and restores{why}")
            tm["chain"] += time.perf_counter() - h0
            for c in pend.get(t - 1, ()):                           # the image at T = t-1 with step t in flight
                out.append(self.challenge(c, pol, snap, stair))
            h0 = time.perf_counter()
            for a, b in runs_of(rs):                               # commit t: the ledger update
                led[a:b].zero_()
            if len(rst):
                img._put_rows(led, rst[:, 0], np.stack([K.recs_of(u)[i] for _, u, i in rst.tolist()]).view(np.int32))
            ok = rows[:, 2] >= 0
            img._put_rows(led, rows[ok, 2], K.recs_of(t)[ok].view(np.int32))
            b3k.ext().root(led.data_ptr(), img.nled * 32, img.kt["led"], img._root_scratch(img.nled * 32), img.root_out)
            Lt = img.root_out.cpu().numpy().tobytes()
            tm["ledger"] += time.perf_counter() - h0
            h0 = time.perf_counter()
            if n - ni:
                stair = vf.stair_update(stair, vf.act_end(n - ni), vf.fid(t, 0))
            stair = vf.stair_expire(stair, t, ws_age)
            W = vf.stair_hash(pub, stair)
            Et = vf.events_hash(pub, dict(release=K.get("release", t), bind=binds, restore=rst, inject=K.get("inject", t)))
            D = blake3.blake3(K.recs_of(t).tobytes(), key=pub["keys"]["dstep"]).digest()
            if vf.chain_value(pub, self.chain[t - 1], t, n, D, Lt, W, Et) != self.chain[t]:
                raise Reject(f"commit {t}: the chain value is not what the kept records, the ledger, the map and the "
                             f"events give")
            tm["chain"] += time.perf_counter() - h0
            for c in at.get(t, ()):
                out.append(self.challenge(c, pol, None, stair))
        return dict(challenges=out, steps=K.T, open_at_end=self.open_at_end, pass_s={k: round(v, 3) for k, v in tm.items()},
                    setup_s=round(self.t_setup, 3))

    # ---------------- one challenge ----------------
    def challenge(self, c, pol, snap, stair):
        """c: the witness's record (T, pending, gate, response); pol: the rule's state after T (or after step T+1's
        events, with snap the content before them); stair: the map at T."""
        img, K = self.img, self.kept
        T, t1 = c["t"], (c["t"] + 1 if c["pending"] else None)
        st = dict(filler_slots=0, restored_slots=0, records=0, kv_rows=0)
        ph = {}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # 1. the replay set
        extra = set(K.rows_of(t1)[:, 0].tolist()) if t1 else set()
        if snap is not None:
            cu, ci = snap
            for uu in np.unique(cu[cu >= 0]).tolist():
                extra.update(np.unique(K.rows_of(uu)[ci[cu == uu], 0]).tolist())
        R, u0 = pol.replay_set(extra)
        Rset = np.array(sorted(R), dtype=np.int64)
        ph["replay_set"] = time.perf_counter() - t0
        # 2. the window, the replay set's rows only
        t0 = time.perf_counter()
        d = np.nonzero(self.vu != -1)[0]                    # the previous challenge's rebuilt KV back to filler
        self._filler(d)
        self.vu[:], self.vi[:] = -1, -1
        st["filler_slots"] += len(d)
        torch.cuda.synchronize()
        ph["clean"] = time.perf_counter() - t0
        ph["kv_standin"] = ph["records"] = 0.0
        rows_R = 0
        for u in range(u0, T + 1):
            t0 = time.perf_counter()
            inj = self._pre(u, Rset, st)
            rows = K.rows_of(u)
            ni = int(K.n_inj[u - 1])
            fw = ni + np.nonzero(np.isin(rows[ni:, 0], Rset) & (rows[ni:, 2] >= 0))[0]
            if len(fw):
                img.fill_slots(rows[fw, 2], TAG_SIM ^ int(K.nstep[u - 1]))
                self.vu[rows[fw, 2]], self.vi[rows[fw, 2]] = u, fw
            st["kv_rows"] += len(inj) + len(fw)
            torch.cuda.synchronize()
            t1_ = time.perf_counter()
            ph["kv_standin"] += t1_ - t0
            self._records(u, inj, True, st)
            self._records(u, fw, False, st)
            ph["records"] += time.perf_counter() - t1_
            rows_R += len(inj) + len(fw)
        # 3. the step in flight
        t0 = time.perf_counter()
        part = np.zeros(0, dtype=np.int64)
        if t1:
            self._pre(t1, Rset, st)
            rows = K.rows_of(t1)
            ni = int(K.n_inj[t1 - 1])
            lg = chal_kb.layers_of_gate(c["gate"], L)
            fw = ni + np.nonzero(rows[ni:, 2] >= 0)[0]
            if lg >= L:
                img.fill_slots(rows[fw, 2], TAG_SIM ^ int(K.nstep[t1 - 1]))
                self.vu[rows[fw, 2]], self.vi[rows[fw, 2]] = t1, fw
            elif lg > 0:
                img.fill_slots(rows[fw, 2], TAG_SIM ^ int(K.nstep[t1 - 1]), layers=lg)
                part = rows[fw, 2]
            else:
                part = rows[fw, 2]
        torch.cuda.synchronize()
        ph["inflight"] = time.perf_counter() - t0
        # 4. the rebuilt KV is the committed state, slot by slot
        t0 = time.perf_counter()
        cu, ci = pol.content_u.copy(), pol.content_i.copy()
        if len(part):
            cu[part], ci[part] = snap[0][part], snap[1][part]      # the layers above the gate: the content at T
        bad = np.nonzero((self.vu != cu) | (self.vi != ci))[0]
        if len(bad):
            s = int(bad[0])
            raise Reject(f"challenge {c['cid']}: {len(bad)} slots of the rebuilt KV are not the committed state (slot "
                         f"{s}: rebuilt {self.vu[s]}/{self.vi[s]}, committed {cu[s]}/{ci[s]})")
        ph["closure"] = time.perf_counter() - t0
        # 5. digest array, workspace (the ledger region holds the ledger at T: the pass's own)
        t0 = time.perf_counter()
        if img.meta_chain:
            ct_u, ct_i = (snap if snap is not None else (pol.content_u, pol.content_i))
            b3k.ext().fill(img.hid_region.data_ptr(), img.hid_region.numel(), 0, img.kt["pad"], b3k.TAG_HID)
            hs = np.nonzero(ct_u >= 0)[0]
            T_ = img.pidx.shape[0] if img.prealloc else len(hs)
            for a in range(0, len(hs), max(T_, 1)):
                k = min(T_, len(hs) - a)
                ix = img.pidx[:k] if img.prealloc else torch.empty(k, dtype=torch.int64, device="cuda")
                ix.copy_(torch.from_numpy(hs[a:a + k]))
                hb = img.phid[:k] if img.prealloc else torch.empty(k, 8, dtype=torch.int32, device="cuda")
                torch.index_select(self.shid, 0, ix, out=hb)
                img.hiddig.index_copy_(0, ix, hb)
        torch.cuda.synchronize()
        ph["digests"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        ws = img.workspace
        b3k.ext().fill(ws.data_ptr(), ws.numel(), 0, img.kt["pad"], b3k.TAG_ACT)
        for end, f in reversed(stair):                       # oldest first: each forward overwrote a prefix
            u, _ = vf.fid_split(f)
            nf = int(K.n[u - 1] - K.n_inj[u - 1])
            img.forward_proxy(None, nf, write_kv=False, pieces=act_pieces(nf), seed_t=f, ws=ws)
        if t1:
            nf = int(K.n[t1 - 1] - K.n_inj[t1 - 1])
            g = c["gate"]
            img.forward_proxy(None, nf, write_kv=False, pieces=act_pieces(nf), seed_t=vf.fid(t1, 0), ws=ws,
                              stop_at=None if g < 0 else g)
        torch.cuda.synchronize()
        ph["workspace_standin"] = time.perf_counter() - t0
        # 6. the challenge
        t0 = time.perf_counter()
        ne = chal_kb.gate_nonce(c["nonce"], c["gate"]) if t1 else c["nonce"]
        co = img.chal_of(c["kind"])
        co.run(ne, 1)
        nb = co.ck.numel() * 8
        b3k.ext().root(co.ck.data_ptr(), nb, img.kt["resp"], img._root_scratch(nb), img.root_out)
        resp = img.root_out.cpu().numpy().tobytes()
        ph["challenge"] = time.perf_counter() - t0
        if len(part):          # the step in flight's lower layers stay in the rebuilt KV: the next challenge cleans them
            self.vu[part], self.vi[part] = -3, -3
        if resp != c["response"]:
            diff = ""
            if self.debug_digests is not None and c["cid"] in self.debug_digests:
                mine, theirs = img.region_digests(), self.debug_digests[c["cid"]]
                diff = f" (debugging: regions that differ from the prover's: {[k for k in mine if mine[k] != theirs.get(k)]})"
            raise Reject(f"challenge {c['cid']}: the rerun over the rebuilt image gives another response root{diff}")
        wr = len({int(x) for x in Rset})
        return dict(cid=c["cid"], T=T, pending=c["pending"], gate=c["gate"], u0=int(u0), window=int(T - u0 + 1),
                    replay_set=wr, replay_rows=int(rows_R), **st, seconds={k: round(v, 4) for k, v in ph.items()},
                    response_ms=c["response_ms"])
