"""An age limit on inactive residue in HBM: what it would cost, computed on a CPU from the recorded vLLM traces (the
rows of results/vllm_trace_v1_30min and results/vllm_trace_v1; no GPU).

  python scripts/age_limit.py [--results results] [--out results/age_limit/age_limit.json] [--check-every 499]
  python scripts/age_limit.py --traces results/vllm_trace_v1_w30_prefill results/vllm_trace_v1_w30_decode \
      --limits 0 1 2 4 8 16 64 256 1024 --out results/age_limit/age_limit_units.json

Emulated units of disaggregated serving (--traces; scripts/vllm_trace_v1.py --unit): a decode unit's prompt KV,
injected by vLLM's DecodeBenchConnector without a forward (the trace's fill), counts as written in its step, before
the forward's writes. Per workload also: vacancies (how many steps a block that no request holds stays unbound,
until a fresh allocation or a prefix hit binds it), the free blocks when each step is scheduled, the forward's and
the injected KV slots, and the steps' time less the tracer's own (no bare run of these units exists).

The rule: inactive content in HBM gets an age limit of N engine steps. KV: a block that no live request has held for
more than N steps is overwritten with filler; before that it may be copied (offloaded) to host memory or disk, so that
a later prefix-cache hit can be served from there; active KV (blocks a live request holds) is not touched. The
activation workspace: bytes beyond the current step's footprint that still hold an older step's activations are
residue too, and are overwritten once older than N steps. For N in NS and with no limit (as recorded), per workload.

Ages and when the limit applies. The state of step t is the one after its events (coverage.py's): its releases,
binds, prefix hits and KV writes, and its forward's activations. Age is counted in forward passes, at step
boundaries. KV: a block whose last holder was released in step s's events (and that nothing bound again in that
step) is inactive from step s's forward on; at the boundary after step t it has been inactive for t - s + 1 steps.
Workspace: bytes last written by step s's forward and not by steps s+1..t are, after step t, t - s steps old. At every
boundary, inactive content older than N is overwritten (N = 0: no inactive content survives a boundary). A prefix hit
in step t on a block that became inactive in step s finds it in HBM iff t - s <= N (it has been inactive for t - s
steps before the hit); otherwise it is served from host or disk (offload), or recomputed (no offload).

KV, from the replay of the scheduler's events (src/vllm_obs/replay.py, as coverage.trace_intervals drives it; the
events as scripts/coverage_check.py builds them), at the granularity of vLLM's blocks (16 token slots each; a slot's
bytes from the startup row: KV pool bytes over slots, checked against the layer geometry):
- Hits: the trace's binds with the hit flag (each a full block of 16 tokens). A hit is on active KV (shared) if a
  request other than those released in the same step still holds the block before the step's binds, or if another
  request binds it fresh in the same step and writes it in that step's forward (same-step sharing, as the replay
  allows: with every request queued at time 0, requests with a shared prefix start together); otherwise it is on
  residue, with age t - s (0 if its holder was released in the same step). Two requests that hit the same residue
  block in one step both count (the step is atomic); the reload from host is counted once per block and step. A hit
  by a request that was released before (preempted, then resumed) is counted apart: vLLM's step rows'
  prefix_hit_tokens count only new requests' hits (checked).
- Scrub volume: per limit, the written slots of a block whose age reaches N + 1 before anything binds it again, at
  that boundary, in the limited world (slots scrubbed before and not written since are filler and not counted again;
  a hit on an expired block reloads all 16 slots). Offload volume: the same bytes copied to host before the scrub,
  except content already on host (reloaded from it and not written since); the part in complete blocks (the only
  ones a later hit can use) is recorded too. Reload volume: the blocks of expired hits, once per block and step.
- Residue: written slots that no live request's KV covers (coverage.py's "inactive": written slots outside the
  active ones), per step after the boundary's scrub, as a share of the KV pool's slots. It includes the stale tail of
  a held block: slots of an earlier owner that the block's new holder has not overwritten yet; the rule as stated
  does not scrub them (the block is held), and their age is reported apart.
- Ages of the oldest inactive content still resident: in steps since it became inactive (in unheld blocks, and in
  stale tails of held blocks; a stale tail keeps its age when its block is released again, so an unheld block's
  content can be older than the block's own inactive time) and in steps since it was written (the replay bound: a
  verifier explaining that content replays back to its writing step, and its writer's history before it). Active KV:
  each request's lifetime (first bind to its last release, in steps; preemptions included), and the oldest active
  content's age since written (prefix hits on blocks other, earlier requests wrote), with where it sits when it is
  oldest (its slots, positions, whether its writer is still live, and how many live requests hold its blocks).

Workspace (footprint model): the workspace is vLLM's profiled peak activation (startup row), and step t's forward
writes its first act_peak bytes (the step row's measured act_peak: the bytes its forward allocated outside the CUDA
graph pool), a prefix; bytes beyond it keep the activations of the last step whose footprint reached them. The
declared activation (coverage.declared_activation, from the step's token and sampled-row counts) is the second
footprint. Bytes never written by a traced step are not residue (vLLM's profiling run filled the workspace at startup;
under any limit that is one scrub of the whole workspace before serving, not counted).

Assumptions: the scheduler's allocations and hits are as recorded (with an offload tier vLLM would load an expired hit
into a newly allocated block, and its later choices could differ; a reload is counted into the same block here).
Preemption releases the request's blocks (vLLM frees them; its cached full blocks stay hittable until reallocated),
and a resumed request's hits on them are hits like any other. Each workload is replayed into an empty pool and
workspace (the tracing run reset vLLM's prefix cache between workloads; the previous workload's residue is not
counted). Rates: per step, and per second over the trace's own time (its last step's settle time) and at the bare
step rate of vLLM's default configuration (median steps per second over the rounds of results/vllm_config/w30_default_r*
for the 30-minute workloads, of board_a's measured default rounds for the five study workloads: tables.py section 17's
rates); the bare runs take their own number of steps, so their rate applies the trace's bytes per step.

Checks (raise on failure): the no-limit residue per step equals coverage.trace_intervals' inactive count; the
replay's prefix hits (its check callback) equal the binds' hit flags in every step; hits by requests never released
equal the step rows' prefix_hit_tokens; every --check-every steps the per-block bookkeeping equals a slot-level
recount (and the no-limit world's written slots the replay's).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from bisect import bisect_right

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STUDY, "src"))
sys.path.insert(0, HERE)
import rowmeta  # noqa: E402
from coverage_check import events_of, split  # noqa: E402
from vllm_obs.coverage import declared_activation, trace_intervals  # noqa: E402
from vllm_obs.replay import Replay  # noqa: E402
from vllm_trace_v1_tables import sampled_of, steps_of  # noqa: E402

NS = (0, 16, 64, 256, 1024, 4096, 16384)
TRACES = (("results/vllm_trace_v1_30min", "results/vllm_config/w30_default_r*", False),   # every round
          ("results/vllm_trace_v1", "results/vllm_config/board_a/default_r*", True))     # the measured rounds
BIG = np.iinfo(np.int64).max


def load(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def geometry(T):
    """The replay's header and the KV bytes per token slot, from the trace's startup row."""
    kv, shape = load(T, "startup.json")["kv"], load(T, "startup.json")["geometry"]["layer_shape"]
    nb, bs, L = kv["num_blocks"], kv["block_size"], kv["n_layers"]
    slot = kv["storage_bytes"] // (nb * bs)                       # pool bytes over slots
    per = L * shape[2] * shape[3] * shape[4]                       # layers x (K, V) x KV heads x head dim
    el = slot // per
    if slot * nb * bs != kv["storage_bytes"] or el * per != slot or tuple(shape[:2]) != (nb, bs):
        raise ValueError("KV pool bytes do not match the layer geometry")
    header = dict(format="kvtrace1", blocks=nb, block_size=bs, layers=L, kv_heads=shape[3], head_dim=shape[4],
                  element_bytes=el)
    return header, slot


def bare_rates(R, pattern, measured_only):
    """{workload: dict(rounds, steps_per_s)}: median steps per second over the rounds of the bare default runs (with
    measured_only, the rounds whose provenance role is a measured round, as tables.py's vcfg_measured)."""
    by = {}
    for d in sorted(glob.glob(os.path.join(R, os.path.relpath(pattern, "results")))):
        if measured_only and not load(d, "provenance.json")["role"].startswith("measured"):
            continue
        for w, x in load(d, "summary.json")["workloads"].items():
            by.setdefault(w, []).append((os.path.relpath(d, STUDY), x["steps"] / x["seconds"]))
    return {w: dict(rounds=[r for r, _ in v], steps_per_s=float(np.median([s for _, s in v]))) for w, v in by.items()}


def stats(a):
    a = np.asarray(a)
    return dict(median=float(np.median(a)), min=float(a.min()), max=float(a.max())) if len(a) else None


def kv_part(T, w, header, check_every):
    z = np.load(os.path.join(T, f"trace_{w}.npz"))
    ev = events_of(z)
    # an emulated decode unit: prompt KV injected by vLLM's DecodeBenchConnector, written without a forward; the
    # replay takes it as writes in its step, before the forward's (same request, contiguous positions)
    fills = split(z, "fill", "fill_lens") if "fill" in z.files else None
    if fills is not None:
        for e, f in zip(ev, fills, strict=True):
            e["write"] = [[int(q) + 1, int(p), int(c)] for q, p, c in f.tolist()] + e["write"]
    binds = split(z, "bind", "bind_lens")
    wsl = split(dict(writes=z["writes"][:, 2], lens=z["lens"]), "writes", "lens")
    rows = steps_of(T, w)
    nb, bs = header["blocks"], header["block_size"]
    S, K, n = nb * bs, len(NS) + 1, len(ev)
    off = np.arange(bs)

    rp = Replay(dict(header))
    written = np.zeros((K, S), bool)            # per world (each limit, then no limit): content resident, not filler
    on_host = np.zeros((K, nb), bool)           # the block's resident content has a copy on host
    since = np.zeros(S, np.int64)               # per slot: the step whose events left its content inactive
    vac = np.full(nb, -1, np.int64)             # per block: the step its last holder was released in; -1 while held
    held = np.zeros(nb, bool)
    bucket = {}
    bcnt = np.zeros((K, nb), np.int64)          # per world and block: inactive resident slots
    bsince = np.full((K, nb), BIG)              # ... the oldest step their content became inactive
    bwrite = np.full((K, nb), BIG)              # ... the oldest step their content was written
    bact = np.full(nb, BIG)                     # per block: the oldest write step of its active slots
    acc = {k: np.zeros(K, np.int64) for k in ("scrub_slots", "scrub_blocks", "offload_slots", "offload_complete_slots",
                                             "reload_blocks")}
    cnt = np.zeros((K, n), np.int64)
    old_unheld = np.zeros((K, n), np.int64)     # steps since inactive, oldest content in unheld blocks (0: none)
    old_held = np.zeros((K, n), np.int64)       # ... in stale tails of held blocks
    old_write = np.zeros((K, n), np.int64)      # steps since written, oldest inactive content
    act_write = np.zeros(n, np.int64)           # steps since written, oldest active content
    hits = []                                   # (step, block, age; -1 shared), resumed
    found_hits = []                             # per step: the replay's prefix hits equal the binds' hit flags
    oldest_active = {}
    first, last, released = {}, {}, set()
    checked = 0
    vacant_ends = []                            # per vacancy (a block no request holds, from the step after its
    #                                             release): (steps until a request binds it again, by a prefix hit)
    fill_slots = 0
    same_step = 0                               # hit blocks another request fills in the same step

    def oldest(t, v, mask=None):
        m = v if mask is None else np.where(mask, v, BIG)
        lo = m.min(axis=-1)
        return np.where(lo == BIG, 0, t - lo + 1)

    for i, e in enumerate(ev):
        t = e["step"]
        rel = set(e["release"])
        relmaps = {r: list(rp._maps[r]) for r in rel}
        touched = set()
        step_hits = []
        ended = set()
        fresh = {b for _, _, b, h in binds[i].tolist() if not h}   # bound by a request that writes it in this step
        for q, _, b, h in binds[i].tolist():
            r = q + 1
            first.setdefault(r, t)
            if vac[b] >= 1 and b not in ended:          # two requests binding it in one step end one vacancy
                ended.add(b)
                vacant_ends.append((t - int(vac[b]), int(h)))
            if not h:
                continue
            ids = rp._refs.get(b, (None, set()))[1]
            if ids - rel or (not ids and b in fresh):
                age = -1        # active KV: another live holder, or a block another request fills in this step
                same_step += not (ids - rel)
            elif ids:
                age = 0
            else:
                if vac[b] < 1:
                    raise AssertionError("hit on a block never released")
                age = t - int(vac[b])
            step_hits.append((b, age))
            hits.append((t, b, age, r in released))
        for k, N in enumerate(NS):
            for b in {b for b, age in step_hits if age > N}:
                written[k, b * bs:(b + 1) * bs] = True
                on_host[k, b] = True
                acc["reload_blocks"][k] += 1
                touched.add(b)
        act0 = rp.active.copy()
        flagged = sorted((q + 1, b) for q, _, b, h in binds[i].tolist() if h)
        rp.apply(e, check=lambda _, found, f=flagged: found_hits.append(sorted((r, b) for r, _, b, _ in found) == f))
        ws = wsl[i]
        if fills is not None and len(fills[i]):
            fs = []
            for q, p0, c in fills[i].tolist():
                pos = np.arange(p0, p0 + c)
                fs.append(np.asarray(rp._maps[q + 1], np.int64)[pos // bs] * bs + pos % bs)
            ws = np.concatenate([ws] + fs)
            fill_slots += sum(len(x) for x in fs)
        written[:, ws] = True
        wb = np.unique(ws // bs)
        on_host[:, wb] = False
        touched.update(wb.tolist())
        for q, _, b, _ in binds[i].tolist():
            vac[b] = -1
            held[b] = True
            touched.add(b)
        for r in rel:
            released.add(r)
            last[r] = t
            for b in relmaps[r]:
                if b not in rp._refs:
                    vac[b] = t
                    held[b] = False
                    bucket.setdefault(t, []).append(b)
                    touched.add(b)
        since[np.flatnonzero(act0 & ~rp.active)] = t
        for k, N in enumerate(NS):                 # the boundary after step t: blocks inactive for N + 1 steps
            s = t - N
            for b in bucket.get(s, ()):
                if vac[b] != s:
                    continue
                sl = slice(b * bs, (b + 1) * bs)
                c = int(written[k, sl].sum())
                if c:
                    acc["scrub_slots"][k] += c
                    acc["scrub_blocks"][k] += 1
                    if not on_host[k, b]:
                        acc["offload_slots"][k] += c
                        if rp._full[b] >= 0:
                            acc["offload_complete_slots"][k] += c
                    written[k, sl] = False
                on_host[k, b] = False
                touched.add(b)
        bucket.pop(t - NS[-1] - 1, None)
        if touched:
            tb = np.fromiter(touched, np.int64)
            idx = (tb[:, None] * bs + off).ravel()
            act = rp.active[idx].reshape(len(tb), bs)
            m = (written[:, idx] & ~rp.active[idx]).reshape(K, len(tb), bs)
            bcnt[:, tb] = m.sum(2)
            bsince[:, tb] = np.where(m, since[idx].reshape(len(tb), bs), BIG).min(2)
            src = rp.owners[idx, 0].reshape(len(tb), bs)
            bwrite[:, tb] = np.where(m, src, BIG).min(2)
            bact[tb] = np.where(act, src, BIG).min(1)
        cnt[:, i] = bcnt.sum(1)
        old_unheld[:, i] = oldest(t, bsince, ~held)
        old_held[:, i] = oldest(t, bsince, held)
        lo = bwrite.min(1)
        old_write[:, i] = np.where(lo == BIG, 0, t - lo)
        lo = bact.min()
        act_write[i] = 0 if lo == BIG else t - lo
        if act_write[i] > oldest_active.get("age", 0):     # where the oldest active content sits, when it is oldest
            sl = np.flatnonzero(rp.active & (rp.owners[:, 0] == lo))
            blk = np.unique(sl // bs)
            oldest_active = dict(step=t, age=int(act_write[i]), written_in_step=int(lo), slots=len(sl), blocks=len(blk),
                                 writers=len(set(rp.owners[sl, 1].tolist())),
                                 positions=[int(rp.owners[sl, 2].min()), int(rp.owners[sl, 2].max())],
                                 writer_live=bool(set(rp.owners[sl, 1].tolist()) & set(rp._maps)),
                                 holders=len(set().union(*(rp._refs[b][1] for b in blk.tolist()))))
        if check_every and (i % check_every == 0 or i == n - 1):
            checked += 1
            m = written & ~rp.active
            hs = np.repeat(held, bs)
            for k in range(K):
                sk = since[m[k]]
                assert int(m[k].sum()) == cnt[k, i]
                for mask, o in ((~hs, old_unheld), (hs, old_held)):
                    x = since[m[k] & mask]
                    assert o[k, i] == (t - x.min() + 1 if len(x) else 0)
                assert old_write[k, i] == (t - rp.owners[m[k], 0].min() if len(sk) else 0)
            a = rp.owners[rp.active, 0]
            assert act_write[i] == (t - a.min() if len(a) else 0)
            assert np.array_equal(written[-1], rp.owners[:, 0] != 0)

    # the no-limit residue against coverage.trace_intervals (the labels of tables sections 3 and 18)
    _, counts, _ = trace_intervals(ev, [0] * n, [1] * n, dict(header))
    if not np.array_equal(cnt[-1], np.array([c[1] for c in counts])):
        raise AssertionError("no-limit residue differs from coverage.trace_intervals")
    nhit = int(z["bind"][:, 3].sum())
    # vLLM's prefix_hit_tokens count a new request's computed tokens, the injected ones included
    pht = sum(int(r["prefix_hit_tokens"]) - int(r.get("fill_tokens", 0)) for r in rows)
    if fills is not None and fill_slots != sum(int(r.get("fill_tokens", 0)) for r in rows):
        raise AssertionError("injected slots differ from the step rows' fill_tokens")
    H = np.array([(t, b, a, int(rs)) for t, b, a, rs in hits], np.int64).reshape(-1, 4)
    if not all(found_hits) or len(found_hits) != n or len(H) != nhit or bs * int((H[:, 3] == 0).sum()) != pht:
        raise AssertionError("hits differ between the replay, the trace's hit flags and the step rows")
    for r in first:
        last.setdefault(r, n + 1)              # still mapped at the end (final_release): to the end of the trace
    life = np.array([last[r] - first[r] for r in first])
    final = set(int(x) + 1 for x in z["final_release"].tolist() if x >= 0)
    res = H[H[:, 2] >= 0]
    out = dict(steps=n, slots=S, block_size=bs, requests=len(first), prefix_hit_tokens_step_rows=pht,
               hits=dict(blocks=nhit, tokens=bs * nhit, shared_tokens=bs * int((H[:, 2] < 0).sum()),
                         residue_tokens=bs * len(res), resumed_tokens=bs * int(H[:, 3].sum()),
                         residue_resumed_tokens=bs * int(res[:, 3].sum()),
                         residue_age_quantiles={q: float(np.quantile(res[:, 2], q / 100)) for q in (50, 90, 99)}
                         if len(res) else None,
                         residue_age_max=int(res[:, 2].max()) if len(res) else None,
                         co_hit_blocks=int(len(res) - len({(t, b) for t, b, _, _ in res.tolist()}))),
               lifetimes=dict(median=float(np.median(life)), p99=float(np.quantile(life, 0.99)), max=int(life.max()),
                              still_mapped_at_end=len(final & set(first)) if final else 0),
               active_write_age=dict(max=int(act_write.max()), median=float(np.median(act_write)),
                                     at_max=oldest_active),
               check_points=checked, limits={}, same_step_shared_tokens=bs * same_step)
    V = np.array(vacant_ends, np.int64).reshape(-1, 2)
    open_end = [n - int(vac[b]) for b in range(nb) if vac[b] >= 1]     # still vacant at the end (censored)
    out["vacancies"] = dict(
        ended_by_bind=len(V), ended_by_hit=int(V[:, 1].sum()) if len(V) else 0, open_at_end=len(open_end),
        steps_to_bind=stats(V[:, 0]) if len(V) else None,
        steps_to_bind_quantiles={q: float(np.quantile(V[:, 0], q / 100)) for q in (10, 50, 90, 99)} if len(V) else None,
        open_at_end_steps=stats(open_end) if open_end else None,
        bound_within={str(N): float((V[:, 0] <= N).sum() / max(1, len(V) + len(open_end))) for N in NS},
        note="a vacancy starts at the release of a block's last holder in step s (the block is free from that step's "
             "forward on) and ends when a request binds the block in step t > s (a fresh allocation, or a prefix "
             "hit), after t - s steps; bound_within[N]: share of all vacancies (open ones included) with t - s <= N, "
             "the ones an age limit of N does not scrub (a release and a bind in the same step is no vacancy)")
    if fills is not None:
        out["injected"] = dict(requests=int(sum(len(f) for f in fills)), tokens=fill_slots)
    for k, N in enumerate(list(NS) + [None]):
        exp = res[res[:, 2] > N] if N is not None else res[:0]
        d = dict(expired_hit_tokens=bs * len(exp), expired_hit_tokens_resumed=bs * int(exp[:, 3].sum()),
                 residue_share=stats(cnt[k] / S), residue_slots=stats(cnt[k]),
                 oldest_since_inactive_unheld=stats(old_unheld[k]), oldest_since_inactive_held=stats(old_held[k]),
                 oldest_since_written=stats(old_write[k]))
        if N is not None:
            d.update({x: int(v[k]) for x, v in acc.items()})
        out["limits"]["none" if N is None else str(N)] = d
    return out


def workspace_part(foot, W):
    """Prefix model: step t writes [0, foot[t]); a stack of (step, top byte) holds who wrote what is beyond."""
    n = len(foot)
    stk_s, stk_f = [], []                     # bottom (oldest, largest) to top (newest)
    scrub = np.zeros(len(NS), np.int64)
    older = np.zeros((len(NS), n), np.int64)  # residue older than N after step t (no limit)
    resid = np.zeros(n, np.int64)
    oldest = np.zeros(n, np.int64)
    for i, f in enumerate(foot):
        t = i + 1
        f = int(f)
        if f > W:
            raise ValueError("a step's footprint exceeds the workspace")
        while stk_f and stk_f[-1] <= f:
            stk_s.pop()
            stk_f.pop()
        stk_s.append(t)
        stk_f.append(f)
        resid[i] = stk_f[0] - f
        oldest[i] = t - stk_s[0] if len(stk_s) > 1 else 0
        for k, N in enumerate(NS):
            j = bisect_right(stk_s, t - N - 1)          # entries [0, j) are older than N
            older[k, i] = stk_f[0] - stk_f[j] if j else 0
            if j and stk_s[j - 1] == t - N - 1:         # the entry that just reached N + 1: scrubbed now
                scrub[k] += stk_f[j - 1] - stk_f[j]
    return dict(bytes=W, steps=n, footprint=stats(foot), residue_bytes=stats(resid),
                oldest_no_limit=dict(max=int(oldest.max()), median=float(np.median(oldest))),
                limits={str(N): dict(older_bytes=stats(older[k]), scrub_bytes=int(scrub[k]),
                                     remaining_bytes=stats(resid - older[k])) for k, N in enumerate(NS)})


def main():
    global NS
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(STUDY, "results"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-every", type=int, default=499, help="slot-level recount every this many steps (0: off)")
    ap.add_argument("--traces", nargs="+", default=None, metavar="DIR",
                    help="these trace folders (under --results, as results/...) instead of the default ones, without "
                         "bare runs (e.g. the emulated prefill and decode units)")
    ap.add_argument("--limits", nargs="+", type=int, default=None, help=f"the age limits in steps (default {NS})")
    a = ap.parse_args()
    if a.limits:
        NS = tuple(sorted(set(a.limits)))
    traces = TRACES if a.traces is None else [(t, None, False) for t in a.traces]
    # the study's modules this run loaded (rowmeta.src_files() less the src/*.py it does not import: the protocol's)
    loaded = {os.path.abspath(m.__file__) for m in list(sys.modules.values())
              if isinstance(getattr(m, "__file__", None), str)}
    files = [f for f in rowmeta.src_files() if f in loaded]
    m0 = rowmeta.meta(__file__, extra_files=files)
    t0 = time.time()
    out = dict(limits_steps=list(NS), traces={})
    for T_rel, bare, measured_only in traces:
        T = os.path.join(a.results, os.path.relpath(T_rel, "results"))
        if not os.path.exists(os.path.join(T, "summary.json")):
            continue
        sm, st = load(T, "summary.json"), load(T, "startup.json")
        header, slot = geometry(T)
        rates = bare_rates(a.results, bare, measured_only) if bare else {}
        inputs = {os.path.relpath(p, STUDY): sha256(p) for p in sorted(
            glob.glob(os.path.join(T, "trace_*.npz")) + glob.glob(os.path.join(T, "steps_*.jsonl*"))
            + [os.path.join(T, "startup.json"), os.path.join(T, "summary.json")]
            + [os.path.join(STUDY, r, "summary.json") for x in rates.values() for r in x["rounds"]])}
        tr = dict(header=header, kv_bytes_per_slot=slot, kv_pool_bytes=st["kv"]["storage_bytes"],
                  workspace_bytes=st["peak_activation_memory"], bare=rates, inputs=inputs, workloads={})
        for w in sm["workloads"]:
            if not os.path.exists(os.path.join(T, f"trace_{w}.npz")):
                continue
            t1 = time.time()
            rows = steps_of(T, w)
            z = np.load(os.path.join(T, f"trace_{w}.npz"))
            smp, exact = sampled_of(T, w)
            d = dict(prompt_tokens=sm["workloads"][w]["prompt_tokens"], requests=sm["workloads"][w]["requests"],
                     preemptions=sm["workloads"][w].get("preemptions"), trace_seconds=int(z["step_us"][-1]) / 1e6,
                     bare_steps_per_s=rates.get(w, {}).get("steps_per_s"))
            d["kv"] = kv_part(T, w, header, a.check_every)
            held = np.array([r["held_at_schedule"] for r in rows], np.int64)
            sms, tms = np.array([r["step_ms"] for r in rows]), np.array([r.get("tracer_ms", 0.0) for r in rows])
            d["steps"] = dict(
                unit=sm.get("unit", "colocated"), forward_written_slots=int(z["lens"].sum()),
                injected_slots=d["kv"].get("injected", {}).get("tokens", 0),
                free_blocks_at_schedule=stats(header["blocks"] - 1 - held), step_ms=stats(sms), tracer_ms=stats(tms),
                fresh_binds_per_step=stats(np.bincount(np.repeat(np.arange(len(z["bind_lens"])), z["bind_lens"]),
                                                       weights=z["bind"][:, 3] == 0, minlength=len(z["bind_lens"]))),
                seconds_less_tracer=float((sms - tms).sum() / 1e3),
                note="free blocks: the pool's blocks (less vLLM's null block) that no request holds when the step is "
                     "scheduled; fresh binds: blocks bound without a prefix hit (allocations); seconds_less_tracer: the steps' engine time less the tracer's own time in each step "
                     "(an estimate of the untraced run's time; no bare run of this unit)")
            d["workspace"] = dict(
                act_peak=workspace_part([r["act_peak"] for r in rows], st["peak_activation_memory"]),
                declared=workspace_part([declared_activation(int(r["tokens"]), int(k)) for r, k in
                                         zip(rows, smp, strict=True)], st["peak_activation_memory"]),
                sampled_rows_recorded=bool(exact))
            d["seconds_cpu"] = round(time.time() - t1, 1)
            tr["workloads"][w] = d
            print(f"{T_rel} {w}: {d['kv']['steps']:,} steps, {d['seconds_cpu']} s", flush=True)
        out["traces"][T_rel] = tr
    out["seconds_cpu"] = round(time.time() - t0, 1)
    out["meta"] = rowmeta.recheck(m0, __file__, files)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
