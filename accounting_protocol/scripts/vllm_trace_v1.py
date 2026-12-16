"""Tracing run on real vLLM (Qwen3-32B, one GPU). vLLM is observed, not changed; the run's timing is not a result.

  python vllm_trace_v1.py --out DIR [--cap-tokens 88416] [--fingerprint 50] [--spot 25] [--keep-records] [--quick]
                         [--workloads w30 [--unit colocated|prefill|decode]]

--unit prefill or decode emulates one unit of disaggregated serving on one GPU (vllm_obs/w30.py unit_workloads): the
30-minute workloads' requests all queued at time 0; prefill: one output token each; decode: the prompt's KV injected
by vLLM's DecodeBenchConnector (random values, the blocks of every new request's prompt but its last token, in its
first step), then the listed output tokens. Injected KV is written without a forward: the trace lists it per step
(fill), it gets no records, and the fingerprint counts its blocks as scheduled.

The tracing configuration: vLLM's V1 model runner (VLLM_USE_V2_MODEL_RUNNER=0), the in-process engine, synchronous
scheduling, CUDA graphs and compilation as vLLM's defaults, prefix caching on; otherwise the parameters of the study's
earlier trace (scripts/vllm_memory.py: 8,192 batched tokens, 256 sequences, model length 32,768, 92% memory budget,
seed 0). The KV pool is pinned to the 5,527 blocks vLLM's default configuration reserves on this GPU (--blocks), so
that the schedule follows the default's. The hooks are per step only: the scheduler's schedule() and the model runner's execute_model().

Per step, right after vLLM's forward (before the sampler runs):
  - the scheduler's events (src/vllm_obs/record.py): releases, binds with a hit flag, the forward's write ranges,
    finished and preempted requests, new and cached requests' fields; and every written token's (request, position,
    token, slot) from the forward's own rows (input_ids, positions, slot_mapping);
  - checks, counted per workload: slots inside the pool; positions equal the scheduler's; slot % 16 == pos % 16;
    (request, position, slot) equal to what the scheduler's block tables give (scripts/vllm_memory.py's derivation);
    no (request, position) or slot twice in a step; the token equals the request's token at that position;
  - the protocol's records (src/b3k.py `records`, unchanged) over vLLM's own KV storage, read in place, and the
    forward's output rows (execute_model_state.hidden_states): one record per written token, scattered into a
    per-slot ledger; then the ledger root. Kept per step: D_t (keyed BLAKE3 of the step's records) and the root.
    Every --spot steps one record is recomputed on the CPU from the KV bytes (b3k.record_ref).
Every --fingerprint steps every KV block is hashed and compared with the blocks the scheduler wrote
(vllm_memory.py's fingerprint, here without device allocations). After each workload the ledger is compared with
the last record of every written slot. Memory: HBM classes at each startup stage and at the end (memmap.py).

The profile is opened under the memory meter, the geometry is checked, and each workload runs under the placement
recorder. The workloads, request streams, step rows and startup report are scripts/vllm_memory.py's, imported
unchanged.

Writes DIR/startup.json, DIR/steps_<w>.jsonl, DIR/trace_<w>.npz, DIR/fingerprint_<w>.json, DIR/memory.json,
DIR/summary.json. trace_<w>.npz keeps the earlier format (lens, writes: request, position, slot; loaded by
run_harness.load_trace) and adds the arrays listed in TRACE_FIELDS.
"""
import argparse
import dataclasses
import json
import os
import random
import sys
import time
from collections import Counter

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
import b3k  # noqa: E402
import rowmeta  # noqa: E402
import vllm_memory as vm  # noqa: E402   (read-only: workloads, request streams, Probe, startup report)
from prover import BS, HID, L, SLOT, Keys  # noqa: E402
from vllm_obs import memmap, record, w30  # noqa: E402
from vllm_obs import model_image as mi  # noqa: E402
from vllm_obs import runner as vrun  # noqa: E402
from vllm_obs.memory import Meter  # noqa: E402
from vllm_obs.serve import runner_of  # noqa: E402

GiB = 2 ** 30
TRACE_FIELDS = {
    "lens": "per step: number of written tokens (unchanged)",
    "writes": "per written token: request code, position, slot, in the forward's row order (unchanged columns)",
    "tok": "per written token: the token id the forward read at that row",
    "wrange": "per step (wrange_lens): the forward's write ranges, request code, first position, count (row order)",
    "bind": "per step (bind_lens): request code, logical block, physical block, hit (1: prefix-cache hit)",
    "release": "per step (release_lens): request codes whose blocks were released (finished or preempted)",
    "finished": "per step (finished_lens): the scheduler's finished_req_ids as codes (-1: not of this workload)",
    "preempted": "per step (preempted_lens): the scheduler's preempted_req_ids as codes",
    "new_reqs": "per step (new_lens): new requests: code, num_computed_tokens, blocks",
    "cached_reqs": "per step (cached_lens): cached requests: code, num_computed_tokens, new blocks, resumed",
    "rec_digest": "per step: D_t = keyed BLAKE3 (key K_dstep) of the step's records in row order (32 bytes)",
    "ledger_root": "per step: Lambda_t = keyed BLAKE3 root (key K_led) of the per-slot ledger after the step",
    "step_us": "per step: microseconds since the workload's start when the step settled (tracing-run time)",
    "sampled": "per step: rows the forward computed logits for (execute_model_state.logits rows)",
    "final_release": "request codes still mapped at the end of the workload",
    "fill": "per step (fill_lens; --unit decode only): new requests whose prompt KV vLLM's DecodeBenchConnector injected: "
            "request code, first injected position, tokens (written without a forward, no records)",
    "records": "per written token: its 32-byte record (only with --keep-records)",
}


class Tracer:
    """The recorder's sink: per step after vLLM's forward, the checks and the records over vLLM's KV in place."""

    def __init__(self, llm, probe, keys, max_tokens, spot_every, keep_records):
        self.runner, self.probe, self.sched = runner_of(llm), probe, probe.sched
        layers = vrun.layers_of(llm)                      # canonical views; layout checked by vrun.geometry
        self.nblocks = layers[0].shape[0]
        self.nslots = self.nblocks * BS
        self.layer_bytes = self.nslots * SLOT
        st = layers[0].untyped_storage()
        self.kv_base = st.data_ptr()
        if st.nbytes() != L * self.layer_bytes or any(
                t.untyped_storage().data_ptr() != self.kv_base or t.data_ptr() != self.kv_base + l * self.layer_bytes
                for l, t in enumerate(layers)):
            raise ValueError("vLLM's KV is not one layer-major allocation of nblocks x 64 KiB per layer")
        self.kv_u8 = torch.empty(0, dtype=torch.uint8, device="cuda").set_(st)
        self.e = b3k.ext()
        self.keys = keys
        self.krec, self.kled = b3k.key_tensor(keys.rec), b3k.key_tensor(keys.led)
        self.nled = -(-self.nslots // 32) * 32
        self.ledger = torch.zeros(self.nled, 8, dtype=torch.int32, device="cuda")
        self.hiddig = torch.zeros(self.nslots, 8, dtype=torch.int32, device="cuda")
        self.rec = torch.empty(max_tokens, 8, dtype=torch.int32, device="cuda")
        self.kvd = torch.empty(max_tokens, 8, dtype=torch.int32, device="cuda")
        self.req = torch.empty(max_tokens, dtype=torch.int32, device="cuda")
        self.root_scr = b3k.root_scratch(self.nled * 32)
        self.root_out = torch.empty(8, dtype=torch.int32, device="cuda")
        self.max_tokens, self.spot_every, self.keep = max_tokens, spot_every, keep_records
        torch.cuda.synchronize()

    def tensors(self):
        return [self.ledger, self.hiddig, self.rec, self.kvd, self.req, self.root_scr, self.root_out, self.krec,
                self.kled]

    def begin(self, name):
        """A workload starts from an empty ledger (its own genesis)."""
        self.name = name
        self.ledger.zero_()
        self.hiddig.zero_()
        self.last_rec = np.zeros((self.nslots, 32), dtype=np.uint8)
        self.written = np.zeros(self.nslots, dtype=bool)
        self.steps = []
        self.chk = Counter()
        self.bad = []
        self.rid_of = {}
        self.pending = None
        self.final = None

    def fail(self, what, detail):
        self.chk["fail_" + what] += 1
        if len(self.bad) < 20:
            self.bad.append(dict(step=len(self.steps), check=what, detail=str(detail)[:300]))

    def after_forward(self, event, slots):
        t0 = time.perf_counter()
        obs, wr = event["obs"], event["write"]
        for rid, c in self.probe.req_codes.items():
            if c not in self.rid_of:
                self.rid_of[c] = rid
        n = int(sum(w[2] for w in wr))
        if "fill" in obs:
            self.chk["fill_tokens"] += int(sum(f[2] for f in obs["fill"]))
            self.chk["fill_requests"] += len(obs["fill"])
        lg = self.runner.execute_model_state.logits
        st = dict(event=event, n=n, sampled=0 if lg is None else int(lg.shape[0]))
        self.chk["steps"] += 1
        if n == 0:
            self.steps.append(st)
            self.pending = st
            return
        if n > self.max_tokens or slots.numel() != n:
            raise RuntimeError(f"step of {n} tokens, slot_mapping rows {slots.numel()}")
        r = self.runner
        slots_g, tok_g, pos_g = slots, r.input_ids.gpu[:n], r.positions[:n]
        hid = r.execute_model_state.hidden_states[:n]
        if slots_g.dtype != torch.int64 or tok_g.dtype != torch.int32 or pos_g.dtype != torch.int64 or \
                hid.dtype != torch.bfloat16 or hid.shape[1] != HID or not hid.is_contiguous():
            raise RuntimeError(f"unexpected row tensors {slots_g.dtype} {tok_g.dtype} {pos_g.dtype} {hid.dtype} {hid.shape}")
        slots_h, tok_h, pos_h = slots_g.cpu().numpy(), tok_g.cpu().numpy(), pos_g.cpu().numpy()
        if (slots_h < 0).any() or (slots_h >= self.nslots).any():
            raise RuntimeError(f"a slot outside the pool among the step's {n} rows")     # before any KV read
        req_h = np.repeat(np.array([w[0] for w in wr], dtype=np.int64), [w[2] for w in wr])
        pos_ev = np.concatenate([np.arange(w[1], w[1] + w[2], dtype=np.int64) for w in wr])
        self.chk["writes"] += n
        # the checks
        if not np.array_equal(pos_ev, pos_h):
            self.fail("positions_equal_scheduler", np.nonzero(pos_ev != pos_h)[0][:5])
        if ((slots_h % BS) != (pos_h % BS)).any():
            self.fail("slot_mod_16_equals_pos_mod_16", int(((slots_h % BS) != (pos_h % BS)).sum()))
        mine = sorted(zip(req_h.tolist(), pos_h.tolist(), slots_h.tolist()))
        sched = sorted(tuple(int(x) for x in w) for w in self.probe.trace[-1])
        if mine != sched:
            self.fail("slot_mapping_equals_block_tables", f"{len(set(mine) ^ set(sched))} differ")
        if len(set(zip(req_h.tolist(), pos_h.tolist()))) != n or len(set(slots_h.tolist())) != n:
            self.fail("one_write_per_position_and_slot", "duplicate")
        o = 0
        for c, start, count in wr:
            req = self.sched.requests.get(self.rid_of.get(c))
            want = None if req is None else req.all_token_ids[start:start + count]
            if want is None or len(want) != count or not np.array_equal(np.asarray(want, dtype=np.int64),
                                                                         tok_h[o:o + count].astype(np.int64)):
                self.fail("token_equals_request_token", (c, start, count))
            o += count
        # the records, over vLLM's KV in place
        self.req[:n].copy_(torch.from_numpy(req_h.astype(np.int32)))
        self.e.records(self.kv_base, self.layer_bytes, L, SLOT, hid, tok_g, pos_g, slots_g, self.req[:n], self.krec,
                       self.rec, self.ledger, self.hiddig, self.kvd)
        self.e.root(self.ledger.data_ptr(), self.nled * 32, self.kled, self.root_scr, self.root_out)
        rec_h = self.rec[:n].cpu().numpy().view(np.uint8).reshape(n, 32)
        import blake3
        st.update(slots=slots_h, req=req_h, pos=pos_h, tok=tok_h.astype(np.int32),
                  D=blake3.blake3(rec_h.tobytes(), key=self.keys.dstep).digest(),
                  root=self.root_out.cpu().numpy().tobytes())
        if self.keep:
            st["records"] = rec_h.copy()
        self.last_rec[slots_h] = rec_h
        self.written[slots_h] = True
        self.chk["records"] += n
        if self.spot_every and (self.chk["steps"] - 1) % self.spot_every == 0:
            j = n // 2
            s = int(slots_h[j])
            rows = b"".join(self.kv_u8[l * self.layer_bytes + s * SLOT:l * self.layer_bytes + (s + 1) * SLOT]
                            .cpu().numpy().tobytes() for l in range(L))
            want = b3k.record_ref(self.keys.rec, rows, hid[j].view(torch.uint8).cpu().numpy().tobytes(),
                                  int(req_h[j]), int(pos_h[j]), int(tok_h[j]), s)
            self.chk["spot_records"] += 1
            if want != rec_h[j].tobytes():
                self.fail("spot_record_equals_cpu_reference", (s, int(pos_h[j])))
        st["tracer_ms"] = (time.perf_counter() - t0) * 1e3
        self.steps.append(st)
        self.pending = st

    def settle(self, event, accepted):
        if event.get("write") == [] and event.get("bind") == [] and self.pending is None:
            self.final = event                                   # Recorder.finish: the closing release
        self.pending = None

    def row(self):
        """Fields for the step row (steps_<w>.jsonl)."""
        st = self.steps[-1]
        ev = st["event"]
        return dict(records=st["n"], sampled=st["sampled"], n_bind=len(ev["bind"]), n_hit=int(sum(ev["obs"]["hit"])),
                    n_release=len(ev["release"]), tracer_ms=round(st.get("tracer_ms", 0.0), 3),
                    **({"fill_tokens": int(sum(f[2] for f in ev["obs"]["fill"]))} if "fill" in ev["obs"] else {}))

    def finish_checks(self):
        led = self.ledger.cpu().numpy().view(np.uint8).reshape(self.nled, 32)[:self.nslots]
        self.chk["ledger_slots_written"] = int(self.written.sum())
        if not np.array_equal(led, self.last_rec):
            self.fail("ledger_equals_last_record_per_slot", int((led != self.last_rec).any(1).sum()))
        nz = int(led.any(1).sum())
        if nz != int(self.written.sum()):
            self.fail("ledger_nonzero_equals_written_slots", (nz, int(self.written.sum())))
        if self.chk["records"] != self.chk["writes"]:
            self.fail("one_record_per_write", (self.chk["records"], self.chk["writes"]))

    def save(self, path):
        S = self.steps

        def flat(key, width, dtype=np.int64):
            rows = [x for s in S for x in key(s)]
            return (np.array(rows, dtype=dtype).reshape(-1, width) if width > 1 else np.array(rows, dtype=dtype),
                    np.array([len(key(s)) for s in S], dtype=np.int64))

        lens = np.array([s["n"] for s in S], dtype=np.int64)
        cat = lambda k, dt: np.concatenate([s[k] for s in S if s["n"]]).astype(dt) if lens.sum() else np.zeros(0, dt)  # noqa: E731
        writes = np.stack([cat("req", np.int64), cat("pos", np.int64), cat("slots", np.int64)], 1) if lens.sum() \
            else np.zeros((0, 3), np.int64)
        out = dict(lens=lens, writes=writes, tok=cat("tok", np.int32))
        bind = [[b[0], b[1], b[2], h] for s in S for b, h in zip(s["event"]["bind"], s["event"]["obs"]["hit"],
                                                                     strict=True)]
        out["bind"] = np.array(bind, dtype=np.int64).reshape(-1, 4)
        out["bind_lens"] = np.array([len(s["event"]["bind"]) for s in S], dtype=np.int64)
        for name, key, width in (("wrange", lambda s: s["event"]["write"], 3),
                                 ("release", lambda s: s["event"]["release"], 1),
                                 ("finished", lambda s: s["event"]["obs"]["finished"], 1),
                                 ("preempted", lambda s: s["event"]["obs"]["preempted"], 1),
                                 ("new_reqs", lambda s: s["event"]["obs"]["new"], 3),
                                 ("cached_reqs", lambda s: s["event"]["obs"]["cached"], 4),
                                 ("fill", lambda s: s["event"]["obs"].get("fill", []), 3)):
            a, ln = flat(key, width)
            out[name] = a
            out[{"new_reqs": "new_lens", "cached_reqs": "cached_lens"}.get(name, name + "_lens")] = ln
        z32 = bytes(32)
        out["rec_digest"] = np.frombuffer(b"".join(s.get("D", z32) for s in S), dtype=np.uint8).reshape(-1, 32)
        out["ledger_root"] = np.frombuffer(b"".join(s.get("root", z32) for s in S), dtype=np.uint8).reshape(-1, 32)
        out["step_us"] = np.array([s["event"]["us"] for s in S], dtype=np.int64)
        out["sampled"] = np.array([s["sampled"] for s in S], dtype=np.int64)
        out["final_release"] = np.array(self.final["release"] if self.final else [], dtype=np.int64)
        if self.keep:
            out["records"] = np.concatenate([s["records"] for s in S if s["n"]]) if lens.sum() \
                else np.zeros((0, 32), np.uint8)
        np.savez_compressed(path, **out)
        return {k: int(v.nbytes) for k, v in out.items()}


class TraceProbe(vm.Probe):
    """vllm_memory.py's probe, plus: the count of held KV blocks at each schedule, the placement recorder's settle
    after each engine step, the tracer's fields in the step row, and a fingerprint without device allocations."""

    def __init__(self, llm, h):
        super().__init__(llm, h)
        inner = self.sched.schedule

        def schedule(*a, **k):
            so = inner(*a, **k)
            self.held_at_schedule = sum(1 for b in self.pool.blocks if b.ref_cnt > 0 and not b.is_null)
            m = so.kv_connector_metadata                 # a decode unit: blocks the connector fills in this step
            if m is not None and type(m).__name__ == "DecodeBenchConnectorMetadata":
                for groups, _ in m.reqs_to_fill.values():
                    self.touched_since.update(int(b) for b in groups[0])
            return so
        self.sched.schedule = schedule
        self.held_at_schedule = None
        self.recorder = self.tracer = None
        self.fp_prev_host = None

    def step_row(self, step, wall, dt):
        extra = {}
        if self.recorder is not None:
            self.recorder.settle(self.rec_start, [])
            extra = self.tracer.row()
        extra["held_at_schedule"] = self.held_at_schedule
        row = super().step_row(step, wall, dt)
        row.update(extra)
        return row

    def fingerprint(self):
        st = self.runner.kv_caches[0].untyped_storage()
        nb, nl = len(self.pool.blocks), len(self.runner.kv_caches)
        raw = torch.empty(0, dtype=torch.int64, device="cuda").set_(st).view(nl, nb, -1)
        if not hasattr(self, "fp_mult"):
            g = torch.Generator(device="cpu").manual_seed(5)        # as vllm_memory.py
            self.fp_mult = (torch.randint(-2**62, 2**62, (raw.shape[2],), generator=g, dtype=torch.int64) | 1).cuda()
            self.fp_tmp = torch.empty(256, raw.shape[2], dtype=torch.int64, device="cuda")
            self.fp_out = torch.empty(nl, nb, dtype=torch.int64, device="cuda")
        for l in range(nl):
            for c in range(0, nb, 256):
                k = min(256, nb - c)
                torch.mul(raw[l, c:c + k], self.fp_mult, out=self.fp_tmp[:k])
                torch.sum(self.fp_tmp[:k], 1, out=self.fp_out[l, c:c + k])
        return self.fp_out.cpu().numpy()

    def fingerprint_check(self, step):
        fp = self.fingerprint()
        if self.fp_prev_host is not None:
            changed = set(np.nonzero((fp != self.fp_prev_host).any(0))[0].tolist())
            touched = self.touched_since
            self.fp_rows.append(dict(step=step, changed=len(changed), scheduled=len(touched),
                                     changed_not_scheduled=sorted(changed - touched)[:20],
                                     n_changed_not_scheduled=len(changed - touched),
                                     scheduled_unchanged=len(touched - changed)))
        self.fp_prev_host = fp
        self.touched_since = set()


def backend_name(runner):
    try:
        b = runner.attn_groups[0][0].backend
        return getattr(b, "__name__", type(b).__name__)
    except Exception as e:                                   # informative only
        return f"unknown ({type(e).__name__})"


def compile_cache():
    """Files and bytes in vLLM's torch.compile cache (no path recorded)."""
    import vllm.envs as envs
    root = os.path.join(envs.VLLM_CACHE_ROOT, "torch_compile_cache")
    n = b = 0
    for d, _, fs in os.walk(root):
        for f in fs:
            try:
                b += os.path.getsize(os.path.join(d, f))
                n += 1
            except OSError:
                pass
    return dict(exists=os.path.isdir(root), files=n, bytes=b)


def files_used():
    """The scripts and modules this run imports from the study (for script_sha256)."""
    ob = os.path.join(SRC, "vllm_obs")
    return [os.path.join(HERE, "vllm_memory.py")] + \
        [os.path.join(SRC, f) for f in ("b3k.py", "prover.py", "paths.py", "rowmeta.py")] + \
        sorted(os.path.join(ob, f) for f in os.listdir(ob) if f.endswith(".py"))


def weights_report(wdig, cpu_json, key, path):
    """Compare the GPU digests (after load_model, at the end of serving) with the CPU digests from the safetensors;
    write path; return the counts."""
    cpu = json.load(open(cpu_json))
    cd = {t["name"]: (t["bytes"], bytes.fromhex(t["digest"])) for t in cpu["tensors"]}
    ld, ed = wdig["load"], wdig["end"]
    names = sorted(set(cd) | set(ld))
    rows, mism = [], []
    for n in names:
        c, a, b = cd.get(n), ld.get(n), ed.get(n)
        ok = c is not None and a is not None and b is not None and c == a == b
        pg, tail = mi.pages((c or a)[0])
        rows.append(dict(name=n, bytes=(c or a)[0], cpu=c[1].hex() if c else None, gpu_load=a[1].hex() if a else None,
                         gpu_end=b[1].hex() if b else None, match=ok, pages=pg, tail=tail))
        if not ok:
            mism.append(n)
    roots = dict(cpu=cpu["root"], gpu_load=mi.root(ld, key).hex(), gpu_end=mi.root(ed, key).hex())
    small = [r for r in rows if r["pages"] == 0]
    tails = [r for r in rows if r["pages"] and r["tail"]]
    rep = dict(tensors=len(names), cpu_tensors=len(cd), vllm_tensors=len(ld), matching=len(names) - len(mism),
               mismatches=mism, roots=roots, roots_equal=len(set(roots.values())) == 1,
               bytes=sum(r["bytes"] for r in rows), challenged_bytes=sum(r["pages"] for r in rows) * mi.PAGE,
               under_one_page=dict(tensors=len(small), bytes=sum(r["bytes"] for r in small),
                                   kinds=sorted({r["name"].split(".")[-2] for r in small})),
               tails=dict(tensors=len(tails), bytes=sum(r["tail"] for r in tails), names=[r["name"] for r in tails]),
               gpu_seconds=dict(load=wdig.get("load_seconds"), end=wdig.get("end_seconds")),
               cpu_file_sha256=rowmeta.sha256(cpu_json), cpu_root=cpu["root"])
    json.dump(dict(summary=rep, tensors=rows), open(path, "w"), indent=1)
    return rep


def meta():
    m = rowmeta.meta(__file__, extra_files=files_used())
    m["job_id"] = m.get("job_id") or "none (no scheduler)"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-tokens", type=int, default=None,
                    help="size the workloads for this KV capacity (the earlier trace's: 88416); default: measured")
    ap.add_argument("--fingerprint", type=int, default=50, help="hash every KV block every N steps (0: off)")
    ap.add_argument("--spot", type=int, default=25, help="recompute one record on the CPU every N steps (0: off)")
    ap.add_argument("--keep-records", action="store_true", help="also save every record (32 B per write)")
    ap.add_argument("--blocks", type=int, default=5527,
                    help="pin vLLM's KV pool to this many blocks (num_gpu_blocks_override; 5,527 is what vLLM's default "
                         "configuration reserves on this GPU; 0: let vLLM size it)")
    ap.add_argument("--workloads", choices=("study", "w30"), default="study",
                    help="study: scripts/vllm_memory.py's five; w30: the 30-minute mixed and saturating ones (vllm_obs/w30.py)")
    ap.add_argument("--weights", default=None, metavar="CPU_JSON",
                    help="digest vLLM's weight tensors on the GPU after load_model and at the end of serving, and compare "
                         "with this file of CPU digests from the safetensors (scripts/vllm_weights_cpu.py)")
    ap.add_argument("--unit", choices=w30.UNITS, default="colocated",
                    help="with --workloads w30: prefill or decode emulates one unit of disaggregated serving "
                         "(vllm_obs/w30.py unit_workloads; decode injects prompt KV with vLLM's DecodeBenchConnector)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.unit != "colocated" and args.workloads != "w30":
        raise SystemExit("--unit needs --workloads w30")
    args.config = "trace_v1" if args.workloads == "study" else "trace_v1_w30" + \
        ("" if args.unit == "colocated" else "_" + args.unit)
    os.makedirs(args.out, exist_ok=True)
    h = vm.nvml_handle()
    meter = Meter()
    meter.sample("context")
    profile = vrun.Profile(blocks=args.blocks or None, connector="decode_bench" if args.unit == "decode" else None)
    cache0 = compile_cache()
    t0 = time.time()
    holder = {}
    keys = Keys(*mi.TRACE_SECRETS)
    wdig = {}

    def classify(r):
        holder["runner"] = r
        return memmap.classify(r, nvml_handle=h)

    def at_load(r):                                    # the weight digests right after load_model (scratch freed again)
        if args.weights:
            t = time.time()
            wdig["load"] = mi.gpu_digests(vrun.weights_of(r), keys.w)
            wdig["load_seconds"] = round(time.time() - t, 2)
            torch.cuda.empty_cache()
    with meter.initialization(classify=classify, at_load=at_load):
        llm = profile.open()
    init_s = time.time() - t0
    runner = runner_of(llm)
    if f"{type(runner).__module__}.{type(runner).__name__}" != "vllm.v1.worker.gpu_model_runner.GPUModelRunner":
        raise RuntimeError(f"not the V1 model runner: {type(runner)}")
    cfg = llm.llm_engine.vllm_config
    if cfg.scheduler_config.async_scheduling or cfg.cache_config.block_size != BS:
        raise RuntimeError("async scheduling on, or block size not 16")
    meter.sample("ready", detail=True, classes=memmap.classify(runner, nvml_handle=h))
    geom = vrun.geometry(llm)                                    # exact weights, KV layout, no alias
    layout = memmap.Layout(vrun.weights_of(runner).values(), vrun.layers_of(llm))
    probe = TraceProbe(llm, h)
    probe.fp_every = args.fingerprint
    rep = vm.startup_report(llm, probe, h, args)
    tracer = Tracer(llm, probe, keys, cfg.scheduler_config.max_num_batched_tokens, args.spot, args.keep_records)
    probe.tracer = tracer
    meter.sample("tracer_ready", detail=True, classes=memmap.classify(runner, extra=tracer.tensors(), nvml_handle=h))
    from vllm.compilation.counter import compilation_counter
    rep.update(compile_cache=dict(before=cache0, after=compile_cache(), counter=dataclasses.asdict(compilation_counter),
                                  note="vLLM's torch.compile cache (files and bytes, no path) before and after startup; "
                                       "warm: AOT artifacts loaded and no inductor compiles"))
    rep.update(nvml_used_before_engine=meter.series[0]["nvml_used"], init_seconds=round(init_s, 1),
               profile=profile.json(), geometry=geom, layout_sizes=layout.sizes, cudagraph_mode=str(
                   cfg.compilation_config.cudagraph_mode), compilation_mode=str(cfg.compilation_config.mode),
               attention_backend=backend_name(runner),
               env={k: os.environ.get(k) for k in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_ENABLE_V1_MULTIPROCESSING")},
               b3k_build=dict(nvcc_home=os.path.basename(os.environ.get("CUDA_HOME", "") or "") or None,
                              note="b3k compiled for this process's torch with the CUDA_HOME toolkit"),
               tracer=dict(nslots=tracer.nslots, layer_bytes=tracer.layer_bytes, nled=tracer.nled,
                           bytes=sum(t.numel() * t.element_size() for t in tracer.tensors())),
               trace_fields=TRACE_FIELDS)
    rep["meta"] = meta()
    json.dump(rep, open(os.path.join(args.out, "startup.json"), "w"), indent=1)
    cap_tokens = (len(probe.pool.blocks) - 1) * probe.sched.block_size
    print(f"startup: {init_s:.0f} s, runner {rep['model_runner']}, async {rep['async_scheduling']}, graphs "
          f"{rep['cudagraph_mode']}, KV {rep['kv']['storage_bytes'] / GiB:.2f} GiB = {cap_tokens} tokens, torch "
          f"reserved {rep['torch_reserved'] / GiB:.2f} GiB, NVML used {rep['nvml_used'] / GiB:.2f} GiB", flush=True)
    rng = random.Random(7)
    prefixes = [vm.rand_tokens(rng, 1500) for _ in range(4)]
    summary = dict(config=args.config, startup_seconds=round(init_s, 1), capacity_tokens=cap_tokens,
                   kv_blocks=len(probe.pool.blocks), blocks_pinned=args.blocks or None,
                   workload_cap_tokens=args.cap_tokens or cap_tokens, workloads={})
    wls = w30.unit_workloads(args.unit, args.quick) if args.workloads == "w30" else \
        vm.workloads(args.cap_tokens or cap_tokens, args.quick)
    if args.workloads == "w30":
        summary["unit"] = args.unit
        summary["kv_transfer_config"] = vrun.DECODE_BENCH if args.unit == "decode" else None
        summary["workload_definitions"] = dict(module="src/vllm_obs/w30.py", rate=w30.RATE, n_saturating=w30.N_SAT,
                                               unit=args.unit, all_queued_at_0=args.unit != "colocated",
                                               quick=args.quick, **{n: dict(requests=len(r), prompt_tokens=sum(x[1] for x in r),
                                                                    output_tokens=sum(x[2] for x in r)) for n, r in wls})
    for name, reqs in wls:
        llm.reset_prefix_cache()
        probe.trace, probe.fp_rows, probe.touched_since = [], [], set()
        probe.fp_prev_host = probe.fingerprint() if probe.fp_every else None
        tracer.begin(name)
        rec = record.Recorder(llm, tracer)
        rec.placement.ids = probe.req_codes                      # one request code space (vllm_memory.py's)
        probe.recorder, probe.rec_start = rec, time.perf_counter_ns()
        with rec.installed():
            res = vm.run_workload(llm, probe, name, reqs, args.out, prefixes)
        steps, secs = res[0], res[1]
        tok = res[2] if len(res) > 2 else {}
        probe.recorder = None
        rec.finish(probe.rec_start)
        if not (len(tracer.steps) == len(probe.trace) == steps == rec.placement.steps - 1):
            raise RuntimeError(f"step counts differ: tracer {len(tracer.steps)}, schedule {len(probe.trace)}, "
                               f"engine {steps}, placement {rec.placement.steps}")
        tracer.finish_checks()
        sizes = tracer.save(os.path.join(args.out, f"trace_{name}.npz"))
        fp = {}
        if probe.fp_every:
            probe.fingerprint_check(steps)
            json.dump(probe.fp_rows, open(os.path.join(args.out, f"fingerprint_{name}.json"), "w"))
            fp = dict(checks=len(probe.fp_rows), changed=sum(r["changed"] for r in probe.fp_rows),
                      changed_not_scheduled=sum(r["n_changed_not_scheduled"] for r in probe.fp_rows),
                      scheduled_unchanged=sum(r["scheduled_unchanged"] for r in probe.fp_rows))
        layout.check()
        w = dict(requests=len(reqs), steps=steps, seconds=round(secs, 2), **tok, checks=dict(tracer.chk),
                 failures=tracer.bad, fingerprint=fp, preemptions=rec.placement.preemptions,
                 resumes=rec.placement.resumes, npz_array_bytes=sizes,
                 npz_file_bytes=os.path.getsize(os.path.join(args.out, f"trace_{name}.npz")),
                 torch_reserved_end=torch.cuda.memory_reserved())
        summary["workloads"][name] = w
        nfail = sum(v for k, v in tracer.chk.items() if k.startswith("fail_"))
        print(f"{name}: {len(reqs)} requests, {steps} steps, {tracer.chk['writes']} writes, {tracer.chk['records']} "
              f"records, {tracer.chk['spot_records']} spot checks, failures {nfail}, fingerprint {fp}, preemptions "
              f"{rec.placement.preemptions}, torch reserved {torch.cuda.memory_reserved() / GiB:.3f} GiB", flush=True)
    end = meter.sample("served", detail=True, classes=memmap.classify(runner, extra=tracer.tensors(), nvml_handle=h))
    summary.update(end_classes=end["classes"], end_torch_reserved=torch.cuda.memory_reserved(),
                   end_nvml_used=vm.nvml_used(h), runner=rep["model_runner"], async_scheduling=rep["async_scheduling"])
    if args.weights:
        t = time.time()
        wdig["end"] = mi.gpu_digests(vrun.weights_of(runner), keys.w)
        wdig["end_seconds"] = round(time.time() - t, 2)
        summary["weights"] = weights_report(wdig, args.weights, keys.w, os.path.join(args.out, "weights.json"))
        print(f"weights: {summary['weights']}", flush=True)
    summary["meta"] = meta()
    json.dump(dict(info=meter.info, series=meter.series, peak_activation_memory=rep.get("peak_activation_memory"),
                   cudagraph_memory_estimate=rep.get("cudagraph_memory_estimate")),
              open(os.path.join(args.out, "memory.json"), "w"), indent=1)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
