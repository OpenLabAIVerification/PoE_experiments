"""CPU export. Keep raw counters, absolute clocks, symbol names and private evidence out of the rows."""
from argparse import ArgumentParser
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from unittest.mock import patch

import blake3
import numpy as np
import torch

import activity
import admission_rows
import allocation_rows
import entry_rows
import launch_rows
import metrics
import post_rows
import progress

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE / k) for k in ("live", "src", "coverage_lab", "tails")]
import combined
import combined_endpoints
import cut
import engine
import evidence
import image
import instrument
import offline
import reply_stages
import responder
import responder_p2
import rowmeta
import verify
import witness_log

EARLIER = "6658f56fe1d4ddb17be6f78b409d02a156349283"
FIRST_HISTORY = "e01736a86ca864c5a705edf90bef220fffe491d1"
RESULTS = BASE / "results"


def read(path):
    return json.loads(path.read_bytes())


def sources_match(meta, *, original_history=False, first_check=False):
    for name, digest in meta["script_sha256"].items():
        if rowmeta.sha256(BASE/name) == digest:
            continue
        if original_history and name == "answer_time/history.py":
            data = subprocess.check_output(["git", "show", FIRST_HISTORY+":accounting_protocol/"+name], cwd=BASE)
            assert hashlib.sha256(data).hexdigest() == digest
        elif first_check and name == "answer_time/check.py":
            # The first reduced test predates the optional occupancy limit.
            # Check 3 repeats the original mode with the current wrapper.
            assert digest == "c327599621635a75a217bcd92f3d46af3c8dd0bb20cfd0657f4db4f6d03fdb7e"
        else:
            raise AssertionError(f"source mismatch for {name}")


def device_source(source_meta):
    """Match both recorded responder digests. Extract only literals from the earlier version."""
    src = subprocess.check_output(["git", "show", EARLIER+":accounting_protocol/live/responder.py"], cwd=BASE)
    assert hashlib.sha256(src).hexdigest() == source_meta["script_sha256"]["live/responder.py"]
    values = {s.targets[0].id: ast.literal_eval(s.value) for s in ast.parse(src).body
              if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
              and s.targets[0].id in ("SRC", "CPP")}
    with patch.object(responder, "SRC", values["SRC"]), patch.object(responder, "CPP", values["CPP"]):
        assert responder.digest(True) == source_meta["responder_sha256"]
        old = responder.source(True).split(instrument.MARKER)[0]
    assert old == responder.source(True).split(instrument.MARKER)[0]
    return dict(revision=EARLIER, device_sha256=hashlib.sha256(old.encode()).hexdigest(),
                release_sha256=responder.digest(True), earlier_sha256=source_meta["responder_sha256"])


def commitments(path, config, native):
    """Check all saved records against the CPU ledger, schedule and witness chain.

    This does not re-run the model or recompute any memory challenge from the model image.
    """
    raw = (path/"layout.json").read_bytes()
    opened = json.loads(raw, object_hook=lambda d: bytes.fromhex(d["$hex"]) if set(d) == {"$hex"} else d)
    plan = opened["engine"]["decode_attention_cut"]
    assert plan == config["decode_attention_cut"] == combined.COVERAGE[config["unit"]]
    assert verify.canonical(opened) == raw
    secret = (path/"setup.key").read_bytes()
    keys = {k: verify.derive(secret, k) for k in verify.KEY_NAMES}
    assert opened["key_commitment"] == verify.key_commitment(keys)
    gates = cut.legal_gates(plan, engine.LAYERS, engine.BATCH, image.STRIDE)
    st = evidence.read_witness(path/"witness.log", config["protocol"]["receipt"], gates)
    assert verify.layout_commitment(opened, verify.derive(secret, "layout salt")) == st["layout"]
    assert verify.derive(keys["chain"], "genesis") == st["chain"][0]
    assert len(st["challenges"]) == len(native)
    assert st["T"] == config["work"]["steps"] == config["protocol"]["commitments"]
    h = evidence.Occupancy(config["unit"], 1)
    coverage = np.fromfile(path/"coverage.bin", dtype="<i8").reshape(st["T"], 5)
    counts, forward, incoming = {}, 0, 0
    profile = []
    for s, root in evidence.window_files(path, 1, st["T"], st["T"]):
        prev = st["chain"][s.t-1]
        assert s.announcement(dict(keys=keys), prev) == st["sched"][s.t, 0]
        assert s.commit(dict(keys=keys), prev, root) == st["chain"][s.t]
        h.update(s, anchored=True)
        assert blake3.blake3(h.ledger, key=keys["led"], max_threads=4).digest() == root
        assert tuple(coverage[s.t-1, 1:3]) == (sum(h.ends[q] for q in h.tables), np.count_nonzero(h.until))
        assert coverage[s.t-1, 4] == len(s.rows)-s.ni
        counts[s.t] = len(s.rs), s.ni
        forward += len(s.rows)-s.ni
        incoming += s.ni
        if config["unit"] == "prefill":
            # Aggregate only. Count each newly evaluated query's own token.
            depth = s.rows[s.ni:, 1].astype(np.int64)+1
            profile.append([s.t, len(depth), int(depth.sum()), int(depth.max())])
    assert (forward, incoming) == (config["work"]["forward_tokens"], config["work"]["injected_tokens"])
    # Native pending records whether a step was seen. The witness records
    # whether it is still pending at reply. If the commit gate has passed,
    # the listener waits for the commit and replies for the stable image.
    crossed = (native[:, 1] == 1) & (native[:, 2] == -2)
    assert np.array_equal(crossed, native[:, 5] > native[:, 4])
    assert int(crossed.sum()) == config["protocol"]["responder"]["replies_after_commit"]
    for c, (cid, pending, gate), passed in zip(st["challenges"], native[:, :3], crossed, strict=True):
        assert c["cid"] == cid and c["pending"] == pending-int(passed)
        assert c["gate"] == (None if gate == -2 else gate)
        if c["pending"]:
            combined.before_layer(c["gate"], *counts[c["T"]+1], opened["engine"]["ingress_chunk"])
    return dict(ledger_steps=len(counts), replies=len(native), forward=forward, imported=incoming,
                lanes=opened["nlanes"], rounds=opened["S"], checkpoints=opened["resp_bytes"],
                replies_after_commit=int(crossed.sum()), ledger_on_cpu=True, prefill=profile,
                counts=[counts[t] for t in range(1, len(counts)+1)] if profile else [])


def original_workload(demo, tag):
    """Tie the per-step query-depth aggregates to the original witness, schedule and replay."""
    p = demo/tag
    summary = read(p/"summary.json")
    ref = read(RESULTS/"coverage_demo/rounds"/(tag+".json"))
    replay = replayed(RESULTS/"coverage_demo/replay"/(tag+".json"), summary)
    assert replay["summary_sha256"] == rowmeta.sha256(p/"summary.json")
    assert ref["protocol"]["receipt"] == summary["protocol"]["receipt"]
    assert ref["meta"]["job_id"] == summary["meta"]["job_id"]
    stage, ep, x = durations(p, summary)
    published = read(RESULTS/"coverage_demo/rounds"/(tag+".detail.json"))["replies"]
    assert all(np.array_equal(x[k], published[k]) for k in ("cid", "witness", "gpu", "gate", "t"))
    assert ep["width_ns"] == read(RESULTS/"coverage_demo/endpoints"/(tag+".json"))["width_ns"]
    return commitments(p, summary, stage)


def durations(path, config):
    p = config["protocol"]
    w = witness_log.read(path/"witness.log", p["receipt"])
    native = np.load(path/"reply_stages.npy")
    x = reply_stages.stages(path)
    assert native.shape == (p["challenges"], 12)
    assert p["responder"]["replies"] == len(native) and not p["responder"]["retries"]
    assert p["responder"]["kind"] == "native_p2"
    assert np.array_equal(x["cid"], np.arange(len(native)))
    ep = combined_endpoints.delays(native, w)
    measures = {k: x[k] for k in ("cid", "t", "gate", "witness", "gpu", "send", "lock", "enqueued")}
    measures.update(ready=native[:, 6]-native[:, 3], host=x["answer"]-x["gpu"],
                    pending=native[:, 1], start_seen=native[:, 10], park_seen=native[:, 11],
                    pickup_min=np.asarray(ep["request_min_ns"]), return_min=np.asarray(ep["reply_min_ns"]))
    assert (measures["host"] > 0).all() and (measures["ready"] >= 0).all()
    assert np.array_equal(sum(measures[k] for k in ("ready", "gpu", "host", "pickup_min", "return_min"))
                          + ep["width_ns"], x["witness"])
    return native, ep, measures


def earlier(path, ref, sources):
    r = read(path/"summary.json")
    assert r["meta"]["job_id"] == ref["meta"]["job_id"]
    assert r["meta"]["responder_sha256"] == sources["earlier_sha256"]
    assert r["protocol"]["receipt"] == ref["receipt"]
    native, ep, x = durations(path, r)
    assert np.array_equal(x["witness"], ref["reply_ns"])
    spans, stats, _, excess = activity.trace(path, native)
    assert stats == ref["activity"]["stats"] and len(native) == ref["activity"]["graph_replies"]
    return dict(job_id=r["meta"]["job_id"], stats=stats, excess_ns=excess, width_ns=ep["width_ns"],
                raw_sha256={k: rowmeta.sha256(path/k) for k in
                            ("activity.bin", "activity.json", "names.tsv", "reply_stages.npy", "witness.log")},
                ns={k: v.tolist() for k, v in {**x, **spans}.items()})


def live(root, tag, ref, variants, tests):
    path = root/tag
    r = read(path/"summary.json")
    meta = r["meta"]
    mode = {"m": "probe", "k": "capped_probe", "u": "release", "f": "probe",
            "b": "balanced_probe", "v": "balanced", "x": "probe", "y": "probe", "z": "balanced",
            "e": "balanced", "h": "entry", "w": "launch", "q": "launch",
            "a": "launch", "n": "launch"}[tag[1]]
    assert r["mode"] == "live" and not r["quick"] and r["unit"] == ref["unit"]
    assert r["protocol"]["setup_memory"]["ok"] and not r["dispatch_check"]["mismatches"]
    assert not r["dispatch_check"]["fused_fallback"] and not r["dispatch_check"]["attention_fallback"]
    assert r["bank"] == ref["bank"] and r["submission_window"] == ref["submission_window"]
    admission = tag.startswith(("px", "py"))
    setup = tag.startswith(("pe", "ph"))
    alloc = tag.startswith(("pa", "pn"))
    watch = tag.startswith(("pw", "pq")) or alloc
    assert meta.get("launch_observer", False) == watch
    assert meta.get("post_observer", False) == (tag.startswith("pq") or alloc)
    assert meta.get("allocation_observer", False) == alloc
    assert meta.get("prime_small", False) == tag.startswith("pn")
    scheduling = admission or tag.startswith("pf")
    assert meta.get("stream_events", False) == scheduling
    expected_rate = 16 if setup or (scheduling and tag != "pf1") else ref["protocol"]["rate_hz"]
    if setup:
        assert meta["prefill_entry"] == tag.startswith("ph")
        assert meta["hold_us"] == (18000 if tag[-1] in "23" else 0)
    assert r["protocol"]["rate_hz"] == (48 if watch else expected_rate)
    assert meta["calibration_sha256"] == ref["meta"]["calibration_sha256"]
    assert meta.get("original", meta["responder_sha256"]) == ref["meta"]["responder_sha256"] == variants["release"]
    assert meta["responder_sha256"] == variants[mode] and not meta.get("trace")
    if r["unit"] == "prefill":
        position = "first" if setup or watch or tag.startswith(("py", "pz")) else "last"
        baseline = tests["sc1"]["meta"]["generated_sha256"]
        test = next(k for k, v in admission_rows.CHECKS.items() if v == (position, admission))
        expected = tests[test]["meta"]["generated_sha256"]
        assert baseline == ref["dispatch"]["projections"]["generated_sha256"]
        for dispatch in ("warm_dispatch", "dispatch"):
            assert r[dispatch]["projections"]["generated_sha256"] == expected
        assert meta.get("admission_relay") == (position if admission or setup or watch or tag.startswith("pz") else None)
    assert not meta["files_changed_during_run"] and meta["memory_policy"] == "bound"
    assert meta["board"] == ref["meta"]["board"] and meta["power_cap_w"] == ref["meta"]["power_cap_w"]
    sources_match(meta)
    for field in ("steps", "requests", "inputs_digest", "outputs_digest", "generated_tokens",
                  "injected_tokens", "forward_tokens"):
        assert r["work"][field] == ref["work"][field]
    native, ep, x = durations(path, r)
    checked = commitments(path, r, native)
    replay = replayed(root/"replay"/(tag+".json"), r, x)
    sources_match(replay["meta"])
    assert replay["meta"]["job_id"] != meta["job_id"]
    assert replay["meta"]["board"] in ("verifier", "verifier 2")
    assert replay["meta"]["gpu"] == meta["gpu"]
    assert replay["meta"]["power_cap_w"] == meta["power_cap_w"]
    assert replay["summary_sha256"] == rowmeta.sha256(path/"summary.json")
    files = ["summary.json", "reply_stages.npy", "witness.log"]
    stats = None
    if mode in ("probe", "capped_probe", "balanced_probe"):
        entries = witness_log.read(path/"witness.log", r["protocol"]["receipt"])
        samples, stats = metrics.samples(path, native, entries, ep)
        assert stats["resources"][-1] == (4 if mode == "probe" else 2)
        assert ("pickup" in samples) == meta.get("witness_clock", False)
        files += ["board.npy", "clocks.npz"]
        if r["unit"] == "prefill":
            files.append("step_clock.npy")
            stats["background"] = metrics.background(path, native, checked["ledger_steps"])
        if "pickup" in samples:
            files.append("witness_clock.json")
        if scheduling:
            files.append("progress.npz")
            stats["progress"] = progress.timing(path, native, x["t"])
        if admission:
            files.append("admission.npz")
            delta = (r["dispatch"]["projections"]["repeat_calls"]["pp"] -
                     r["warm_dispatch"]["projections"]["repeat_calls"]["pp"])
            stats["admission"] = admission_rows.dispatches(
                path, position, stats["progress"]["observations"], delta)
        x.update(samples)
    detail = None
    if watch:
        assert meta["witness_clock"] and not meta["sampled"]
        files.extend(["launch.npz", "witness_clock.json"])
        def passes(key):
            calls = r[key]["vocabulary"]["calls"]
            return calls.get("tma", 0)+calls.get("additional_passes", 0)
        extra, detail = launch_rows.measure(path, native, witness_log.read(path/"witness.log", r["protocol"]["receipt"]),
                                            ep, checked["ledger_steps"], passes("dispatch")-passes("warm_dispatch"))
        x.update(extra)
    first = None
    if r["unit"] == "prefill":
        if setup:
            files.append("entry.npy")
        first = entry_rows.measurement(
            path, native, x, witness_log.read(path/"witness.log", r["protocol"]["receipt"]), checked["counts"],
            stream=scheduling, setup=setup, opened=meta.get("prefill_entry", False), hold=meta.get("hold_us", 0))
    checked["retries"] = r["protocol"]["responder"]["retries"]
    checked["wait_ms"] = responder.WAIT_MS
    post = post_rows.measure(path, native, checked["ledger_steps"], tag.startswith("pq") or alloc, files)
    post_rows.validate(post, x, checked["ledger_steps"])
    allocation = None
    if alloc:
        files.append("allocation.npz")
        allocation = allocation_rows.measure(path, checked["ledger_steps"], meta["prime_small"], native)
        allocation["serving_memory"] = r["protocol"]["serving_memory"]
    return dict(meta=meta, kind=mode, unit=r["unit"], checks=checked, seconds=r["work"]["seconds"],
                rate_hz=r["protocol"]["rate_hz"], replay=replay, width_ns=ep["width_ns"], post=post,
                observations=stats, first_projection=first, launch_detail=detail, matched_reference=tag[0]+"l2",
                allocation=allocation,
                raw_sha256={k: rowmeta.sha256(path/k) for k in files}, ns={k: v.tolist() for k, v in x.items()})


def observed_cpu(root, tag, digest):
    """Use all earlier 48 Hz runs. Check host excess and launch time separately."""
    path = root/"older/rare-latency"/tag
    r = read(path/"summary.json")
    public = read(RESULTS/"tails/runs"/(tag+".json"))
    assert r["meta"]["job_id"] == public["meta"]["job_id"]
    assert public["meta"]["unchanged_device_sha256"] == digest
    assert public["receipt"] == r["protocol"]["receipt"]
    native, ep, x = durations(path, r)
    assert np.array_equal(public["ns"]["witness"], x["witness"])
    assert np.array_equal(public["ns"]["gpu"], x["gpu"])
    ev = np.load(path/"listener.npy")
    cpu, _, _ = metrics.listener(ev, native)
    assert public["width_ns"] == ep["width_ns"]
    ids = np.flatnonzero(x["host"] > 1_000_000)
    return dict(job_id=r["meta"]["job_id"], n=len(native), policy=public["policy"], rate_hz=public["rate"],
                launches=launch_rows.archive(ev, x, public),
                observations={k: v[ids].tolist() for k, v in {**x, **cpu}.items()
                              if k in ("cid", "witness", "gpu", "host") or k.startswith("answer_")},
                raw_sha256={k: rowmeta.sha256(path/k) for k in ("reply_stages.npy", "listener.npy", "witness.log")})


def replayed(path, config, replies=None):
    r = read(path)
    p = config["protocol"]
    assert r["receipt"] == p["receipt"] and r["serving_job"] == config["meta"]["job_id"]
    assert r["steps"] == p["commitments"] and r["selection"] == "all"
    assert r["counts"]["outputs_digest"] == config["work"]["outputs_digest"]
    assert r["counts"]["forward"] == config["work"]["forward_tokens"]
    assert r["counts"]["imported"] == config["work"]["injected_tokens"]
    assert r["unit"] == config["unit"] and r["plan"] == config["decode_attention_cut"]
    assert r["account"]["ok"] and not r["meta"]["files_changed_during_run"]
    assert all(r[k] for k in ("commitments_match", "records_match", "cpu_and_gpu_ledgers_match",
                             "occupancy_match", "scheduler_labels_match"))
    assert len(r["verified"]) == p["challenges"] and all(
        v["response_match"] and v["cid"] == i for i, v in enumerate(r["verified"]))
    if replies is not None:
        assert np.array_equal([v["T"] for v in r["verified"]], replies["t"])
        assert np.array_equal([-2 if v["gate"] is None else v["gate"] for v in r["verified"]], replies["gate"])
    return dict(meta=r["meta"], challenges=p["challenges"], steps=r["steps"], outputs_match=True,
                records_match=True, commitments_match=True, all_responses_match=True,
                row_sha256=rowmeta.sha256(path), summary_sha256=r["summary_sha256"])


def repeated(root, tag, digest, measured):
    """Check trial pairing and anchors before stripping absolute timestamps."""
    path = root/tag
    trials = read(path/"trials.json")
    sel = trials["selection"]
    original = RESULTS/"coverage_demo/rounds"/(sel+".json")
    public = read(original)
    old = read(original.with_suffix(".detail.json"))["replies"]
    replay = replayed(path/"verified.json", public, old)
    assert replay["summary_sha256"] == read(RESULTS/"coverage_demo/replay"/(sel+".json"))["summary_sha256"]
    history = tag in ("r2h", "r2d")
    sources_match(replay["meta"], original_history=tag == "r2h")
    if history:
        assert sel == "pl2" and trials["sampled"] == (tag == "r2h")
    else:
        assert tag == "r"+sel[-1]+("s" if trials["sampled"] else "u")
    assert replay["meta"]["responder_sha256"] == (measured if trials["sampled"] else digest)
    rows = trials["rows"]
    assert len(rows) == trials["checkpoints"] == trials["responses"]
    vectors = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    ids = np.unique(vectors["cid"])
    assert np.array_equal(ids, [21, 184] if sel == "pl2" else [6, 11, 66, 130, 171, 174])
    assert set(np.flatnonzero(np.asarray(old["witness"]) > 3_000_000)).issubset(ids)
    arms = ["copy", "gemm", "recover", "idle"]
    if history:
        counts = replay["meta"]["repeated_prefill"]
        if tag == "r2h":
            arms = ["copy", "steady", "forward", "rested"]
            n = 2
        else:
            waits = counts["requested_us"]
            assert waits == {f"us{k}": k for k in (0, 250, 1000, 3000, 10000, 50000)}
            arms = sorted(waits, key=waits.get)
            n = len(arms)
            vectors["rest"] = np.asarray(counts["actual_ns"])
            assert (vectors["rest"] >= [waits[a]*1000 for a in vectors["arm"]]).all()
        assert counts["matched"] == counts["forwards"] == n*trials["blocks"]*len(ids)
        assert counts["tokens"] == counts["forwards"]*8192
    elif trials["sampled"]:
        arms.append("stall")
    rng = random.Random(trials["seed"])
    plan = []
    for cid in ids:
        for i in range(trials["blocks"]):
            order = arms.copy()
            rng.shuffle(order)
            plan.extend((cid, i, arm) for arm in order)
    assert plan == list(zip(vectors["cid"], vectors["block"], vectors["arm"]))
    submit, end, ready = [vectors.pop(k) for k in ("submit", "complete", "ready")]
    assert (ready <= submit).all() and (end[:-1] < ready[1:]).all()
    assert (vectors["gpu"] > 0).all() and (end-submit > vectors["gpu"]).all()
    assert (vectors["prior"] > 0).all() and (vectors["cpu"] > 0).all()
    vectors.update(wall=end-submit, submission_gap=submit-ready)
    observations, board = metrics.board(path, submit)
    vectors.update(observations)
    files = ["trials.json", "board.npy"]
    if trials["sampled"]:
        files.append("clocks.npz")
        clocks = np.load(path/"clocks.npz")
        vectors.update(metrics.blocks(clocks["clocks"], vectors["gpu"]))
        assert np.all(vectors["wall"][vectors["arm"] == "stall"] >= 4_000_000)
    return dict(meta=replay.pop("meta"), replay=replay, run=sel, seed=trials["seed"], sampled=trials["sampled"],
                repetitions=trials["blocks"], matched_roots_and_checkpoints=len(rows), board=board,
                raw_sha256={k: rowmeta.sha256(path/k) for k in files}, ns={k: v.tolist() for k, v in vectors.items()})


def compiled(root, variants):
    """Check the register count and executable chain instructions in each built module."""
    build = root.parent/"live-combined-test/p2/build"
    out = {}
    func = "_Z9rsp_chainILi1EEvPKyyjjjjS1_PjjPyS3_"
    for label, digest in variants.items():
        name = "rsp_"+digest[:10]
        lib = build/name/(name+".so")
        desc = subprocess.check_output(["cuobjdump", "-res-usage", lib], text=True)
        stats, = re.findall(r"Function "+func+r":\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", desc)
        sass = subprocess.check_output(["cuobjdump", "-sass", lib], text=True)
        body, = [f for f in sass.split("Function : ") if f.startswith(func+"\n")]
        assert "EXIT" in body
        out[label] = dict(registers=int(stats[0]), stack=int(stats[1]), local=int(stats[3]),
                          shared=int(stats[2]), chain_sha256=hashlib.sha256(body.strip().encode()).hexdigest(),
                          module_sha256=rowmeta.sha256(lib))
    assert out["limited"]["chain_sha256"] == out["release"]["chain_sha256"]
    assert out["capped_probe"]["chain_sha256"] == out["probe"]["chain_sha256"]
    assert out["entry"]["chain_sha256"] == out["balanced"]["chain_sha256"] == out["launch"]["chain_sha256"]
    return out


def excluded(root):
    """No latency samples from failed jobs. Record the first visible failure."""
    out = {}
    for trial, stage in (("pt1", "empty collector"), ("dt1", "unspecified launch failure")):
        log = root/"logs"/(trial+".log")
        if not log.exists():
            continue
        text = log.read_text()
        job = text.splitlines()[0].removeprefix("job ")
        assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job)
        assert not (root/trial/"summary.json").exists()
        if trial == "pt1":
            assert "CUPTI capture failed" in text and not read(root/trial/"activity.json")["entries"]
        else:
            assert "Activity preflight complete" in text
            assert "vocabulary.py\", line 165, in read" in text
            assert "CUDA error: unspecified launch failure" in text
        out[trial] = dict(job_id=job, log_sha256=rowmeta.sha256(log), stage=stage)
    log = root/"logs/last3.log"
    if log.exists():
        text = log.read_text()
        job = text.splitlines()[0].removeprefix("job ")
        assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job) and "TimeoutError: timed out" in text
        assert "the forward neither parked nor passed its commit gate" in text
        assert not (root/"admission/last3.json").exists()
        out["last3"] = dict(job_id=job, log_sha256=rowmeta.sha256(log), stage="synthetic socket timeout")
    for path in sorted(root.glob("[pd]??")):
        log = root/"logs"/(path.name+".log")
        if not (path/"witness.log").exists() or (path/"summary.json").exists() or not log.exists():
            continue
        text = log.read_text()
        if "ValueError: incomplete witness exchange" not in text:
            continue
        job = text.splitlines()[0].removeprefix("job ")
        assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job)
        entries = witness_log.read(path/"witness.log")
        st = witness_log.state(entries)
        final, nonce = entries[-2:]
        assert final["type"] == "commit" and nonce["type"] == "nonce"
        assert final["t"] == st["T"] and not st["pending"]
        assert st["open"]["cid"] == nonce["cid"] and st["open"]["reply"] is None
        assert len(st["challenges"]) == nonce["cid"]+1
        assert all(c["reply"] is not None for c in st["challenges"][:-1])
        assert np.array_equal(np.load(path/"reply_stages.npy")[:, 0], np.arange(nonce["cid"]))
        out[path.name] = dict(job_id=job, stage="open challenge at close", log_sha256=rowmeta.sha256(log),
                              witness_sha256=rowmeta.sha256(path/"witness.log"), completed=nonce["cid"],
                              steps=st["T"], issued_after_commit_ns=nonce["t_ns"]-final["t_ns"],
                              due_after_commit_ns=nonce["scheduled_ns"]-final["t_ns"])
    log = root/"logs/verify-dv2.log"
    if (root/"logs/repeat-verify-dv2.log").exists():
        txt = log.read_text()
        job = txt.splitlines()[0].removeprefix("job ")
        assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", job) and "All checks passed" not in txt
        at, steps, reps = re.fullmatch(r"Verified (\d+) of (\d+) steps, (\d+) replies", txt.splitlines()[-1]).groups()
        out["verify-dv2"] = dict(job_id=job, log_sha256=rowmeta.sha256(log), stage="terminated during verification",
                                 last_step=int(at), steps=int(steps), responses_at_last_step=int(reps))
    return out


def reduced(root, key):
    r = read(root/(key+".json"))
    log = (root/"logs"/(key+".log")).read_text()
    assert "ERROR SUMMARY: 0 errors" in log
    assert r["meta"]["job_id"] == log.splitlines()[0].split()[1]
    assert not r["meta"]["files_changed_during_run"]
    sources_match(r["meta"], first_check=key == "check1")
    assert r.get("reference_checkpoints", False) or r["p2"]["full_checkpoints_and_keyed_roots_match_cpu_and_stock"]
    return r


def write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, separators=(",", ":"), allow_nan=False), file=f)


def finished_live(root):
    # The two unsuccessful collection attempts are accounted for separately.
    return {p.parent.name for p in root.glob("[pd]??/summary.json")} - {"pt1", "dt1"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--demo", required=True, type=Path)
    a = parser.parse_args()
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        parser.error("use CUDA_VISIBLE_DEVICES='' and enable assertions")
    if a.out.exists():
        parser.error("use a new destination")
    finished = finished_live(a.root)
    replays = {p.stem for p in (a.root/"replay").glob("*.json")}
    if finished != replays:
        parser.error(f"wait for exhaustive replay of all serving runs, unmatched tags {sorted(finished ^ replays)}")
    refs = {tag: RESULTS/"commit_time"/(tag+".json") for tag in ("pt1", "dt1")}
    release = {k: RESULTS/"coverage_demo/rounds"/(k+"l2.json") for k in ("p", "d")}
    cpu = sorted((RESULTS/"tails/runs").glob("*.json"))
    old_files = [RESULTS/"coverage_demo"/area/(tag+suffix) for tag in ("pl2", "pl3")
                 for area, suffix in (("rounds", ".json"), ("rounds", ".detail.json"),
                                      ("endpoints", ".json"), ("replay", ".json"))]
    files = rowmeta.src_files()+[responder_p2.CHAIN, *release.values(), *refs.values(), *cpu, *old_files]
    meta = offline.start(__file__, "<PRIVATE> <OUT> --demo <DEMO>", files)
    data = {k: read(f) for k, f in release.items()}
    sources = device_source(read(refs["pt1"])["meta"])
    assert sources["release_sha256"] == data["p"]["meta"]["responder_sha256"]
    checks = {f"check{i}": reduced(a.root, "check"+str(i)) for i in range(1, 9)}
    assert checks["check1"]["sampled"] == checks["check3"]["sampled"]
    variants = dict(release=sources["release_sha256"], probe=checks["check1"]["sampled"],
                    capped_probe=checks["check2"]["sampled"], limited=checks["check4"]["meta"]["responder_sha256"],
                    balanced_probe=checks["check5"]["meta"]["responder_sha256"],
                    balanced=checks["check6"]["meta"]["responder_sha256"],
                    entry=checks["check7"]["meta"]["responder_sha256"],
                    launch=checks["check8"]["meta"]["responder_sha256"])
    entry_test = entry_rows.synthetic(read(a.root/"entry-test.json"), variants["entry"])
    sources_match(entry_test["meta"])
    binaries = compiled(a.root, variants)
    tests = admission_rows.micros(a.root, variants["release"], sources_match)
    traces = {tag: earlier(a.root/"older/commit-timing"/tag, read(ref), sources) for tag, ref in refs.items()}
    host = {f.stem: observed_cpu(a.root, f.stem, sources["device_sha256"]) for f in cpu}
    profile = [original_workload(a.demo, tag)["prefill"] for tag in ("pl2", "pl3")]
    assert profile[0] == profile[1] and profile[0]
    live_rows, trials = {}, {}
    for tag in sorted(replays):
        live_rows[tag] = live(a.root, tag, data[tag[0]], variants, tests)
        assert live_rows[tag]["checks"].pop("prefill") == (profile[0] if tag[0] == "p" else [])
        print("Checked", tag, live_rows[tag]["replay"]["challenges"], "replies", flush=True)
    for path in sorted(a.root.glob("companions/*/replay/*.json")):
        tag, ref = path.parent.parent.name, path.stem
        assert ref == "pq6" and "additional_replay" not in live_rows[tag]
        extra = replayed(path, read(a.root/ref/"summary.json"), live_rows[ref]["ns"])
        sources_match(extra["meta"])
        assert extra["meta"]["board"] == "verifier 2"
        assert extra["meta"]["gpu"] == live_rows[ref]["meta"]["gpu"]
        assert extra["meta"]["power_cap_w"] == live_rows[ref]["meta"]["power_cap_w"]
        assert extra["summary_sha256"] == live_rows[ref]["raw_sha256"]["summary.json"]
        assert (path.parent.parent/("close-"+ref+".json")).is_file()
        live_rows[tag]["additional_replay"] = dict(extra, run=ref)
    post_rows.paired(a.root, live_rows)
    if finished != finished_live(a.root):
        raise RuntimeError("live records changed during export")
    failures = excluded(a.root)
    post_rows.startup(a.root, live_rows, failures)
    for path in sorted(a.root.glob("r*/trials.json")):
        tag = path.parent.name
        trials[tag] = repeated(a.root, tag, variants["release"], variants["probe"])
        print("Checked", tag, trials[tag]["matched_roots_and_checkpoints"], "repeats", flush=True)
    row = rowmeta.recheck(meta, __file__, files)
    assert not row["files_changed_during_run"] and not torch.cuda.is_initialized()
    payload = dict(meta=row, sources=sources, first_history=FIRST_HISTORY, variants=variants, binaries=binaries,
                   traces=traces, prefill=profile[0],
                   controls=host, checks=checks, entry_test=entry_test, excluded=failures)
    a.out.mkdir(parents=True)
    for section, rows in (("live", live_rows), ("repeat", trials), ("admission", tests)):
        (a.out/section).mkdir()
        for tag, result in rows.items():
            dest = a.out/section/(tag+".json")
            write(dest, result)
            payload.setdefault(section, {})[tag] = rowmeta.sha256(dest)
    write(a.out/"checks.json", payload)


if __name__ == "__main__":
    main()
