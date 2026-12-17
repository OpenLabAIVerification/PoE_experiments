"""Verify the public rows and print the measurements of the coverage demo.

Run with Python assertions enabled. No GPU or private inputs are needed.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE/"live"), str(BASE/"src")]
import combined
import engine
import remainder

BUNDLED = BASE/"results/coverage_demo"
ROOT = Path(os.environ.get("POE_COVERAGE_ROWS", BUNDLED))
OP = BASE/"results/coverage_lab"
HEX = re.compile("[0-9a-f]{64}")
ROLES = dict(p="prefill", d="decode")
ORDER = dict(p="pb2 pl2 pl3 pb3", d="dl2 db2 db3 dl3")
REF = dict(p="pc02", d="dc02")
PRELIMINARY = ("pc01", "dc01", "pb1")
CONTROLS = ("default", "grouped", "clear", "gates", "gates2", "clear2", "grouped2", "default2")
MIB = 1 << 20

if not __debug__:
    raise RuntimeError("run without -O")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(row, gpu=True):
    m = row["meta"]
    assert m["date_utc"] <= m["date_end_utc"] and not m["files_changed_during_run"]
    assert m["command"] and m["python"] and m["script_sha256"]
    assert any(k in m["command"] for k in m["script_sha256"])
    for k, v in m["script_sha256"].items():
        assert not Path(k).is_absolute() and ".." not in Path(k).parts
        assert sha(BASE/k) == v, k
    if gpu:
        assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", m["job_id"])
        assert m["board"] == "board c" and m["gpu"] == "NVIDIA H100 NVL" and m["power_cap_w"] == 400
        assert m["driver"] and m["torch"] and m["cuda_runtime"] and m["vllm"].startswith(engine.VLLM)
    else:
        assert m["gpu"] is None
    return m["job_id"]


def checks():
    log = read(ROOT/"validation/sanitizer.json")
    source(log, False)
    assert [c["operator"] for c in log["checks"]] == ["attention", "vocabulary", "fused"]
    for c in log["checks"]:
        d = read(OP/(c["stem"]+".json"))
        cases = d["cases"]
        assert source(d) == c["job_id"] and d["check"] and d["operator"] == c["operator"]
        assert d["meta"]["command"].startswith("compute-sanitizer --tool memcheck")
        assert not c["errors"] and HEX.fullmatch(c["log_sha256"])
        assert len(cases) == c["cases"] and all(z["exact"] for z in cases)
        if c["operator"] == "attention":
            assert not d["hook"]["fallback"]
            assert [p for z in cases for p in z["forced_passes"]] == [4]*6
        if c["operator"] == "vocabulary":
            assert [z["rows"] for z in cases] == [1, 2, 16, 17, 32, 33]
            for z in cases[:-1]:
                f = z["forced_remaining"]
                assert len(f) == 4 and f == sorted(f, reverse=True) and f[2] > 0 and not f[3]
        if c["operator"] == "fused":
            assert {z["original"] for z in cases} == {"pack", "norm", "residual", "activation", "qk_1", "qk_4"}
            assert all(z["rows"] == 257 for z in cases)
        print("memcheck", c["operator"], c["job_id"], len(cases), "cases", c["errors"], "errors")


def location(name):
    return ROOT/("reference" if name[1] == "c" else "rounds")/(name+".json")


def load(name):
    r = read(location(name))
    unit = ROLES[name[0]]
    source(r)
    assert r["unit"] == unit and r["mode"] == ("bare" if name[1] == "b" else "live")
    assert not r["quick"] and r["check"] == (name[1] == "c")
    assert r["profile"] == engine.PROFILE and engine.STEP == 8192
    assert r["module_loading"] == "lazy"
    assert r["warmup_requests"] == (25 if name[0] == "d" and name[1] != "b" else 6)
    work = r["work"]
    assert work["requests"] == len(work["output_hashes"]) == (64 if unit == "prefill" else 48)
    assert work["seconds"] > 0 and np.isclose(work["tokens_per_second"]*work["seconds"], work["forward_tokens"])
    assert all(HEX.fullmatch(v) for v in [r["bank"], work["inputs_digest"], work["outputs_digest"], *work["output_hashes"]])
    assert work["stagger"] == (unit == "decode") and r["async_scheduling"] == (r["mode"] == "bare")
    if r["mode"] == "bare":
        assert r["decode_attention_cut"] is None
        return r
    plan = combined.validate(r["decode_attention_cut"], unit)
    assert plan == combined.COVERAGE[unit]
    assert r["submission_window"] == (2 if unit == "prefill" else 0)
    assert r["meta"]["memory_policy"] == "bound" and r["meta"]["prime"] == "both"
    p = r["protocol"]
    assert p["rate_hz"] == 4 and p["responder"]["kind"] == "native_p2"
    assert p["responder"]["replies"] == p["challenges"]
    assert p["responder"]["steps_with_gc_deferred"] == work["steps"]
    assert p["responder"]["announced_at_import"] == p["ingress"]["steps"]
    assert p["rows"] == work["forward_tokens"]+work["injected_tokens"]
    assert p["injected"] == work["injected_tokens"] and p["record_bytes"] == 32*p["rows"]
    assert p["response_bytes"] == 32 and p["ingress"]["chunk"] == combined.PULL_ROWS
    assert work["steps"] == p["commitments"] == r["dispatch_check"]["steps"]
    assert r["dispatch_check"]["observed"] == r["dispatch_check"]["expected"]
    assert not r["dispatch_check"]["mismatches"] and not r["dispatch_check"]["fused_fallback"]
    assert not r["dispatch_check"]["attention_fallback"] and not r["dispatch_check"]["vocabulary"].get("stock", 0)
    a, b = r["warm_dispatch"], r["dispatch"]
    g = b["projections"]
    assert g["gate_sites"] == g["cooperative_sites"] == 256 and g["interrupt"]
    if unit == "prefill":
        assert g["schedule"] == "repeat" and g["cooperative_calls"]-a["projections"]["cooperative_calls"] == 256*work["steps"]
        assert r["dispatch_check"]["observed"]["attention"] == work["steps"]*engine.LAYERS
    else:
        assert p["responder"]["entry_supported"] and p["responder"]["entry_steps"] > 0
    mem = p["setup_memory"]
    assert mem["ok"] and mem["total"]-mem["challenged"] == mem["remainder"] <= mem["limit"]
    assert mem["limit"]-mem["remainder"] == mem["slack"]
    if name[1] == "l":
        ref = location(REF[name[0]])
        assert r["meta"]["calibration_sha256"] == sha(ref) and r["account"] == "profile"
        assert mem["profile"] == combined.calibration(unit, ref, plan)
    else:
        assert r["account"] == "fixed"
    return r


def timing(name, r):
    p = r["protocol"]
    d = read(location(name).with_suffix(".detail.json"))
    ep = read(ROOT/"endpoints"/(name+".json"))
    assert d["job_id"] == ep["job_id"] == r["meta"]["job_id"]
    assert d["receipt"] == ep["receipt"] == p["receipt"]
    assert ep["derived_by"] == sha(BASE/"live/combined_endpoints.py")
    assert ep["cid"] == d["replies"]["cid"] == list(range(p["challenges"]))
    assert len(d["steps"]["interval_ns"]) == len(d["resets"]["slots"]) == p["commitments"]
    assert d["resets"]["t"] == list(range(1, p["commitments"]+1))
    assert sum(d["resets"]["slots"]) == p["reset_slots"]
    assert sum(d["steps"]["tokens"]) == r["work"]["forward_tokens"]
    assert sum(d["ingress"]["rows"]) == p["injected"]
    assert all(c == (n+31)//32 for n, c in zip(d["ingress"]["rows"], d["ingress"]["chunks"], strict=True))
    a = {k: np.asarray(v) for k, v in d["replies"].items()}
    assert all(len(v) == p["challenges"] for v in a.values())
    a["ready"] = a["lock"] + a["enqueued"] + a["gate_wait"]
    a["pickup"] = np.asarray(ep["request_min_ns"])
    a["return"] = np.asarray(ep["reply_min_ns"])
    a["uncertainty"] = np.full(p["challenges"], ep["width_ns"])
    assert np.array_equal(a["witness"], a["ready"]+a["answer"]+a["send"]+a["before"])
    assert np.array_equal(a["witness"], a["pickup"]+a["ready"]+a["answer"]+a["return"]+a["uncertainty"])
    assert all(np.min(a[k]) >= 0 for k in ("lock", "enqueued", "gate_wait", "ready", "gpu", "answer",
                                           "pickup", "return", "uncertainty"))
    assert np.allclose(np.percentile(a["witness"], [50, 95, 99])/1e6,
                       [p["reply_ms"][k] for k in ("p50", "p95", "p99")])
    assert np.isclose(p["max_reply_ms"], max(a["witness"])/1e6)
    assert sum(a["enqueued"] > 0) == p["responder"]["replies_after_commit"]
    assert np.array_equal(a["enqueued"] > 0, (a["pending"] == 1) & (a["gate"] == -2))
    entry = (a["pending"] == 1) & (a["gate"] == 804) & (a["parked"] == -1)
    assert sum(entry) == p["responder"].get("entry_replies", 0)
    labels = []
    incoming = dict(zip(d["ingress"]["t"], d["ingress"]["rows"], strict=True))
    for j, (g, t) in enumerate(zip(a["gate"], a["t"], strict=True)):
        if g != -2:
            assert 0 <= t < p["commitments"]
            combined.before_layer(g, d["resets"]["slots"][t], incoming.get(t+1, 0), combined.PULL_ROWS)
        label = "decode preparation" if entry[j] else "after commit" if a["enqueued"][j] else combined.label(g)
        labels.append(label)
    a["label"] = np.asarray(labels)
    return a, d


def check_dispatch(r, result):
    a, b = r["dispatch"], result["dispatch"]
    for section, keys in (("prefill", ["build", "script_sha256"]),
                          ("projections", ["generated_sha256", "schedule", "cooperative_sites"]),
                          ("fused", ["cubins", "matched_sites"])):
        assert all(a[section][k] == b[section][k] for k in keys)
    assert all(r["protocol"]["setup_memory"][k] == val for k, val in result["account"].items())
    assert r["meta"].get("calibration_sha256") == result["meta"].get("calibration_sha256")
    cache = result["meta"].get("prefill_cache")
    if r["unit"] == "prefill" and r["account"] == "profile":
        assert cache and cache["entries"] > 0
        assert "coverage_lab/replay_prefill.py" in result["meta"]["script_sha256"]
        assert "coverage_lab/replay_prefill.py " in result["meta"]["command"]
        n = result["steps"] if "steps" in result else sum(v["forwards"] for v in result["verified"])
        assert cache["eager_forwards"] == n
    else:
        assert cache is None


def replay(name, r, a, d):
    result = read(ROOT/"replay"/(name+".json"))
    source(result)
    check_dispatch(r, result)
    p, w = r["protocol"], r["work"]
    assert result["selection"] == "all" and result["input_source"] == "bank"
    assert result["plan"] == r["decode_attention_cut"] and result["unit"] == r["unit"]
    assert result["receipt"] == p["receipt"] and result["bank"] == r["bank"]
    assert result["summary_sha256"] == sha(location(name)) and result["serving_job"] == r["meta"]["job_id"]
    assert all(result[k] for k in ("commitments_match", "records_match", "cpu_and_gpu_ledgers_match",
                                    "scheduler_labels_match", "occupancy_match"))
    assert result["steps"] == p["commitments"] == sum(result["modes"].values())
    assert result["modes"] == {("NONE" if r["unit"] == "prefill" else "FULL"): result["steps"]}
    assert result["account"]["ok"] and result["account"]["challenged"] == p["setup_memory"]["challenged"]
    assert result["counts"] == dict(requests=w["requests"], generated=w["generated_tokens"],
                                    forward=w["forward_tokens"], imported=w["injected_tokens"],
                                    feedback=w["generated_tokens"]-w["requests"], outputs_digest=w["outputs_digest"])
    assert len(result["verified"]) == p["challenges"]
    incoming = dict(zip(d["ingress"]["t"], d["ingress"]["rows"], strict=True))
    for j, v in enumerate(result["verified"]):
        t, g = v["T"], v["gate"]
        assert v["response_match"] and v["cid"] == j and t == a["t"][j]
        assert a["gate"][j] == (-2 if g is None else g)
        expected = (None, None, None)
        if g is not None:
            prefix = combined.before_layer(g, d["resets"]["slots"][t], incoming.get(t+1, 0), combined.PULL_ROWS)
            expected = (*prefix, combined.layers_written(g))
        assert (v["resets_done"], v["incoming_done"], v["layers_written"]) == expected
    return result


def percentiles(ns, scale=1e3, places=1):
    return "/".join(f"{z:.{places}f}" for z in np.percentile(np.asarray(ns)/scale, [50, 95, 99, 100]))


def spread(xs, places=2):
    return f"{np.median(xs):.{places}f} [{min(xs):.{places}f}, {max(xs):.{places}f}]"


def memory(r):
    s = r["protocol"]
    m = s["setup_memory"]
    sm = s["serving_memory"]
    used = remainder.measured(r)
    assert sum(used["parts"].values()) + sm["min_free"] == m["remainder"]
    return dict(total=m["total"]/MIB, challenged=m["challenged"]/MIB,
                percent=100*m["challenged"]/m["total"], remainder=m["remainder"]/MIB,
                limit=m["limit"]/MIB, slack=m["slack"]/MIB, free=sm["min_free"]/MIB,
                pad=m["pad"]/MIB, protocol=used["parts"]["protocol_buffers"]/MIB)


def show(name, r, a, rep):
    w, m = r["work"], r["meta"]
    print(name, m["job_id"], r["unit"], r["mode"], w["steps"], f'{w["seconds"]:.3f}',
          f'{w["tokens_per_second"]:.2f}', m["gpu"], m["power_cap_w"], m["board"])
    print("  engine", r["profile"]["model"], r["profile"]["revision"], m["vllm"], m["torch"],
          m["driver"], m["cuda_runtime"], "step", r["profile"]["max_num_batched_tokens"],
          "warmup", r["warmup_requests"], "memory after bank MiB", round(r["bank_stages"][-1]["cuda_used"]/MIB, 2))
    if a is None:
        return
    p, stats = r["protocol"], r["protocol"]["responder"]
    plan = r["decode_attention_cut"]
    print("  settings", {k: plan[k] for k in ("version", "size", "reset_chunk", "ingress_chunk",
                                            "split_cap", "record_chunk")}, "submission window", r["submission_window"])
    print("  commitments", p["commitments"], "rows", p["rows"], "reset slots", p["reset_slots"],
          "challenges", len(a["cid"]), "rate", p["rate_hz"], "max replies at one pending step",
          max(Counter(a["t"][a["gate"] != -2].tolist()).values(), default=0))
    print("  µs p50/95/99/max ready", percentiles(a["ready"]), "reply ms", percentiles(a["witness"], 1e6, 3))
    print("  checks", r["dispatch_check"]["observed"], "prefill", r["dispatch_check"]["prefill"],
          "vocabulary", r["dispatch_check"]["vocabulary"])
    print("  entry", stats.get("entry_steps"), stats.get("entry_replies"), "gc", stats["steps_with_gc_deferred"])
    print("  memory MiB", {k: round(v, 3) for k, v in memory(r).items()})
    print("  build", r["dispatch"]["prefill"]["build"]["source"],
          r["dispatch"]["prefill"]["build"]["cutlass"])
    if rep:
        cache = rep["meta"].get("prefill_cache")
        if cache:
            print("  prefill verifier", cache["entries"], "unused graph entries,", cache["eager_forwards"],
                  "eager forwards, before/after MiB", {k: [round(cache[p][k]/MIB, 2) for p in ("before", "after")]
                                                    for k in ("free", "allocated", "reserved")},
                  "free change MiB", (cache["after"]["free"]-cache["before"]["free"])/MIB)
        print("  verified", rep["meta"]["job_id"], rep["steps"], len(rep["verified"]),
              "setup/replay seconds", *(round(rep[k], 3) for k in ("setup_seconds", "replay_seconds")),
              rep["modes"], {k: v for k, v in rep["counts"].items() if k != "outputs_digest"})


def booked(name, *, require_replay=True):
    r = load(name)
    if r["mode"] == "bare":
        return r, None, None, None
    a, d = timing(name, r)
    step_clocks(r, d)
    rep = replay(name, r, a, d) if require_replay or (ROOT/"replay"/(name+".json")).is_file() else None
    return r, a, d, rep


def step_clocks(r, d):
    """The synchronization in Online.finish includes the native commitment kernels."""
    p = r["protocol"]
    steps, transfer, reset = d["steps"], d["ingress"], d["resets"]
    dt = np.asarray(steps["interval_ns"])
    to_sync = np.asarray(steps["to_synced_ns"])
    rest = np.asarray(steps["to_commit_ns"])
    assert dt.shape == to_sync.shape == rest.shape == (p["commitments"],)
    before = dt-to_sync-rest
    assert min(dt) > 0 and min(before) >= 0 and min(rest) >= 0 and min(to_sync) > 0
    assert np.isclose(p["max_step_ms"], max(dt)/1e6)
    assert p["ingress"]["steps"] == len(transfer["t"]) == len(set(transfer["t"]))
    assert all(1 <= i <= len(dt) for i in transfer["t"])
    reset_mask = np.asarray(reset["slots"]) > 0
    assert reset_mask.sum() == p["resets"]["steps"] and sum(reset["runs"]) == p["resets"]["runs"]
    partial = dict(interval=dt, before_begin=before, through_sync=to_sync, after_sync=rest,
                   pull=np.asarray(transfer["gpu_ns"]), reset=np.asarray(reset["kv_gpu_ns"])[reset_mask],
                   reset_meta=np.asarray(reset["meta_gpu_ns"])[reset_mask])
    for key, summary in (("interval", p["step_ms"]), ("pull", p["ingress"]["gpu_ms"]),
                         ("reset", p["resets"]["kv_gpu_ms"]), ("reset_meta", p["resets"]["meta_gpu_ms"])):
        assert np.allclose(np.percentile(partial[key], [50, 95, 99])/1e6,
                           [summary[k] for k in ("p50", "p95", "p99")])
    assert np.isclose(sum(partial["reset"])/1e9, p["resets"]["kv_gpu_total_s"])
    assert np.isclose(sum(partial["reset_meta"])/1e9, p["resets"]["meta_gpu_total_s"])
    return partial


def telemetry(unit, live, stock, data):
    clocks = [step_clocks(data[k][0], data[k][2]) for k in live]
    for k in clocks[0]:
        ns = np.concatenate([s[k] for s in clocks])
        print(unit, k, len(ns), "pooled p50/95/99/max ms", percentiles(ns, 1e6, 3),
              "per-run total s", spread([s[k].sum()/1e9 for s in clocks], 3))
    rows = [data[k][0] for k in live]
    print(unit, "timed totals",
          {k: sum(r["protocol"][k] for r in rows) for k in ("commitments", "challenges", "reset_slots", "rows")},
          "generated", sum(r["work"]["generated_tokens"] for r in rows),
          "entry replies", sum(r["protocol"]["responder"].get("entry_replies", 0) for r in rows),
          "commit waits", sum(r["protocol"]["responder"]["replies_after_commit"] for r in rows))
    for k in ("queries", "layer_calls", "repeated_chunks", "additional_passes"):
        print(unit, "FA3", k, sum(r["dispatch_check"]["prefill"].get(k, 0) for r in rows))
    print(unit, "vocabulary retries", sum(r["dispatch_check"]["vocabulary"].get("additional_passes", 0)
                                          for r in rows))
    def pinned(r):
        stage = r["bank_stages"][-1]
        assert stage["tag"] == "bank pinned"
        return stage["cuda_used"]/MIB
    print(unit, "extra CUDA MiB after pin", spread([pinned(r)-pinned(ref)
                                                   for r, ref in zip(rows, stock, strict=True)]))
    for k in ("record_bytes", "private_bytes", "witness_bytes", "average_active_bytes", "average_inactive_bytes",
              "average_declared_bytes"):
        print(unit, k, "MiB", spread([r["protocol"][k]/MIB for r in rows], 3))
    for k in ("ready", "witness"):
        print(unit, k, "p99 range µs", spread([np.percentile(data[n][1][k], 99)/1e3 for n in live], 2))
    for k in ("gpu", "witness"):
        seconds = [data[n][1][k].sum()/1e9 for n in live]
        print(unit, k, "summed s", spread(seconds, 3), "summed durations / elapsed %",
              spread([100*s/r["work"]["seconds"] for s, r in zip(seconds, rows, strict=True)], 3))
    for k in ("total_before_ms", "total_after_ms"):
        print(unit, k, "observer seconds", spread([row["protocol"][k]/1000 for row in rows], 3))
    for name in live:
        r, a, d, rep = data[name]
        stats = r["protocol"]["responder"]
        assert sum(d["steps"]["to_commit_ns"]) <= 1e6*r["protocol"]["total_after_ms"]
        print(name, "retries", stats["retries"], "after commit", stats["replies_after_commit"],
              "announcements waited", stats["announce_waits"], "max ms", round(stats["announce_wait_max_ms"], 3),
              "reset GiB", round(r["protocol"]["reset_slots"]*engine.LAYERS*engine.SLOT/2**30, 3),
              "released before starting", stats["released_before_start"])
        incoming = dict(zip(d["ingress"]["t"], d["ingress"]["rows"], strict=True))
        for i in np.flatnonzero(np.isin(a["label"], ["reset", "incoming KV"])):
            t, v = int(a["t"][i]), rep["verified"][i]
            print(name, i, a["label"][i], "reset", v["resets_done"], "/", d["resets"]["slots"][t],
                  "incoming", v["incoming_done"], "/", incoming.get(t+1, 0), "reply ms", round(a["witness"][i]/1e6, 3))
        for i in np.flatnonzero((a["ready"] >= 1e6) | (a["witness"] >= 4e6)):
            print(name, "tail", i, a["label"][i], "gate", a["gate"][i], "µs",
                  {k: round(float(a[k][i])/1e3, 1) for k in ("pickup", "lock", "enqueued", "gate_wait", "ready",
                      "answer", "gpu", "return", "uncertainty", "witness")})


def history(role, data):
    """Historical context only. The older schedules were not interleaved with these runs."""
    compare_to = data[REF[role]][0]
    for folder, suffixes in (("combined/rounds", ("l1", "l2")), ("tails/confirm", ("f1",))):
        rows, runs = [], []
        for suffix in suffixes:
            path = BASE/"results"/folder/(role+suffix+".json")
            r, d = read(path), read(path.with_suffix(".detail.json"))
            rows.append(r)
            m = r["meta"]
            assert r["mode"] == "live" and not r["check"] and not r["quick"] and not m["files_changed_during_run"]
            assert r["decode_attention_cut"] == combined.PLAN and r["profile"] == compare_to["profile"]
            assert r["bank"] == compare_to["bank"] and r["submission_window"] == compare_to["submission_window"]
            assert all(compare_to["work"][k] == r["work"][k] for k in ("requests", "steps", "forward_tokens",
                       "generated_tokens", "injected_tokens", "inputs_digest", "outputs_digest"))
            assert all(compare_to["meta"][k] == m[k] for k in ("board", "power_cap_w", "gpu", "torch", "vllm"))
            assert m["job_id"] == d["job_id"] and r["protocol"]["receipt"] == d["receipt"]
            assert r["protocol"]["rate_hz"] == 4 and len(d["replies"]["witness"]) == r["protocol"]["challenges"]
            assert np.isclose(max(d["replies"]["witness"]), r["protocol"]["max_reply_ms"]*1e6)
            if folder == "tails/confirm":
                assert m["prime"] == "both" and m["memory_policy"] == "bound"
                assert r["warmup_requests"] == compare_to["warmup_requests"]
            runs.append({k: np.asarray(v) for k, v in d["replies"].items()})
        ready = np.concatenate([a["lock"]+a["enqueued"]+a["gate_wait"] for a in runs])
        wt = np.concatenate([a["witness"] for a in runs])
        print(ROLES[role], "historical", folder, [r["meta"]["job_id"] for r in rows],
              len(rows), "runs", len(wt), "replies", "tokens/s", spread([r["work"]["tokens_per_second"] for r in rows]),
              "ready µs", percentiles(ready), "reply ms", percentiles(wt, 1e6, 3),
              "ready >=1 ms", sum(ready >= 1e6), "reply >=4/5/10 ms", *(sum(wt >= x*1e6) for x in (4, 5, 10)))
        if folder == "tails/confirm":
            prior = rows[0]
            live = [data[k][0] for k in ORDER[role].split() if k[1] == "l"]
            values = [remainder.measured(r)["parts"] for r in (prior, *live)]
            for k, old in values[0].items():
                print("  MiB", k, round(old/MIB, 2), "to", spread([v[k]/MIB for v in values[1:]]),
                      "change", spread([(v[k]-old)/MIB for v in values[1:]]))
            old = memory(prior)["challenged"]
            print("  challenged MiB", old, "change", spread([memory(r)["challenged"]-old for r in live]))


def compare(role, data):
    names = ORDER[role].split()
    runs = [data[k][0] for k in names]
    ref = data[REF[role]][0]
    assert all(x["end_utc_ns"] < y["start_utc_ns"] for x, y in zip([ref, *runs], runs))
    unit = ROLES[role]
    a = [r for r in runs if r["mode"] == "bare"]
    b = [r for r in runs if r["mode"] == "live"]
    w = ref["work"]
    assert all(r["bank"] == ref["bank"] and all(r["work"][field] == w[field] for field in
               ("requests", "forward_tokens", "input_tokens", "generated_tokens", "injected_tokens",
                "max_context", "pcie_bytes", "inputs_digest")) for r in runs)
    assert all(r["work"]["outputs_digest"] == w["outputs_digest"] for r in b)
    assert all(r["work"]["outputs_digest"] == a[0]["work"]["outputs_digest"] for r in a)
    assert len({tuple(r["meta"][k] for k in ("gpu", "power_cap_w", "torch", "driver", "board", "vllm"))
                for r in [ref, *runs]}) == 1
    print(unit, "order", names, "work", {k: w[k] for k in ("requests", "steps", "max_context", "max_concurrent",
          "forward_tokens", "generated_tokens", "injected_tokens", "input_tokens", "pcie_bytes")})
    rate = {}
    for mode, rows in (("bare", a), ("live", b)):
        rate[mode] = np.array([r["work"]["tokens_per_second"] for r in rows])
        print(unit, mode, "tokens/s", spread(rate[mode]), "time s", spread([r["work"]["seconds"] for r in rows], 3))
        for k in ("first_token_ms", "token_gap_ms", "request_latency_ms"):
            if not rows[0]["work"][k]:
                continue
            print(unit, mode, k, *(spread([r["work"][k][pct] for r in rows], 3) for pct in ("p50", "p99")))
    diff = sum(x != y for x, y in zip(a[0]["work"]["output_hashes"], w["output_hashes"], strict=True))
    print(unit, "paired throughput change %", spread(100*(rate["live"]/rate["bare"]-1)),
          "elapsed change %", spread(100*(rate["bare"]/rate["live"]-1)), "stock mismatches", diff,
          "of", w["requests"])
    print(unit, "paired changes %", [round(float(v), 2) for v in 100*(rate["live"]/rate["bare"]-1)],
          "matching stock", w["requests"]-diff)
    live = [k for k in names if k[1] == "l"]
    both = {key: np.concatenate([data[n][1][key] for n in live]) for key in data[live[0]][1]}
    ready, wt = both["ready"], both["witness"]
    print(unit, "pooled replies", len(wt), "p50/p95/p99/max µs")
    for k in ("pickup", "lock", "enqueued", "gate_wait", "ready", "gpu", "answer", "send", "return",
              "uncertainty", "witness"):
        print(k, percentiles(both[k]))
    print("GPU answer ms", percentiles(both["gpu"], 1e6, 3))
    print("reply ms", percentiles(wt, 1e6, 3), "ready >=1 ms", sum(ready >= 1e6),
          "reply >=3/4/5/10 ms", *(sum(wt >= x*1e6) for x in (3, 4, 5, 10)))
    for metric, threshold in (("ready", 250_000), ("witness", 3_000_000)):
        mask = both[metric] >= threshold
        if mask.any():
            print(unit, metric, ">=", int(threshold/1000), "µs", Counter(both["label"][mask].tolist()),
                  "p50/95/99/max µs", {k: percentiles(both[k][mask]) for k in ("ready", "gpu", "enqueued", "witness")})
    for k, n in Counter(both["label"].tolist()).most_common():
        sel = both["label"] == k
        print(unit, k, n, percentiles(ready[sel]), percentiles(wt[sel], 1e6, 3))
    for metric in ("ready", "witness"):
        n = max(live, key=lambda x: data[x][1][metric].max())
        v = data[n][1]
        j = int(v[metric].argmax())
        print(unit, "worst", metric, n, j, "T", v["t"][j], v["label"][j], "gate", v["gate"][j],
              {k: round(float(v[k][j])/1e3, 1) for k in ("pickup", "lock", "enqueued", "gate_wait", "ready",
                                                    "answer", "gpu", "return", "uncertainty", "witness")})
    for k in memory(b[0]):
        print(unit, k, spread([memory(r)[k] for r in b], 3))
    telemetry(unit, live, a, data)
    return both


def audit_targets(name):
    """Choose one eligible run for each boundary and check both slowest replies."""
    first, second = [n for n in ORDER[name[0]].split() if n[1] == "l"]
    assert name in (first, second)
    gates = {n: {combined.label(v["gate"]) for v in read(ROOT/"replay"/(n+".json"))["verified"]}
             for n in (first, second)}
    result = ["slowest"]
    for i, label in enumerate(("reset", "incoming KV", "commit", "inside attention", "vocabulary", "between steps")):
        preferred, other = (second, first) if i % 2 else (first, second)
        chosen = preferred if label in gates[preferred] else other
        if name == chosen and label in gates[name]:
            result.append(label)
    return result


def audit_row(name, data):
    r, a, d, rep = data[name]
    au = read(ROOT/"audits"/(name+".json"))
    job = source(au)
    check_dispatch(r, au)
    p = r["protocol"]
    assert au["receipt"] == p["receipt"] and au["unit"] == r["unit"] and au["input_source"] == "bank"
    assert au["meta"]["calibration_sha256"] == r["meta"]["calibration_sha256"]
    assert au["account"]["ok"] and au["account"]["challenged"] == p["setup_memory"]["challenged"]
    assert au["decode_attention_cut"] == r["decode_attention_cut"] and au["filler"] == "bf512"
    assert au["commitments"] == p["commitments"] and au["challenges"] == p["challenges"]
    assert au["selection"] == "random plus coverage" and len(au["random_ids"]) == 1
    assert au["cover"] == audit_targets(name)
    ids = list(au["random_ids"])
    labels = [combined.label(v["gate"]) for v in rep["verified"]]
    for label in au["cover"]:
        if label == "slowest":
            j = int(a["witness"].argmax())
            if j not in ids:
                ids.append(j)
        elif all(labels[j] != label for j in ids):
            ids.append(labels.index(label))
    assert ids == [v["cid"] for v in au["verified"]]
    incoming = dict(zip(d["ingress"]["t"], d["ingress"]["rows"], strict=True))
    for v in au["verified"]:
        c = v["cid"]
        match = rep["verified"][c]
        assert v["response_match"] and v["T"] == match["T"] and v["gate"] == match["gate"]
        assert np.isclose(v["reply_ms"]*1e6, a["witness"][c])
        assert v["records"] == v["forward_rows"]+v["injected"]
        assert v["active"]+v["inactive"]+v["headroom"] == engine.BS*engine.BLOCKS
        if v["last_replayed"]:
            assert v["scheduler_labels_match"]
        if match["gate"] is not None:
            t = match["T"]
            assert v["pending_step"] == dict(resets=d["resets"]["slots"][t], incoming=incoming.get(t+1, 0),
                **{k: match[k] for k in ("resets_done", "incoming_done", "layers_written")})
        else:
            assert "pending_step" not in v
    print(name, "window audit", job, "random", au["random_ids"], "all", ids,
          "labels", [a["label"][i].item() for i in ids], "records", sum(v["records"] for v in au["verified"]),
          "rebuild s", round(sum(v["rebuild_seconds"] for v in au["verified"]), 3))
    return au


def control_row(name, data):
    live = data["dl2"][0]
    stock = data["db2"][0]
    row = read(ROOT/"controls"/(name+".json"))
    job = source(row)
    assert row["mode"] == "control" and row["unit"] == "decode" and not row["async_scheduling"]
    assert row["profile"] == live["profile"] and row["bank"] == live["bank"]
    assert row["live_receipt"] == live["protocol"]["receipt"]
    assert row["runner"] == live["runner"]
    assert all(row["meta"][k] == live["meta"][k] for k in ("torch", "driver", "board", "vllm"))
    plan = row["decode_attention_cut"]
    kind = name.removesuffix("2")
    if kind == "default":
        assert plan is None
    else:
        assert plan["size"] == 4 and plan["split_cap"] == "one wave"
        assert plan.items() <= live["decode_attention_cut"].items()
    w = row["work"]
    assert all(w[k] == live["work"][k] for k in ("inputs_digest", "steps", "forward_tokens", "generated_tokens",
                                                "injected_tokens", "requests", "active_clients", "pcie_bytes"))
    assert w["seconds"] > 0 and np.isclose(w["seconds"]*w["tokens_per_second"], w["forward_tokens"])
    if kind in ("clear", "gates"):
        assert plan == live["decode_attention_cut"] and row["separate_gates"] is (kind == "gates")
        assert row["warmup_requests"] == live["warmup_requests"]
        assert row["host_calls_through_warmup"]["attention"] > 0 and row["host_calls_through_warmup"]["projection"] > 0
        assert row["host_calls_serving"] == {"vocabulary": w["steps"]}
        for field in ("warm_dispatch", "dispatch"):
            for key, subkey in (("fused", "cubins"), ("projections", "generated_sha256"), ("prefill", "build")):
                assert row[field][key][subkey] == live[field][key][subkey]
        a = row["warm_dispatch"]["vocabulary"]["calls"]
        b = row["dispatch"]["vocabulary"]["calls"]
        assert b["tma"]-a.get("tma", 0) == w["steps"]
        assert b.get("additional_passes", 0) == a.get("additional_passes", 0)
    else:
        assert kind in ("default", "grouped") and "separate_gates" not in row
    def matching(other):
        return sum(x == y for x, y in zip(other["work"]["output_hashes"], w["output_hashes"], strict=True))
    a = row["agreement"]
    prefix = a["shared_prefix_tokens"]
    assert len(prefix) == w["requests"] and a["matched"] == matching(live)
    assert min(prefix) >= 0 and sum(prefix) == a["tokens_before_first_difference"] <= w["generated_tokens"]
    assert sum(x > 0 for x in prefix) == a["first_token_matches"]
    if a["matched"] == w["requests"]:
        assert sum(prefix) == w["generated_tokens"] and w["outputs_digest"] == live["work"]["outputs_digest"]
    print("control", name, job, row["runner"], "matches stock/live", matching(stock), a["matched"],
          "first-token matches live", a["first_token_matches"], "shared prefix", spread(prefix, 1),
          "tokens before first difference", sum(prefix), "seconds", round(w["seconds"], 3))
    return row


def model_gates(data):
    """Estimate separate launches from the schedule. Graph replay skips Python counters."""
    from cut import bounds
    from reply_stages import SIZES
    live, _, detail, _ = data["dl2"]
    plan = live["decode_attention_cut"]
    assert plan["grouping"] == "requests" and plan["gemm_gates"]
    tokens = detail["steps"]["tokens"]
    assert tokens == data["dl3"][2]["steps"]["tokens"]
    assert Counter(map(str, tokens)) == live["work"]["active_clients"]
    attention = []
    for n in tokens:
        padded = next(x for x in SIZES if x >= n)
        groups = bounds(plan, [1]*n + [0]*(padded-n))
        # One gate per boundary between groups and one after the attention op.
        attention.append(engine.LAYERS*(len(groups)-1))
    if ROOT.resolve() == BUNDLED:
        trace = read(BASE/"results/commit_time/dq2.json")
        assert trace["steps"]["forward"] == tokens and trace["activity"]["attention_calls"] == attention
    return dict(attention=sum(attention), projection=4*engine.LAYERS*len(tokens), vocabulary=len(tokens))


def control_times(controls, data):
    """Interleave diagnostic controls, keeping the timed endpoints in their original comparison."""
    meta = [r["meta"] for r in controls.values()]
    assert tuple(controls) == CONTROLS
    assert all(x["date_end_utc"] <= y["date_utc"] for x, y in zip(meta, meta[1:]))
    for field in ("host_calls_through_warmup", "host_calls_serving"):
        assert all(controls[name][field] == controls["gates"][field] for name in ("clear", "clear2", "gates2"))
    times = {"stock": np.array([data[n][0]["work"]["seconds"] for n in ("db2", "db3")])}
    for kind in CONTROLS[:4]:
        r, s = controls[kind], controls[kind+"2"]
        assert r["agreement"] == s["agreement"] and r["work"]["output_hashes"] == s["work"]["output_hashes"]
        times[kind] = np.array([row["work"]["seconds"] for row in (r, s)])
    times["live"] = np.array([data[n][0]["work"]["seconds"] for n in ("dl2", "dl3")])
    gap = np.median(times["live"]-times["stock"])
    prev = None
    for name, seconds in times.items():
        print("decode", name, "seconds", spread(seconds, 3), "tokens/s",
              spread(data["dl2"][0]["work"]["forward_tokens"]/seconds, 2))
        if prev is not None:
            dt = seconds-times[prev]
            print("  from", prev, "delta s", spread(dt, 3), "share of time gap %",
                  round(100*np.median(dt)/gap, 2) if gap else "undefined")
        prev = name
    gates = model_gates(data)
    count = sum(gates.values())
    print("estimated model gates", gates, "total", count, "wall delta per planned gate us",
          spread((times["gates"]-times["clear"])*1e6/count, 3))
    return times


def cross(data):
    audits = {k: audit_row(k, data) for k in data if k[1] == "l"}
    controls = {k: control_row(k, data) for k in CONTROLS}
    control_times(controls, data)
    for role, name in ROLES.items():
        rows = [v for k, r in audits.items() if k.startswith(role) for v in r["verified"]]
        print(name, "window checks", len(rows), "records", sum(v["records"] for v in rows),
              "forwards", sum(v["forwards"] for v in rows))
    print("window checks", sum(len(r["verified"]) for r in audits.values()),
          "random", sum(len(r["random_ids"]) for r in audits.values()),
          "records", sum(v["records"] for r in audits.values() for v in r["verified"]))
    return audits, controls


def profile_prediction(reference, worker):
    """Apply the unchanged sizing rule to a measured setup snapshot, before the pad."""
    row = load(reference)
    plan = row["decode_attention_cut"]
    profile = combined.calibration(row["unit"], location(reference), plan)
    pr = remainder.PROFILES[profile]
    buffers = next(z for z in worker["setup_stages"] if z["tag"] == "protocol buffers")
    mem = worker["protocol"]["setup_memory"]
    group = 16  # live/image.py G, in 2 MiB pages
    rounded = group*remainder.PAGE
    extra = buffers["cuda_free"]-pr["growth"]-pr["margin"]
    target = (mem["challenged"]-mem["pad"]+extra)//rounded*rounded
    expected = remainder.expected(pr, group)["total"]+pr["tolerance"]
    return dict(free=buffers["cuda_free"]/MIB, reserved=buffers["torch_reserved"]/MIB,
                outside=buffers["nontorch"]/MIB, target=target/MIB, growth=pr["growth"]/MIB,
                remainder=(mem["total"]-target)/MIB, limit=expected/MIB, margin=pr["margin"]/MIB)


def profiles(data):
    for role in ROLES:
        fixed = REF[role]
        for name in [fixed, *[n for n in ORDER[role].split() if n[1] == "l"]]:
            r = data[name][0]
            mem = r["protocol"]["setup_memory"]
            q = profile_prediction(fixed, r)
            if name[1] == "l":
                assert q["target"]*MIB == mem["challenged"]
                assert q["limit"]*MIB == mem["limit"] and q["remainder"] <= q["limit"]
            print(name, "reference", fixed, "modeled MiB", {k: round(v, 2) for k, v in q.items()})
        if ROOT.resolve() == BUNDLED:
            old = role+"c01"
            first, second = load(old), data[fixed][0]
            assert first["profile"] == second["profile"] and first["bank"] == second["bank"]
            assert first["work"]["inputs_digest"] == second["work"]["inputs_digest"]
            assert first["work"]["outputs_digest"] == second["work"]["outputs_digest"]
            original = profile_prediction(old, first)
            for name, run in ((old, first), (fixed, second)):
                q = profile_prediction(old, run)
                print(name, "with first reference", old, "modeled MiB", {k: round(v, 2) for k, v in q.items()},
                      "would pass", q["remainder"] <= q["limit"])
                print("  setup free change", round(q["free"]-original["free"], 2), "MiB, target change",
                       q["target"]-original["target"], "MiB, excess", round(q["remainder"]-q["limit"], 2), "MiB")


def worker_logs(jobs):
    m = read(ROOT/"validation/workers.json")
    source(m, False)
    assert len(m["workers"]) == len(jobs)
    found = set()
    for name, entry in m["workers"].items():
        assert name.split("/")[0] in ("reference", "rounds", "replay", "audits", "controls")
        assert re.fullmatch(r"[a-z]+/[a-z]+\d*", name) and entry["completed"] and HEX.fullmatch(entry["log_sha256"])
        path = ROOT/(name+".json")
        assert entry["row_sha256"] == sha(path) and entry["job_id"] == read(path)["meta"]["job_id"]
        found.add(entry["job_id"])
        for event in entry["allocation_warnings"]:
            assert 0 <= event["free"] < event["total"] and event["requested"] > 0
            print(name, "allocator warning MiB",
                  {k: round(event[k]/MIB, 2) for k in ("requested", "free", "total")})
    assert found == jobs
    expected = {p.relative_to(ROOT).as_posix() for group in ("rounds", "reference", "endpoints")
                for p in (ROOT/group).glob("*.json")}
    assert set(m["exports"]) == expected
    assert all(sha(ROOT/k) == v for k, v in m["exports"].items())
    print(len(expected), "serving exports reproduced and matched")
    keys = {Path(p).stem for p in expected if p.startswith("endpoints/")}
    assert set(m["workspace"]) == keys
    for name, result in m["workspace"].items():
        r = read(location(name))
        p = r["protocol"]
        details = read(location(name).with_suffix(".detail.json"))["steps"]
        assert result["steps"] == p["commitments"] and result["job_id"] == r["meta"]["job_id"]
        assert result["receipt"] == p["receipt"] and result["declared_match"]
        n = np.asarray(details["tokens"])
        if r["unit"] == "prefill":
            # Even the maximum supported batch of logits is smaller here.
            credit = n*(engine.HIDDEN+2*25600)*2
            assert min(credit) >= engine.BATCH*(engine.HIDDEN+151936)*2
            assert result["sampled_rows"] == r["dispatch_check"]["prefill"]["requests"]
        else:
            assert Counter(n.tolist()) == {int(k): v for k, v in r["work"]["active_clients"].items()}
            assert result["sampled_rows"] == sum(n) == r["work"]["generated_tokens"]
            credit = n*(engine.HIDDEN+151936)*2
        assert result["min_bytes"] == min(credit) and result["max_bytes"] == max(credit)
        assert np.isclose(np.average(credit, weights=details["interval_ns"]), p["average_declared_bytes"],
                          rtol=1e-12)
        print(name, "workspace credit MiB min/max", min(credit)/MIB, max(credit)/MIB,
              "from", result["sampled_rows"], "sampled rows")
    if ROOT.resolve() == BUNDLED:
        rejected, = m["rejected"]
        assert rejected["reason"] == "out-of-profile uncovered memory" and rejected["step"] == "setup"
        assert rejected["job_id"] not in jobs and HEX.fullmatch(rejected["log_sha256"])
        assert rejected["startup"] == "loaded" and rejected["calibration_sha256"] == sha(location("pc01"))
        print("rejected", rejected["name"], rejected["job_id"], rejected["reason"], rejected["startup"],
              "engine open seconds", rejected["engine_open_seconds"])
        failure, = m["capacity"]
        assert failure["name"] == "pl2" and failure["step"] == "verifier forward"
        assert failure["job_id"] not in jobs and HEX.fullmatch(failure["log_sha256"])
        assert failure["reason"] == "torch.OutOfMemoryError" and failure["startup"] == "loaded"
        last = failure["allocation_warnings"][-1]
        assert last["free"] < last["requested"] == engine.STEP*51200*2
        print("capacity", failure["job_id"], failure["name"], failure["reason"], "requested and free MiB",
              *(round(last[k]/MIB, 2) for k in ("requested", "free")))
        invalid, = m["invalid_argument"]
        assert invalid["name"] == "pl2" and invalid["step"] == "window audit arguments"
        assert invalid["job_id"] not in jobs and HEX.fullmatch(invalid["log_sha256"])
        assert invalid["reason"] == "missing witness receipt" and invalid["opened_engine"] is False
        print("launcher", invalid["job_id"], invalid["step"], invalid["reason"])
        for role in ROLES:
            assert m["workers"]["reference/"+role+"c01"]["startup"] == "compiled"
            assert m["workers"]["reference/"+REF[role]]["startup"] == "loaded"
            assert all(m["workers"]["rounds/"+n]["startup"] == "loaded" for n in ORDER[role].split() if n[1] == "l")
    print(len(jobs), "completed worker logs", sum(bool(z["allocation_warnings"]) for z in m["workers"].values()),
          "jobs with allocator warnings")


def read_all():
    if ROOT.resolve() == BUNDLED:
        checks()
    data = {}
    jobs = set()
    if ROOT.resolve() == BUNDLED:
        print("Preliminary workers outside the timed pairs")
        for n in PRELIMINARY:
            row, a, _, rep = booked(n)
            show(n, row, a, rep)
            for record in (row, rep):
                if record:
                    job = record["meta"]["job_id"]
                    assert job not in jobs
                    jobs.add(job)
    for role in ROLES:
        for name in [REF[role], *ORDER[role].split()]:
            row, a, d, rep = data[name] = booked(name)
            for record in (row, rep):
                if record:
                    job = record["meta"]["job_id"]
                    assert job not in jobs
                    jobs.add(job)
            show(name, row, a, rep)
        compare(role, data)
        if ROOT.resolve() == BUNDLED:
            import demo_cost
            history(role, data)
            demo_cost.historical(role, data, read, spread)
    for title, group in (("timed", "l"), ("including matched calibration", "lc")):
        live = [r for k, (r, _, _, _) in data.items() if k[1] in group]
        print("total", title, len(live), {k: sum(r["protocol"][k] for r in live) for k in
                                         ("challenges", "commitments", "rows", "reset_slots", "injected")},
              {k: sum(r["work"][k] for r in live) for k in ("forward_tokens", "generated_tokens", "requests")})
    if ROOT.resolve() == BUNDLED:
        every = [*live, *[load(n) for n in PRELIMINARY if n[1] == "c"]]
        print("all verified live runs", len(every), {k: sum(r["protocol"][k] for r in every) for k in
              ("commitments", "challenges", "rows")}, "generated", sum(r["work"]["generated_tokens"] for r in every))
    profiles(data)
    audits, controls = cross(data)
    for row in [*audits.values(), *controls.values()]:
        job = row["meta"]["job_id"]
        assert job not in jobs
        jobs.add(job)
    worker_logs(jobs)
    return data


if __name__ == "__main__":
    read_all()
