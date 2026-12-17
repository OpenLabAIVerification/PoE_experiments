"""Check the new measurements offline, without importing torch or vLLM."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROWS = ROOT / "results" / HERE.name
sys.path.insert(1, str(ROOT))
from fast_start.tile_tables import counts

FULL = [[n, m, x, k] for m in (8192, 8184) for n, x, k in
        (("qkv", 10240, 5120), ("o", 5120, 8192), ("gu", 51200, 5120), ("down", 5120, 25600))]
SMALL = [["check", m, 5120, 1024] for m in (2048, 2040)]
HOOKS = ["pp_tile", "pp_step", "co_tile", "co_step"]
PAIRS = [("vllm", v) for v in ("gate", "pp_plain", "co_plain", *HOOKS)] + [
    ("pp_plain", "pp_step"), ("co_plain", "co_step"), ("pp_step", "co_step")]
ATTN = ["uncut", "stock_chunks", "stop", "reuse"]
ISO = [*ATTN, "stock4", "co4"]
CHECKS = ["check%02d" % i for i in range(1, 6)]
RUNS = [*CHECKS, "timing01", "memory01", *[n+"01" for n in ISO], *[n+"02" for n in ISO]]
FIRST_CHECKER = "eef368f30b794bd2666a8fdc7c8516a61bd9eb416e546ec050ffa6b4c137cbd5"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_counts(c, variant, record):
    steps = c["k"]//128
    tile = 128 if variant.startswith("pp") else 256
    tiles = ((c["m"] + tile - 1) // tile) * (c["n"]//128)
    encoded = record["cluster_counts"]
    require(len(encoded) == 66, "cluster count")
    for k, v in counts([e for e in encoded for _ in range(2)], steps, tiles).items():
        require(record[k] == v, k)
    if "cut" in record:
        require(record["partial_exact"] and encoded == [~record["cut"]] * 66, "forced stop")
    else:
        require(not record["stopped_ctas"] or record["gate_id"] == 7, "missing park")


def timing(row):
    p, cases = row["plan"], row["cases"]
    small = p["small"]
    require(p == dict(small=small, shapes=SMALL if small else FULL, seed=9276, gate_id=7, hold_us=2000,
                      warm_s=0 if small else 1, reps=1 if small else 2, rounds=1 if small else 31,
                      requests=1 if small else 128), "timing plan")
    require([[c[k] for k in ("name", "m", "n", "k")] for c in cases] == p["shapes"], "shape list")
    for i, c in enumerate(cases):
        require(c["inputs_exact"] and c["dry_exact"], "validation")
        rng = np.random.default_rng(p["seed"]+i)
        steps = c["k"]//128
        cuts = [0, 1, steps-1, steps, steps+1, 2*steps-1] if small else [steps+steps//2]
        require([(f["schedule"], f["cut"]) for f in c["forced"]] ==
                [(s, k) for s in ("pp", "co") for k in cuts], "forced list")
        for f in c["forced"]:
            require(f["exact"], "resume mismatch")
            verify_counts(c, f["schedule"], f)
        require(len(c["rounds"]) == p["rounds"], "round count")
        samples = {h: [] for h in HOOKS}
        for rs in c["rounds"]:
            require([(r["base"], r["test"]) for r in rs] ==
                    [PAIRS[j] for j in rng.permutation(len(PAIRS))], "randomized comparison order")
            for r in rs:
                a = np.array(r["ms"])
                require(a.shape == (4,) and np.all(np.isfinite(a)) and np.all(a > 0), "times")
                if r["base"] == "vllm" and r["test"] in HOOKS:
                    samples[r["test"]].extend(a[1:3])
        scale = {k: float(np.median(v))*1000 for k, v in samples.items()}
        fs = (rng.permutation(p["requests"])+.5)/p["requests"]
        expected = [(i, f, h) for i, f in enumerate(fs) for h in rng.permutation(HOOKS)]
        for t, (i, f, h) in zip(c["trials"], expected, strict=True):
            require(t["exact"] and (t["pair"], t["fraction"], t["variant"]) == (i, f, h), "request order")
            require(t["delay_us"] == f*scale[h], "request delay")
            require(t["gate_id"] in (-1, 7) and (t["gate_id"] == 7) == (t["pause_us"] is not None), "gate")
            if t["pause_us"] is not None:
                require(t["pause_us"] > 0 and t["trigger_us"] is not None and t["held_us"] >= p["hold_us"],
                        "native timing")
            if h.endswith("_step"):
                verify_counts(c, h, t)


def graph(r, chunks):
    name = r["name"]
    sizes = r["payload"]
    work = ({"stop": 524*chunks, "reuse": 524, "co4": 2048}.get(name, 0)
            or (2048 if name.endswith("_step") else 1024 if name.endswith("_tile") else 0))
    require(r["exact"] and sizes["progress"] == work, "progress size or correctness")
    if name in ATTN:
        require(sizes["lse"] == 64*(8192 if chunks == 32 else 760)*4, "LSE size")
        require(sizes["planner"] == 48*(1 if name == "uncut" else chunks), "metadata")
    else:
        require(sizes["lse"] == sizes["planner"] == 0, "unexpected extra state")
    for field in ("requested", "allocated"):
        require(r["resident"][field] == r["captured"][field] == r["replay"][field], field)
    require(r["replay"]["requested"] - r["base"]["requested"] == sum(sizes.values()) + 16,
            "graph plus payload bytes")
    require(r["replay"]["peak_allocated"] == r["resident"]["allocated"], "replay increased allocation")
    if "released" in r:
        require(r["released"]["allocated"] == r["base"]["allocated"], "leaked tensors")


def memory(row):
    p = row["plan"]
    small = p["small"]
    require(p["gemm"] == (SMALL[1:] if small else FULL[2:4]) and
            p["attention"] == ([2040, 760, 3] if small else [40960, 8192, 32]) and
            p["copies"] == ([1] if small else [1, 64]) and p["rounds"] == (1 if small else 2) and
            p["attention_words"] == 131 and p["host_control_bytes"] == 16, "memory plan")
    require(list(row["cases"]) == [g[0] for g in p["gemm"]] + ["attention"], "memory cases")
    for name, c in row["cases"].items():
        keys = ATTN if name == "attention" else ["vllm", "pp_tile", "co_tile", "pp_step", "co_step"]
        require(c["inputs_exact"] and c["forced_exact"] == (["stop", "reuse"] if name == "attention" else []),
                "memory checks")
        expected = [(n, copies) for copies in p["copies"] for j in range(p["rounds"])
                    for n in (keys if j == 0 else keys[::-1])]
        for (n, copies), r in zip(expected, c["records"], strict=True):
            require((r["name"], r["copies"]) == (n, copies), "graph order")
            graph(r, p["attention"][2])


def isolated(row):
    p, records = row["plan"], row["records"]
    small, name = p["small"], p["name"]
    shapes = ([[2040, 760, 3]] if small else [[40960, 8192, 32]]) if name in ATTN else (
        SMALL*2 if small else FULL[:4])
    require(p == dict(small=small, name=name, seed=9276, shapes=shapes, copies=2 if small else 64,
                      rounds=1 if small else 2) and len(records) == p["rounds"], "isolated plan")
    for r in records:
        require(r["name"] == name and r["copies"] == p["copies"], "isolated case")
        graph(r, 3 if small else 32)
    if small:
        return
    total, gates, sets = dict(uncut=(2, 0, 0), stock_chunks=(96, 32, 0), stop=(96, 32, 32),
                              reuse=(96, 32, 32), stock4=(4, 0, 0), co4=(12, 4, 0))[name]
    trace = row["profile"]
    kernels = trace["kernels"]
    require(len(kernels) == total+2 and trace["memsets"] == sets, "profiler coverage " + name)
    require(kernels[0] == kernels[-1] and kernels[0]["block"] == [32, 1, 1]
            and kernels.count(kernels[0]) == gates+2, "gate sentinels")
    require(all(t["regs"] > 0 and t["smem"] >= 0 for t in kernels), "launch attributes")


def audit():
    data = {n: read(ROWS / (n+".json")) for n in RUNS}
    require(len({row["meta"]["job_id"] for row in data.values()}) == len(data), "duplicate job")
    summary = read(ROWS / "memcheck01.json")
    require(summary["script_sha256"] == sha(ROOT / "fa3_stop/memcheck.py"), "sanitizer script")
    require(set(summary["runs"]) == {n+".json" for n in CHECKS}, "sanitizer list")
    prior = read(ROOT / "results/fa3_stop/q32d.json")["meta"]["schedules"]["combined"]
    gemm = data["timing01"]["meta"]["generated_sha256"]
    require(gemm["step"] == read(ROOT / "results/fast_start/tile.json")["meta"]["generated_sha256"],
            "GEMM code mismatch")
    for n, row in data.items():
        meta, small = row["meta"], n in CHECKS
        failed = n == "check02"
        require(bool(row["complete"]) != failed and row["plan"]["small"] == small, n+" status")
        require(not meta["files_changed_during_run"] and meta["generated_sha256"] == gemm and
                meta["modules"] == data["timing01"]["meta"]["modules"], n+" builds")
        for path, digest in meta["script_sha256"].items():
            expect = FIRST_CHECKER if failed and path == "gemm_schedules/memory.py" else sha(ROOT / path)
            require(digest == expect, n+" "+path)
        for k in ("gpu", "driver", "torch", "vllm", "power_cap_w", "board", "cuda_runtime"):
            require(meta[k] == data["timing01"]["meta"][k], n+" "+k)
        if small:
            require(summary["runs"][n+".json"] == dict(job_id=meta["job_id"], tool="memcheck", errors=0,
                                                       host_error=failed, strided_view=False, complete=not failed), n)
        script = ("bench" if n in ("check01", "timing01") else
                  "memory" if n in ("check02", "check03", "memory01") else "isolated")
        cmd = f"gemm_schedules/{script}.py results/gemm_schedules/{n}.json" + (" --small" if small else "")
        if script == "isolated":
            cmd += " --name " + row["plan"]["name"]
        require(meta["command"] == cmd and meta["date_utc"] <= meta["date_end_utc"], n+" command or time")
        if script != "bench":
            require(meta["attention"] == prior and meta["allocator"] == "native", n+" attention or allocator")
        if failed:
            require(row["exception_type"] == "RuntimeError" and list(row["cases"]) == ["check"], "failed check")
            continue
        if not small:
            pre = {"bench": "check01", "memory": "check03", "isolated": "check05"}[script]
            require(meta["date_utc"] >= data[pre]["meta"]["date_end_utc"] and
                    meta["script_sha256"] == data[pre]["meta"]["script_sha256"], n+" preflight")
        dict(bench=timing, memory=memory, isolated=isolated)[script](row)
    cases = data["timing01"]["cases"]
    for c in cases[2:4]:
        other = data["memory01"]["cases"][c["name"]]
        for k in ("ref_sha256", "input_sha256"):
            require(c[k] == other[k], "GEMM fingerprints")
    for name in ISO:
        a, b = [data[name+i] for i in ("01", "02")]
        refs = data["uncut01"]["ref_sha256"] if name in ATTN else [c["ref_sha256"] for c in cases[:4]]
        require(a["plan"]["name"] == b["plan"]["name"] == name and
                a["ref_sha256"] == b["ref_sha256"] == refs, name+" references")
        require(a["profile"] == b["profile"], name+" launch traces")
    resources = data["memory01"]["cases"]["gu"]["resources"]
    for schedule in ("pp", "co"):
        plain, tile, step = [resources[schedule+"_"+kind]["kernels"] for kind in ("plain", "tile", "step")]
        require([len(plain), len(tile), len(step)] == [1, 3, 3] and
                tile[0] == tile[2] == step[2] and tile[1] == step[1] and step[1]["smem"] == 0,
                schedule+" incomplete profile")
        require(all(k["smem"] > 0 and k["regs"] > 0 for k in (plain[0], tile[0], step[0])), "missing resources")
    require(data["memory01"]["cases"]["attention"]["ref_sha256"] == data["uncut01"]["ref_sha256"][0],
            "attention reference")
    return data


if __name__ == "__main__":
    print(f"Checked {len(audit())} jobs, including the recorded host check failure.")
