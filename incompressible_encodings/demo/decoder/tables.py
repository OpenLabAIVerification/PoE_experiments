"""Prints every table and figure of README.md from the rows in results/ and the build records in build/ (CPU only,
standard library).

  python incompressible_encodings/demo/decoder/tables.py          (from the repository root, or from any folder)
  python tables.py summary|construction|runs|tests|sass|stream|panel|encode   (one section)
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ADV = 3.9e12                       # advertised HBM bandwidth of the H100 NVL, B/s


def load(name):
    with open(os.path.join(HERE, "results", name)) as f:
        return json.load(f)


def sha(rel):
    p = os.path.join(HERE, rel)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def buildread(name):
    """A record of the measured build in build/ (git ignores build/ by default; these small files are committed)."""
    p = os.path.join(HERE, "build", name)
    if not os.path.exists(p):
        print(f"(build/{name} not found: the records of the measured build are missing)\n")
        return []
    with open(p) as fh:
        return [ln.rstrip("\n") for ln in fh]


def logread(name):
    with open(os.path.join(HERE, "logs", name)) as fh:
        return [ln.rstrip("\n") for ln in fh]


def f(x, nd=2):
    if x is None:
        return "–"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def rng(xs, nd=0):
    xs = [x for x in xs if x is not None]
    lo, hi = min(xs), max(xs)
    return f(lo, nd) if f(lo, nd) == f(hi, nd) else f"{f(lo, nd)}–{f(hi, nd)}"


def pct(x, ref):
    """x relative to ref, in whole percent with a sign (−0 printed as +0)."""
    return f"{round(100 * (x / ref - 1)):+d}"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def section(title):
    print(f"\n## {title}\n")


# ---------------------------------------------------------------- runs and sources
ROWS = ["test_gpu.json", "test_weights.json", "stream.json", "panel.json", "panel_whole.json"]


def runs():
    section("Runs (rows' meta)")
    rows = []
    for name in ROWS:
        m = load(name)["meta"]
        rows.append([f"`results/{name}`", m["date_cet"], f"`{m['command']}`", m["gpu"], m["pci_bus"], m["uuid"],
                     f"{m['power_cap_w']:.0f} W", m["sm_count"], f"{m['sm_clock_max_mhz']} / {m['mem_clock_max_mhz']}"])
    table(["Row", "Written", "Command", "GPU", "PCI bus", "Label", "Power cap", "SMs", "Max SM / mem MHz"], rows)
    m = load("stream.json")["meta"]
    print(f"Software (every row above): driver {m['driver']}, Python {m['python']}, torch {m['torch']} (CUDA runtime "
          f"{m['cuda_runtime']}), nvcc {m['nvcc']}.\n")
    s = load("sanitizers.json")
    t = [v["launch"].split(" CET")[0] for v in s["results"].values()]
    print(f"Sanitizer runs (`results/sanitizers.json`): {min(t)} to {max(t)} CET, GPU {s['gpu']}.\n")

    print("Run windows (logs/runs.log: the last run of each step; all CET):\n")
    runs_, n = {}, {}
    for ln in logread("runs.log"):
        m = re.match(r"(\S+ \S+) CET (launch|end) (\S+) pid (\d+)(?:.* rc=(\d+))?", ln)
        if m:
            when, what, name, pid, rc = m.groups()
            if what == "launch":
                n[name] = n.get(name, 0) + 1
                runs_[name] = dict(launch=when, pid=pid)
            elif runs_.get(name, {}).get("pid") == pid:
                runs_[name].update(end=when, rc=rc)
    rows = []
    for name, r in sorted(runs_.items(), key=lambda kv: kv[1]["launch"]):
        h0, m0, s0 = map(int, r["launch"].split()[1].split(":"))
        h1, m1, s1 = map(int, r["end"].split()[1].split(":"))
        dur = (h1 - h0) * 3600 + (m1 - m0) * 60 + (s1 - s0)
        rows.append([name, r["launch"], r["end"].split()[1], f"{dur // 60} min {dur % 60:02d} s", r["rc"], n[name]])
    table(["Step", "Launch", "End", "Duration", "Exit code", "Runs of this step in the log"], rows)

    print("The rows' own description of their setup (`meta.notes`):\n")
    for name in ["stream.json", "panel.json", "panel_whole.json"]:
        print(f"`results/{name}`:\n```\n{load(name)['meta']['notes']}\n```\n")

    section("Source hashes: recorded in the rows and build/sha256.txt, and now")
    rec = {}
    for name in ROWS:
        for k, v in load(name)["meta"]["sha256"].items():
            rec.setdefault(k, set()).add(v)
    for k, v in load("sanitizers.json")["sha256"].items():
        rec.setdefault(k, set()).add(v)
    for ln in buildread("sha256.txt"):
        if ln.strip():
            h, p = ln.split()
            rec.setdefault("/".join(p.split("/")[-2:]), set()).add(h)
    rows = []
    for k in sorted(rec):
        now = sha(k)
        r = sorted(rec[k])
        rows.append([f"`{k}`", ", ".join(x[:12] for x in r), now[:12] if now else "not in the repository",
                     "–" if now is None else ("same" if now in r else "changed")])
    table(["File", "sha256 recorded (first 12)", "sha256 now", ""], rows)
    sc = load("sass_counts.json")["meta"]
    for k, v in sc["script_sha256"].items():
        now = sha(k)
        print(f"- `results/sass_counts.json` records `{k}` {v[:12]}; now {now[:12]} "
              f"({'same' if now == v else 'changed'}).")
    print()


# ---------------------------------------------------------------- build and tests
def tests():
    section("Build: registers and spills (build/resources.txt, ptxas of nvcc 13.4)")
    rows = []
    for ln in buildread("resources.txt"):
        m = re.match(r"(\S+)\s+Used (\d+) registers, used (\d+) barriers(?:, (\d+) bytes smem)? \|\s+(\d+) bytes "
                     r"stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ln)
        if m:
            n, reg, bar, smem, st, ss, sl = m.groups()
            rows.append([f"`{n}`", reg, bar, smem or "0", st, ss, sl])
    table(["Kernel", "Registers", "Barriers", "Shared B", "Stack B", "Spill stores B", "Spill loads B"], rows)

    section("Test 1, 2 and graph capture (results/test_gpu.json)")
    t = load("test_gpu.json")
    ok = sum(c.startswith("ok") for c in t["checks"])
    for c in t["checks"]:
        print(f"- {c.strip()}")
    log = logread("test_gpu.log")
    print(f"\n{ok} of {len(t['checks'])} checks ok; failures: {t['failures'] or 'none'}. logs/test_gpu.log: "
          f"{sum(ln.startswith('ok') for ln in log)} ok lines, '{[ln for ln in log if 'FAILURES' in ln][-1]}'.\n")

    section("Test 3: Qwen3-32B round trip (results/test_weights.json)")
    w = load("test_weights.json")
    rows = []
    for r in w["rows"]:
        rows.append([r["matrix"], f"[{r['shape'][0]:,}, {r['shape'][1]:,}]", f(r["bytes"] / 2 ** 20, 1),
                     f"{r['panels']} × {r['panel_rows']:,}", r["round_trip_whole"], r["round_trip_panels"],
                     r["copy_rows_panels"], r["cpu_reference_rows_0_and_last"], f"{r['words_changed_by_encode']:.6f}",
                     r["ok"]])
    table(["Matrix (layer 0)", "Shape [N, K]", "MiB", "Panels × rows", "Whole decode == W", "Panel decode == W",
           "copy_rows == encoded", "Rows 0, N−1 == CPU encoder", "Words changed by encode", "ok"], rows)
    print(f"{sum(r['ok'] for r in w['rows'])} of {len(w['rows'])} matrices ok; failures: {w['failures'] or 'none'}; "
          f"{w['meta']['notes']}.")
    log = logread("test_weights.log")
    print(f"logs/test_weights.log: {sum(ln.startswith('ok') for ln in log)} ok lines, "
          f"'{[ln for ln in log if 'FAILURES' in ln][-1]}'.\n")

    section("Test 4: compute-sanitizer (results/sanitizers.json)")
    s = load("sanitizers.json")
    print(f"Program: {s['program']}. Tool: {s['tool'].split('/')[-1]}.\n")
    rows = []
    for k, v in s["results"].items():
        log = logread(f"san_{k}.log")
        rows.append([k, v["summary"], v["ok_checks"], v["failures_none"], v["end"].split(" rc=")[-1],
                     sum(ln.startswith("ok") for ln in log), [ln for ln in log if "SUMMARY" in ln][-1].strip("= ")])
    table(["Tool", "Summary", "Checks ok", "No failures", "Exit code", "ok lines in logs/san_<tool>.log",
           "Log's last summary line"], rows)


# ---------------------------------------------------------------- SASS
def sass():
    section("Measurement 1: static SASS count of the main loops (results/sass_counts.json)")
    d = load("sass_counts.json")
    src = d["meta"]["source"]
    print(f"Listing {src['listing']['file']} ({src['listing']['bytes']:,} B, sha256 {src['listing']['sha256']}), "
          f"= cuobjdump -sass of {src['cubin']['file']}: {src['cubin']['listing_equals_cuobjdump_of_cubin']}. "
          f"Cubin sha256 {src['cubin']['sha256']} (built {src['cubin']['modified_cet']}); equals build/sha256.txt: "
          f"{src['cubin']['matches_sha256_txt']}. Counts equal results/sass.json: {src['equals_results_sass_json']}. "
          f"Derived {d['meta']['date_cet']}, {d['meta']['derived']}.\n")
    rows = []
    for k in ["s2w_decode_v2", "s2w_copy_v2", "s2w_read_v2"]:
        r = d[k]
        rows.append([f"`{k}`", r["loop_instr"], r["words_per_trip"], r["rare_path_instr_excluded"],
                     f(r["per_word_total"], 3), f(r["per_byte_total"], 3), f(r["issue_slots_per_word"], 3),
                     f(r["issue_slots_per_word"] / 8, 3)])
    table(["Kernel", "Instructions per loop trip", "Words per trip", "Rare-path instructions excluded",
           "Instructions per word", "per byte", "Issue slots per word (IMAD.WIDE = 2)", "per byte"], rows)
    dec = d["s2w_decode_v2"]
    print(f"Decode minus the copy loop: {f(dec['per_word_minus_copy_loop'], 3)} instructions per word = "
          f"{f(dec['per_word_minus_copy_loop'] / 8, 3)} per byte.\n")
    rows = [[f"`{k}`", n, f(n / dec["words_per_trip"], 3)] for k, n in dec["per_trip_by_type"].items()]
    table(["Decode loop, opcode family", "Per trip (8 words)", "Per word"], rows)
    rows = [[f"`{k}`", n] for k, n in dec["per_trip_by_opcode"].items()]
    table(["Decode loop, full opcode", "Per trip"], rows)

    st = {r["variant"]: r for r in load("stream.json")["table"]}["decode_full"]
    sms = load("stream.json")["meta"]["sm_count"]
    mhz = st["single_sm_mhz_kernel_twin"]
    cpb = mhz * 1e6 * sms / (st["single_gbs"] * 1e9)
    print(f"Achieved (decode → full-size output, single, `results/stream.json`): {f(st['single_gbs'], 1)} GB/s at "
          f"{f(mhz, 1)} MHz on {sms} SMs = {cpb:.4f} SM-clocks per byte = {8 * cpb:.3f} SM-clocks per word = "
          f"{dec['per_word_total'] / (8 * cpb):.1f} instructions per SM per clock "
          f"({dec['issue_slots_per_word'] / (8 * cpb):.1f} issue slots).\n")


# ---------------------------------------------------------------- streaming
LABEL = {"decode_full": "decode → full-size output", "decode_L2": "decode → 16 MiB scratch",
         "copy_full": "copy → full-size output", "copy_L2": "copy → 16 MiB scratch",
         "read_full": "read-only, one launch", "read_L2": "read-only, 16 MiB-panel launches",
         "torch_copy_full": "torch `copy_` → full-size output (reference)"}


def stream():
    d = load("stream.json")
    g = d["geometry"]
    v = d["variants"]
    section("Measurement 2: streaming (results/stream.json)")
    print(f"Buffer {g['rows']:,} rows × {g['K']:,} BF16 = {g['rows'] * g['K'] * 2 / 2 ** 30:.2f} GiB, "
          f"{g['rows'] // g['chunk_rows']} chunks of {g['chunk_rows']:,} rows = "
          f"{g['chunk_rows'] * g['K'] * 2 / 1e9:.2f} GB (one chunk per unit, rotating); scratch launches of "
          f"{g['panel_rows']:,} rows = {g['panel_rows'] * g['K'] * 2:,} B, {g['panels_per_chunk']} per unit. "
          f"Single: {d['rounds']} rounds; cap: {d['cap_rounds']} rounds of 3.5 s, first 1 s dropped.\n")
    rows = []
    for r in d["table"]:
        k = r["variant"]
        s, c = r["single_gbs_stats"], r["cap_gbs_stats"]
        cap = v[k]["cap"]
        rows.append([LABEL[k], f"{f(s['median'], 0)} [{f(s['min'], 0)}–{f(s['max'], 0)}]",
                     f(r["single_pct"], 1), f(r["single_sm_mhz_kernel_twin"], 0),
                     f(r["single_event_minus_span_us"], 0),
                     f"{f(c['median'], 0)} [{f(c['p10'], 0)}–{f(c['p90'], 0)}]", f(r["cap_pct"], 1),
                     rng(r["cap_sm_mhz_nvml"]), rng(r["cap_power_w"]), rng([100 * x for x in r["cap_flag"]]),
                     f"{c['n']:,}"])
    table(["Variant", "Single GB/s, median [min–max]", "% of 3.9 TB/s", "SM MHz (instrumented twin)",
           "Event − span µs", "Cap GB/s, median [p10–p90]", "% of 3.9 TB/s", "NVML SM MHz", "W (energy counter)",
           "Power-capped samples %", "Steady units"], rows)
    rows = []
    for key, lab in [("full_single", "full-size output, single"), ("full_cap", "full-size output, cap"),
                     ("L2_single", "16 MiB scratch, single"), ("L2_cap", "16 MiB scratch, cap")]:
        r = d["ratios"][key]
        rows.append([lab, f(r["decode_over_copy"], 3), f(r["decode_over_read"], 3), f(r["copy_over_read"], 3)])
    table(["Rate ratio", "decode / copy", "decode / read-only", "copy / read-only"], rows)
    t = {r["variant"]: r for r in d["table"]}
    print(f"Memory-challenge convention, full-size launches: read-only {f(t['read_full']['single_pct'], 1)}% single / "
          f"{f(t['read_full']['cap_pct'], 1)}% cap; full response (decode, output written) "
          f"{f(t['decode_full']['single_pct'], 1)}% / {f(t['decode_full']['cap_pct'], 1)}% of 3.9 TB/s.")
    print("Length of a single unit (stamped span, median): "
          + ", ".join(f"{k} {v[k]['single']['span_ms']['median']:.2f} ms" for k in t) + ".")
    sp = [(k, r["single_gbs"] / r["single_twin_span_gbs"]) for k, r in t.items() if r["single_twin_span_gbs"]]
    print("Instrumented twin's span rate / stamped rate (single): "
          + ", ".join(f"{k} {f(1 / x, 3)}" for k, x in sp) + ".")
    print(f"Scratch vs one launch (single): decode {f(t['decode_L2']['single_gbs'] / t['decode_full']['single_gbs'], 3)}"
          f", copy {f(t['copy_L2']['single_gbs'] / t['copy_full']['single_gbs'], 3)}, read-only "
          f"{f(t['read_L2']['single_gbs'] / t['read_full']['single_gbs'], 3)}.\n")


# ---------------------------------------------------------------- panel pattern
VAR = ["plain_gemm", "dec_gemm", "copy_gemm", "dec_only", "copy_only", "scratch_gemm"]
VLAB = {"whole_gemm": "whole-matrix GEMM", "plain_gemm": "GEMM on plain panel", "dec_gemm": "decode + GEMM",
        "copy_gemm": "copy + GEMM", "dec_only": "decode alone", "copy_only": "copy alone",
        "scratch_gemm": "GEMM on scratch"}


def panel():
    d = load("panel.json")
    w = load("panel_whole.json")
    pp, wp = d["per_panel"], w["per_panel"]
    Ms = sorted(int(m) for m in d["panels_per_unit"])
    v0 = d["variants"][f"dec_gemm_M{Ms[0]}"]
    pb = v0["bytes_per_unit"] / v0["panels_per_unit"]
    section("Measurement 3: panel pattern (results/panel.json, results/panel_whole.json)")
    print(f"Panel {v0['panel_rows']:,} rows = {pb:,.0f} B = {pb / 2 ** 20:.1f} MiB; panels per unit by M: "
          + ", ".join(f"{m:,}: {d['panels_per_unit'][str(m)]}" for m in Ms)
          + "; whole-matrix GEMMs per unit: " + ", ".join(f"{m:,}: {w['gemms_per_unit'][str(m)]}" for m in Ms)
          + f"; matrix {w['variants']['whole_gemm_M1']['bytes_per_unit'] / w['gemms_per_unit']['1']:,.0f} B = "
          f"{w['variants']['whole_gemm_M1']['bytes_per_unit'] / w['gemms_per_unit']['1'] / pb:.0f} panels"
          + f". Single: {d['rounds']} rounds; cap: {d['cap_rounds']} rounds. Checks before timing (decoded panel == "
          f"plain panel, mm on it == mm on plain, bit for bit): "
          + ", ".join(f"M = {m:,} {all(d['checks'][str(m)].values())}" for m in Ms) + ".\n")
    rows = []
    for m in Ms:
        for cond, key in [("single", "single_us"), ("cap", "cap_us")]:
            t = {x: pp[f"{x}_M{m}"][key]["median"] for x in VAR}
            wh = wp[f"whole_gemm_M{m}"][key]["median"]
            rows.append([f"{m:,}", cond, f(wh), f(t["plain_gemm"]), f(t["dec_gemm"]), f(t["copy_gemm"]),
                         f(t["dec_only"]), f(t["copy_only"]), f(t["scratch_gemm"]),
                         f(t["dec_only"] / wh), f(t["dec_only"] / t["plain_gemm"]), f(t["dec_gemm"] / wh),
                         f(t["dec_gemm"] / t["plain_gemm"]), f(t["copy_gemm"] / t["plain_gemm"])])
    table(["M", "Cond.", "Whole-matrix GEMM", "GEMM on plain panel", "decode + GEMM", "copy + GEMM", "decode alone",
           "copy alone", "GEMM on scratch", "decode / whole GEMM", "decode / panel GEMM", "(decode+GEMM) / whole GEMM",
           "(decode+GEMM) / panel GEMM", "(copy+GEMM) / panel GEMM"], rows)

    print("Factors from the whole-matrix GEMM to decode + GEMM (products of the medians above):\n")
    rows = []
    for m in Ms:
        for cond, key in [("single", "single_us"), ("cap", "cap_us")]:
            t = {x: pp[f"{x}_M{m}"][key]["median"] for x in VAR}
            wh = wp[f"whole_gemm_M{m}"][key]["median"]
            rows.append([f"{m:,}", cond, f(t["plain_gemm"] / wh), f(t["copy_gemm"] / t["plain_gemm"]),
                         f(t["dec_gemm"] / t["copy_gemm"]), f(t["dec_gemm"] / wh),
                         f(t["dec_gemm"] - t["copy_gemm"]), f(t["dec_gemm"] - t["plain_gemm"])])
    table(["M", "Cond.", "panelling (panel GEMM / whole)", "null decoder (copy+GEMM / panel GEMM)",
           "decode arithmetic (decode+GEMM / copy+GEMM)", "total (decode+GEMM / whole)",
           "decode+GEMM − copy+GEMM, µs", "decode+GEMM − panel GEMM, µs"], rows)

    rows = []
    for t in d["table"]:
        rows.append([f"{t['M']:,}", t["condition"], f(t["dec_only_us"]), f(t["dec_rate_gbs"], 0)])
    table(["M", "Cond.", "decode alone, µs per panel", "decode alone, GB/s of encoded bytes"], rows)

    print("Spread around the median, % (single: min, max of 20 units; cap: p10, p90 of the steady units):\n")
    rows = []
    for m in Ms:
        row = [f"{m:,}"]
        for x in ["whole_gemm"] + VAR:
            st = (wp if x == "whole_gemm" else pp)[f"{x}_M{m}"]
            s, c = st["single_us"], st["cap_us"]
            row.append(f"{pct(s['min'], s['median'])}/{pct(s['max'], s['median'])} · "
                       f"{pct(c['p10'], c['median'])}/{pct(c['p90'], c['median'])}")
        rows.append(row)
    table(["M"] + [VLAB[x] + " (single · cap)" for x in ["whole_gemm"] + VAR], rows)
    ns = [pp[k]["cap_us"]["n"] for k in pp] + [wp[k]["cap_us"]["n"] for k in wp]
    print(f"Steady units per variant at the cap: {min(ns):,}–{max(ns):,} (panel.json "
          f"{min(pp[k]['cap_us']['n'] for k in pp):,}–{max(pp[k]['cap_us']['n'] for k in pp):,}, panel_whole.json "
          f"{min(wp[k]['cap_us']['n'] for k in wp):,}–{max(wp[k]['cap_us']['n'] for k in wp):,}).\n")

    print("Clock and power at the cap (NVML SM clock, round medians; W from the energy counter; power-capped sample "
          "share):\n")
    rows = []
    for m in Ms:
        for x in ["whole_gemm"] + VAR:
            if x == "whole_gemm":
                c = wp[f"whole_gemm_M{m}"]
                mhz, pw, fl = c["cap_sm_mhz"], c["cap_power_w"], w["variants"][f"whole_gemm_M{m}"]["cap"]["cap_flag"]
            else:
                c = d["cap_nvml"][f"{x}_M{m}"]
                mhz, pw, fl = c["sm_mhz"], c["power_w"], c["flag"]
            rows.append([f"{m:,}", VLAB[x], rng(mhz), rng(pw), rng([100 * q for q in fl])])
    table(["M", "Variant", "SM MHz", "W", "Power-capped %"], rows)


# ---------------------------------------------------------------- encode
def encode():
    d = load("stream.json")
    g = d["geometry"]
    section("Measurement 4: encode rate (results/stream.json, 'encode')")
    rows = [[r["rep"], f(r["ms"], 1), f(r["gbs"], 1), f(r["sm_mhz_nvml"], 0), f(r["power_w_nvml"], 0)]
            for r in d["encode"]]
    print(f"`encode_` in place on the {g['rows'] * g['K'] * 2 / 2 ** 30:.2f} GiB buffer, once per run:\n")
    table(["Run", "ms", "GB/s", "NVML SM MHz", "NVML W (averaged, lags)"], rows)
    w = load("test_weights.json")
    gu = [r for r in w["rows"] if r["matrix"].startswith("gate_up")][0]
    print(f"Wall clock of `encode_` in test 3 (host timer around one call), gate_up {gu['bytes'] / 2 ** 20:.0f} MiB: "
          f"{1e3 * gu['encode_s_event_free_wallclock']:.0f} ms = "
          f"{gu['bytes'] / gu['encode_s_event_free_wallclock'] / 1e9:.1f} GB/s.\n")


# ---------------------------------------------------------------- construction (reference.py)
def construction():
    sys.path.insert(0, HERE)
    import reference as ref
    section("Construction (reference.py)")
    _, nsq, nmul = ref.root_chain(12345)
    print(f"p = 2^64 - {2 ** 64 - ref.P} = {ref.P:,} = 0x{ref.P:X}; p mod 4 = {ref.P % 4}; Fermat test bases 2, 3: "
          f"{pow(2, ref.P - 1, ref.P) == 1 and pow(3, ref.P - 1, ref.P) == 1}; 64-bit words >= p: {2 ** 64 - ref.P}.")
    print(f"sigma_inv's exponent (p + 1) / 4 = {ref.E:,}; root_chain: {nsq} squarings + {nmul} multiplications = "
          f"{nsq + nmul} modular products.")
    print(f"Session key of the demo 0x{ref.SESSION_KEY:016X} ({ref.SESSION_KEY.to_bytes(8, 'big').decode()!r}); "
          f"pi's round constants " + ", ".join(f"0x{c:08X}" for c in ref.C_PI) + ".\n")


# ---------------------------------------------------------------- the numbers of the README's answer
def summary():
    section("Answer (the README's key numbers, rounded as quoted there)")
    t = load("test_gpu.json")
    w = load("test_weights.json")
    s = load("sanitizers.json")["results"]
    print(f"- tests: test_gpu {sum(c.startswith('ok') for c in t['checks'])} of {len(t['checks'])} ok; test_weights "
          f"{sum(r['ok'] for r in w['rows'])} of {len(w['rows'])} matrices ok; sanitizers "
          + ", ".join(f"{k} {v['ok_checks']} checks, rc {v['end'].split(' rc=')[-1]}" for k, v in s.items()))
    d = load("sass_counts.json")
    dec, cp = d["s2w_decode_v2"], d["s2w_copy_v2"]
    print(f"- decode: {dec['per_word_total']:.2f} instructions per word = {dec['per_byte_total']:.2f} per byte; "
          f"{dec['issue_slots_per_word']:.1f} issue slots per word; copy loop {cp['per_word_total']:.2f} per word")
    st = {r["variant"]: r for r in load("stream.json")["table"]}
    r = load("stream.json")["ratios"]
    print(f"- stream: decode full {st['decode_full']['single_gbs']:,.0f} GB/s ({st['decode_full']['single_pct']:.1f}%) "
          f"single, {st['decode_full']['cap_gbs']:,.0f} GB/s ({st['decode_full']['cap_pct']:.1f}%) cap at "
          f"{rng(st['decode_full']['cap_sm_mhz_nvml'])} MHz; read-only {st['read_full']['single_pct']:.1f}% / "
          f"{st['read_full']['cap_pct']:.1f}%; decode / read-only {r['full_single']['decode_over_read']:.2f} / "
          f"{r['full_cap']['decode_over_read']:.2f}; decode into the 16 MiB scratch "
          f"{st['decode_L2']['single_gbs']:,.0f} / {st['decode_L2']['cap_gbs']:,.0f} GB/s")
    p = load("panel.json")
    pp, wp = p["per_panel"], load("panel_whole.json")["per_panel"]
    Ms = sorted(int(m) for m in p["panels_per_unit"])
    for key, cond in [("single_us", "single"), ("cap_us", "cap")]:
        dec_only = [pp[f"dec_only_M{m}"][key]["median"] for m in Ms]
        tot = [pp[f"dec_gemm_M{m}"][key]["median"] / wp[f"whole_gemm_M{m}"][key]["median"] for m in Ms]
        print(f"- panel {cond}: decode alone {min(dec_only):.2f}–{max(dec_only):.2f} µs per panel; (decode+GEMM) / "
              f"whole GEMM " + ", ".join(f"M {m:,} {x:.2f}×" for m, x in zip(Ms, tot)))
    small = [m for m in Ms if m <= 64]
    for name, num, den in [("panelling", "plain_gemm", "whole_gemm"), ("copy baseline", "copy_gemm", "plain_gemm"),
                           ("decode arithmetic", "dec_gemm", "copy_gemm")]:
        xs = [(pp if num != "whole_gemm" else wp)[f"{num}_M{m}"]["single_us"]["median"] /
              (pp if den != "whole_gemm" else wp)[f"{den}_M{m}"]["single_us"]["median"] for m in small]
        print(f"- panel single, M <= 64: {name} {min(xs):.2f}–{max(xs):.2f}×")
    e = [x["gbs"] for x in load("stream.json")["encode"]]
    print(f"- encode {min(e):.1f}–{max(e):.1f} GB/s over {len(e)} runs\n")


SECTIONS = {"summary": summary, "construction": construction, "runs": runs, "tests": tests, "sass": sass, "stream": stream, "panel": panel, "encode": encode}

if __name__ == "__main__":
    for name in (sys.argv[1:] or SECTIONS):
        SECTIONS[name]()
