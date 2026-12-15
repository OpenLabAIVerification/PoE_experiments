"""Tables of the vLLM demo (S2-64-encoded weights in vLLM; Qwen3-32B BF16 on one H100 NVL at the 400 W cap), printed
from the row files in results/ (CPU only, Python standard library). README.md quotes this output.

  python tables.py                 # every section
  python tables.py decode prefill  # some sections: setup, correctness, decode, prefill, panels16, pipelined, sweep,
                                   # probes

Overheads: total = s2w/plain - 1; panel cost (panelling and data movement) = copy/plain - 1; decode work =
(s2w - copy)/plain. In vLLM: medians over rounds of each round's median pass time; in brackets the lowest and highest
per-round ratio (round r of each mode). The rows also hold an estimate column (estimate_pct, estimate_8p2_pct) from an
earlier energy model that is not in this repository; it is not printed.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MODES = ("plain", "copy", "s2w")


def load(*parts):
    with open(os.path.join(RES, *parts)) as f:
        return json.load(f)


def pct(x):
    return f"{x:+.1f}%"


def rng(v):
    return f"[{min(v):+.1f}, {max(v):+.1f}]"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def hhmm(ts):
    return ts[11:16]


def series_window(d):
    dates = [t for tag in d["launch_dates_utc"].values() for m in tag.values() for t in m.values()]
    return f"{min(dates)[:10]} {hhmm(min(dates))}-{hhmm(max(dates))} UTC"


def p_c_s(r, key, fmt="{:.0f}"):
    return "/".join(fmt.format(r[m][key]) for m in MODES)


def kept(r):
    return min(n for m in MODES for n in r[m]["passes_per_round"])


# ------------------------------------------------------------------------------------------------------------ setup
def setup():
    fin = load("overhead_final.json")
    s2w = load("raw", "correct_s2w.json")["meta"]
    g, st, plug = fin["gpu"], fin["settings"], fin["plugin"]
    print("## Setup (from the rows)\n")
    print(f"- GPU: {g['name']} {g['uuid']}, PCI bus {g['pci_bus_id']}, power limit {g['power_limit_w']:.0f} W, "
          f"max SM clock {g['sm_clock_max_mhz']} MHz, driver {g['driver']}")
    print(f"- vLLM {fin['vllm']}, torch {fin['torch']}, CUDA runtime {s2w['cuda_runtime']}; model {s2w['model']} "
          f"revision {s2w['revision']}")
    print(f"- vLLM settings (every mode): KV pool {st['kv_cache_memory_bytes']:,} B = {st['kv_blocks']:,} blocks of "
          f"{st['block_size']} tokens ({st['kv_capacity_tokens']:,} tokens usable), max_model_len {st['max_model_len']:,}, "
          f"max_num_seqs {st['max_num_seqs']}, max_num_batched_tokens {st['max_num_batched_tokens']:,}, prefix caching "
          f"{'on' if st['prefix_caching'] else 'off'}, CUDA graphs {st['cudagraph_mode']} (capture sizes "
          f"{st['cudagraph_capture_sizes'][0]}-{st['cudagraph_capture_sizes'][-1]}, {len(st['cudagraph_capture_sizes'])} "
          f"sizes), compilation mode {st['compile_mode']}, model runner {st['model_runner']}")
    enc, par = plug["encoded_bytes"], s2w["param_bytes"]
    print(f"- Encoded: {plug['matrices']} matrices, {enc:,} B; parameters {par:,} B; left plain (embedding table and "
          f"norms) {par - enc:,} B = {100 * (par - enc) / par:.2f}%")
    for i, sc in enumerate(plug["schedule"]):
        kinds = ", ".join(f"{k} {'/'.join(f'{b / 2**20:.1f}' for b in v)}" for k, v in sc["panel_bytes_by_kind"].items())
        nxt = plug["schedule"][i + 1]["min_tokens"] if i + 1 < len(plug["schedule"]) else None
        calls = f"calls with fewer than {nxt:,} tokens" if sc["min_tokens"] == 0 else f"calls with {sc['min_tokens']:,} tokens or more"
        print(f"- Panel plan for {calls}: target {sc['panel_target_bytes'] / 2**20:.0f} MiB, "
              f"{sc['panels_per_pass']:,} panels per pass; panel MiB by matrix: {kinds}")
    p16 = load("overhead_main_16MiB.json")["plugin"]
    pip = load("overhead_pipelined.json")["plugin"]
    print(f"- Fixed 16 MiB plan: {p16['schedule'][0]['panels_per_pass']:,} panels per pass")
    print(f"- Scratch: {plug['scratch_buffers']} x {plug['scratch_bytes_each']:,} B (32/64 MiB plans); "
          f"{p16['scratch_buffers']} x {p16['scratch_bytes_each']:,} B (16 MiB); pipelined {pip['scratch_buffers']} x "
          f"{pip['scratch_bytes_each']:,} B, second stream below {pip['pipeline_below_tokens']:,} tokens per call")
    print(f"- Decoder: {plug['decoder']}, cubin sha256 {plug['cubin']['sha256']}, row multiple {plug['row_multiple']}")
    for f in ("overhead_main.json", "overhead_final.json", "overhead_pipelined.json"):
        d = load(f)
        print(f"- {f}: rounds " + "; ".join(f"series {t}: " + ", ".join(f"{m} {len(v)}" for m, v in r.items())
                                            for t, r in d["rounds"].items()) + f"; launches {series_window(d)}")
    print(f"- Time of a pass: {fin['time']}")
    init = {}
    for f in sorted(os.listdir(os.path.join(RES, "raw"))):
        if f.startswith(("main_", "decbig_", "pipe_")):
            m = load("raw", f)["meta"]
            init.setdefault(m["mode"], []).append(m["init_seconds"])
    print("- Engine start-up (LLM() incl. load, encoding, compile, graph capture), timing launches: " + "; ".join(
        f"{m} median {statistics.median(v):.0f} s ({min(v):.0f}-{max(v):.0f} s, {len(v)} launches)" for m, v in init.items()))
    print()


# ------------------------------------------------------------------------------------------------------ correctness
def correctness():
    d = load("raw", "correct_s2w.json")
    lv, pc = d["meta"]["load_verify"], d["postcheck"]
    print("## Correctness\n")
    print(f"Load check (correct_s2w, S2W_VERIFY=1): every panel of every matrix decoded once and compared bit for bit "
          f"with the original weights, for each panel plan:")
    by = {}
    for m in lv:
        for s in m["by_schedule"]:
            b = by.setdefault(s["panel_bytes"], [0, 0])
            b[0] += s["panels"]
            b[1] += s["panels_equal"]
    for pb, (n, eq) in sorted(by.items()):
        print(f"- {pb / 2**20:.0f} MiB plan: {eq:,} of {n:,} panels bit-exact ({len(lv)} matrices)")
    ch = [m["words_changed_by_encoding"] for m in lv]
    print(f"- 8-byte words changed by the encoding: {100 * min(ch):.1f}-{100 * max(ch):.1f}% per matrix")
    toks = d["tokens"]
    print(f"- After the run ({len(toks)} requests): {sum(r['equal'] for r in pc['rows'])} of {pc['matrices']} matrices "
          f"decode to the checkpoint bytes (all equal: {pc['all_equal']}); stored bytes equal to plain: "
          f"{pc['stored_equal_plain']} of {pc['matrices']}")
    print()
    runs = []
    for f in ("correct_s2w", "correct_copy", "correct_plain", "correct_plain_solo", "correct_s2w_pipe"):
        m = load("raw", f + ".json")["meta"]
        p = m.get("plugin") or {}
        plan = "/".join(f"{s['panel_target_bytes'] / 2**20:.0f}" for s in p.get("schedule", []))
        runs.append(f"{f} {hhmm(m['date_utc'])}" + (f" ({plan} MiB plan{', second stream' if p['pipelined'] else ''})" if plan else ""))
    print("Correctness runs (2026-12-15, UTC, after engine start-up): " + "; ".join(runs) + "\n")
    print("Runs compared (bench.py --task correct, greedy; logits rows compared while both runs have the same context):\n")
    rows = []
    for f, label in (("compare_s2w_vs_copy.json", "s2w vs copy"), ("compare_s2w_pipe_vs_s2w.json", "s2w pipelined vs s2w sequential"),
                     ("compare_copy_vs_plain.json", "copy vs plain"), ("compare_s2w_vs_plain.json", "s2w vs plain"),
                     ("compare_plain_solo_vs_plain.json", "plain, each prompt alone vs plain batched")):
        c = load(f)
        rows.append((label, f"{c['requests_identical']}/{c['requests']}",
                     f"{c['tokens_identical_positionwise']:,}/{c['tokens_total']:,}",
                     f"{c['logits_rows_bit_identical']:,}/{c['logits_rows_compared']:,}",
                     f"{c['logits_max_abs_diff']}", f"{c['logits_argmax_same']:,}/{c['logits_rows_compared']:,}"))
    table(("runs", "requests identical", "tokens equal (by position)", "logits rows bit-identical",
           "largest abs. logit difference", "argmax equal"), rows)
    tpr = load("compare_s2w_vs_copy.json")["tokens_per_request"]
    groups = {}
    for k, v in tpr.items():
        groups.setdefault((k[0], v), 0)
        groups[(k[0], v)] += 1
    print("Requests per run: " + " + ".join(f"{n} x {v} tokens" for (_, v), n in groups.items()) +
          f"; logits dtype {load('compare_s2w_vs_copy.json')['logits_dtype']}")
    sw = load("panel_sweep_real1.json")["checks"]
    eq = [v for k, v in sw.items() if "_s2w_eq_copy" in k]
    cp = [k for k in sw if k.endswith("_eq_plain")]
    print(f"Kernel level (panel_sweep_real1): s2w output equal to copy bit for bit in {sum(eq)} of {len(eq)} "
          f"(tokens, panel plan) cases; copy equal to the whole-matrix GEMM in {sum(sw[k] for k in cp)} of {len(cp)}, "
          f"largest difference {max(v for k, v in sw.items() if k.endswith('_maxdiff_plain')):g}")
    t = load("test_mm_slice.json")

    def kinds(kn):
        c = {}
        for name, n in kn.items():
            k = ("copies" if "Memcpy" in name else "memsets" if "Memset" in name else
                 "split-K reductions" if "splitKreduce" in name else "GEMMs")
            c[k] = c.get(k, 0) + n
        return ", ".join(f"{n} {k}" for k, n in c.items())
    print("Kernels launched by one panel loop (test_mm_slice.json; the copies are the copies into the scratch): " +
          "; ".join(f"M {m}: {kinds(r['kernels'])}" for m, r in t.items()))
    print("Panel GEMMs into column slices vs one F.linear (test_mm_slice.json, a gate_up-shaped random matrix): " +
          "; ".join(f"M {m}: {'bit-identical' if r['bitwise_equal_to_linear'] else 'max diff %g' % r['max_abs_diff']}"
                    for m, r in t.items()))
    print()


# ----------------------------------------------------------------------------------------------- decode and prefill
def overhead_rows(rows, decode):
    out = []
    for r in rows:
        inc = "" if all(r[m]["complete_all_rounds"] for m in MODES) else " (incomplete)"
        lead = [f"{r['tokens_per_pass']:,}{inc}"]
        if decode:
            lead.append("%d-%d" % tuple(r["context_tokens_range"]))
        out.append(lead + [
            f"{r[m]['median_ms']:.2f}" for m in MODES] + [
            f"{pct(r['total_pct'])} {rng(r['total_pct_rounds'])}", f"{pct(r['panel_pct'])} {rng(r['panel_pct_rounds'])}",
            f"{pct(r['decode_pct'])} {rng(r['decode_pct_rounds'])}", p_c_s(r, "sm_mhz_median"), p_c_s(r, "power_w_mean"),
            f"{min(r[m]['rounds'] for m in MODES)}; {kept(r)}"])
    return out


HEAD = ("plain ms", "copy ms", "s2w ms", "total", "panel cost", "decode work", "SM MHz p/c/s", "W p/c/s",
        "rounds; fewest kept passes in a round")


def decode():
    d = load("overhead_final.json")
    print(f"## Decode: one new token per sequence (overhead_final.json; series {', '.join(d['tags'])}; "
          f"{d['gpu']['name']} {d['gpu']['uuid']}, {d['gpu']['power_limit_w']:.0f} W cap)\n")
    table(("batch", "context tokens") + HEAD, overhead_rows(d["decode"], True))
    for r in d["decode"]:
        print(f"- batch {r['tokens_per_pass']}: series {r['series']}; s2w - copy = "
              f"{r['s2w']['median_ms'] - r['copy']['median_ms']:.2f} ms per pass")
    print()


def prefill():
    d = load("overhead_final.json")
    print(f"## Prefill: one new request of N tokens per pass (overhead_final.json; series "
          f"{', '.join(sorted({r['series'] for r in d['prefill']}))})\n")
    table(("chunk",) + HEAD, overhead_rows(d["prefill"], False))


def panels16():
    d, f = load("overhead_main_16MiB.json"), load("overhead_final.json")
    ref = {r["config"]: r for r in f["decode"] + f["prefill"]}
    print(f"## Fixed 16 MiB panels (overhead_main_16MiB.json: variants {d['variants']['copy']}, {d['variants']['s2w']}; "
          f"the same plain runs)\n")
    rows = []
    for r in d["decode"] + d["prefill"]:
        name = ("batch " if r["kind"] == "decode" else "chunk ") + f"{r['tokens_per_pass']:,}"
        rows.append((name, f"{r['copy']['median_ms']:.2f}", f"{r['s2w']['median_ms']:.2f}",
                     f"{pct(r['total_pct'])} {rng(r['total_pct_rounds'])}", f"{pct(r['panel_pct'])} {rng(r['panel_pct_rounds'])}",
                     f"{pct(r['decode_pct'])} {rng(r['decode_pct_rounds'])}", p_c_s(r, "power_w_mean"),
                     pct(ref[r["config"]]["total_pct"])))
    table(("config", "copy ms", "s2w ms", "total", "panel cost", "decode work", "W p/c/s", "total, 32/64 MiB plan"), rows)


def pipelined():
    d, f = load("overhead_pipelined.json"), load("overhead_final.json")
    ref = {r["config"]: r for r in f["decode"] + f["prefill"]}
    print(f"## Second stream (overhead_pipelined.json: series {', '.join(d['tags'])}, its own plain runs; panel i+1 "
          f"decoded on a second stream while panel i's GEMM runs, below {d['plugin']['pipeline_below_tokens']:,} tokens "
          f"per call)\n")
    rows = []
    for r in d["decode"] + d["prefill"]:
        s = ref[r["config"]]
        name = ("batch " if r["kind"] == "decode" else "chunk ") + f"{r['tokens_per_pass']:,}"
        rows.append((name, f"{r['plain']['median_ms']:.2f}", f"{r['copy']['median_ms']:.2f}", f"{r['s2w']['median_ms']:.2f}",
                     f"{pct(r['total_pct'])} {rng(r['total_pct_rounds'])}", f"{pct(r['panel_pct'])} {rng(r['panel_pct_rounds'])}",
                     f"{pct(r['decode_pct'])} {rng(r['decode_pct_rounds'])}", p_c_s(r, "power_w_mean"),
                     f"{s['copy']['median_ms']:.2f}", f"{s['s2w']['median_ms']:.2f}", pct(s["total_pct"]),
                     pct(100 * (r["copy"]["median_ms"] / s["copy"]["median_ms"] - 1)),
                     pct(100 * (r["s2w"]["median_ms"] / s["s2w"]["median_ms"] - 1))))
    table(("config", "plain ms", "copy ms", "s2w ms", "total", "panel cost", "decode work", "W p/c/s",
           "copy ms sequential", "s2w ms sequential", "total sequential", "copy pipelined / sequential - 1",
           "s2w pipelined / sequential - 1"), rows)


# ------------------------------------------------------------------------------------------------------ kernel level
def med(res, v, m, key="median_ms"):
    return statistics.median(x[key] for x in res[v][m])


def sweep():
    d = load("panel_sweep_real1.json")
    res, a = d["results"], d["args"]
    print(f"## Kernel level: the panel op on the linear layers of layers {d['layers'][0]}-{d['layers'][-1]} "
          f"(panel_sweep_real1.json, decoder {d['decoder']}; one CUDA graph per variant, {a['rounds']} interleaved rounds "
          f"of >= {a['warm']} s warm-up and >= {a['meas']} s timed; power limit {d['power_limit_w']:.0f} W; "
          f"finished {d['date_utc'][:10]} {hhmm(d['date_utc'])} UTC)\n")
    var = [v for v in res if v.startswith("s2w@")]
    ms = list(res["plain"])
    label = {v: (v[4:-1] + " MiB pipelined") if v.endswith("p") else v[4:] + " MiB" for v in var}
    rows, rows2, spread, pspread = [], [], (0.0, None, None), (0.0, None)
    for m in ms:
        p = med(res, "plain", m)
        row, row2 = [m, f"{p:.3f}"], [m]
        pr = [x["median_ms"] for x in res["plain"][m]]
        pspread = max(pspread, (100 * (max(pr) / min(pr) - 1), m))
        for v in var:
            c = "copy" + v[3:]
            s, cc = med(res, v, m), med(res, c, m)
            row.append(f"{pct(100 * (s / p - 1))} ({med(res, v, m, 'power_w'):.0f} W)")
            row2.append(f"{pct(100 * (cc / p - 1))} / {pct(100 * (s - cc) / p)}")
            per = [100 * (x["median_ms"] / y["median_ms"] - 1) for x, y in zip(res[v][m], res["plain"][m])]
            spread = max(spread, (max(per) - min(per), label[v], m))
        rows.append(row)
        rows2.append(row2)
    print("Total s2w/plain - 1 (mean power of the s2w runs):\n")
    table(("tokens M", "plain ms") + tuple(label[v] for v in var), rows)
    print("Panel cost copy/plain - 1 / decode work (s2w - copy)/plain:\n")
    table(("tokens M",) + tuple(label[v] for v in var), rows2)
    print(f"Round to round: the totals of the two rounds differ by at most {spread[0]:.1f} percentage points "
          f"({spread[1]}, M {spread[2]}); plain's two round medians differ by at most {pspread[0]:.1f}% (M {pspread[1]}). "
          f"Words changed by the encoding: {100 * d['words_changed_by_encoding'][0]:.0f}%.\n")

    for f, title in (("panel_sweep_standin.json", "stand-in decoder, earlier revision; its copy kernel is not recorded"),
                     ("panel_sweep_standin_sm.json", "stand-in decoder, SM copy"),
                     ("panel_sweep_standin_pipe.json", "stand-in decoder, SM copy, sequential and pipelined")):
        d = load(f)
        res = d["results"]
        var = [v for v in res if v != "plain"]
        print(f"Stand-in ({title}; {f}, {d['args']['rounds']} rounds, finished {d['date_utc'][:10]} {hhmm(d['date_utc'])} UTC): "
              f"copy/plain - 1 (mean power):\n")
        lab = [(v[5:].replace(".0", "")[:-1] + " MiB pipelined") if v.endswith("p") else v[5:].replace(".0", "") + " MiB"
               for v in var]
        rows = []
        for m in res["plain"]:
            p = med(res, "plain", m)
            rows.append([m, f"{p:.3f}"] + [f"{pct(100 * (med(res, v, m) / p - 1))} ({med(res, v, m, 'power_w'):.0f} W)"
                                            for v in var])
        table(["tokens M", "plain ms"] + lab, rows)


def probes():
    d = load("l2_test.json")
    print("## Probe: one panel at a time, one token (l2_test.json; SM copy; CUDA graphs; microseconds per panel)\n")
    rows = []
    for mib, r in d.items():
        rows.append((mib, f"{r['copy_to_scratch']['us_per_panel']:.2f} ({r['copy_to_scratch']['gb_s_of_panel_bytes']:,.0f} GB/s)",
                     f"{r['gemv_l2_warm_panel']['us_per_panel']:.2f}",
                     f"{r['gemv_hbm_panels']['us_per_panel']:.2f}", f"{r['panel_pattern']['us_per_panel']:.2f}",
                     f"{r['plain_gemv_whole']['us_per_panel']:.2f}",
                     f"{r['panel_pattern']['us_per_panel'] / r['plain_gemv_whole']['us_per_panel']:.1f}x"))
    table(("panel MiB", "copy into scratch", "GEMV on the scratch panel (L2-warm)", "GEMV on distinct panels (HBM)",
           "copy then GEMV", "same bytes in one whole-matrix GEMV", "copy then GEMV / whole"), rows)


SECTIONS = dict(setup=setup, correctness=correctness, decode=decode, prefill=prefill, panels16=panels16,
                pipelined=pipelined, sweep=sweep, probes=probes)

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        SECTIONS[name]()
