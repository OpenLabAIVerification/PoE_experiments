"""Tables of the reset lab (GPU filler from a seed) from its rows in results/reset_lab.

Run from the repository root: python accounting_protocol/reset_lab/tables.py
CPU only; reads JSON rows and the npz traces, standard library and numpy.

Rows used: those made with the current kernel source (fill.cu's SHA-256 in the row equals the file's); the earlier
attempt's row is printed separately (section 0). Every figure is a median over rounds [min-max of the round values],
unless the table says otherwise. Estimates are labelled: the cheater model is the KV referees' answer-time model
(incompressible_encodings/kv2/sloth/sloth_model.py, cheater_time) and the rebuild-after-the-nonce equation of
incompressible_encodings/synthesis/COST_MODEL.md (section 4), with this study's measured inputs.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUT = STUDY / "results/reset_lab"
MATCHED = STUDY / "results/live/matched/1"
ROLES = ("prefill", "decode")
LANES, ROUNDS, READS, LINE = 4224, 600, 16, 128
N_READS = LANES * ROUNDS * READS
GEOMETRY = {"xof": (0, 1, False), "bf32": (5, 1, False), "bf128": (7, 1, False), "bf512": (9, 1, False),
            "sbf32": (5, 2, False), "sbf512": (9, 2, False), "s2bf32": (5, 1, True)}
NAMES = {"pcie": "host copy over PCIe (today)", "xof": "keyed XOF per cell (baseline)",
         "bf32": "butterfly, 2 KiB", "bf128": "butterfly, 8 KiB", "bf512": "butterfly, 32 KiB",
         "sbf32": "stacked butterfly x2, 2 KiB", "sbf512": "stacked butterfly x2, 32 KiB",
         "s2bf32": "S2-64 leaves + butterfly, 2 KiB"}
DEADLINES = (1.10, 1.30)
# The KV referees' cheater profiles (kv2/sloth/sloth_model.py, PROFILES): idle integer share phi, catch-up kappa,
# first-hit caching of whole blocks in the unchallenged room (SCRATCH, their estimate).
PROFILES = {"strong": dict(phi=0.15, kappa=0.2, cache=True), "central": dict(phi=0.07, kappa=0.4, cache=True),
            "weak": dict(phi=0.0, kappa=0.8, cache=False)}
SCRATCH = 80e6
BW = 3.9e12                 # COST_MODEL.md: HBM traffic available to a rebuild, a bound
HOST_FLOOR = 0.54           # COST_MODEL.md T0: host offload not caught, % of the challenged image
GATE_US = (2.36, 2.64)      # ../README.md, "Pause gates": measured cost of one gate (us), cited for an estimate


def counts(method):
    """filler.counts, repeated here so that the tables need no CUDA module."""
    L, P, sl = GEOMETRY[method]
    if not L:
        return dict(block_bytes=64, compress_cell=1, roots_cell=0, compress_line=2, roots_line=0)
    T = 1 << L
    return dict(block_bytes=T * 64, compress_cell=1 + P * L, roots_cell=16 if sl else 0,
                compress_line=T * (1 + (P - 1) * L) + 2 * T - 2, roots_line=16 * T if sl else 0)


def med(xs):
    return statistics.median(xs)


def span(xs, fmt="{:.1f}"):
    xs = list(xs)
    return (fmt + " [" + fmt + "-" + fmt + "]").format(med(xs), min(xs), max(xs))


def size(slots):
    kib = slots * 128
    return f"{kib // 1024} MiB" if kib >= 1024 else f"{kib} KiB"


def kernel_hash():
    return hashlib.sha256((HERE / "fill.cu").read_bytes()).hexdigest()


def board(row):
    """The board's label in the row (record.py, POE_BOARD_LABEL); the first rows of 16 Dec carry none."""
    return row["meta"].get("board", "first board (no label)")


def rows(prefix):
    out, old = [], []
    for path in sorted(OUT.glob(prefix + "-*.json")):
        row = json.loads(path.read_text())
        (out if row["meta"]["script_sha256"].get("reset_lab/fill.cu") == kernel_hash() else old).append(row)
    return out, old


def poisson_max(mu, n):
    """kv2/sloth/sloth_model.py: smallest k with P(X <= k)^n >= 1/2 for X ~ Poisson(mu)."""
    if mu <= 0:
        return 0
    k, p, cdf = 0, math.exp(-mu), math.exp(-mu)
    while cdf ** n < 0.5:
        k += 1
        p *= mu / k
        cdf += p
    return k


def workloads():
    w = {}
    for role in ROLES:
        row = json.loads((MATCHED / f"{role}-b-live.json").read_text())
        w[role] = dict(seconds=row["work"]["seconds"], steps=row["work"]["steps"],
                       reset_bytes=row["protocol"]["reset_slots"] * 64 * 2048,
                       memory=row["protocol"]["setup_memory"], job=row["meta"]["job_id"])
    with np.load(OUT / "masks.npz", allow_pickle=False) as data:
        for role in ROLES:
            frac = np.unpackbits(data[role], axis=1)[:, :int(data["nslots"])].mean(axis=1)
            w[role]["kv_filler"] = frac
    return w


def main():
    work = workloads()
    bulk, bulk_old = rows("bulk")
    chunk, chunk_old = rows("chunk")
    sparse, sparse_old = rows("sparse")
    mem = work["prefill"]["memory"]
    M = mem["challenged"]
    rho = N_READS * LINE / M
    print("# Reset lab tables (results/reset_lab)\n")
    print(f"Challenged layout M = {M:,} B; reads per challenge {N_READS:,} of 128 B = {100 * rho:.2f}% of M.")
    for role in ROLES:
        w = work[role]
        share = (w["kv_filler"].mean() * mem["kv"] + mem["pad"]) / M
        w["filler_share"] = share
        print(f"{role}: matched run {w['job']}, {w['steps']:,} steps in {w['seconds']:.0f} s; resets "
              f"{w['reset_bytes'] / 1e9:.1f} GB = {w['reset_bytes'] / w['seconds'] / 1e6:.1f} MB/s of live time; "
              f"filler (KV headroom, mean of 7 masks {100 * w['kv_filler'].mean():.1f}% of the pool, plus the pad) "
              f"= {100 * share:.1f}% of M")
    print(f"The digest array's filler (32 B per slot, {mem['hidden_digests'] / 1e6:.1f} MB) is "
          f"{100 * mem['hidden_digests'] / M:.4f}% of M.")

    print("\n## 0. Rows")
    for name, group in (("bulk", bulk), ("chunk", chunk), ("sparse", sparse)):
        for r in group:
            m = r["meta"]
            print(f"- {name}: job {m['job_id']}, {board(r)}, {m['gpu']}, cap {m['power_cap_w']:.0f} W, driver {m['driver']}, "
                  f"torch {m['torch']}, {m['nvcc']}, command `{m['command']}`")
    for r in bulk_old + chunk_old + sparse_old:
        m = r["meta"]
        what = ", ".join(r.get("methods") or sorted({x["method"] for x in r["measurements"]}))
        print(f"- not used (another source of fill.cu, {m['script_sha256']['reset_lab/fill.cu'][:12]}): "
              f"`{m['command']}`, job {m['job_id']} ({what})")
        if "cases" in r:
            cs = r["cases"]
            full = [med(row["us"]["seed"]) for raw in r["measurements"] if raw["method"] == "bf512"
                    for row in raw["rows"] if cs[row["case"]]["pct"] == 100 and cs[row["case"]]["role"] == "prefill"]
            one = [med(row["us"]["seed"]) - med(row["us"]["resident"]) for raw in r["measurements"]
                   if raw["method"] == "s2bf32" for row in raw["rows"] if cs[row["case"]]["pct"] is None]
            print(f"  bf512 rebuild of a full prefill batch {med(full):.0f} us; s2bf32 one line alone {med(one):.0f} us added")
        if "sizes" in r:
            one = [x for m in r["measurements"] for x in m["cells"].get("s2bf32/1", {}).get("alone", [])]
            print(f"  s2bf32 chunk of 1 slot alone {med(one):.0f} us")

    # ---------------------------------------------------------------- 1. honest generation
    meas = [m for r in bulk for m in r["measurements"]]
    methods = [k for k in NAMES if any(m["method"] == k for m in meas)]
    setup = {}
    for r in chunk:
        for m in r["measurements"]:
            for k, us in m.get("setup_us", {}).items():
                setup.setdefault(k, []).append(mem["kv"] / (us * 1e-6) / 1e9)
    rate = {}
    print("\n## 1. Honest generation on the GPU (measured): replay of the recorded reset sets, GB/s")
    print("| Generator | Prefill set | Decode set | Rounds | Whole pool (setup) | GPU share, prefill unit | "
          "GPU share, decode unit | Pool + pad at setup | SM clock (MHz) | Power (W) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in methods:
        pre = [m["GBps"] for m in meas if m["method"] == k and m["role"] == "prefill"]
        dec = [m["GBps"] for m in meas if m["method"] == k and m["role"] == "decode"]
        clk = [m["clocks"]["sm_mhz_median"] for m in meas if m["method"] == k and m["role"] == "prefill"]
        pw = [m["clocks"]["power_w_median"] for m in meas if m["method"] == k and m["role"] == "prefill"]
        rate[k] = dict(prefill=med(pre), decode=med(dec), setup=med(setup[k]) if k in setup else None)
        shares = [100 * work[r]["reset_bytes"] / work[r]["seconds"] / (rate[k][r] * 1e9) for r in ROLES]
        init = (mem["kv"] + mem["pad"]) / (rate[k]["setup"] * 1e9) if rate[k]["setup"] else None
        print(f"| {k}: {NAMES[k]} | {span(pre)} | {span(dec)} | {len(pre)} | "
              f"{span(setup[k]) if k in setup else '-'} | {shares[0]:.3f}% | {shares[1]:.4f}% | "
              f"{'%.2f s' % init if init else '-'} | {span(clk, '{:.0f}')} | {span(pw, '{:.0f}')} |")
    for role in ROLES:
        wl = [r["workloads"][role] for r in bulk][0]
        print(f"{role}: {wl['reset_steps']:,} steps with resets, {wl['bytes'] / wl['reset_steps'] / 1e6:,.0f} MB per "
              f"such step on average; {wl['runs']:,} runs of consecutive slots")
    print("GPU share: the unit's reset bytes per second of live time over the generator's rate on its set (for the "
          "host copy: the stream time of the copies, done by the copy engines, which the forward waits for).")

    # ---------------------------------------------------------------- 2. chunks and the reply
    print("\n## 2. Chunk latency and a challenge queued behind one chunk (measured), us")
    idle = [x for r in chunk for m in r["measurements"] for x in m["idle_us"]]
    idle_rounds = [med(m["idle_us"]) for r in chunk for m in r["measurements"]]
    T_h = med(idle) * 1e-6
    print(f"Challenge alone (lane128 + response root, high-priority stream): {span(idle_rounds)} us "
          f"(round medians; {len(idle)} replies)")
    cells = {}
    for r in chunk:
        for m in r["measurements"]:
            for key, o in m["cells"].items():
                c = cells.setdefault(key, dict(alone=[], excess=[], alone_all=[]))
                c["alone"].append(med(o["alone"]))
                c["excess"].append(med(b - a for a, b in zip(o["idle"], o["behind"], strict=True)))
                c["alone_all"] += o["alone"]
    sizes = sorted({int(k.split("/")[1]) for k in cells})
    gens = [k for k in NAMES if f"{k}/{sizes[0]}" in cells]
    print("| Generator | " + " | ".join(f"{n} slot{'s' if n > 1 else ''} ({size(n)})" for n in sizes)
          + " | Largest chunk with reply excess <= 100 us | <= 200 us |")
    print("|---|" + "---|" * (len(sizes) + 2))
    chunk_lat = {}
    for k in gens:
        cols, best = [], {100: None, 200: None}
        for n in sizes:
            c = cells[f"{k}/{n}"]
            cols.append(f"{med(c['alone']):.1f} / {med(c['excess']):+.1f}")
            for lim in best:
                if max(c["excess"]) <= lim:
                    best[lim] = n
        chunk_lat[k] = med(cells[f"{k}/1"]["alone"])
        print(f"| {k} | " + " | ".join(cols) + " | "
              + " | ".join(f"{best[l]} slots ({size(best[l])})" if best[l] else "none" for l in best) + " |")
    print("Each cell: chunk alone (from the host's enqueue, Python launch included) / reply time behind the chunk "
          "minus the challenge alone just before it (median over the rounds of the round medians of the paired "
          "differences). 'Largest chunk': the largest size whose excess stays within the limit in every round.")

    # ---------------------------------------------------------------- 3. cheater work
    t_read = T_h / N_READS
    print(f"\n## 3. The cheater's rebuild (measured kernels; counted DAG), honest time per read "
          f"t = T_h / reads = {t_read * 1e12:.1f} ps of the whole GPU")
    sp = {}
    for r in sparse:
        cases = r["cases"]
        for raw in r["measurements"]:
            k = raw["method"]
            d = sp.setdefault(k, dict(work={}, single={}, rounds={}))
            for row in raw["rows"]:
                info = cases[row["case"]]
                us = {name: med(v) for name, v in row["us"].items()}
                if info["pct"] == 100:
                    for name in us:
                        if name != "resident":
                            d["work"].setdefault(name, []).append((us[name] - us["resident"]) * 1e-6 / info["probes"])
                if info["pct"] is None:
                    for name in us:
                        if name != "resident":
                            d["single"].setdefault(name, []).append((us[name] - us["resident"]) * 1e-6)
                if info["pct"] in (1, 10, 100):
                    d["rounds"].setdefault((info["role"], info["pct"]), []).append(us["seed"])
    # best rates: compressions per second of the fastest honest butterfly, roots per second of s2bf32
    comp_rate = max(rate[k]["prefill"] * 1e9 / 64 * counts(k)["compress_cell"] for k in rate
                    if k in GEOMETRY and GEOMETRY[k][0] and not GEOMETRY[k][2])
    t_comp = 1 / comp_rate
    t_root = None
    if "s2bf32" in rate:
        c = counts("s2bf32")
        t_root = (64 / (rate["s2bf32"]["prefill"] * 1e9) - c["compress_cell"] * t_comp) / c["roots_cell"]
    print(f"Best honest rates (measured, prefill set): {comp_rate / 1e9:.1f} G compressions/s (whole GPU)"
          + (f"; S2-64 roots {1e-9 / t_root:.2f} G/s (s2bf32 less its compressions)" if t_root else ""))
    print("| Generator | Compressions / roots per line (counted) | Per line, measured kernel (ns of the whole GPU) | "
          "Omega, measured | Omega, counted at the best rates | Saved half-stage: per line (ns), Omega | "
          "One line alone (us added) | One round's filler reads rebuilt, prefill 1% / 10% / 100% dropped (us; honest "
          f"round {T_h / ROUNDS * 1e6:.2f} us) |")
    print("|---|---|---|---|---|---|---|---|")
    cheat = {}
    for k in [k for k in NAMES if k in sp]:
        c = counts(k)
        d = sp[k]
        w_meas = med(d["work"]["seed"])
        w_count = c["compress_line"] * t_comp + c["roots_line"] * (t_root or 0)
        lat = med(d["single"]["seed"])
        saved = med(d["work"]["saved"]) if "saved" in d["work"] else None
        cheat[k] = dict(w_meas=w_meas, w_count=w_count, lat=lat, saved=saved,
                        lat_saved=med(d["single"]["saved"]) if "saved" in d["single"] else None)
        rnd = " / ".join(f"{med(d['rounds'][('prefill', p)]):.1f}" for p in (1, 10, 100))
        print(f"| {k} | {c['compress_line']:,}" + (f" + {c['roots_line']:,} roots" if c["roots_line"] else "")
              + f" | {w_meas * 1e9:.2f} | {w_meas / t_read:.0f} | {w_count / t_read:.0f} | "
              + (f"{saved * 1e9:.2f}, {saved / t_read:.0f}" if saved else "-")
              + f" | {lat * 1e6:.1f} | {rnd} |")
    print("Per line: (rebuild - resident gather) / lines, batches of all first-round reads that hit filler "
          "(7 recorded masks per unit, 100% of the filler dropped); one line alone: the same for a batch of one.")

    # ---------------------------------------------------------------- 4. compressibility
    print("\n## 4. Compressibility of 16 MiB samples (sanity check): compressed / original")
    print("| Generator | zlib -6, physical order | zstd -3, physical order | zlib -6, slot order | zstd -3, slot order "
          "| Repeated 128-B lines |")
    print("|---|---|---|---|---|---|")
    for r in sparse[:1]:
        for k, s in r["compression"].items():
            p, q = s["physical"], s["slot"]
            print(f"| {k} | {p['zlib6'] / p['sample']:.5f} | {p['zstd3'] / p['sample']:.5f} | "
                  f"{q['zlib6'] / q['sample']:.5f} | {q['zstd3'] / q['sample']:.5f} | "
                  f"{p['duplicates']} / {q['duplicates']} |")

    # ---------------------------------------------------------------- 5. undetected memory
    print(f"\n## 5. Memory a cheater frees undetected, % of the challenged layout (estimate; T_h = {T_h * 1e3:.3f} "
          f"ms measured here)")
    print("Rebuild after the nonce: s <= (D - 1) T_h min(R, BW) / M, R = the generator's whole-pool rate (measured), "
          "full drop (f = 1). On demand: answer = T_h + max(0, reads s w - phi T_h) + kappa kmax lat (KV referees' "
          "model), w per hit: strong = counted at the best measured rates, central and weak = the measured kernel; "
          "strong and central rebuild a hit block whole when that is cheaper, cached in 80 MB of unchallenged room. "
          f"Capped at the filler's share (prefill unit {100 * work['prefill']['filler_share']:.1f}%, decode unit "
          f"{100 * work['decode']['filler_share']:.1f}%). Host offload floor for comparison: {HOST_FLOOR}%.")
    hdr = ["Generator"]
    for D in DEADLINES:
        hdr += [f"after nonce, {D:.2f} T_h"] + [f"on demand {p}, {D:.2f} T_h" for p in PROFILES]
    print("| " + " | ".join(hdr) + " |")
    print("|---" * len(hdr) + "|")
    def on_demand(k, D, prof, scratch=SCRATCH):
        """Largest dropped share s whose modelled answer stays within D T_h (bisection on log s)."""
        c, p = counts(k), PROFILES[prof]
        lam = c["block_bytes"] / LINE * rho
        R = rate[k]["setup"] * 1e9 if rate[k]["setup"] else rate[k]["prefill"] * 1e9
        cached = c["block_bytes"] / R * (1 - math.exp(-lam)) / lam
        w0 = cheat[k]["w_count"] if prof == "strong" else cheat[k]["w_meas"]
        lat = cheat[k]["lat"]

        def answer(s):
            w = w0
            if p["cache"] and c["block_bytes"] > LINE and cached < w0:
                need = s * M * (1 - math.exp(-lam))
                frac = min(1.0, scratch / need) if need > 0 else 1.0
                w = frac * cached + (1 - frac) * w0
            mu = ROUNDS * (1 - (1 - s) ** READS)
            return T_h + max(0.0, N_READS * s * w - p["phi"] * T_h) + p["kappa"] * poisson_max(mu, LANES) * lat

        lo, hi = 1e-8, 1.0
        if answer(hi) <= D * T_h:
            return hi
        if answer(lo) > D * T_h:
            return 0.0
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if answer(mid) <= D * T_h else (lo, mid)
        return lo

    def after(k, D):
        R = rate[k]["setup"] * 1e9 if rate[k]["setup"] else rate[k]["prefill"] * 1e9
        return (D - 1) * T_h * min(R, BW) / M

    result = {}
    order = [k for k in NAMES if k in cheat]
    for k in order:
        cells_out = []
        for D in DEADLINES:
            cells_out.append(f"{100 * after(k, D):.3f}")
            for prof in PROFILES:
                s = on_demand(k, D, prof)
                result[(k, D, prof)] = max(after(k, D), s)
                cells_out.append(f"{100 * s:.3f}")
        print(f"| {k} | " + " | ".join(cells_out) + " |")
    print("\nThe larger of the two cheaters, capped at the filler's share, % of the layout:")
    print("| Generator | " + " | ".join(f"{D:.2f} T_h, {p}" for D in DEADLINES for p in PROFILES) + " |")
    print("|---" * (1 + len(DEADLINES) * len(PROFILES)) + "|")
    for k in order:
        cap = work["prefill"]["filler_share"]
        print(f"| {k} | " + " | ".join(f"{100 * min(cap, result[(k, D, p)]):.3f}" for D in DEADLINES
                                       for p in PROFILES) + " |")
    print(f"(Capped at the prefill unit's filler share; the decode unit's cap is "
          f"{100 * work['decode']['filler_share']:.1f}%.)")
    room = mem["remainder"]
    print(f"\nSensitivity, strong profile on demand: caching room 80 MB (above) against the live demo's whole "
          f"uncovered remainder ({room / 1e9:.2f} GB, setup_memory of the matched rows), % of the layout")
    print("| Generator | " + " | ".join(f"{D:.2f} T_h, 80 MB | {D:.2f} T_h, {room / 1e9:.1f} GB" for D in DEADLINES) + " |")
    print("|---" * (1 + 2 * len(DEADLINES)) + "|")
    for k in order:
        print(f"| {k} | " + " | ".join(f"{100 * on_demand(k, D, 'strong'):.3f} | {100 * on_demand(k, D, 'strong', room):.3f}"
                                       for D in DEADLINES) + " |")

    # ---------------------------------------------------------------- 6. summary
    print("\n## 6. Summary per generator")
    print("| Generator | Honest rate, prefill set (GB/s) | GPU share prefill / decode unit | Chunk of 1 slot alone / "
          "reply excess (us) | Largest chunk, excess <= 100 us | Rebuild after the nonce (GB/s, whole pool) | "
          "Omega: one line from the seed (counted / measured kernel) | Omega with first-hit caching (strong) | "
          "Undetected at 1.10 T_h, weak-strong (%) | at 1.30 T_h (%) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in [x for x in NAMES if x in rate]:
        row = [k, f"{rate[k]['prefill']:.1f}",
               " / ".join(f"{100 * work[r]['reset_bytes'] / work[r]['seconds'] / (rate[k][r] * 1e9):.3f}%"
                          for r in ROLES)]
        ch = cells.get(f"{k}/1")
        if ch:
            lim = max((n for n in sizes if max(cells[f"{k}/{n}"]["excess"]) <= 100), default=None)
            row += [f"{med(ch['alone']):.0f} / {med(ch['excess']):+.0f}", f"{lim} slots ({size(lim)})" if lim else "none"]
        else:
            row += ["-", "-"]
        row.append(f"{rate[k]['setup']:.0f}" if rate[k]["setup"] else "-")
        if k in cheat:
            c = counts(k)
            lam = c["block_bytes"] / LINE * rho
            cached = c["block_bytes"] / (rate[k]["setup"] * 1e9) * (1 - math.exp(-lam)) / lam
            w = min(cheat[k]["w_count"], cached) if c["block_bytes"] > LINE else cheat[k]["w_count"]
            cap = work["prefill"]["filler_share"]
            row += [f"{cheat[k]['w_count'] / t_read:.0f} / {cheat[k]['w_meas'] / t_read:.0f}", f"{w / t_read:.0f}"]
            row += [" - ".join(f"{100 * min(cap, result[(k, D, p)]):.3f}" for p in ("weak", "strong"))
                    for D in DEADLINES]
        else:
            row += ["-"] * 4
        print("| " + " | ".join(row) + " |")

    print("\nReads per block per challenge (lambda = lines per block x share of the layout read): "
          + ", ".join(f"{k} {counts(k)['block_bytes'] / LINE * rho:.2f}" for k in order if counts(k)["block_bytes"] > LINE))
    if "bf512" in rate:
        n = 64
        t_chunk = n * 64 * 2048 / (rate["bf512"]["prefill"] * 1e9) * 1e6
        wl = [r["workloads"]["prefill"] for r in bulk][0]
        per_step = wl["bytes"] / wl["reset_steps"] / (n * 64 * 2048)
        print(f"bf512 in chunks of {n} slots: {t_chunk:.1f} us of generation per chunk at the prefill-set rate; "
              f"{per_step:.0f} chunks per average prefill reset step; a gate per chunk at {GATE_US[0]}-{GATE_US[1]} us "
              f"(cited) adds {100 * GATE_US[0] / t_chunk:.1f}-{100 * GATE_US[1] / t_chunk:.1f}% to the reset time "
              f"(estimate)")

    # ---------------------------------------------------------------- 7. per board
    boards = sorted({board(r) for r in bulk + chunk + sparse})
    if len(boards) > 1:
        print("\n## 7. Cross-check by board (medians over each board's rounds; the tables above pool both)")
        print("| Board | Challenge alone (us) | " + " | ".join(f"{k} prefill set / whole pool (GB/s)" for k in methods
                                                         if k != "pcie") + " | bf512 per line, kernel (ns) |")
        print("|---" * (3 + len([k for k in methods if k != "pcie"])) + "|")
        for b in boards:
            ids = [med(m["idle_us"]) for r in chunk if board(r) == b for m in r["measurements"]]
            cols = []
            for k in [k for k in methods if k != "pcie"]:
                pre = [m["GBps"] for r in bulk if board(r) == b for m in r["measurements"]
                       if m["method"] == k and m["role"] == "prefill"]
                st = [mem["kv"] / (m["setup_us"][k] * 1e-6) / 1e9 for r in chunk if board(r) == b
                      for m in r["measurements"] if k in m.get("setup_us", {})]
                cols.append(f"{med(pre):.1f} / {med(st):.1f}" if pre and st else "-")
            line = [(row["us"]["seed"], row["us"]["resident"], r["cases"][row["case"]]["probes"])
                    for r in sparse if board(r) == b for raw in r["measurements"] if raw["method"] == "bf512"
                    for row in raw["rows"] if r["cases"][row["case"]]["pct"] == 100]
            per = med((med(a) - med(c)) * 1e3 / n for a, c, n in line) if line else float("nan")
            print(f"| {b} | {med(ids):.1f} | " + " | ".join(cols) + f" | {per:.1f} |" if ids else f"| {b} | - |")

    # ---------------------------------------------------------------- 8. bound on the cheater's rebuild
    bound(T_h, t_read, rho, M, rate, sparse)


# BLAKE3's compression: 7 rounds of 8 mixing functions G. One G is 12 integer operations (two three-input additions,
# two two-input additions, four XORs, four rotations: IADD3, IADD3, LOP3, PRMT or SHF ...), each depending on the one
# before; a round runs the column Gs, then the diagonal Gs on their outputs. Counted from the BLAKE3 specification.
B3_ROUNDS, B3_G, B3_OPS_PER_G = 7, 8, 12
B3_OPS = B3_ROUNDS * B3_G * B3_OPS_PER_G          # 672 instructions per compression, the output XORs not counted
B3_CHAIN = B3_ROUNDS * 2 * B3_OPS_PER_G           # 168 instructions in a dependent chain per compression
ISSUE_PEAK = 4 * 32                               # instructions per SM per clock: 4 schedulers x 32 lanes (H100)
CONSTANTS = STUDY.parent / "incompressible_encodings/nvl_constants/results"


def bound(T_h, t_read, rho, M, rate, sparse):
    """A bound on the cheater's rebuild for the BLAKE3-only generators (AGENTS.md rule 6: peak rates, every
    operation counted). Assumption: a compression's output cannot be had without computing it from its inputs (no
    shortcut through BLAKE3, the standard assumption); stored outputs do not help (a compression is not inverted)."""
    const = [json.loads(p.read_text()) for p in sorted(CONSTANTS.glob("item1_int_*.json"))]
    sms = {c["meta"]["sm_count"] for c in const}
    lat = min(r["latency"]["cycles_per_op"]["median"] for c in const for r in c["rows"]
              if r.get("op") in ("LOP3", "IADD3", "SHF", "PRMT"))
    def per_clk(r):
        v = r["single"]["per_sm_per_clk"]
        return v["median"] if isinstance(v, dict) else v
    issue_meas = max(per_clk(r) for c in const for r in c["rows"] if r.get("op") in ("LOP3", "IADD3", "SHF", "PRMT"))
    clock = max(r["meta"]["sm_clock_max_mhz"] for r in sparse) * 1e6
    assert len(sms) == 1
    sm = sms.pop()
    comp_max = ISSUE_PEAK * sm * clock / B3_OPS
    level = B3_CHAIN * lat / clock
    print(f"\n## 8. Bound on the cheater's rebuild (BLAKE3-only generators; assumption: no shortcut through BLAKE3's "
          f"compression)")
    print(f"Peak: {ISSUE_PEAK} instructions per SM per clock x {sm} SMs x {clock / 1e6:.0f} MHz (the rows' maximum SM "
          f"clock) / {B3_OPS} instructions per compression = {comp_max / 1e9:.1f} G compressions/s, the whole GPU"
          + (f" (measured integer issue: {issue_meas:.1f} per SM per clock, incompressible_encodings/nvl_constants)"
             if issue_meas else "")
          + f". Latency floor: {B3_CHAIN} dependent instructions per compression x {lat:.2f} cycles (measured, "
          f"nvl_constants) = {level * 1e6:.3f} us per level of a rebuild. Honest read t = {t_read * 1e12:.1f} ps; "
          f"honest round {T_h / ROUNDS * 1e6:.2f} us; the challenge reads at {N_READS * LINE / T_h / 1e12:.2f} TB/s.")
    print("| Generator | One line from the seed: compressions, ns of the whole GPU, x the honest read | Whole block "
          "per read (reads per block): compressions, x the honest read | Levels in order, latency floor per line (us) "
          "| Whole-GPU rate (GB/s) | Rebuilt after the nonce, % of the layout, 1.10 / 1.30 T_h |")
    print("|---|---|---|---|---|---|")
    for k in [k for k in NAMES if k in GEOMETRY and not GEOMETRY[k][2] and k in rate]:
        L, P, _ = GEOMETRY[k]
        c = counts(k)
        line = c["compress_line"] / comp_max
        cells = c["block_bytes"] // 64
        lam = c["block_bytes"] / LINE * rho
        block = cells * c["compress_cell"] / max(lam, 1.0)
        per_read = min(c["compress_line"], block) if c["block_bytes"] > LINE else c["compress_line"]
        levels = 1 + P * L
        R = 64 * comp_max / c["compress_cell"]
        holes = " / ".join(f"{100 * (D - 1) * T_h * min(R, BW) / M:.3f}" for D in DEADLINES)
        print(f"| {k} | {c['compress_line']:,}, {line * 1e9:.1f}, {line / t_read:.0f} | "
              + (f"{per_read:,.0f} ({lam:.1f}), {per_read / comp_max / t_read:.0f}" if c["block_bytes"] > LINE else "-")
              + f" | {levels}, {levels * level * 1e6:.2f} | {R / 1e9:.0f} | {holes} |")
    print("A bound in the sense of AGENTS.md rule 6: peak issue rate, every compression of the rebuild counted, no "
          "memory traffic charged. What it rests on: no shortcut through BLAKE3; and no partial-storage strategy "
          "better than dropping whole blocks (keeping half a middle stage is measured in section 3; others are not "
          "excluded).")


if __name__ == "__main__":
    main()
