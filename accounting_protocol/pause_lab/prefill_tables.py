"""Long-prefill tables from the paired rounds, raw pauses and independent CUDA traces."""
from datetime import datetime, timezone

import numpy as np


SHAPES = ((24576, 8192), (32768, 8184), (32768, 8192))
PLANS = ["layer", "kernel+q32", *[f"{g}+e8+q32{k}" for k in ("", "kv2", "kv4") for g in ("g4", "g8", "i")]]
REUSE = {
    "sweep_prefill_24576.json": ("layer", "g8+e8+q32", "i+e8+q32"),
    "sweep_prefill_24576_kv.json": ("g8+e8+q32kv4", "i+e8+q32kv2", "i+e8+q32kv4"),
}


def describe_job(meta):
    assert not meta["files_changed_during_run"]
    return (f"{meta['job_id']} on {meta['board']}, {meta['gpu']}, {meta['power_cap_w']:.0f} W limit, "
            f"driver {meta['driver']}, torch {meta['torch']}, vLLM {meta['vllm']}. "
            f"Command `{meta['command']}`.")


def spread(xs, digits=2, sign=False):
    a, b, c = np.percentile(xs, [25, 50, 75])
    fmt = ("+" if sign else "") + f".{digits}f"
    return f"{b:{fmt}} [{a:{fmt}}, {c:{fmt}}]"


def cost(c):
    return spread((np.asarray(c["ratios"]) - 1) * 100, sign=True)


def pause(c):
    if not c.get("pause_us"):
        return "–"
    p = c["pause_us"]
    return " / ".join(f"{x:,.0f}" for x in np.percentile(p, [50, 99, 100])) + f" ({len(p)})"


def merged(load, graph):
    """Reuse the original principal run for i+e8+q32. Its key-range follow-up also timed that option."""
    cfg = dict(graph["configs"])
    if (graph["prefix"], graph["tokens"]) == SHAPES[0]:
        for filename, names in REUSE.items():
            src = load(filename)
            assert all(src[k] == graph[k] for k in ("tokens", "prefix", "layers_per_forward"))
            assert not set(names).intersection(cfg)
            cfg.update({k: src["configs"][k] for k in names})
    return cfg


def verify(row):
    """Check all four times in every ABBA round, including the pairing order."""
    import random
    cfgs = row["configs"]
    rounds = row["rounds"]
    baseline = iter(cfgs["none"]["fwd_ms"])
    for seed in (100, 200):
        for i in range(rounds // 2):
            order = [k for k in cfgs if k != "none"]
            random.Random(seed + i).shuffle(order)
            for k in order:
                idx = i + (rounds // 2 if seed == 200 else 0)
                c = cfgs[k]
                t = c["fwd_ms"]
                assert len(t) == 2 * rounds and len(c["ratios"]) == rounds
                assert (t[2 * idx] + t[2 * idx + 1]) / (next(baseline) + next(baseline)) == c["ratios"][idx]
    assert next(baseline, None) is None
    for name, c in cfgs.items():
        assert min(c["fwd_ms"]) > 0
        if "pause_us" in c:
            n = len(c["pause_us"])
            assert n == len(c["gate_ids"]) and n + c["skipped"] == row["trials"]
            assert min(c["pause_us"]) > 0
            if "held_us" in c:
                assert min(c["held_us"]) >= row["hold_us"] and len(c["held_us"]) == n
        if "enqueue_ms" in c:
            assert len(c["enqueue_ms"]) == len(c["fwd_ms"])


def grid(graph, eager, names):
    print("| Plan | Graph Δ% | Graph pause, µs (n) | Eager Δ% | Eager pause, µs (n) |")
    print("|---|---:|---:|---:|---:|")
    for name in [*names, "none2"]:
        g, e = graph[name], eager[name]
        assert all(g[k] == e[k] for k in ("gemm", "attn", "gates"))
        print(f"| `{name}` | {cost(g)} | {pause(g)} | {cost(e)} | {pause(e)} |")


def gap_blocks(custom, stock, paired):
    """Compare the same estimators as grid(), with timing blocks kept separate when resampling."""
    i, g = (np.array(c["ratios"]).reshape(2, -1) * 100 for c in (custom, stock))
    rng = np.random.default_rng(1284)

    def indices(x):
        return rng.integers(x.shape[1], size=(10000, 2, x.shape[1]))

    a = indices(i)
    if paired:
        assert i.shape == g.shape
    b = a if paired else indices(g)
    half = np.arange(2)[:, None]
    samples = np.median(i[half, a], axis=(1, 2)) - np.median(g[half, b], axis=(1, 2))
    return (*tuple(np.median(i, axis=1) - np.median(g, axis=1)),
            np.median(i) - np.median(g), *np.percentile(samples, [2.5, 97.5]))


def gemm_waits(data):
    """Positions immediately following a whole GEMM are unique in kernel+q32."""
    from collections import Counter

    labels = {2: "QKV", 202: "output", 204: "gate-up", 206: "down"}
    print("### Why a gate after each kernel is insufficient\n")
    print("For `kernel+q32`, attribute each observed wait of at least 1 ms to the operation before the "
          "reporting gate. Counts include time for the host to notice the report. The final column repeats "
          "the threshold check for the stock `g4+e8+q32` plan.\n")
    print("| Context | Mode | At least 1 ms / parks | QKV | Output | Gate-up | Down | Other | Longest after "
          "| `g4` at least 1 ms / parks |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
    total = slow = 0
    for ctx, graph, eager, _ in data:
        for mode, cfg in (("graph", graph), ("eager", eager)):
            c = cfg["kernel+q32"]
            times = c["pause_us"]
            ids = [gate % 1000 for gate in c["gate_ids"]]
            counts = Counter(k for us, k in zip(times, ids, strict=True) if us >= 1000)
            longest = labels.get(ids[np.argmax(times)], "other")
            other = sum(v for k, v in counts.items() if k not in labels)
            by_op = " | ".join(str(counts[k]) for k in labels)
            stock = cfg["g4+e8+q32"]["pause_us"]
            n = sum(us >= 1000 for us in stock)
            print(f"| {ctx:,} | {mode} | {sum(counts.values())} / {len(times)} | {by_op} | {other} | "
                  f"{longest} | {n} / {len(stock)} |")
            total += len(stock)
            slow += n
    print(f"\nAcross these shapes and modes, {slow} of {total:,} observed `g4+e8+q32` parks took at least "
          "1 ms. These trials sample different workloads and do not establish a deadline.\n")


def rankings(data):
    print("### Did the cost ranking change during the run?\n")
    print("Difference in median added time, in percentage points, for `i+e8+q32` minus the same plan "
          "with stock pieces. A negative value favors `i`. The timing blocks bracket the pause trials. "
          "The last column gives the pooled difference and a descriptive 95% bootstrap interval "
          "from 10,000 resamples of rounds within each block. Plans in one job share the resampled rounds. "
          "Separate jobs use independent samples, so that interval misses any systematic drift between jobs.\n")
    print("| Context | Mode | Stock | Same job | Before | After | Pooled [interval] |")
    print("|---:|---|---|---|---:|---:|---:|")
    for ctx, graph, eager, _ in data:
        for launch, cfg in (("graph", graph), ("eager", eager)):
            for stock in ("g4", "g8"):
                paired = not (ctx == sum(SHAPES[0]) and launch == "graph" and stock == "g4")
                pre, post, d, lo, hi = gap_blocks(cfg["i+e8+q32"], cfg[stock + "+e8+q32"], paired)
                print(f"| {ctx:,} | {launch} | `{stock}` | {'yes' if paired else 'no'} | {pre:+.2f} | "
                      f"{post:+.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    print()


def after_release(c):
    """Count launchers still submitting when the native observer released the gate."""
    times = (c[k] for k in ("parked_enqueue_us", "trigger_us", "pause_us", "held_us"))
    n = sum(last > request + wait + hold for last, request, wait, hold in zip(*times, strict=True))
    return f"{n} / {len(c['pause_us'])}"


def launches(graph, eager, trace, layers):
    print("\nTime in ms. GPU columns are median per layer. CPU time is median [quartiles] to enqueue the "
          "first eager layer on an empty stream, then the median per layer through the last launch. "
          "After release counts eager trials in which enqueue returned after gate release, out of "
          "observed parks. This includes time submitting the rest of the forward. The final columns come "
          "from separate eager traces. They count calls that **started** after "
          "the preceding GPU operation ended and the longest such delay.\n")
    print("| Plan | GPU graph | GPU eager | CPU first | CPU all / layers | After release | Ops / layer "
          "| Late / matched | Max late, µs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in ["none", *PLANS[1:], "g4+e8", "i+e8"]:
        e = eager[n]
        t = trace["configs"][n]
        late = [x for trial in t for x in trial["late_us"]]
        count = sum(x["ops"] - 1 - x["unpaired"] for x in t)
        ops = np.median([x["ops"] / trace["layers"] for x in t])
        print(f"| `{n}` | {graph[n]['per_layer_ms_median']:.3f} | {e['per_layer_ms_median']:.3f} | "
              f"{spread(e['first_layer_enqueue_ms'])} | {np.median(e['enqueue_ms']) / layers:.2f} | "
              f"{after_release(e) if n != 'none' else '–'} | {ops:.0f} | {len(late)} / {count:,} | "
              f"{max(late, default=0):.2f} |")
    records = [x for ts in trace["configs"].values() for x in ts]
    overlaps = [gap for x in records for gap in x["overlap_gaps_us"]]
    print(f"\n{trace['rounds']} traces per plan of {trace['layers']} layers. "
          f"{sum(x['unpaired'] for x in records):,} unmatched transitions. "
          f"At {len(overlaps):,} transitions the previous GPU operation ended during the next CUDA API call "
          f"(largest gap {max(overlaps, default=0):.2f} µs). The longest gap between consecutive operations, "
          f"including device scheduling, was {max(x['max_gap_us'] for x in records):.2f} µs.\n")


def ordered_trace(row):
    """Only allow complete, physically plausible traces into the statistics."""
    assert set(row["configs"]) == {"none", *PLANS[1:], "g4+e8", "i+e8"}
    events = []
    for k, trials in row["configs"].items():
        assert len(trials) == row["rounds"]
        assert len({(t["ops"], t["gates"]) for t in trials}) == 1
        expected = 1 if "+q32" not in k else 32 * (int(k[-1]) if "kv" in k else 1)
        for t in trials:
            assert len(t["fa_us"]) == row["layers"] * expected and min(t["fa_us"]) > 0
            assert sum(t["fa_us"]) <= t["span_us"] <= t["wall_ms"] * 1000
            assert 0 <= t["unpaired"] < t["ops"] - 1
            assert sum(t["late_us"]) <= t["gaps_us"] <= t["span_us"]
            events.append((t["start_utc_ns"], k, t))
    assert len(set(time for time, _, _ in events)) == len(events)
    return sorted(events)


def trace_gaps(traces, load):
    print("### Did eager submission leave the GPU waiting?\n")
    print("The original traces used the same plan order at each context. The shuffled check changed the "
          "order. The by-round check kept the original order and restarted profiling between rounds. "
          "Each row counts late calls over matched transitions. The percentage is the sum of those "
          "delays divided by the sum of the GPU spans. The last columns locate the longest late call by forward "
          "number and the UTC start of that forward. All times include profiling overhead.\n")
    print("| Context | Trace | Late / matched | % of span | Max late, µs | Max GPU gap, µs | Plan | Forward | UTC start |")
    print("|---:|---|---:|---:|---:|---:|---|---:|---|")
    original_order = None
    for label, row in traces:
        events = ordered_trace(row)
        order = [k for _, k, _ in events]
        if original_order is None:
            original_order = order
        assert (order != original_order) == (label == "shuffled")
        samples = [t for _, _, t in events]
        longest = [max(t["late_us"], default=0) for t in samples]
        i = int(np.argmax(longest))
        start, name, _ = events[i]
        utc = datetime.fromtimestamp(start / 1e9, timezone.utc).isoformat(timespec="milliseconds")
        n = sum(t["ops"] - 1 - t["unpaired"] for t in samples)
        late = [x for t in samples for x in t["late_us"]]
        frac = sum(late) / sum(t["span_us"] for t in samples)
        maximum = f"`{name}` | {i + 1} / {len(events)} | {utc}" if late else "– | – | –"
        print(f"| {row['prefix'] + row['tokens']:,} | {label} | {len(late)} / {n:,} | {frac:.4%} | "
              f"{longest[i]:,.2f} | {max(t['max_gap_us'] for t in samples):,.2f} | {maximum} |")
    print()
    invalid = load("long_trace_blocks.json")
    if invalid:
        samples = [t for trials in invalid["configs"].values() for t in trials]
        bad = sum(t["span_us"] == 0 for t in samples)
        assert bad
        print(f"**Retracted.** Job {invalid['meta']['job_id']} (`long_trace_blocks.json`) saved all traces "
              f"after the last profiler stopped. {bad} of {len(samples)} forwards had zero GPU duration. "
              "That job is excluded throughout. The corrected script saves each round immediately and "
              "rejects empty spans and zero-duration attention kernels.\n")


def checks(rows, load):
    print("### Correctness of the long-prefill runs\n")
    print("Against eager uncut, the first layer’s attention and the hidden, residual and new KV bytes after "
          "two layers. Key-range columns give the largest absolute difference across those plans. "
          "The final columns count actual parks followed by a byte match against the same plan unpaused, "
          "out of all requests. A late request may miss the last gate.\n")
    print("| Context | Set | No key ranges, exact | Key plans | Attention Δ (ref max) | Hidden Δ (ref max) | Graph | Eager |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|")
    total = observed = 0
    for title, row in rows:
        opts = {k: v for k, v in row["options"].items() if k != "none"}
        assert not row["failed"]
        assert all(v["finite"] and v["same_attention_plan"] and v["graph_same_as_eager"] and v["eager_same_as_eager"]
                   for v in opts.values())
        keys = [v for k, v in opts.items() if "kv" in k]
        exact = [all(v["identical"].values()) for k, v in opts.items() if "kv" not in k]
        assert all(exact)
        counts = []
        for mode in ("graph", "eager"):
            trials = [r for v in opts.values() for r in v["pauses"][mode]]
            assert all(r["identical"] for r in trials)
            assert all(any(r["gate_id"] >= 0 for r in v["pauses"][mode]) for v in opts.values())
            n = sum(r["gate_id"] >= 0 for r in trials)
            counts.append(f"{n} / {len(trials)}")
            observed += n
            total += len(trials)
        print(f"| {row['contexts'][0]:,} | {title} | {sum(exact)} / {len(exact)} | {len(keys)} | "
              f"{max(v['att_max_abs_diff'] for v in keys):.5g} ({row['att_max_abs']:.4g}) | "
              f"{max(v['hidden_max_abs_diff'] for v in keys):.4g} ({row['hidden_max_abs']:.4g}) | "
              f"{counts[0]} | {counts[1]} |")
    base = load("check_kv.json")["units"]["prefill-24576"]["options"]
    old = [v for k, v in base.items() if k != "none"]
    old_a = [v["att_max_abs_diff"] / v["att_max_abs"] for v in old]
    old_x = [v["x_max_diff_rel_to_max"] for v in old]
    a, x, shared = [], [], []
    for label, row in rows:
        if label == "grid":
            for k, v in row["options"].items():
                if "kv" in k:
                    a.append(v["att_max_abs_diff"] / row["att_max_abs"])
                    x.append(v["hidden_max_abs_diff"] / row["hidden_max_abs"])
                    if (row["prefix"], row["tokens"]) == SHAPES[0] and k in base:
                        shared.append(v["att_max_abs_diff"] == base[k]["att_max_abs_diff"] and
                                      v["hidden_max_abs_diff"] == base[k]["x_max_abs_diff"])
    print(f"\nKey-range maximum differences as fractions of the uncut peak across the grids were "
          f"{min(a):.2%}–{max(a):.2%} for attention and {min(x):.2%}–{max(x):.2%} for hidden. "
          f"The earlier §2b run at a nonempty prefix gave {min(old_a):.2%}–{max(old_a):.2%} and "
          f"{min(old_x):.2%}–{max(old_x):.2%}. Its largest absolute attention difference was "
          f"{max(v['att_max_abs_diff'] for v in old):.5g}.")
    if shared:
        print(f"At the same prefix both absolute maxima matched the earlier measurements for "
              f"{sum(shared)} of {len(shared)} shared key-range plans.")
    print("\nEvery graph replay matched its eager plan. Changing only the GEMM plan preserved all bytes at a "
          f"fixed attention partition. All {total} requests matched the unpaused output, including "
          f"{observed} actual parks. Every plan tested with requests parked in each mode.\n")
    print("Independent spot check on the first layer, using the uncut FP8 inputs. The CPU restores logical "
          "key order and computes causal attention in FP64 for the first and last query, both sides of the "
          "first and last chunk boundaries and one head per KV group. RMS errors are relative to the sampled "
          "reference RMS. The key column gives the range over all key plans. Maxima are absolute errors.\n")
    print("| Context | Set | Rows × heads | Uncut RMS error | Keys RMS error | Max uncut / keys |")
    print("|---:|---|---:|---:|---:|---:|")
    for label, row in rows:
        ref = row["cpu_reference"]
        keys = [v for k, v in row["options"].items() if "kv" in k]
        uncut = row["options"]["none"]
        rms = [v["sample_rms_diff"] / ref["rms"] for v in keys]
        print(f"| {row['contexts'][0]:,} | {label} | {len(ref['rows'])} × {len(ref['heads'])} | "
              f"{uncut['sample_rms_diff'] / ref['rms']:.2%} | {min(rms):.2%}–{max(rms):.2%} | "
              f"{uncut['sample_max_diff']:.5g} / {max(v['sample_max_diff'] for v in keys):.5g} |")
    print()


def q32_residuals(cfg):
    """Only for the q32 single-range plans. Positions 101–131 and 0 immediately follow FA3."""
    assert tuple(cfg["attn"]) == ("q", 32) and cfg["gates"] == "piece"
    ids = np.asarray(cfg["gate_ids"]) % 1000
    fa = (ids == 0) | ((101 <= ids) & (ids <= 131))
    delay = np.asarray(cfg["pause_us"])
    return delay[fa], delay[~fa]


def waves(trace):
    """Single-range query cuts only, one slowest FA3 kernel per measured layer."""
    return [max(xs) for k, trials in trace["configs"].items() if k.endswith("+q32")
            for t in trials for xs in np.array(t["fa_us"]).reshape(trace["layers"], -1)]


def estimates(data):
    print("### Stopping FA3 at tile boundaries (estimate only)\n")
    print("The measured cost controls keep attention whole and cut only the GEMMs and elementwise work. "
          "They estimate the always-paid layer cost **if** checking the stop word and dispatching a no-op "
          "resume have negligible cost. FA3 share is its measured fraction of the uncut eager GPU span. "
          "The time of the longest query chunk in each profiled layer estimates a full tile’s drain time. "
          "The last column reports median / max of these layer maxima across the single-range query cuts.\n")
    print("| Context | Graph Δ% g4+e8 | Graph Δ% i+e8 | Eager Δ% g4+e8 | Eager Δ% i+e8 | FA3 share | Wave, µs |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for ctx, graph, eager, trace in data:
        ts = trace["configs"]
        frac = np.median([sum(x["fa_us"]) / x["span_us"] for x in ts["none"]])
        maxima = waves(trace)
        print(f"| {ctx:,} | {cost(graph['g4+e8'])} | {cost(graph['i+e8'])} | {cost(eager['g4+e8'])} | "
              f"{cost(eager['i+e8'])} | {frac:.1%} | {np.median(maxima):.0f} / {max(maxima):.0f} |")
    print("\nCheck against measured `q32` parks with one key range. The gate immediately following each "
          "FA3 launch identifies requests during attention, up to the time taken by the gate itself. "
          "The other requests give a check on how much the remaining kernels could delay a park. "
          "The estimated worst wait takes the larger of the slowest profiled wave above and the largest "
          "observed wait outside attention for each plan. It assumes one outstanding tile per worker and "
          "negligible stop overhead. Values are graph / eager in µs. These are sample maxima and estimates, "
          "with no worst-case guarantee.\n")
    print("| Context | `g4` attention | `g4` other | `g4` estimate | `i` attention | `i` other | `i` estimate |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for ctx, graph, eager, trace in data:
        wave = max(waves(trace))
        cells = []
        for g in ("g4", "i"):
            fa, other = zip(*(q32_residuals(c[g + "+e8+q32"]) for c in (graph, eager)))
            for samples in (fa, other):
                cells.append(" / ".join(f"{max(x):.0f}" if len(x) else "–" for x in samples))
            cells.append(" / ".join(f"{max(wave, max(x)):.0f}" if len(x) else "–" for x in other))
        print(f"| {ctx:,} | " + " | ".join(cells) + " |")
    print("\nEstimated room for a stop check on eager launches. Saving is the difference of the two measured "
          "median layer costs with and without query cuts. Dividing by the uncut FA3 fraction estimates how "
          "much extra time FA3, the gate and the empty resume could take together before losing that saving, "
          "relative to whole FA3. This assumes unchanged time outside attention.\n")
    print("| Context | Saved points, `g4` | Allowance, `g4` | Saved points, `i` | Allowance, `i` |")
    print("|---:|---:|---:|---:|---:|")
    for ctx, _, eager, trace in data:
        frac = np.median([sum(x["fa_us"]) / x["span_us"] for x in trace["configs"]["none"]])
        cells = []
        for g in ("g4", "i"):
            saved = np.median(eager[g + "+e8+q32"]["ratios"]) - np.median(eager[g + "+e8"]["ratios"])
            cells.extend((f"{100 * saved:.2f}", f"{saved / frac:.1%}"))
        print(f"| {ctx:,} | " + " | ".join(cells) + " |")
    print()


def jobs(records):
    first = records[0][1]["meta"]
    print("### Long-prefill jobs\n")
    print(f"{first['gpu']}, {first['board']}, {first['power_cap_w']:.0f} W limit, driver {first['driver']}, "
          f"torch {first['torch']}, vLLM {first['vllm']}. The clock and power are medians.\n")
    print("| Context | Measurement | Job | SM MHz | W |")
    print("|---:|---|---|---:|---:|")
    stalls = []
    for label, row in records:
        meta = row["meta"]
        assert not meta["files_changed_during_run"]
        assert all(meta[k] == first[k] for k in ("gpu", "board", "power_cap_w", "torch", "driver", "vllm"))
        clocks = row.get("clocks")
        clk = f"{clocks['sm_clock_mhz_p5_p50_p95'][1]:.0f}" if clocks else "–"
        watts = f"{clocks['power_w_p5_p50_p95'][1]:.0f}" if clocks else "–"
        print(f"| {row['prefix'] + row['tokens']:,} | {label} | {meta['job_id']} | {clk} | {watts} |")
        for s in row.get("slow_forwards", []):
            utc = datetime.fromtimestamp(s["start_utc_ns"] / 1e9, timezone.utc).isoformat(timespec="milliseconds")
            stalls.append(f"- {utc}, {meta['job_id']}, {s['phase']}, `{s['option']}`, {s['wall_ms']:.2f} ms")
    threshold = next(r["slow_ms"] for _, r in records if "slow_ms" in r)
    print(f"\nWe saw {len(stalls)} forwards longer than {threshold} ms in the new sweeps and valid traces. "
          "This includes sweep warm-up and pause trials. All timings in those runs were retained.\n")
    if stalls:
        print("\n".join(stalls), end="\n\n")
    waits = []
    for mode, row in records:
        if mode not in ("graph", "eager"):
            continue
        for name, cfg in row["configs"].items():
            for sample in cfg.get("long_parks", []):
                utc = datetime.fromtimestamp(sample["start_utc_ns"] / 1e9, timezone.utc).isoformat(timespec="milliseconds")
                waits.append(f"- Long pause in {mode} `{name}`, forward started {utc}, {sample['pause_us']:.1f} µs "
                             f"wall, {sample['cpu_us']:.1f} µs polling thread CPU, gate {sample['gate_id']}.")
    if waits:
        print("\n".join(waits), end="\n\n")


def show(load):
    data, checked, records = [], [], []
    for prefix, tokens in SHAPES:
        ctx = prefix + tokens
        rows = [load(f"long_{k}_{ctx}.json") for k in ("check", "graph", "eager", "trace")]
        if not all(rows):
            continue
        row, graph, eager, trace = rows
        assert all((r["prefix"], r["tokens"]) == (prefix, tokens) for r in rows)
        assert graph["launch"] == "graph" and eager["launch"] == "eager"
        assert set(row["options"]) == set(eager["configs"]) - {"none2"}
        for r in (graph, eager):
            verify(r)
        g = merged(load, graph)
        e = eager["configs"]
        assert set(g) == set(e)
        if not data:
            print("## 3e. Long prefill, stock cuts against the interruptible GEMM\n")
            print(f"Measured on {graph['meta']['board']}. New sweeps use {graph['layers_per_forward']} layers per "
                  f"forward, {graph['warm_s']:.0f} s warm-up and {graph['rounds']} paired rounds split around "
                  f"{graph['trials']} requests per plan. A native thread holds the gate for "
                  f"{graph['hold_us'] / 1000:g} ms after the report. Δ% is added time against the same mode uncut, "
                  "median [quartiles]. Pause is request to parked report, median / p99 / observed max. "
                  "Counts exclude requests that arrived after the last gate. `none2` repeats the uncut control.\n")
            cuts = [e[g + "+e8+q32"]["gemm"] for g in ("g4", "g8")]
            def pieces(c):
                return " / ".join(str(c[k]) for k in ("qkv", "o", "gu", "down"))
            print(f"Stock row pieces for QKV / output / gate-up / down are {pieces(cuts[0])} for `g4` and "
                  f"{pieces(cuts[1])} for `g8`. `i` interrupts the GEMM on request. `e8` divides elementwise "
                  f"work into {cuts[0]['ew']} pieces. `q32` divides queries into {e['g4+e8+q32']['attn'][1]} "
                  "chunks. `kv2` keeps the prefix as a single range and `kv4` divides it into three. "
                  "The last range in each case covers the new keys with a causal mask. `kernel+q32` adds "
                  "gates between exposed kernels and query chunks, leaving GEMMs whole. `g4+e8` and `i+e8` "
                  "are controls with whole attention. Their measured waits include the entire remaining "
                  "attention call when a request arrives during it.\n")
        print(f"### {ctx:,} tokens ({tokens:,} after {prefix:,})\n")
        if (prefix, tokens) == SHAPES[0]:
            old = load(next(iter(REUSE)))
            print(f"Graph `layer`, `g8+e8+q32`, `i+e8+q32` come from §3. The graph key-range cells for `i` and "
                  f"`g8+e8+q32kv4` come from §3c. These used {old['rounds']} rounds, {old['trials']} requests "
                  "and immediate release. Only the missing cells and new cost controls were timed here.\n")
        grid(g, e, [*PLANS, "g4+e8", "i+e8"])
        launches(g, e, trace, eager["layers_per_forward"])
        data.append((ctx, g, e, trace))
        checked.append(("grid", row))
        records.extend(zip(("check", "graph", "eager", "trace"), rows, strict=True))
    if not data:
        return
    controls = [load(f"long_{k}_controls.json") for k in ("check", "graph", "eager")]
    if all(controls):
        row, graph, eager = controls
        for r in (graph, eager):
            verify(r)
        print(f"### Earlier cutting options at {row['contexts'][0]:,} tokens\n")
        print(f"{graph['rounds']} paired rounds and {graph['trials']} requests per gated plan. At "
              f"{graph['tokens']:,} rows `i` uses the same tile as `i0`. The heuristic `qh64` already changed "
              "the output in §2 and is excluded.\n")
        grid(graph["configs"], eager["configs"], [n for n in row["options"] if n != "none"])
        print()
        checked.append(("controls", row))
        records.extend(zip(("check controls", "graph controls", "eager controls"), controls, strict=True))
    gemm_waits(data)
    rankings(data)
    traces = [("original", r) for _, _, _, r in data]
    for name, description in (("order", "shuffled"), ("blocks_fixed", "by round")):
        trace = load(f"long_trace_{name}.json")
        if trace:
            assert (trace["prefix"], trace["tokens"]) == SHAPES[-1]
            traces.append((description, trace))
            records.append(("trace " + description, trace))
    trace_gaps(traces, load)
    checks(checked, load)
    estimates(data)
    jobs(records)
    sanitizer = load("sanitizer_long.json")
    if sanitizer:
        small = [load(name) for name in ("long_check_small_initial.json", "long_check_small.json")]
        by_job = {r["meta"]["job_id"]: r for r in small if r}
        print("Reduced prefill checks under compute-sanitizer. The initial job failed on FA3 output shape "
              "validation when a rounded boundary exceeded the reduced query count. "
              "Completed checks include the uncut reference.\n")
        print("| Check | Job | Tool | Errors | Exit | Queries | Plans checked |")
        print("|---|---|---|---:|---:|---:|---:|")
        for r in sanitizer["runs"]:
            row = by_job.get(r["job_id"])
            if row:
                assert r["exit"] == 0 and not row["failed"] and not row["meta"]["files_changed_during_run"]
            print(f"| {r['run']} | {r['job_id']} | {r['tool']} | {r['errors']} | {r['exit']} | "
                  f"{row['tokens'] if row else '–'} | {len(row['options']) if row else '–'} |")
        print()
