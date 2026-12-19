"""Offline vLLM FULL prefill graph comparison. Called by pause_lab/tables.py."""
from collections import defaultdict

import numpy as np


def spread(values, digits=1, signed=False):
    lo, mid, hi = np.percentile(values, [25, 50, 75])
    fmt = ("+" if signed else "") + f".{digits}f"
    return f"{mid:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def groups(row):
    """Keep the original adjacent ABBA comparisons, including outliers."""
    by_prefix = defaultdict(list)
    for pair in row["pairs"]:
        assert [x["mode"] for x in pair] == ["NONE", "FULL", "FULL", "NONE"]
        assert [x["replays"] for x in pair] == [0, 1, 1, 0]
        assert all(x["refreshes"] == 1 and x["prefix"] == pair[0]["prefix"] for x in pair)
        by_prefix[pair[0]["prefix"]].append(pair)
    assert sorted(by_prefix) == sorted(c["graph"]["prefix"] for c in row["checks"])
    assert all(len(pairs) == row["rounds"] for pairs in by_prefix.values())
    return sorted(by_prefix.items())


def stats(pairs, field):
    arr = np.asarray([[s[field] for s in pair] for pair in pairs])
    eager, graph = arr[:, (0, 3)], arr[:, (1, 2)]
    ratio = (graph.mean(axis=1) / eager.mean(axis=1) - 1) * 100
    return eager.ravel(), graph.ravel(), ratio


def margins(row):
    """Estimate free CUDA bytes with the larger demo KV pool, no additional demo state or graphs."""
    m, peak = row["memory"], row["step_extra_peak"]["graph"]
    growth = m["demo_kv"] - m["kv"]
    capture = min(m["before"]["free"] - m["capture_extra_peak_reserved"], m["after"]["free"])
    step = min(peak["before_free"] - peak["reserved"], peak["after_free"])
    return capture - growth, step - growth


def mib(byte_count):
    return f"{byte_count / 2**20:,.1f}"


def slow_steps(row):
    """Keep the original observations in all summaries, even if they include a long stall."""
    for _, pairs in groups(row):
        for mode in ("NONE", "FULL"):
            subset = [s for pair in pairs for s in pair if s["mode"] == mode]
            typical = np.median([s["step_ms"] for s in subset])
            for sample in subset:
                if sample["step_ms"] > typical + 500:
                    yield sample, typical


def setting(row):
    return f"{row['splits']} / {row['memory']['kv'] / 2**30:g}"


def show(load, meta_line, clocks_line):
    data = [load(f"prefill_graph_{s}.json") for s in (32, 1)]
    data.append(load("prefill_graph_1_demo.json"))
    data = [r for r in data if r is not None]
    if not data:
        return
    row = data[0]
    profile = row["profile"]
    step = profile["max_num_batched_tokens"]
    print("### Whole prefill forward in vLLM (measured offline)\n")
    print(f"{profile['model']}, {row['layers']} layers, real FP8-quantized weights, FP8 KV, FA{row['fa']}, "
          f"maximum context {profile['max_model_len']:,}. "
          f"One synthetic request, {step:,} new tokens, padded to {profile['max_num_seqs']} requests "
          f"in FULL mode. Capture sizes {profile['compilation_config']['cudagraph_capture_sizes']}. "
          "The V1 worker prepares inputs and FA3 scheduler metadata on each step and computes logits after the "
          "model. The graph covers the model forward, including attention and KV writes.\n")
    checks = row["checks"]
    if "checked_bytes" in checks[0]:
        n = checks[0]["checked_bytes"]
        assert all(c["checked_bytes"] == n for r in data for c in r["checks"])
        print(f"Each correctness check compared {n['hidden']:,} hidden bytes, {n['logits']:,} logits bytes and "
              f"{n['kv']:,} bytes of new KV with eager.\n")
    print("Wall time through stream synchronization, median [quartiles]. Added time is the ratio of sums minus "
          "one within each round (eager, graph, graph, eager).\n")
    print("| Split cap / KV GiB | Context | Rounds | Eager step, ms | Graph step, ms | Added time, % |")
    print("|---:|---:|---:|---:|---:|---:|")
    for row in data:
        for p, pairs in groups(row):
            a, b, d = stats(pairs, "step_ms")
            print(f"| {setting(row)} | {p + step:,} | {len(pairs)} | {spread(a)} | {spread(b)} | "
                  f"{spread(d, 2, True)} |")
    print("\nModel forward alone. GPU time uses CUDA events, host time ends as soon as the model returns.\n")
    print("| Split cap / KV GiB | Context | Eager GPU, ms | Graph GPU, ms | Eager enqueue, ms | Graph enqueue, ms |")
    print("|---:|---:|---:|---:|---:|---:|")
    for row in data:
        for p, pairs in groups(row):
            a, b, _ = stats(pairs, "model_ms")
            c, d, _ = stats(pairs, "model_enqueue_ms")
            print(f"| {setting(row)} | {p + step:,} | {spread(a)} | {spread(b)} | "
                  f"{spread(c, 3)} | {spread(d, 3)} |")
    print("\nDevice memory in MiB. Capture delta uses free device memory before and after capture with unused "
          "allocator segments released. The private pool is part of that delta. Extra peak is additional PyTorch "
          "reserve during one isolated step with the graph already resident.\n")
    print("| Split cap / KV GiB | Capture delta | Private pool | Eager extra peak | Graph extra peak | Free after capture |")
    print("|---:|---:|---:|---:|---:|---:|")
    for row in data:
        mem, peak = row["memory"], row["step_extra_peak"]
        print(f"| {setting(row)} | {mib(mem['after']['used'] - mem['before']['used'])} | "
              f"{mib(mem['private_pool'])} | {mib(peak['eager']['reserved'])} | {mib(peak['graph']['reserved'])} | "
              f"{mib(mem['after']['free'])} |")
    print(f"\nEstimated free CUDA memory from the smaller-pool runs, extrapolated to the demo's {data[0]['memory']['demo_kv'] / 2**30:g} GiB KV pool. "
          "Subtract the extra KV from the smaller of free memory at the end and free memory at the start "
          "less the peak increase in PyTorch reserve. This assumes unchanged workspace, no other graphs or "
          "accounting buffers and no extra driver allocations at peak.\n")
    print("| Graph split cap | Capture including warmup, MiB | Graph step, MiB |")
    print("|---:|---:|---:|")
    for row in data:
        if row["memory"]["kv"] == row["memory"]["demo_kv"]:
            continue
        capture, step_free = margins(row)
        print(f"| {row['splits']} | {mib(capture)} | {mib(step_free)} |")
    print()
    for row in data:
        checks = row["checks"]
        diffs = {k: sum(c["differing_bytes"][k] for c in checks) for k in ("hidden", "logits", "kv")}
        samples = [s for pair in row["pairs"] for s in pair]
        print(f"Split cap {row['splits']}, {row['memory']['kv'] / 2**30:g} GiB KV. "
              f"{sum(s['replays'] for s in samples)} timed replays of the same "
              f"graph, {sum(s['refreshes'] for s in samples)} scheduler metadata refreshes across "
              f"{len(samples)} timed steps. Across {len(checks)} separate comparisons with eager, differing "
              f"bytes in hidden rows / logits / new KV were {diffs['hidden']:,} / {diffs['logits']:,} / "
              f"{diffs['kv']:,}.{clocks_line(row['clocks'])}\n")
        slow = list(slow_steps(row))
        print(f"Steps exceeding their context and mode median by over 500 ms — {len(slow)}.\n")
        for s, typical in slow:
            print(f"Slow step retained at {s['utc']} ({s['mode']}, {s['max_seq_len']:,} tokens), "
                  f"{s['step_ms']:,.1f} ms against a median of {typical:,.1f} ms.\n")
        print(f"Row {meta_line(row['meta'])}\n")
