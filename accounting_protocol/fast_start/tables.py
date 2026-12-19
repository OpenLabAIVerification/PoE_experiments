"""CPU tables for fast start. Defaults to the short tables. Use --all for
the appendix, --write to refresh the Markdown or --check to verify it.
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np

from metrics import (ROOT, SHAPES, CUTS, NS_MS, NS_US, Row, load_json,
                     quantile, reach, share, require)
import tile_tables

HERE = Path(__file__).resolve().parent
HEAD = "<!-- measured tables -->"
END = "<!-- end measured tables -->"
LABEL = {"32k": "32k", "40k": "40k", "last": "40k short", "d28": "decode"}
DESC = {"uncut": "uncut", "kernel": "per kernel", "stock": "stock"}
FRACTIONS = (10, 50, 90, 100)


def fmt(x, digits=0):
    if np.isposinf(x):
        return "∞"
    if not np.isfinite(x):
        return "—"
    if round(float(x), digits) == 0:
        x = 0
    return f"{x:,.{digits}f}"


def med(a, unit=1, digits=0):
    return fmt(quantile(a, 50) / unit, digits)


def spread(a, unit=1, digits=0):
    if not len(a):
        return "—"
    lo, mid, hi = [fmt(quantile(a, q) / unit, digits) for q in (25, 50, 75)]
    return f"{mid} [{lo}, {hi}]"


def ms(a):
    return spread(a, NS_MS, 3)


def us(a):
    return spread(a, NS_US, 0)


def peak(a):
    return " / ".join(fmt(quantile(a, q)/NS_MS, 3) for q in (99, 100))


def table(*cells):
    print()
    row(*cells)
    row(*(["---"] * len(cells)))


def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def heading(heading, text):
    print(f"\n{heading}\n\n{text}")


def idle(a):
    return np.array([r["root_ns"] for r in a.data["idle"]])


def attention_steps(a, fallback):
    """Same query chunk over two key lengths. Slope per tile, in ns.
    These are estimates for aggregate key work, not instruction timings.
    """
    profiles = a.data["shape"]["fa_profile"]
    if profiles:
        require(len(profiles) == 3 and profiles[1]["tile"] == profiles[2]["tile"], "different FA3 tiles")
        m, n = profiles[1]["tile"]
    else:
        m, n = fallback
    long, short = [a.spans[name] for name in ("fa_piece", "fa_short")]
    require(long["queries"] == short["queries"] and long["splits"] == short["splits"], "different FA3 queries")
    require([r["pair"] for r in long["rounds"]] == [r["pair"] for r in short["rounds"]], "unpaired lengths")
    durations = [np.array([t["dry_ns"] for t in s["rounds"]]) for s in (long, short)]
    n_blocks = [(s["max_keys"] + n - 1) // n for s in (long, short)]
    return m, n, n_blocks, durations, (durations[0] - durations[1]) / (n_blocks[0] - n_blocks[1])


def cap_table(cap):
    n = cap.n
    c = cap.data["challenge"]
    h = cap.capacity()
    m = cap.meta
    print(f'Measured on {m["board"]}, {m["gpu"]}, {m["power_cap_w"]:g} W. Job '
          f'`{m["job_id"]}` measured the challenges. A separate job measured the GEMMs below. '
          'Values are medians [25th, 75th percentiles] across trials unless marked otherwise.')
    plan = cap.data["plan"]
    heading("### How many SMs are needed?",
            f'{n:,} lanes, {c["rounds"]} rounds, a fixed {c["image_mib"]//1024} GiB synthetic image. '
            f'{plan["rounds"]} shuffled rounds. The keyed root includes the final copy to mapped memory. '
            'The register blockers ran through publication. Every logged run used exactly the requested '
            'set size with no blocked SM among the lane stamps.')
    table("Available SMs", "Full root, ms", "p99 / max, ms", "Paired ratio to idle", "Time to 90% of lanes, µs¹")
    for sm in reversed(plan["available"]):
        r = cap.capacity(sm)
        t = cap.traces(available=sm)
        row(sm, ms(r), peak(r), spread(r / h, digits=2), us(reach(t.by_lane, 90)))
    k = cap.data["resources"]
    plain = k["kernels"]["plain"]
    warp_count = n // (k["sms"] * plain["blocks_per_sm"])
    print(f'\n¹ Starts come from separate logged runs. A block has {plain["threads"]} threads, '
          f'{warp_count} warps and {plain["registers"]} registers per thread. '
          f'{plain["blocks_per_sm"]} blocks fit per SM, or {n//k["sms"]} lanes. '
          f'A third needs {3*plain["threads"]*plain["registers"]:,} registers in total. '
          f'The SM has {k["registers_per_sm"]:,}.')
    heading("### When does a shorter prefix help?",
            'Idle board. The short launch computes only the fixed prefix and hashes it. '
            'The last two columns instead follow the logical prefix in a logged full launch, '
            'before hashing. Those times exclude the work of producing a partial root.')
    t = cap.traces(available=cap.sms)
    table("Share", "k", "Short launch to root, ms", "p99 / max, ms", "Prefix ready in full launch, ms",
          "Lead over last lane, µs")
    for pct, count in cap.prefix.items():
        r = cap.capacity(pct=pct)
        row(f"{pct}%", f"{count:,}", ms(r), peak(r), ms(t.prefix(count)), us(t.prefix(n) - t.prefix(count)))


def layer_table(groups):
    plan = groups[0].data["plan"]
    heading("### Do most SMs start early?",
            f'{plan["layer_rounds"]} request offsets per cut. Time from request to the first logged claim '
            'on the stated share of all board SMs, in µs. “All” can be infinite when a launch skips some '
            'SMs. The last column counts runs where every SM took work. A start means the SM ran a '
            'challenge warp. It can still be running forward work.')
    table("Shape", "Cut", "10% of SMs", "50%", "90%", "All", "All seen / parks")
    for a in groups:
        for name in CUTS:
            t = a.traces(name)
            row(LABEL[a.name], DESC[name], *(us(reach(t.by_sm, f)) for f in FRACTIONS),
                f"{sum(t.missing()==0)}/{len(t.records)}")
    example = next(a for a in groups if a.name == "40k")
    heading("### Where do the stragglers show up?",
            f'{LABEL[example.name]} isolated calls. Time to a claim on the indicated share of SMs, in µs. '
            'The gap is the within-trial time from the 90% mark to the last SM. '
            'Saving is from separate, unlogged pairs, including the park. The pieces and full '
            'interruptible GEMMs differ in size.')
    table("Operation", "Logged parks", "50%", "90%", "All", "Last 10% gap", "Saved, µs")
    for key, label in (("fa_piece", "Final attention piece"), ("gu_piece", "Stock gate-up piece"),
                       ("gu_tile", "Gate-up, tile boundary"), ("gu_step", "Gate-up, in-tile"),
                       ("silu", "SiLU and multiply"), ("quant", "Activation quantization")):
        t = example.traces(key)
        milestone = [reach(t.by_sm, f) for f in (50, 90, 100)]
        row(label, len(t.records), *(us(v) for v in milestone), us(milestone[2] - milestone[1]),
            us(example.pairs(key).joint_saved))
    heading("### Does overlap shorten a full reply?",
            'Unlogged, matched offsets where both trials parked. Wait starts the challenge at the gate. '
            'Early starts as soon as the protected KV window permits. “Both” is the later of root and park '
            'in the early trial. Savings are wait minus both within each pair. The idle column comes from '
            'full challenges interleaved with that shape.')
    table("Shape", "Cut", "Pairs", "Idle, ms", "Wait, ms", "Early root, ms", "Both, ms",
          "Saved, µs", "Faster pairs")
    for a in groups:
        for name in CUTS:
            p = a.pairs(name)
            row(LABEL[a.name], DESC[name], len(p), ms(idle(a)), ms(p.wait), ms(p.early), ms(p.both),
                us(p.joint_saved), sum(p.joint_saved > 0))
    heading("### What happens in the tail?",
            'Stock cut. Sample p99 and maximum, in ms. No value is a bound or a proposed deadline. '
            'Offsets were paired by time. The gate can change if the two forward replays progress at different rates.')
    table("Shape", "Wait p99 / max", "Early root p99 / max", "Both p99 / max", "Same gate pairs",
          "Saved at same gate, µs", "Both minus idle, ms")
    for a in groups:
        p = a.pairs("stock")
        row(LABEL[a.name], peak(p.wait), peak(p.early), peak(p.both), f"{p.same.sum()}/{len(p)}",
            us(p.joint_saved[p.same]), fmt((quantile(p.both, 50) - quantile(idle(a), 50))/NS_MS, 3))
    heading("### What about partial replies under the stock cut?",
            'In the first two timing columns the grid size is chosen before launch. The final column is '
            'the lead of the last required checkpoint over the last full-grid checkpoint in the same trace. '
            'A smaller launch and an early return from a full launch are different experiments.')
    table("Shape", "k", "Wait, ms", "Early root, ms", "Both, ms", "Saved, µs", "Full-grid lead, µs")
    for a in groups:
        t = a.traces("stock")
        for pct, k in a.prefix.items():
            p = a.pairs("stock", pct)
            row(LABEL[a.name], f"{k:,}", ms(p.wait), ms(p.early), ms(p.both), us(p.joint_saved),
                us(t.prefix(a.n)-t.prefix(k)))


def tile_summary(tile):
    plan = tile["plan"]
    heading("### What does a check inside a GEMM tile buy?",
            f'Job `{tile["meta"]["job_id"]}`. {plan["rounds"]} interleaved no-stop rounds. '
            f'{plan["pauses"]} native requests per method and matrix. Times are host request to observed park. '
            'Step cost includes polling, coordination, instrumentation, the gate and empty resume. '
            'Redo is the abandoned fraction of padded K work, per observed step park.')
    table("Rows · GEMM · tile", "Step vs vLLM, %", "Step vs tile, %", "Tile park, µs", "Step park, µs",
          "Step max, µs", "Redone, %")
    for c in tile["cases"]:
        by_method = {v: [t for t in c["trials"] if t["variant"] == v and t["pause_us"] is not None]
                     for v in ("tile", "step")}
        lat = {v: [t["pause_us"] for t in trials] for v, trials in by_method.items()}
        redo = [tile_tables.work(c, t)["redo_pct"] for t in by_method["step"]]
        row(tile_tables.label(c), *(spread(100 * (np.array(c["step_over"][v]) - 1), digits=2)
                                     for v in ("vllm", "tile")),
            *(spread(lat[v], digits=1) for v in ("tile", "step")), fmt(max(lat["step"]), 1), spread(redo, digits=2))
    trials = [r for c in tile["cases"] for r in c["trials"]]
    forced = [r for c in tile["cases"] for r in c["forced"]]
    fmt_n = lambda n: f"{n:,}"
    print(f'\nAll {fmt_n(sum(t["identical"] for t in trials))} of {fmt_n(len(trials))} request trials '
          f'matched vLLM byte for byte, including {sum(t["pause_us"] is None for t in trials)} that missed the gate. '
          f'{sum(t["partial_exact"] and t["identical"] for t in forced)}/{len(forced)} forced stops had '
          'only complete tiles or untouched output before resume and matched the reference afterwards.')


def flash_table(groups):
    heading("### How short could an attention step be?",
            'Estimated from the installed FA3 binary. The same final causal query piece ran at two key lengths. '
            'Full and shorter call times include the surrounding device markers, with no concurrent waiter. '
            'The slope divides their paired time difference by the change in key blocks. It assumes linear '
            'cost and equal fixed overhead. Neither a step check nor an attention restart was implemented.')
    table("Shape", "Queries", "Tile Q × K", "Blocks long / short", "Long, µs", "Short, µs",
          "Long / blocks, µs", "Slope, µs per block")
    ref = groups[0]
    fallback = ref.data["shape"]["fa_profile"][1]["tile"]
    for a in groups:
        if a.name == "d28":
            continue
        m, n, b, d, slope = attention_steps(a, fallback)
        status = "profiled" if a.data["shape"]["fa_profile"] else "assumed"
        row(LABEL[a.name], a.spans["fa_piece"]["queries"], f"{m} × {n} {status}", f"{b[0]} / {b[1]}",
            us(d[0]), us(d[1]), spread(d[0]/b[0], NS_US, 2), spread(slope, NS_US, 2))
    print(f'\nCUPTI returned the query and key tile sizes at {LABEL[ref.name]}. '
          'Where no matching kernel name was recorded, the block count and time per block assume that same '
          'tile. The call times themselves were measured in every row.')


def environment(cap, groups, tile, safety):
    print("# Fast start · supporting measurements")
    print()
    print("Generated by [tables.py](tables.py) from the [rows](../results/fast_start/). "
          "See the [study](README.md) for what the gates protect, the recommendation and the open questions.")
    m, g, r = cap.meta, cap.data["challenge"], cap.data["resources"]
    heading("## Jobs and checks",
            f'{m["gpu"]}, {m["board"]}, {m["power_cap_w"]:g} W cap, driver {m["driver"]}, '
            f'CUDA runtime {m["cuda_runtime"]}, torch {m["torch"]}, vLLM {m["vllm"]}. '
            'Powers and clocks are p5 / median / p95 from the active measurement windows.')
    table("Part", "Job", "SM clock, MHz", "Power, W", "Samples", "Slow host calls¹")
    for d, name in [(a.data, a.name) for a in [cap, *groups]] + [(tile, "GEMM")]:
        clocks = d["clocks"]
        stalls = sum(len(c["stalls"]) for c in d["cases"]) if name == "GEMM" else len(d["slow_calls"])
        row(name, f'`{d["meta"]["job_id"]}`',
            " / ".join(fmt(v) for v in clocks["sm_clock_mhz_p5_p50_p95"]),
            " / ".join(fmt(v) for v in clocks["power_w_p5_p50_p95"]), clocks["samples"], stalls)
    print("\n¹ A host call taking over 500 ms wall time was recorded separately, with no row removed.")
    table("Memcheck job", "Errors", "Application outcome", "Source row")
    for run in safety["runs"]:
        outcome = "passed" if not run["host_error"] else (
            "duplicate contexts field in Python" if run["duplicate_contexts"] else "application error")
        row(f'`{run["job_id"]}`', run["errors"], outcome, f'`{run["row"]}`')
    print(f'\n{g["slices"]} contiguous logical slices. {g["page_bytes"]//2**20} MiB per page. '
          f'Checkpoint interval of {g["checkpoint_every"]} round. Priorities forward / challenge '
          f'{r["priorities"][0]} / {r["priorities"][1]}. Resource counts are from the compiled functions.')
    table("Kernel", "Threads / block", "Blocks / SM", "Registers / thread", "Shared bytes", "Local bytes")
    for name, attrs in r["kernels"].items():
        row(name, *(attrs[k] for k in ("threads", "blocks_per_sm", "registers", "shared_bytes", "local_bytes")))
    table("Shape", "New rows", "Context including new KV", "Stock plan", "Forward byte checks¹",
          "GEMM resume checks", "Full-grid traces²", "Root checks³")
    for a in groups:
        shape = a.data["shape"]
        ctx = shape["contexts"]
        pl = a.spans["stock"]["plan"]
        checks = [all(c["exact"]) for name in CUTS for c in a.spans[name]["bit_checks"]]
        mm = [s["exact"] for s in a.spans.values() if s["kind"] in ("step", "tile")]
        c = fmt(ctx[0]) if len(ctx) == 1 else f"{len(ctx)} real, {min(ctx):,}–{max(ctx):,}"
        row(LABEL[a.name], fmt(shape["tokens"]), c, f"`{pl}`", f"{sum(checks)}/{len(checks)}",
            f"{sum(mm)}/{len(mm)}" if mm else "—", len(a.t0), fmt(a.check() + len(a.data["idle"])))
    print("\n¹ Early and wait with the same plan, each compared with its unpaused reference before timing. "
          "Hidden state, residual and both new KV writes were checked, with poisoned destinations. "
          "The GEMM controls check each interruptible method against vLLM separately.")
    print("\n² Includes logged runs that missed their gate. All records remain available.")
    print(f'\n³ Includes the interleaved full idle controls. Every timed graph that published a root '
          f'was compared with its CPU reference. Another {cap.check()} checks covered the capacity study.')
    n_traces = sum(len(a.t0) for a in [cap, *groups])
    n_roots = sum(a.check() + len(a.data.get("idle", [])) for a in [cap, *groups])
    n_spans = sum(len(list(spans(a))) for a in groups)
    print(f'\nThe full study checked {n_roots:,} timed roots and saved {n_traces:,} '
          f'full-grid traces, with {n_spans} workload and operation combinations in the explorer.')
    for a in groups:
        if a.name == "d28":
            ctx = a.data["shape"]["inputs"]["contexts"]
            print(f'\nDecode order before adding the new token, in tokens — {ctx}. '
                  f'Isolated attention group index {a.spans["fa_piece"]["chosen_group"]}, '
                  f'split cap {a.spans["fa_piece"]["split_cap"]}.')


def cap_diagnostics(cap):
    heading("## Launch order and probe effect",
            "The main timings use the original lane body with no stamps. The separate traced kernel "
            "can change scheduling and throughput even at equal occupancy. Nothing is subtracted from the data.")
    table("SMs", "Raw root, ms", "Traced root, ms", "Paired trace cost, %", "First lane, µs",
          "50% of lanes, µs", "Last lane, µs")
    for sm in reversed(cap.data["plan"]["available"]):
        plain, logged = cap.capacity(sm), cap.capacity(sm, logged=True)
        a = cap.traces(available=sm).by_lane
        row(sm, ms(plain), ms(logged), spread(100*(logged/plain-1), digits=2), us(a[:, 0]),
            us(reach(a, 50)), us(a[:, -1]))
    print("\nA prefix waits for its largest completion time. The distinction matters with per-slice counters. "
          "The last column counts logical prefix lanes absent from the first set of k claims by start time. "
          "Ties in the hardware clock are ordered by lane ID. No timing uses a fastest-k subset as a reply.")
    table("SMs", "k", "Logical prefix ready, ms", "Lead over full checkpoints, µs",
          "Prefix IDs outside first k starts")
    for sm in reversed(cap.data["plan"]["available"]):
        t = cap.traces(available=sm)
        order = np.argsort(t.start, kind="stable", axis=1)
        for k in cap.prefix.values():
            row(sm, fmt(k), ms(t.prefix(k)), us(t.prefix(cap.n) - t.prefix(k)),
                spread((order[:, :k] >= k).sum(axis=1)))


def spans(a):
    for name, span in a.spans.items():
        if name != "fa_short":
            yield name, span


def curve_tables(a):
    heading(f"### {LABEL[a.name]} · cumulative starts",
            "Share of all board SMs with at least one successful claim by the stated time from request, "
            "in percent. Median [quartiles] over logged parks. Times include protected-write deferral. "
            "Use the trace archive to evaluate any other threshold.")
    ticks = [10, 50, 100, 250, 500, 1000, 5000, 20000]
    table("Span", "Parks / logged", *(fmt(k) + " µs" for k in ticks))
    for name, span in spans(a):
        t = a.traces(name)
        row(name, f'{len(t.records)}/{len(span["rounds"])}',
            *(spread(share(t.by_sm, tick * NS_US)) for tick in ticks))
    heading(f"### {LABEL[a.name]} · SM and lane milestones",
            "Times in µs. A missing SM counts as an infinite start time. All lanes finish in every retained "
            "trace. Go is the GPU trigger after any KV deferral. Before park means before the gate ran, "
            "which can itself be delayed by the high-priority challenge.")
    table("Span", "Go", "50% SMs", "90% SMs", "All SMs", "Some SM absent, runs",
          "10% lanes", "50% lanes", "90% lanes", "All lanes", "Before park, %")
    for name, span in spans(a):
        t = a.traces(name)
        row(name, us(t.field("go_ns")), *(us(reach(t.by_sm, f)) for f in (50, 90, 100)),
            sum(t.missing() > 0), *(us(reach(t.by_lane, f)) for f in FRACTIONS),
            spread(t.before_park(), digits=1))


def diagnostics(a):
    p = a.data["plan"]
    heading(f"### {LABEL[a.name]} · controls",
            f'{p["layer_rounds"]} offsets per layer cut, {p["op_rounds"]} per isolated call. '
            f'Requests were stratified over {100*p["phase_min"]:g}–{100*p["phase_max"]:g}% of each round’s '
            'waiter-only duration. The dry control removes the waiter. Both controls keep the device markers. '
            'Park times use unlogged full replies. The last column pairs a logged early run with its '
            'unlogged counterpart, restricted to hits. They can still land in different kernels.')
    table("Span", "Dry, µs", "Waiter only, µs", "Wait park, µs", "Early park, µs",
          "Root ahead of park, runs", "Traced root change, %")
    for name, span in spans(a):
        q = a.pairs(name)
        cost = []
        for t in span["rounds"]:
            v = [r for r in t["cases"] if r["k"] == a.n and r["mode"] == "early" and r["park_ns"] is not None]
            if len(v) == 2:
                roots = {"trace" in r: r["root_ns"] for r in v}
                cost.append(100*(roots[True]/roots[False] - 1))
        row(name, *(us([r[k] for r in span["rounds"]]) for k in ("dry_ns", "shadow_ns")),
            us(q.wait_park), us(q.park), sum(q.early < q.park), spread(cost, digits=1))


def reply_tables(a, cap):
    heading(f"### {LABEL[a.name]} · matched replies",
            'All times in ms except paired savings in µs. E/W are separate hit counts and n is their '
            'intersection. Every timing uses that intersection. “Both” waits for root and park. '
            'Idle k is the corresponding launch in the separate capacity study. The last two columns '
            'come from the logged full grid, over every trace that parked. They exclude hashing. '
            'Empty samples are marked —.')
    table("Span", "k", "E/W · n", "Idle k", "Wait", "Early root", "Both", "Saved, µs", "Wait p99 / max",
          "Both p99 / max", "Prefix ready", "Lead, µs")
    idle_k = {pct: ms(cap.capacity(pct=pct)) for pct in cap.prefix}
    for name, span in spans(a):
        t = a.traces(name)
        for pct, k in a.prefix.items():
            q = a.pairs(name, pct)
            row(name, fmt(k), f"{q.hits[0]}/{q.hits[1]} · {len(q)}", idle_k[pct], ms(q.wait), ms(q.early), ms(q.both),
                us(q.joint_saved), peak(q.wait), peak(q.both), ms(t.prefix(k)), us(t.prefix(a.n)-t.prefix(k)))


def short(cap, groups, tile):
    cap_table(cap)
    layer_table(groups)
    tile_summary(tile)
    flash_table(groups)


def appendix(cap, groups, tile):
    safety = load_json(ROOT/"memcheck.json")
    environment(cap, groups, tile, safety)
    cap_diagnostics(cap)
    heading("## Reading the spans",
            'uncut, kernel and stock are the cyclic layer windows. In isolated calls, fa is a full '
            'FA3 call, fa_piece the final query piece or the decode group containing the longest sequence. '
            'qkv, o, gu and down are the four vLLM GEMMs. Suffixes _piece, _tile and _step select the '
            'first stock piece, the original interruptible kernel and the in-tile variant. Norm includes '
            'residual add and per-token quantization. rope includes Q/K normalization. q8 and quant '
            'are the static query and dynamic activation quantizers. silu includes the multiply. '
            'Decode uses vLLM’s decode GEMMs. The patched schedules apply to prefill only.')
    for a in groups:
        heading("## " + LABEL[a.name], f'Row [`{a.name}.json`](../results/fast_start/run/{a.name}.json). '
                'All curves use the separate logged full grid. Reply comparisons use unlogged trials.')
        curve_tables(a)
        diagnostics(a)
        reply_tables(a, cap)
    print("\n## Native GEMM timing and correctness\n")
    tile_tables.show(load_json(ROOT/"tile_small.json"))
    print()
    tile_tables.show(tile)


def render(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        fn(*args)
        return buf.getvalue().strip() + "\n"


def load():
    cap = Row(ROOT/"run/capacity.json")
    groups = [Row(ROOT/"run"/(name + ".json")) for name in SHAPES]
    tile = load_json(ROOT/"tile.json")
    for a in [cap, *groups]:
        a.check()
        require(cap.data["checked_roots"] == a.data["checked_roots"], "different images")
        require(cap.data["resources"] == a.data["resources"], "different kernels")
    return cap, groups, tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    for flag in ("check", "write", "all"):
        choices.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    data = load()
    if not (args.check or args.write):
        print(render(appendix if args.all else short, *data), end="")
        return
    readme = HERE / "README.md"
    pre, tail = readme.read_text().split(HEAD)
    _, post = tail.split(END)
    updated = pre + HEAD + "\n\n" + render(short, *data) + "\n" + END + post
    for path, content in ((readme, updated), (HERE/"TABLES.md", render(appendix, *data))):
        if args.write:
            path.write_text(content)
        require(content == path.read_text(), "stale " + path.name)
        print("verified", path.name)


if __name__ == "__main__":
    main()
