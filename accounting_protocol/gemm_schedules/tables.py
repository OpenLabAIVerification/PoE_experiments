"""Reproduce the measured sections of README.md on CPU. Run with --check to verify."""
import argparse
from contextlib import redirect_stdout
import io

import numpy as np

from audit import HERE, HOOKS, ISO, ROWS, audit, read, require

LABEL = dict(uncut="Uncut stock FA3", stock_chunks="Stock chunks + gates", stop="FA3 stop",
             reuse="FA3 stop, shared buffer", stock4="Four stock GEMMs", co4="Four cooperative stops")
MIB = 2**20


def table(head, items):
    print()
    print("| " + " | ".join(head) + " |")
    print("|" + "---|"*len(head))
    for cells in items:
        require(len(cells) == len(head), "table width")
        print("| " + " | ".join(map(str, cells)) + " |")
    print()


def spread(x, n=2):
    a, b, c = np.percentile(x, [25, 50, 75])
    return f"{b:.{n}f} [{a:.{n}f}, {c:.{n}f}]"


def ratios(c, variant, ref="vllm"):
    return [100*((b+d)/(a+e)-1) for rs in c["rounds"] for r in rs
            if r["base"] == ref and r["test"] == variant for a, b, d, e in [r["ms"]]]


def label(c):
    return f'{c["m"]:,} {c["name"]}'


def timing(row):
    plan, m, cs, clocks = row["plan"], row["meta"], row["cases"], row["clocks"]
    print("## GEMM time without a request\n")
    print(f'{m["gpu"]}, {m["board"]}, {m["power_cap_w"]:g} W. During the measured sections the SM clock '
          f'was {clocks["sm_clock_mhz_p5_p50_p95"][1]:g} MHz median '
          f'(p5–p95 {clocks["sm_clock_mhz_p5_p50_p95"][0]:g}–{clocks["sm_clock_mhz_p5_p50_p95"][2]:g}). '
          f'The median power was {clocks["power_w_p5_p50_p95"][1]:.1f} W. '
          f'Job `{m["job_id"]}` used {plan["rounds"]} paired rounds, {plan["reps"]} calls per graph '
          f'after {plan["warm_s"]} s of warm-up per shape. Each cell gives the median [quartiles].\n')
    print("Each comparison used its own reference, test, test, reference sequence in randomized order within "
          "each round. The change is the percentage difference between the two sums. Positive means slower. "
          "The plain columns include neither the stop logic nor a gate. The step columns include the "
          "in-tile checks, gate and masked resume. PP means ping-pong and CO means cooperative.\n")
    print("### Paired change relative to the same plain kernel\n")
    print("This isolates the cost of making each schedule interruptible. The last column directly compares "
          "the two interruptible builds.")
    table(["Rows and GEMM", "PP step vs PP plain, %", "CO step vs CO plain, %", "CO step vs PP step, %"],
          [[label(c), *[spread(ratios(c, a, b)) for a, b in
                        (("pp_step", "pp_plain"), ("co_step", "co_plain"), ("co_step", "pp_step"))]] for c in cs])
    def bounds(name):
        x = [np.median(ratios(c, name+"_step", name+"_plain")) for c in cs if c["m"] == cs[0]["m"]]
        return f"{min(x):.2f}–{max(x):.2f}%"
    print(f'At {cs[0]["m"]:,} rows the paired medians span {bounds("co")} for cooperative and '
          f'{bounds("pp")} for ping-pong. The gate-up cooperative interval crosses zero.\n')
    print("### Paired change relative to installed vLLM\n")
    print("The stock time pools the flanking vLLM observations. Each percentage uses only its own pair. "
          "The tiles have dimensions M × N × K of 128 × 128 × 128 for PP and 256 × 128 × 128 for CO.")
    def stock(c):
        return [r["ms"][i] for rs in c["rounds"] for r in rs if r["base"] == "vllm" for i in (0, 3)]
    table(["Rows and GEMM", "N × K", "Stock, ms", "PP plain, %", "CO plain, %", "PP step, %", "CO step, %"],
          [[label(c), f'{c["n"]:,} × {c["k"]:,}', spread(stock(c), 3),
            *[spread(ratios(c, h)) for h in ("pp_plain", "co_plain", "pp_step", "co_step")]] for c in cs])
    print("Gate alone and tile-boundary controls, also relative to installed vLLM.")
    table(["Rows and GEMM", "Stock + gate, %", "PP boundary, %", "CO boundary, %"],
          [[label(c), *[spread(ratios(c, h)) for h in ("gate", "pp_tile", "co_tile")]] for c in cs])
    print("## Pauses and correctness\n")
    all_trials = [t for c in cs for t in c["trials"]]
    forced = [t for c in cs for t in c["forced"]]
    print(f'All {len(all_trials):,} native request trials and {len(forced)} forced resumes matched stock '
          'output byte for byte. Before forced resume each committed tile matched and all other tiles held '
          'the original poison. The dry graph checks and input hashes passed.\n')
    print(f'A native host thread targeted {plan["requests"]} stratified fractions of each dry median per '
          f'shape and variant. It held each park for {plan["hold_us"]:,} µs. A trial can finish before the '
          'thread fires or miss the gate. The latency distributions condition on a park, retain all outliers, '
          'and measure from host request to gate acknowledgement. Rework is the discarded fraction of '
          'padded K steps among trials with a stop. The tables pool shapes within each row count.')
    items = []
    for m in dict.fromkeys(c["m"] for c in cs):
        for h in HOOKS:
            trials = [t for c in cs if c["m"] == m for t in c["trials"] if t["variant"] == h]
            parked = [t["pause_us"] for t in trials if t["pause_us"] is not None]
            redo = [t["redo_pct"] for t in trials if t.get("stopped_ctas")]
            items.append([f"{m:,} {h}", f"{len(parked)}/{len(trials)}", spread(parked),
                          f"{np.percentile(parked, 99):.2f} / {max(parked):,.2f}",
                          f"{len(redo)} · {spread(redo)}" if redo else "—"])
    table(["Rows and method", "Parks / trials", "Wait, µs", "p99 / max, µs", "Stops · redo, %"], items)
    co = [t for t in all_trials if t["variant"] == "co_step" and t["pause_us"] is not None]
    late = max(co, key=lambda t: t["pause_us"])
    sent = [t for t in co if t["trigger_us"] >= t["enqueued_us"]]
    print(f'The longest cooperative step wait was {late["pause_us"]:,.2f} µs. The request arrived '
          f'{late["trigger_us"]:.2f} µs after the timer started, while the host returned from enqueue at '
          f'{late["enqueued_us"]:,.2f} µs. This includes host submission time. Among the {len(sent)} of '
          f'{len(co)} cooperative parks requested after enqueue returned, the maximum was '
          f'{max(t["pause_us"] for t in sent):.2f} µs. These are sample maxima.\n')


def delta(r, key, stage="replay"):
    return r[stage][key]-r["base"][key]


def fixed(values):
    xs = set(values)
    require(len(xs) == 1, "disagreement between measurements")
    return xs.pop()


def footprint(data):
    row = data["memory01"]
    p = row["plan"]
    k, q, chunks = p["attention"]
    print("## GPU memory\n")
    print(f'The attention case has {q:,} query rows, {k:,} keys, one split and {chunks} chunks. '
          f'Each interruptible chunk uses {p["attention_words"]} int32 words ({4*p["attention_words"]} bytes). The mapped host control '
          f'uses {p["host_control_bytes"]} bytes. The table counts device memory only.\n')
    print("### Live tensor allocations\n")
    print("The installed and private attention paths both retain the same softmax log-sum-exp outputs. "
          "Each delta includes planner metadata and progress state, relative to the indicated stock control. "
          "Payload counts requested tensor bytes. Allocated counts allocator rounding too. Values agreed "
          "in both orders with one and repeated calls. No graph replay raised peak live tensor allocation.")
    entries = []
    for c, ref, tests in (("gu", "vllm", ["pp_tile", "co_tile", "pp_step", "co_step"]),
                          ("down", "vllm", ["co_tile", "co_step"]),
                          ("attention", "uncut", ["stock_chunks", "stop", "reuse"]),
                          ("attention", "stock_chunks", ["stop", "reuse"])):
        records = row["cases"][c]["records"]
        def size(n, key):
            return fixed(delta(r, key) for r in records if r["name"] == n)
        for t in tests:
            payload = fixed(r["payload"]["progress"] for r in records if r["name"] == t)
            entries.append([c+" "+t, ref, f"{payload:,}", *[f"{size(t,key)-size(ref,key):,}"
                                                        for key in ("requested", "allocated")]])
    table(["Test", "Reference", "Progress, B", "Extra payload, B", "Extra allocated, B"], entries)
    print("The sequential reuse test forces a stop in each chunk during warm-up and checks both output and "
          "log-sum-exp values against the uncut reference. Only the final chunk’s counters remain available "
          "when reusing one buffer. The original timing study kept all counters for diagnostics.\n")
    n = data["uncut01"]["plan"]["copies"]
    print("### Device memory including CUDA graphs\n")
    print(f'Each graph repeats the same operation {n} times serially, sharing inputs, outputs, '
          'metadata and work buffers between repetitions. The GEMM operation runs QKV, output, gate-up '
          'and down projection in order on independent inputs. This is a graph size test, with no full '
          'model, model-wide KV cache, challenge computation or concurrent work.\n')
    print("Each variant ran in two fresh processes, with the second set in reverse order. Both sets gave "
          "the same deltas. The first capture column reports the decrease in free device memory from before "
          "preparation to replay. PyTorch reserve is included in that decrease. Retained measures the "
          "remaining decrease after graph release and emptying the allocator cache. Recapture gives the "
          "increment from the new baseline in that same process. Modules were already warm.")
    entries = []
    for name in ISO:
        a, b = [data[name+i]["records"] for i in ("01", "02")]
        first, again = [a[0], b[0]], [a[1], b[1]]
        def mib(rs, key="used", stage="replay"):
            return fixed(delta(t, key, stage) for t in rs)/MIB
        entries.append([LABEL[name], *[f"{v:g}" for v in (mib(first), mib(first, "reserved"),
                        mib(first, stage="released"), mib(again))]])
    table(["Operation", "First capture, MiB", "PyTorch reserve, MiB", "Retained, MiB", "Recapture, MiB"], entries)
    first = {n: delta(data[n+"01"]["records"][0], "used")/MIB for n in ISO}
    print(f'The interruptible attention graph cost {first["stop"]-first["uncut"]:g} MiB more than uncut stock '
          f'and {first["stop"]-first["stock_chunks"]:g} MiB more than gated chunks. The extra footprint '
          'survived sharing the progress buffer. The values outside PyTorch reserve are process-level '
          'observations. They do not identify a particular driver allocation.\n')
    print("### Launch resources\n")
    print("The profiler ran separately after the memory measurements. The table shows the main compute "
          "kernel per launch. Gate and resume launches execute separately. Shared memory here is on-chip.")
    entries = []
    for name in ("uncut", "stock_chunks", "stop", "reuse", "stock4", "co4"):
        kernels = data[name+"01"]["profile"]["kernels"][1:-1]
        cases = sorted({(t["block"][0], t["regs"], t["smem"]) for t in kernels if t["smem"]})
        for threads, regs, smem in cases:
            entries.append([LABEL[name], threads, regs, f"{smem/1024:g}"])
    gemm = row["cases"]["gu"]["resources"]
    for name in ("pp_plain", "pp_tile", "pp_step", "co_plain", "co_tile", "co_step"):
        t = gemm[name]["kernels"][0]
        entries.append(["gu "+name, t["block"][0], t["regs"], f'{t["smem"]/1024:g}'])
    table(["Operation", "Threads / block", "Registers / thread", "Shared KiB / block"], entries)


def render():
    data = audit()
    timing(data["timing01"])
    footprint(data)
    print("## Job records")
    checks = read(ROWS / "memcheck01.json")["runs"]
    table(["File stem", "Job", "Result"], [[n, "`"+d["meta"]["job_id"]+"`",
          (f'memcheck errors {checks[n+".json"]["errors"]}, ' if n+".json" in checks else "") +
          ("complete" if d["complete"] else "failed host check, excluded")] for n,d in data.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--write", action="store_true")
    args = parser.parse_args()
    buf = io.StringIO()
    with redirect_stdout(buf):
        render()
    if not (args.check or args.write):
        print(buf.getvalue(), end="")
        return
    path = HERE / "README.md"
    original = path.read_text()
    start, end = "<!-- measured -->\n", "<!-- end measured -->"
    before, after = original.split(start)
    _, tail = after.split(end)
    new = before + start + buf.getvalue() + end + tail
    if args.write:
        path.write_text(new)
    else:
        require(new == original, "tables differ from README.md")
        print("README.md matches the measured rows.")


if __name__ == "__main__":
    main()
