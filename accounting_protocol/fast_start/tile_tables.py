"""Reproduce the GEMM tables on a CPU from a row made by tile.py."""
import json
import sys

import numpy as np


def counts(encoded, steps, tiles):
    """Decode cumulative grants per CTA. Count padded hardware work even for
    the short final M tile. Partners each compute one different output tile.
    """
    if not encoded or steps <= 0 or tiles <= 0 or encoded[::2] != encoded[1::2]:
        raise ValueError("invalid shape or disagreeing cluster partners")
    done = 0
    partial = []
    stopped = 0
    for v in encoded:
        issued = ~v if v < 0 else v
        whole, frac = divmod(issued, steps)
        if v < 0:
            stopped += 1
        elif frac:
            raise ValueError("incomplete tile without stop")
        if frac:
            partial.append(frac)
        done += whole
    if done + stopped > tiles or (not stopped and done != tiles):
        raise ValueError("inconsistent completed tile count")
    return dict(committed_tiles=done, stopped_ctas=stopped, partial_tiles=len(partial),
                redone_steps=sum(partial), redo_pct=100 * sum(partial) / (steps * tiles))


def work(case, trial):
    encoded = [v for v in trial["cluster_counts"] for _ in range(2)]
    if len(encoded) != case["ctas"]:
        raise ValueError("missing cluster counters")
    return counts(encoded, case["steps"], case["tiles"])


def spread(values, digits=1):
    if not values:
        return "—"
    lo, mid, hi = np.percentile(values, [25, 50, 75])
    return f"{mid:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def waits(values):
    if not values:
        return "—"
    return f"{spread(values)} / {np.percentile(values, 99):.1f} / {max(values):.1f}"


def label(case):
    return f'{case["m"]:,} {case["name"]} {case["tile_m"]}×{case["tile_n"]}'


def show(row):
    meta, plan, cases = row["meta"], row["plan"], row["cases"]
    kind = "Reduced GEMM correctness checks" if plan["small"] else "Measured FP8 GEMMs"
    print(f'### {kind} on {meta["board"]}, {meta["gpu"]}, {meta["power_cap_w"]:g} W, job `{meta["job_id"]}`')
    print()
    checks = [v for c in cases for v in c["no_stop"].values()]
    forced = [v for c in cases for v in c["forced"]]
    native = [v for c in cases for v in c["trials"]]
    latencies = [r for r in native if r["pause_us"] is not None]
    print(f'Output matched vLLM byte for byte in {sum(checks)}/{len(checks)} no-stop graph checks, '
          f'{sum(v["identical"] for v in forced)}/{len(forced)} forced resumes and '
          f'{sum(v["identical"] for v in native)}/{len(native)} native request trials. '
          f'Before forced resume, {sum(v["partial_exact"] for v in forced)}/{len(forced)} '
          'outputs held complete reference tiles and untouched poison elsewhere.')
    if plan["small"]:
        print(f'Forced grant counts per CTA were {[t["after"] for t in cases[0]["forced"]]}. '
              f'The native thread released {len(latencies)} parks.')
        return
    print()
    print(f'No-stop CUDA event times in ms per GEMM, median [quartiles]. '
          f'{plan["reps"]} calls per graph, {plan["rounds"]} paired rounds. '
          'Costs are paired percentage changes. Both interruptible graphs include gate and resume.')
    print()
    print("| rows · GEMM · tile | N × K | vLLM ms | boundary ms | step ms | step vs vLLM % | step vs boundary % |")
    print("|---|---|---|---|---|---|---|")
    for c in cases:
        ms = [spread(c["ms"][v], 3) for v in ("vllm", "tile", "step")]
        overhead = [spread([100 * (t - 1) for t in c["step_over"][v]], 2) for v in ("vllm", "tile")]
        print(f'| {label(c)} | {c["n"]:,} × {c["k"]:,} | ' + " | ".join(ms + overhead) + " |")
    print()
    print(f'Host request to observed park in µs, median [quartiles] / p99 / maximum. '
          f'{plan["pauses"]} requests per method and shape. A gate after GEMM signals that all CTAs finished. '
          f'The release follows {plan["hold_us"]:,} µs later.')
    print()
    print("| rows · GEMM · tile | parks boundary / step | boundary µs | step µs | step parks with partial tiles |")
    print("|---|---|---|---|---|")
    for c in cases:
        b, s = ([t for t in c["trials"] if t["variant"] == v and t["pause_us"] is not None]
                for v in ("tile", "step"))
        partial = sum(work(c, t)["partial_tiles"] > 0 for t in s)
        print(f'| {label(c)} | {len(b)} / {len(s)} | {waits([t["pause_us"] for t in b])} | '
              f'{waits([t["pause_us"] for t in s])} | {partial} |')
    print()
    print("Timing check. The host can issue a request before graph submission returns. The last column "
          "restricts step parks to requests after submission with at least one interrupted tile. "
          "A late request may park after the GEMM already finished.")
    print()
    print("| rows · GEMM · tile | early boundary / step | step parks with no stopped CTA | filtered n | step µs |")
    print("|---|---|---|---|---|")
    for c in cases:
        parked = [t for t in c["trials"] if t["pause_us"] is not None]
        early = [sum(t["trigger_us"] < t["enqueued_us"] and t["variant"] == v for t in parked)
                 for v in ("tile", "step")]
        s = [t for t in parked if t["variant"] == "step"]
        completed = sum(not work(c, t)["stopped_ctas"] for t in s)
        filtered = [t["pause_us"] for t in s if t["trigger_us"] >= t["enqueued_us"]
                    and work(c, t)["partial_tiles"]]
        print(f'| {label(c)} | {early[0]} / {early[1]} | {completed} | {len(filtered)} | {waits(filtered)} |')
    print()
    print("Redone work per observed step park, median [quartiles]. Counts include every CTA of a multicast cluster. "
          "The denominator includes the padded rows of a ragged final tile.")
    print()
    print("| rows · GEMM · tile | K steps per tile | partial tiles | K steps redone | % of GEMM | max % |")
    print("|---|---|---|---|---|---|")
    for c in cases:
        stops = [work(c, r) for r in c["trials"] if r["variant"] == "step" and r["pause_us"] is not None]
        pct = [w["redo_pct"] for w in stops]
        peak = f"{max(pct):.3f}" if pct else "—"
        print(f'| {label(c)} | {c["steps"]} × {c["tile_k"]} | {spread([w["partial_tiles"] for w in stops])} | '
              f'{spread([w["redone_steps"] for w in stops])} | {spread(pct, 3)} | {peak} |')
    print()
    stalls = [s for c in cases for s in c["stalls"]]
    missed = len(native) - len(latencies)
    print(f'Graphs over 500 ms wall time — {len(stalls)}. Requests that missed the gate — {missed}.')
    sample = row["clocks"]
    if sample and sample["samples"]:
        lo, mid, hi = sample["sm_clock_mhz_p5_p50_p95"]
        print(f'SM clock p5 / median / p95 was {lo:.0f} / {mid:.0f} / {hi:.0f} MHz '
              f'over {sample["samples"]} samples.')


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with open(path) as f:
            show(json.load(f))
