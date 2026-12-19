"""Tables for the side-by-side README, from results/side_by_side/board.json. CPU only."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = HERE.parent / "results" / "side_by_side" / "board.json"
NAMES = {"chal": "stock (chal.py)", "s1": "s1: like stock", "k3": "k3: K shared, 48 lanes/SM",
         "k4": "k4: K shared, 64 lanes/SM", "p2": "p2: 2 lanes/warp, 64 lanes/SM",
         "p2k3": "p2k3: 2 lanes/warp, 96 lanes/SM"}
LOADS = {"attn": "attention", "gemm": "gate-up GEMM", "layer": "whole layer"}


def load(path=ROWS):
    return json.loads(Path(path).read_text())


def q(a):
    a = np.asarray(a, dtype=float)
    return np.percentile(a, [50, 25, 75, 99, 100]) if len(a) else [np.nan] * 5


def ms(a):
    m, lo, hi, p99, mx = q(a)
    return f"{m / 1e6:.3f} [{lo / 1e6:.3f}, {hi / 1e6:.3f}]", f"{p99 / 1e6:.3f} / {mx / 1e6:.3f}"


def table(head, body):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


def span(t):
    return t["after"] - t["before"]


def select(trials, **kw):
    return [t for t in trials if all(t.get(k) == v for k, v in kw.items())]


def main(path=ROWS):
    d = load(path)
    tr, m = d["trials"], d["meta"]
    variants = ["chal"] + [v for v in d["variants"]]
    parts = sorted(int(p) for p in d["partitions"])
    rounds = d["config"]["rounds"]
    print(f"Measured on {m['board']}, {m['gpu']}, {m['power_cap_w']:.0f} W. Job `{m['job_id']}`. "
          f"{rounds} rounds, every combination once per round in shuffled order. "
          f"Values are medians [25th, 75th percentiles] unless marked otherwise.\n")
    base = np.median([span(t) for t in select(tr, part=None, variant="chal", load="none")])

    print("### Variants\n")
    body = [[NAMES[v], a["registers"], a["local_bytes"], a["blocks_per_sm"],
             a["blocks_per_sm"] * 16 * (2 if v.startswith("p2") else 1)]
            for v, a in d["variants"].items()]
    print(table(["Variant", "Registers", "Spill bytes", "Blocks per SM", "Lanes per SM"], body))

    print("\n### The challenge on part of an idle board\n")
    print(f"Time from the mark before the launch to the mark after it, in ms. The stock kernel on the whole "
          f"board took {base / 1e6:.3f} ms. Ratio: median over that.\n")
    head = ["Variant"] + [f"{d['partitions'][str(p)]['sms']} SMs" for p in parts] + ["132 SMs"]
    body = []
    for v in variants:
        row = [NAMES[v]]
        for p in [*parts, None]:
            a = [span(t) for t in select(tr, part=p, variant=v, load="none")]
            row.append(f"{np.median(a) / 1e6:.3f} ({np.median(a) / base:.2f}×)")
        body.append(row)
    print(table(head, body))

    for p in parts:
        sms, rest = d["partitions"][str(p)]["sms"], d["partitions"][str(p)]["rest"]
        print(f"\n### {sms} SMs for the challenge, the forward on the other {rest}\n")
        print("Challenge time in ms, from the mark before its launch. The request is when the waiting kernel "
              "released it at a random point of a forward iteration; request to start is in µs.\n")
        body = []
        for v in variants:
            idle = np.median([span(t) for t in select(tr, part=p, variant=v, load="none")])
            for ld in LOADS:
                a = select(tr, part=p, variant=v, load=ld)
                s = [span(t) for t in a]
                med, tail = ms(s)
                gap = [(t["before"] - t["request"]) / 1e3 for t in a]
                body.append([NAMES[v], LOADS[ld], med, tail, f"{np.median(s) / idle:.2f}",
                             f"{np.median(gap):.1f} / {max(gap):.1f}", f"{np.median(s) / base:.2f}"])
        print(table(["Variant", "Forward on the rest", "Challenge, ms", "p99 / max, ms", "vs idle part",
                     "Request to start, µs", "vs whole board"], body))

    print("\n### What the forward loses\n")
    print("Forward iteration time in ms on the whole board and on the rest of each partition (forward alone). "
          "Delay: the forward's time from the iteration before the challenge to its last iteration, minus the "
          "same without a challenge (median of those), in µs, for the challenge kernel stated.\n")
    head = ["Forward", "132 SMs, ms"] + [f"{d['partitions'][str(p)]['rest']} SMs, ms" for p in parts]
    body = []
    for ld in LOADS:
        row = [LOADS[ld]]
        for p in [None, *parts]:
            a = [t["ticks"][2] - t["ticks"][1] for t in select(tr, part=p, variant=None, load=ld)]
            row.append(f"{np.median(a) / 1e6:.3f}")
        body.append(row)
    print(table(head, body))
    print()
    head = ["Forward", "Challenge"] + [f"delay with {d['partitions'][str(p)]['sms']} SMs taken, µs" for p in parts]
    body = []
    for ld in LOADS:
        for v in variants:
            row = [LOADS[ld], NAMES[v]]
            for p in parts:
                sh = select(tr, part=p, variant=None, load=ld)
                ref = np.median([t["ticks"][-1] - t["ticks"][1] for t in sh])
                a = [t["ticks"][-1] - t["ticks"][1] - ref for t in select(tr, part=p, variant=v, load=ld)]
                row.append(f"{np.median(a) / 1e3:.0f} [{np.percentile(a, 25) / 1e3:.0f}, "
                           f"{np.percentile(a, 75) / 1e3:.0f}]")
            body.append(row)
    print(table(head, body))

    print("\n### SM clock during the challenge\n")
    print("From clock64 and the global timer over the run of block 0's first warp, MHz.\n")
    body = []
    for p in parts:
        for ld in ["none", *LOADS]:
            a = [t["clock_mhz"] for t in select(tr, part=p, load=ld) if t["variant"] not in (None, "chal")]
            body.append([d["partitions"][str(p)]["sms"], "idle" if ld == "none" else LOADS[ld],
                         f"{np.median(a):.0f} [{np.percentile(a, 25):.0f}, {np.percentile(a, 75):.0f}]"])
    print(table(["Challenge SMs", "Forward on the rest", "SM clock, MHz"], body))
    print("\nThe challenge alone on the whole board, by what the previous trial (shuffled order) ran beside or "
          "before it:\n")
    after = {}
    for a, c in zip(tr, tr[1:]):
        if c["part"] is None and c["load"] == "none" and c["variant"] not in (None, "chal"):
            after.setdefault("idle" if a["load"] == "none" else LOADS[a["load"]], []).append(c["clock_mhz"])
    body = [[k, len(v), f"{np.median(v):.0f} [{np.percentile(v, 25):.0f}, {np.percentile(v, 75):.0f}]"]
            for k, v in sorted(after.items())]
    print(table(["Previous trial's forward", "Runs", "SM clock, MHz"], body))

    print("\n### Checks\n")
    ex = [t["exact"] for t in tr if t["variant"]]
    out = [t.get("sm_outside", 0) for t in tr if t["variant"]]
    print(f"{sum(ex)}/{len(ex)} challenge runs matched chal.py's checkpoints byte for byte. "
          f"{sum(1 for o in out if o)} runs used an SM outside their partition. "
          f"Forward outputs on each partition matched the whole board: "
          f"{sum(d['load_checks'].values())}/{len(d['load_checks'])}.")


if __name__ == "__main__":
    main(*sys.argv[1:])
