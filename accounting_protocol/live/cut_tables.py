"""Tables of the decode attention cut (live/cut.py), on a CPU: the lab rows (results/pause_lab/*decode_cut*) and the
live demo's rows (results/live/decode_cut).

    python live/cut_tables.py                     print the tables
    python live/cut_tables.py collect RUN OUT     the row of a live run (its summary, and per step: wall time, forward
                                                  rows, whether a challenge fell in it), from the run folder
"""
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "results" / "pause_lab"
LIVE = ROOT / "results" / "live" / "decode_cut"
BATCHES = ("d28", "d20", "d12", "d6", "d3", "l10", "l28")


def pct(x):
    return f"{100 * x:+.1f}%"


def lab():
    rows = {b: json.loads((LAB / f"sweep_decode_cut_{b}.json").read_text()) for b in BATCHES
            if (LAB / f"sweep_decode_cut_{b}.json").exists()}
    if not rows:
        return
    print("## Lab: the cut on one layer's kernels (pause_lab), per padded decode batch\n")
    print("| Batch | Requests (padded) | Contexts | Context tokens | Uncut layer, ms | Rounds | Pause trials | Job |")
    print("|---|---:|---|---:|---:|---:|---:|---|")
    for b, d in rows.items():
        c = d["contexts"]
        print(f"| {b} | {len(c)} ({d['padded_to']}) | {min(c):,}-{max(c):,} | {sum(c):,} | "
              f"{d['configs']['none']['per_layer_ms_median']:.3f} | {d['rounds']} | {d['trials']} | "
              f"{d['meta']['job_id']} |")
    names = [n for n in next(iter(rows.values()))["configs"] if n not in ("none", "none2")]
    print("\nAdded time per layer, median of paired rounds [quartiles]; then pause latency median / p99 / max, µs "
          "(a request at a random time to the parked report).\n")
    print("| Option | " + " | ".join(rows) + " |")
    print("|---|" + "---|" * len(rows))
    for n in ["none2"] + names:
        cells = []
        for d in rows.values():
            e = d["configs"][n]
            cell = f"{pct(e['overhead_median'])} [{pct(e['overhead_q25_q75'][0])}, {pct(e['overhead_q25_q75'][1])}]"
            if e.get("pause_us"):
                p = np.percentile(e["pause_us"], [50, 99, 100])
                cell += f"<br>{p[0]:.0f} / {p[1]:.0f} / {p[2]:.0f}"
            cells.append(cell)
        print(f"| {n} | " + " | ".join(cells) + " |")
    m = next(iter(rows.values()))["meta"]
    sm = [r["clocks"]["sm_clock_mhz_p5_p50_p95"][1] for r in rows.values()]
    pw = [r["clocks"]["power_w_p5_p50_p95"][1] for r in rows.values()]
    print(f"\nBoard: {m['board']}, {m['gpu']}, power cap {m['power_cap_w']:.0f} W; per sweep median SM clock "
          f"{min(sm):.0f}-{max(sm):.0f} MHz, median power {min(pw):.0f}-{max(pw):.0f} W; torch {m['torch']}, "
          f"vLLM {m['vllm']}. Each sweep: " + ", ".join(f"{b} job {r['meta']['job_id']}" for b, r in rows.items()) + ".")
    for b in BATCHES:
        p = LAB / f"check_decode_cut_{b}.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        u = next(iter(c["units"].values()))["options"]
        same = [n for n, o in u.items() if o["x_identical"] and o["kv_identical"]]
        diff = {n: o for n, o in u.items() if not o["x_identical"]}
        paused = [r["identical"] for o in u.values() for r in o["paused_runs"]]
        inside = sum(r["gate_id"] != -1 for o in u.values() for r in o["paused_runs"])
        print(f"\nCheck {b} (job {c['meta']['job_id']}): identical to the uncut forward: {', '.join(same)}. Cut options: "
              f"attention output max difference {max(o['att_max_abs_diff'] for o in diff.values()):.4f} "
              f"(largest value {max(o['att_max_abs'] for o in diff.values()):.4f}); paused runs identical to the same "
              f"option unpaused: {sum(paused)} of {len(paused)} ({inside} parked inside the forward, the others after "
              f"its end).")
    san = LAB / "sanitizer_decode_cut.json"
    if san.exists():
        print("\ncompute-sanitizer at reduced size (contexts / 16), before the full-size runs:\n")
        print("| Run | Job | Tool | Errors | Exit | Failed checks |")
        print("|---|---|---|---:|---:|---:|")
        for r in json.loads(san.read_text())["runs"]:
            print(f"| {r['run']} | {r['job_id']} | {r['tool']} | {r['errors']} | {r['exit']} | {r['failed_checks']} |")


def collect(run, out):
    """Steps of a live run: coverage.bin (online.py: per step the time since the previous step's end, ns, ... forward
    rows) and the witness log's challenges (a challenge counted against the steps after its commit count T: T + 1,
    which it may park, and T + 2, whose start a reply may delay)."""
    import witness_log
    run = Path(run)
    row = json.loads((run / "summary.json").read_text())
    cov = np.fromfile(run / "coverage.bin", "<i8").reshape(-1, 5)
    st = witness_log.state(witness_log.read(run / "witness.log"))
    hit = np.zeros(len(cov), bool)
    for c in st["challenges"]:
        for t in (c["T"] + 1, c["T"] + 2):
            if 1 <= t <= len(cov):
                hit[t - 1] = True
    # FA3's split choice on the run's own decode batches (contexts from the private step records; only these counts
    # leave the run folder): tiles (kv heads x splits) of vLLM's one call and of the largest group call of
    # requests:4 with FA3's splits and with the one-wave cap, on 132 SMs
    from state import Step
    import cut
    off = np.fromfile(run / "index.bin", "<u8").tolist()
    data = (run / "steps.bin").read_bytes()
    fa3 = []
    for t, (a, b) in enumerate(zip(off[:-1], off[1:]), 1):
        s = Step.decode(t, data[a:b])
        fw = s.rows[s.ni:]
        if len(fw) == 0 or len(fw) > SIZES[-1] or len(np.unique(fw[:, 0])) != len(fw):
            fa3.append([0, 0, 0, 0, 0])
            continue
        ctx = (fw[:, 1] + 1).tolist() + [0] * (next(x for x in SIZES if x >= len(fw)) - len(fw))
        g = cut.bounds(cut.parse("requests:4"), ctx)
        tiles = lambda c, cap=32: 8 * sum(cut.fa3_splits(c, 132, max_splits=cap))
        calls = [ctx[s0:s1] for s0, s1 in zip(g, g[1:])]
        fa3.append([len(ctx), tiles(ctx), max(tiles(c) for c in calls),
                    max(tiles(c, cut.split_cap(c, 132)) for c in calls), len(calls)])
    row["steps"] = dict(columns=["wall_us", "forward_rows", "challenged", "padded", "uncut_tiles",
                                 "max_group_tiles_fa3", "max_group_tiles_capped", "groups"],
                        rows=[[int(dt // 1000), int(n), int(h), *f] for (dt, *_, n), h, f in zip(cov, hit, fa3)])
    with open(out, "x") as f:
        json.dump(row, f, indent=1)


SIZES = (1, 2, 4, 8, 16, 24, 32)      # vLLM's CUDA-graph batch sizes up to the demo's decode batches


BINS = ((1, 4), (5, 8), (9, 16), (17, 24), (25, 32))


def fa3_table(rows):
    st = np.array([x for r in rows for x in r["steps"]["rows"] if len(x) > 3 and x[3] > 0])
    print("FA3's split choice on the run's decode steps: tiles of one call (kv heads x splits; one wave is 132 SMs), "
          "per padded batch size.\n")
    print("| Padded batch | Steps | vLLM's one call: tiles, median [max]; steps over one wave | requests:4, largest "
          "group call with FA3's splits: median [max]; steps with a group over one wave | with the cap: max |")
    print("|---:|---:|---|---|---|")
    for b in sorted(set(st[:, 3].tolist())):
        x = st[st[:, 3] == b]
        print(f"| {b} | {len(x)} | {np.median(x[:, 4]):.0f} [{x[:, 4].max()}]; {(x[:, 4] > 132).sum()} | "
              f"{np.median(x[:, 5]):.0f} [{x[:, 5].max()}]; {(x[:, 5] > 132).sum()} | {x[:, 6].max()} |")


def stages_table(path):
    d = json.loads(path.read_text())["runs"]
    print("Reply stages (live/reply_stages.py --json), ms: median / p90 / p99 / max.\n")
    print("| Run | Replies | n | nonce sent -> reply received | wait for a gate | challenge launch -> first kernel |")
    print("|---|---|---:|---|---|---|")
    fmt = lambda q: " / ".join(f"{x:.3f}" for x in q)
    for name, r in d.items():
        for g, v in r["groups"].items():
            if g == "no step in flight":
                continue
            start = v.get("challenge launch -> first kernel running")
            wait = v["wait for a gate (or the forward's end)"]
            print(f"| {name} | {g} | {v['n']} | {fmt(v['witness: nonce sent -> reply received'])} | "
                  f"{fmt(wait)} | {fmt(start) if start else '-'} |")


def audit_table(path):
    d = json.loads(path.read_text())
    m = d["meta"]
    print(f"Audit (job {m['job_id']}, `{m['command']}`; plan {d['decode_attention_cut']}): "
          f"{sum(v['response_match'] for v in d['verified'])} of {len(d['verified'])} {d['selection']} replies "
          f"accepted.\n")
    print("| Challenge | Commit count | Gate | Kind | Forwards replayed | Response matches |")
    print("|---:|---:|---:|---|---:|---|")
    after = (d["decode_attention_cut"] or {}).get("gate_after_attention", 0)
    for v in d["verified"]:
        g = v["gate"]
        kind = ("no step in flight" if g is None else "forward finished" if g == -1 else
                "after the attention op" if g % 1000 == after else "between attention groups")
        print(f"| {v['cid']} | {v['T']} | {g} | {kind} | {v['forwards']} | {v['response_match']} |")


def run_line(name, r):
    m = r["meta"]
    return (f"{name}: job {m['job_id']}, {m['gpu']} (board b, power cap {m['power_cap_w']:.0f} W), vLLM {m['vllm']}, "
            f"`{m['command']}`, files changed during the run: {', '.join(m['files_changed_during_run']) or 'none'}; "
            f"{r['work']['steps']} steps in {r['work']['seconds']:.2f} s, {r['protocol']['challenges']} challenges")


def live():
    tests = LIVE / "tests"
    if (tests / "run-b-cut.json").exists():
        r = json.loads((tests / "run-b-cut.json").read_text())
        print("\n## Live decode run with the cut (a test run, --check)\n")
        print(run_line("run-b-cut", r) + ".\n")
        fa3_table([r])
        print()
        if (tests / "stages.json").exists():
            stages_table(tests / "stages.json")
            print()
        if (tests / "audit-b-cut.json").exists():
            audit_table(tests / "audit-b-cut.json")
    rows = {p.stem: json.loads(p.read_text()) for p in sorted((p for p in LIVE.glob("*.json") if p.stem[0].isdigit()),
                                                              key=lambda p: int(p.stem.split("-")[0]))
            if p.stem[0].isdigit()}
    if not rows:
        return
    print("\n## Live decode runs with and without the cut (board b)\n")
    m = next(iter(rows.values()))["meta"]
    print(f"{m['gpu']}, power cap {m['power_cap_w']:.0f} W, vLLM {m['vllm']}, torch {m['torch']}; command "
          f"`{m['command']}` (with `--cut requests:4+cap` for the cut). Runs in the order of their number, each in a "
          f"fresh process. Step wall time: from the end of the previous step to the end of this one (online.py), "
          f"over the steps in which no challenge fell (a challenge counts against the steps T + 1 and T + 2), by the "
          f"step's decode batch size.\n")
    print("| Run | Cut | Job | Files changed during the run | Steps | Seconds | Challenges | Steps without a "
          "challenge | Step wall time, ms: median per batch size (" + ", ".join(f"{a}-{b}" for a, b in BINS) + ") |")
    print("|---|---|---|---|---:|---:|---:|---:|---|")
    per = {}
    for name, r in rows.items():
        st = np.array(r["steps"]["rows"])
        free = st[(st[:, 2] == 0)][1:]
        meds = []
        for a, b in BINS:
            m = free[(free[:, 1] >= a) & (free[:, 1] <= b), 0]
            meds.append(float(np.median(m)) / 1e3 if len(m) else None)
        plan = r.get("decode_attention_cut")
        import cut
        label = "none" if plan is None else cut.text(plan)
        per.setdefault(label, []).append(meds)
        print(f"| {name} | {label} | {r['meta']['job_id']} | {', '.join(r['meta']['files_changed_during_run']) or 'none'}"
              f" | {r['work']['steps']} | {r['work']['seconds']:.2f} | {r['protocol']['challenges']} | {len(free)} | "
              + ", ".join("-" if x is None else f"{x:.1f}" for x in meds) + " |")
    secs = {}
    for r in rows.values():
        plan = r.get("decode_attention_cut")
        secs.setdefault("none" if plan is None else "cut", []).append(r["work"]["seconds"])
    if len(secs) == 2:
        a, b = median(secs["none"]), median(secs["cut"])
        print(f"\nRun time (same {next(iter(rows.values()))['work']['steps']} steps each), median [min, max]: without "
              f"the cut {a:.2f} s [{min(secs['none']):.2f}, {max(secs['none']):.2f}], {len(secs['none'])} runs; with it "
              f"{b:.2f} s [{min(secs['cut']):.2f}, {max(secs['cut']):.2f}], {len(secs['cut'])} runs; "
              f"{100 * (b / a - 1):+.1f}%.")
    base = per.get("none")
    if base:
        print("\nAdded step wall time against the runs without the cut, per batch-size bin: median over runs of the "
              "per-run medians, ms [min, max over runs].\n")
        print("| Cut | " + " | ".join(f"{a}-{b}" for a, b in BINS) + " |")
        print("|---|" + "---|" * len(BINS))
        b0 = [median(x[i] for x in base if x[i] is not None) for i in range(len(BINS))]
        for label, runs in per.items():
            if label == "none":
                continue
            cells = []
            for i in range(len(BINS)):
                d = [x[i] - b0[i] for x in runs if x[i] is not None]
                cells.append(f"{median(d):+.2f} ({100 * median(d) / b0[i]:+.1f}%) [{min(d):+.2f}, {max(d):+.2f}]"
                             if d else "-")
            print(f"| {label} | " + " | ".join(cells) + " |")
    print()
    fa3_table(rows.values())
    if (LIVE / "stages.json").exists():
        print()
        stages_table(LIVE / "stages.json")
    for a in sorted(LIVE.glob("audit-*.json")):
        print()
        audit_table(a)


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        collect(sys.argv[2], sys.argv[3])
    else:
        lab()
        live()
