"""Recompute the decode study from relative timings. Only the table labels come from Markdown."""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLUMNS = ("control_s", "live_s", "delta_s", "delta_full_s", "delta_combined_halves_s")


def intervals(filename, key):
    with (HERE / filename).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {r[key]: np.array([float(r[k]) for k in COLUMNS]) for r in rows}
    return rows, data


def seconds(row, signed=False):
    return [f"{v:+.3f}" if signed and i >= 2 else f"{v:.3f}" for i, v in enumerate(row)]


def distribution(ns, trim=False):
    x = np.sort(ns) / 1000  # microseconds
    stats = [x.mean(), np.median(x)]
    if trim:
        edge = len(x) // 10
        stats.append(x[edge:-edge].mean())
    stats.extend(np.percentile(x, [10, 90]))
    return [len(x), *(f"{v:.1f}" for v in stats)]


def summarize():
    meta = json.loads((HERE / "runs.json").read_text())
    runs, n = meta["runs"], meta["steps"]
    baseline = json.loads((HERE.parent / "fullbank_controls.json").read_text())["units"]["decode"]
    host_rows, host = intervals("host.csv", "operation")
    _, gpu = intervals("gpu.csv", "interval")
    steps = np.genfromtxt(HERE / "steps.csv", delimiter=",", names=True,
                          dtype=None, encoding="utf-8").view(np.recarray)
    f, a, b = (steps[steps.pair == tag] for tag in ("f1", "a1", "b1"))
    for pair in (f, a, b):
        np.testing.assert_array_equal(pair.step, np.arange(1, n + 1))
        for field in ("batch", "imported", "reset"):
            np.testing.assert_array_equal(pair[field], f[field])
        for mode, times in (("s", pair.schedule_ns), ("l", pair.live_ns)):
            run = runs[pair.pair[0] + mode]
            np.testing.assert_allclose(times.sum() / 1e9, run["seconds"], atol=1e-8, rtol=0)
            np.testing.assert_equal(pair.detailed.sum(), run["timed_steps"])
    np.testing.assert_array_equal(a.detailed + b.detailed, np.ones(n))
    np.testing.assert_array_equal(a.detailed.reshape(-1, 2).sum(axis=1), np.ones(n // 2))

    groups = ("plan_local", "plan_import", "plan_digest", "plan placement plan_alloc plan_expiry",
              "after_model stage_upload", "stage_hidden", "stage_records", "stage_download")
    detail = [sum(host[k] for k in group.split()) for group in groups]
    yield [seconds(row[-2:]) for row in detail]

    def spread(row):
        return "{seconds_median:.3f} [{seconds_min:.3f}–{seconds_max:.3f}]".format(**row)

    s, l = baseline["schedule"], baseline["live"]
    gap = l["seconds_median"] - s["seconds_median"]
    serving = [[spread(s), spread(l), f"{gap:.3f}", "—", "—"]]
    for tag in ("p1", "f1", "a1", "b1"):
        live = runs[tag + "l"]
        control_s, live_s = runs[tag + "s"]["seconds"], live["seconds"]
        serving.append([*seconds([control_s, live_s, live_s - control_s]),
                        live["challenges"], f"{live['gpu_challenge_ns'] / 1e9:.3f}"])
    yield serving

    # A and B have opposite instrumentation choices on every step.
    timed_a = a.detailed.astype(bool)
    full, da, db = (p.live_ns - p.schedule_ns for p in (f, a, b))
    timed = np.where(timed_a, da, db)
    light = np.where(timed_a, db, da)
    imported = f.imported > 0
    reset = ~imported & (f.reset > 0)
    ordinary = ~imported & ~reset
    masks = (imported, reset, ordinary, np.ones(n, dtype=bool))
    yield [[m.sum(), *seconds([x[m].sum() / 1e9 for x in (full, timed, light)])] for m in masks]

    regions = {}
    for r in host_rows:
        regions.setdefault(r["region"], np.zeros(5))[:] += host[r["operation"]]
    total = sum(regions.values())
    np.testing.assert_allclose(total[-2:], [full.sum() / 1e9, timed.sum() / 1e9], atol=1e-6)
    yield [seconds(row, True) for row in regions.values()] + [seconds(total)]
    order = "forward logits transfer reset stage upload hidden records download ledger root"
    yield [seconds(gpu[key], True) for key in order.split()]

    # Reversing the sign on alternate treatments cancels fixed offsets between runs.
    clean = ordinary & (a.busy_engine == 0) & (b.busy_engine == 0)
    both = clean.reshape(-1, 2).all(axis=1)

    def cost(key):
        delta = (a[key] - b[key]) * np.where(timed_a, 1, -1)
        return delta.reshape(-1, 2).mean(axis=1)[both]

    control, live = cost("schedule_engine_ns"), cost("live_engine_ns")
    yield [distribution(x, trim=True) for x in (control, live, live - control)]
    counters = meta["counter_totals_ns"]
    yield [seconds([x / 1e9, y / 1e9, (y - x) / 1e9], True)
           for x, y in (counters[k] for k in ("pre", "post", "transfer", "reset"))]

    valid = ordinary & (f.busy_engine > 0) & (f.gpu_challenge_ns > 0) & (f.gpu_challenge_ns < 3e6)
    valid[[0, -1]] = False
    for shift in (-1, 1):
        valid &= np.roll(ordinary & (f.busy_engine == 0), shift)
        valid &= f.batch == np.roll(f.batch, shift)
    local = []
    for x in (f.live_engine_ns, full, f.forward_and_logits_delta_ns):
        neighbors = (np.roll(x, 1) + np.roll(x, -1)) / 2
        local.append(distribution((x - neighbors)[valid]))
    yield local + [distribution(f.gpu_challenge_ns[valid])]

    clocks = []
    for tag in ("f1s", "f1l", "a1s", "a1l", "b1s", "b1l"):
        v = runs[tag]["nvml"]
        clocks.append([tag, v["count"], f"{v['power_w']:.1f}", int(v["sm_clock_mhz"]),
                       int(v["mem_clock_mhz"]), f"{v['cap']:.1%}", f"{v['thermal']:.1%}", int(v["temp_c"])])
    yield clocks

    planner = meta["planner"]
    replay = np.array(planner["rows"])
    plain, nested = (replay[replay[:, 0] == k, 1:] / 1e6 for k in (0, 1))
    yield [[calls, f"{np.median(x):.1f} [{x.min():.1f}–{x.max():.1f}]"]
           for calls, x in zip([n, n, *planner["calls"]], [plain[:, 0], *nested.T], strict=True)]
    yield [[tag, r["job_id"], r["source_sha256"][:12], r["timed_steps"], f"{r['seconds']:.3f}",
            f"{meta['tokens'] / r['seconds']:.1f}", f"{r['max_step_ms']:.2f}"] for tag, r in runs.items()]

    gross = sum(row[1] for row in regions.values() if row[0] == 0)
    shared = total[2] - gross - host["meter"][2]
    quiet = ordinary & (np.where(timed_a, b.busy_wall, a.busy_wall) == 0)
    print(f"Live-only {gross:.3f} s, shared {shared:.3f} s, timing queries {host['meter'][2]:.3f} s")
    print(f"Planning and record submission {sum(detail)[2] / gross:.0%} of live-only time")
    print(f"Free memory checks {host['mem_info'][1]:.2f} s, ordinary steps {light[ordinary].sum()/light.sum():.0%} of light gap")
    print(f"{quiet.sum()} ordinary steps without overlap added {light[quiet].sum()/1e9:.2f} s "
          f"({light[quiet].sum()/light.sum():.0%}), median {np.median(light[quiet])/1e6:.2f} ms")
    print({k: v for k, v in meta.items() if not isinstance(v, dict)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare calculated cells with README.md")
    args = parser.parse_args()
    lines = (HERE / "README.md").read_text().splitlines()
    tables = [list(group) for is_table, group in groupby(lines, lambda line: line.startswith("|")) if is_table]
    count = 0
    for table, rows in zip(tables, summarize(), strict=True):
        print(*table[:2], sep="\n")
        for line, values in zip(table[2:], rows, strict=True):
            cells = [c.strip() for c in line.strip("|").split("|")]
            result = cells[:-len(values)] + list(map(str, values))
            print("| " + " | ".join(result) + " |")
            if args.check and cells != result:
                raise SystemExit(f"Mismatch in {table[0]}\nPublished row {line}")
            count += 1
        print()
    if args.check:
        print(f"Checked {count} rows across {len(tables)} tables.")


if __name__ == "__main__":
    main()
