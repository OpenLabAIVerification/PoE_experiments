"""Private cross-check of active demand and eligibility by the age of the last write."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from hbm32.image import PRIVATE, RESULTS
from hbm32.online import load_log
from hbm32.service import NS, read
from hbm32.witness import Record

ROW = 1 << 18
HORIZONS = (32, 128, 512, 1024, 2048, 4096, 8192)
LENGTH = 1800 * NS


def demand_stats(cuts, capacity, nvml_capacity, warmup_ns=180 * NS):
    """Partition all time, including the first ramp and shorter dips after it.

    A cut holds (duration_ns, active_rows, active_requests, releasing_rows).
    The stricter count drops all rows released at the next cut for the entire
    interval while withholding credit for any newly written rows.
    """
    total = sum(dt for dt, *_ in cuts)
    if not 0 <= warmup_ns < total or not 0 < capacity <= nvml_capacity:
        raise ValueError("invalid duration or capacity")
    clock = after = live = people = strict = above = below = longest = 0
    after_above = dips = nvml_above = strict_above = 0
    first = None
    for dt, n, k, releasing in cuts:
        if dt < 0 or not 0 <= releasing <= n or k < 0 or n * ROW > capacity:
            raise ValueError("invalid demand interval")
        if not dt:
            continue
        volume = n * ROW
        low = (n - releasing) * ROW
        late = max(0, clock + dt - max(clock, warmup_ns))
        after += volume * late
        live += volume * dt
        strict += low * dt
        people += k * dt
        if 10 * low >= 7 * capacity:
            strict_above += dt
        if 10 * volume >= 7 * nvml_capacity:
            nvml_above += dt
        if 10 * volume >= 7 * capacity:
            if first is None:
                first = clock
            above += dt
            after_above += late
            below = 0
        elif first is not None:
            if not below:
                dips += 1
            below += dt
            longest = max(longest, below)
        clock += dt
    return dict(
        seconds=total / NS,
        mean_active_rows=live / (total * ROW),
        mean_concurrent=people / total,
        active_rows_per_active_request=live / (people * ROW) if people else None,
        fraction=live / (capacity * total),
        seconds_above_or_equal_70=above / NS,
        first_70_s=None if first is None else first / NS,
        later_dips=dips,
        longest_later_dip_s=longest / NS,
        below_after_first_s=None if first is None else (total - above - first) / NS,
        after_warmup=dict(
            omitted_s=warmup_ns / NS,
            fraction=after / ((total - warmup_ns) * capacity),
            time_above_or_equal_70=after_above / (total - warmup_ns),
        ),
        excluding_next_releases=dict(
            fraction=strict / (capacity * total),
            time_above_or_equal_70=strict_above / total,
        ),
        nvml=dict(
            nonweight_B=nvml_capacity,
            fraction=live / (nvml_capacity * total),
            time_above_or_equal_70=nvml_above / total,
        ),
    )


def durations(starts, end, t):
    """Row-nanoseconds before the write's age reaches the given step count."""
    starts = starts[starts != 0]
    if not starts.size:
        return Counter()
    enter = t[starts]
    stop = t[end]
    maximum = len(t) - 1
    d = Counter(all=int(np.sum(stop - enter)))
    for k in HORIZONS:
        at = np.minimum(starts + k, maximum)
        d[k] = int(np.sum(np.minimum(stop, t[at]) - enter))
    return d


def measure(public, log):
    ledger = Record(public / "witness.jsonl")
    coverage = read(public / "coverage.json")
    if ledger.digest != coverage["evidence"]["receipt"]:
        raise ValueError("coverage source")
    window = coverage["windows"]["evaluation"]
    capacity = window["nonweight"]
    slots = read(public / "metadata.json")["image"]["slots"]
    t = np.array([v["received_ns"] for v in ledger.cuts], dtype=np.int64)
    t -= t[0]
    if t[-1] < LENGTH:
        raise ValueError("short trace")
    t = np.minimum(t, LENGTH)
    active = 0
    active_time = Counter()
    assigned = Counter()
    active_age = Counter()
    stamp = np.zeros(slots, dtype=np.int32)
    present = np.zeros(slots, bool)
    owner = {}
    above = first = 0
    eligible_steps = 0
    writes = 0
    stop = int(np.searchsorted(t, LENGTH))
    events = load_log(log)
    demand = []
    for i in range(1, stop + 1):
        dt = int(t[i] - t[i - 1])
        active_time[active] += dt
        if active * ROW * 10 >= capacity * 7:
            if not above:
                first = int(t[i - 1])
            above += dt
        e, accepted, batch = next(events)
        if e["step"] != i:
            raise ValueError("missing step")
        leaving = sum(len(owner[r]) for r in e["release"])
        demand.append((dt, active, len(owner), leaving))
        if i == stop:
            break
        for r in e["release"]:
            s = owner.pop(r)
            if not np.all(present[s]):
                raise ValueError("inactive release")
            active_age.update(durations(stamp[s], i, t))
            active -= len(s)
            present[s] = False
        p = 0
        for r, pos, n in e["write"]:
            entry = owner.setdefault(r, [])
            if len(entry) != pos:
                raise ValueError("shared prefixes unsupported")
            entry.extend(batch["slot"][p : p + n].tolist())
            p += n
        new = batch["slot"]
        if p != len(batch) or np.any(present[new]) or len(set(new.tolist())) != p:
            raise ValueError("unaccounted write")
        assigned.update(durations(stamp[new], i, t))
        present[new] = True
        stamp[new] = i
        active += p
        writes += p
        if i >= 4096:
            eligible_steps += 1
    events.close()
    active_age.update(durations(stamp[present], stop, t))
    assigned.update(durations(stamp, stop, t))
    byte_time = sum(n * dt for n, dt in active_time.items())
    if (
        sum(active_time.values()) != LENGTH
        or byte_time != active_age["all"]
        or abs(ROW * byte_time / LENGTH - window["mean_bytes"]["active"]) > 0.01
        or abs(ROW * assigned["all"] / LENGTH - window["mean_bytes"]["real_kv"]) > 0.01
    ):
        raise ValueError("interval partition or byte-time mismatch")
    a = active_age["all"]
    s = assigned["all"] - a
    stats = demand_stats(demand, capacity, window["nvml_nonweight"])
    if (
        stats["fraction"] != a * ROW / (LENGTH * capacity)
        or stats["first_70_s"] != (first / NS if above else None)
        or stats["seconds_above_or_equal_70"] != above / NS
    ):
        raise ValueError("demand cross-check")
    rows = {}
    for k in HORIZONS:
        old = assigned["all"] - assigned[k]
        rows[k] = dict(
            active_share=active_age[k] / a,
            stale_share=(assigned[k] - active_age[k]) / s if s else None,
            assigned_share=assigned[k] / assigned["all"],
            average_older_B=old * ROW / LENGTH,
            active_older_B=(a - active_age[k]) * ROW / LENGTH,
            eligible_fraction_of_all_slots=assigned[k] / (slots * LENGTH),
        )

    def quantile(p):
        total = 0
        for n in sorted(active_time):
            total += active_time[n]
            if total >= p * LENGTH:
                return n * ROW / capacity
        raise RuntimeError("empty")

    return dict(
        seconds=LENGTH / NS,
        cuts=stop,
        writes_before_last=writes,
        full_history_steps=eligible_steps,
        minimum_tokens_for_70=(7 * capacity + 10 * ROW - 1) // (10 * ROW),
        active_mean_B=a * ROW / LENGTH,
        active_mean=a * ROW / (LENGTH * capacity),
        demand=stats,
        first_70_s=first / NS if above else None,
        fraction_time_at_least_70=above / LENGTH,
        active_quantiles={
            f"p{int(p * 100):02}": quantile(p) for p in (0.01, 0.05, 0.5, 0.95, 0.99)
        },
        origin_eligibility=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--public", type=Path, default=RESULTS)
    p.add_argument("--private", type=Path, default=PRIVATE)
    a = p.parse_args()
    for name in a.names:
        folder = a.public / name
        d = measure(folder, a.private / name / "updates.bin")
        (folder / "age.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
        print(name, d["active_mean"], d["fraction_time_at_least_70"], d["origin_eligibility"][4096])
