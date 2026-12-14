"""Diagnostic summaries for the measured path. All metrics are pool-local."""

import json
from pathlib import Path

import numpy as np

from .replay import Replay
from .verify import verify_online


def percentile(x, p):
    return float(np.percentile(x, p))


def boot_median(x, seed=88721):
    v = np.array(x, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(v, (20_000, len(v)), replace=True)
    medians = np.median(draws, axis=1)
    return dict(
        median=float(np.median(v)),
        low=percentile(medians, 2.5),
        high=percentile(medians, 97.5),
        min=float(v.min()),
        max=float(v.max()),
    )


def coverage(manifest, events):
    """Time integral of the previous settled state, including startup."""
    mode = manifest["mode"]
    rp = Replay(manifest["header"])
    size = rp.block_size
    bound = np.zeros_like(rp.active)
    accum = np.zeros(6, dtype=np.float64)
    hashed = peak_unbound = max_delay = updates = 0
    payload = 0
    for event in events:
        start = rp.us
        active = int(rp.active.sum())
        live_bound = int(np.count_nonzero(bound & rp.active))
        known = int(np.count_nonzero(rp.owners[:, 0]))
        counts = [
            len(bound),
            active,
            known - active,
            len(bound) - known,
            live_bound,
            int(bound.sum()),
        ]
        accum += np.array(counts) * (event["us"] - start)
        peak_unbound = max(peak_unbound, active - live_bound)
        rp.apply(event)
        if event["clear"]:
            bound.reshape(-1, size)[event["clear"]] = False
        written = rp.owners[:, 0] == rp.step
        updates += int(written.sum())
        payload += int(np.any(written))
        bound[written] = False
        if mode == "write":
            bound[written] = True
            hashed += int(written.sum())
        elif mode == "seal":
            ends = written[size - 1 :: size]
            complete = bound.reshape(-1, size)
            complete[ends] = True
            hashed += int(ends.sum()) * size
            if ends.any():
                start_steps = rp.owners[:, 0].reshape(-1, size)[ends]
                max_delay = max(max_delay, rp.step - int(start_steps.min()))
    total, active, stale, fill, live_bound, bound_all = map(float, accum)
    if total == 0 or active == 0:
        raise ValueError("empty trace")
    return dict(
        settled_pool_active=active / total,
        settled_pool_stale=stale / total,
        settled_pool_never_written_or_cleared=fill / total,
        live_kv_directly_committed=live_bound / active,
        all_kv_directly_committed=bound_all / (active + stale),
        directly_committed_share_of_pool=bound_all / total,
        max_unbound_active_slots=peak_unbound,
        max_delay_for_sealed_steps=max_delay,
        directly_hashed_slots=hashed,
        written_slots=updates,
        writing_steps=payload,
    )


def summarize_online(directory):
    d = Path(directory)
    manifest = json.loads((d / "manifest.json").read_bytes())
    anchor = (d / "anchor.txt").read_text().strip()
    lines = (d / "steps.jsonl").read_bytes().splitlines()
    checked = verify_online(manifest, lines, anchor)
    lines = [json.loads(line)[0] for line in lines]
    trace = list(map(json.loads, (d / "trace.jsonl").read_bytes().splitlines()))
    if trace != [manifest["header"]] + lines:
        raise ValueError("event export diverges from anchored steps")
    cov = coverage(manifest, lines)
    if (
        cov["directly_hashed_slots"] != checked["hashed"]
        or cov["written_slots"] != checked["updates"]
    ):
        raise ValueError("unexpected commitment size")
    return cov


def summarize_benchmark(directory):
    d = Path(directory)
    config = json.loads((d / "run.json").read_bytes())
    trials = [json.loads(row) for row in (d / "trials.jsonl").read_bytes().splitlines()]
    pairs = {}
    for trial in trials:
        pair = pairs.setdefault(trial["pair"], {})
        if trial["mode"] in pair:
            raise ValueError("duplicate trial")
        pair[trial["mode"]] = trial
    if len(pairs) != config["rounds"]:
        raise ValueError("unfinished test")
    noisy = []
    for i, block in pairs.items():
        if set(block) != set(config["modes"]):
            raise ValueError("missing a trial")
        if len({v["output_hash"] for v in block.values()}) != 1:
            raise ValueError("inconsistent output")
        if any(v[k]["others"] for v in block.values() for k in ("before", "after")):
            noisy.append(i)

    def compare(indices):
        if not indices:
            return None
        stats = {}
        for mode in config["modes"]:
            runs = [pairs[i][mode] for i in indices]
            ratio = np.array(
                [pairs[i][mode]["seconds"] / pairs[i]["bare"]["seconds"] for i in indices]
            )
            result = dict(
                throughput_loss_pct=boot_median(100 * (1 - 1 / ratio)),
                elapsed_overhead_pct=boot_median(100 * (ratio - 1)),
                output_tokens_per_second=percentile([r["tokens_per_second"] for r in runs], 50),
                median_step_us=percentile([r["latency_us"][0] for r in runs], 50),
                p95_step_us=percentile([r["latency_us"][1] for r in runs], 50),
            )
            if mode != "bare":
                result["step_log_bytes_per_output"] = percentile(
                    [r["log_bytes"] / r["outputs"] for r in runs], 50
                )
                result["payload_read_fraction"] = percentile(
                    [r["hashed"] / r["updates"] for r in runs], 50
                )
            stats[mode] = result
        return stats

    modes = [m for m in config["modes"] if m != "bare"]
    cov = {m: summarize_online(d / m) for m in modes}
    for mode in modes:
        if pairs[0][mode]["root"] != (d / mode / "anchor.txt").read_text().strip():
            raise ValueError("trial anchor mismatch")
    return dict(
        n=len(pairs),
        co_tenant_pairs=noisy,
        matched_outputs=True,
        all=compare(list(pairs)),
        isolated=compare([i for i in pairs if i not in noisy]) if noisy else None,
        first_trial_coverage=cov,
    )
