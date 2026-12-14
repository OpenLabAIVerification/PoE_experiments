"""Print the study overview from the public run records with standard Python."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
START = "<!-- results:start -->"
END = "<!-- results:end -->"


def load(name):
    return json.loads((HERE / "q32/results" / name).read_bytes())


def tables():
    trial = load("layers/record.json")
    reference = load("extended/record.json")
    replay = load("layers/replay.json")
    analysis = load("layers/analysis.json")
    comparison = load("layers/comparison.json")
    image = load("layers/metadata.json")["image"]
    window = load("layers/window-4096-cpu.json")
    placement = load("sizes/record.json")
    sizes = load("live_sizes.json")

    info = trial["info"]
    evidence = trial["evidence"]
    baseline = analysis["reference"]
    if not (
        evidence == replay["evidence"] == analysis["evidence"]
        and evidence["receipt"] == window["receipt"]
        and baseline["receipt"] == reference["evidence"]["receipt"]
        and sizes["receipt"] == placement["evidence"]["receipt"]
        and all(
            row["info"][key] == info[key]
            for row in (reference, replay, placement)
            for key in ("device", "power_cap_w", "model_revision")
        )
    ):
        raise ValueError("inconsistent experiment identifiers")

    online, bare = comparison["online"], comparison["bare"]
    if not (
        trial["run"] == online
        and comparison["outputs_match"]
        and online["outputs"] == bare["outputs"]
    ):
        raise ValueError("serving comparison does not match the recorded run")
    base_rate = bare["outputs"] / bare["seconds"]
    rate = online["outputs"] / online["seconds"]
    seconds = analysis["evaluation"]["seconds"]
    spacing = image["layer_law"]["spacing"]
    yield (
        f"Each recording used one {info['device']} capped at {info['power_cap_w']:g} W. "
        f"The layer trial served {online['requests']:,} synthetic long-context requests. "
        f"Active KV averaged **{analysis['active_fraction']:.2%}** of non-weight CUDA capacity "
        f"over the first {seconds / 60:g} minutes, including the initial ramp."
    )
    yield ""
    yield "| Layer trial | Measured result |"
    yield "| --- | ---: |"
    yield f"| Bare serving | {base_rate:.2f} output tokens/s |"
    yield f"| Serving with commitments and challenges | {rate:.2f} output tokens/s |"
    yield f"| Throughput loss during serving | {1 - rate / base_rate:.2%} |"
    yield f"| Outside the assigned image, CUDA capacity | {trial['cuda_gap'] / 1e6:,.1f} MB |"
    yield f"| Outside the assigned image, total board capacity | {trial['nvml_gap'] / 1e6:,.1f} MB |"
    yield f"| Full replay, steps and replies | {evidence['steps']:,} and {evidence['answers']:,} |"
    yield (
        f"| Private CPU interval, steps / writes / replies | {window['steps']:,} / "
        f"{window['writes']:,} / {len(window['answers']):,} |"
    )
    yield (
        f"| Interval packet / private opening | {window['packet_bytes']:,} bytes / "
        f"{window['private_window_bytes'] / 1e9:.2f} GB |"
    )
    yield ""
    yield (
        f"Time from the scheduled arrival to the digest, including the wait to pause, "
        f"over the first {seconds / 60:g} minutes of each run."
    )
    yield ""
    yield "| Pause opportunity | Replies | Median (ms) | p95 (ms) | p99 (ms) |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for label, study in (("End of step", baseline), (f"Every {spacing} layers", analysis)):
        evaluation = study["evaluation"]
        timing = evaluation["all"]["end_to_end_ms"]
        if evaluation["seconds"] != seconds or evaluation["all"]["count"] != timing["n"]:
            raise ValueError("inconsistent evaluation interval or reply count")
        yield (
            f"| {label} | {timing['n']:,} | {timing['median']:.2f} | "
            f"{timing['p95']:.2f} | {timing['p99']:.2f} |"
        )
    yield ""
    samples = sizes["samples"]
    yield (
        "A separate serving run moved KV pages to host memory in "
        f"{samples['0']['blocks_measured']} balanced blocks. Each deadline ran from nonce "
        "issuance to reply. The last column gives pointwise 95% paired block bootstrap "
        "intervals for the change in late rate relative to all-local service."
    )
    yield ""
    yield "| KV on host (MiB) | Late / total | Late rate | Interval (percentage points) |"
    yield "| ---: | ---: | ---: | ---: |"
    for size in sorted(samples, key=int):
        row = samples[size]
        lo, hi = row["excess"]["paired_block95"]
        change = "Reference" if size == "0" else f"[{100 * lo:+.2f}, {100 * hi:+.2f}]"
        yield (
            f"| {int(size):,} | {row['late']} / {row['n']} | "
            f"{row['late'] / row['n']:.2%} | {change} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the README")
    args = parser.parse_args()
    block = "\n".join([START, *tables(), END])
    if args.check:
        readme = (HERE / "README.md").read_text()
        if block not in readme or readme.count(START) != 1 or readme.count(END) != 1:
            raise SystemExit("README differs from the records. Run tables.py to see the tables.")
        print("README tables match the public records.")
    else:
        print(block)


if __name__ == "__main__":
    main()
