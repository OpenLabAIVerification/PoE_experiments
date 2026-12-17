# Does tracing delay CUDA graph entry? A synthetic replay test

The [decode trace analysis](../graph_gaps/README.md) found long waits at the transition from an eager operation into a graph. This test isolates a possible cause by changing only whether the original CUPTI collector observes the same sequence of synthetic replays. No model or challenge runs here.

**CUPTI alone was enough to introduce millisecond waits in this test.** The GPU recorded an entry delay of at least 1 ms on 292 of 400 traced replays and zero of 400 untraced replays. The maximum increased from 121.6 µs to 8,769.4 µs. No traced replay had a millisecond gap between its interior nodes.

The [paired measurement](../../results/interrupt_lab/graph_probe/pairs01.json) used a 400 W NVIDIA H100 NVL on board c, CUPTI 12.9.79 and job `local-20261217-162606-3001225`. Each of five pairs ran 16 replays per size per arm. Arm order alternated. Values are medians of arm medians and of paired differences in µs, with [25th, 75th percentiles] across pairs.

| Kernel nodes | Decode steps of this size | Entry without tracing | Entry with tracing | Added time |
|---:|---:|---:|---:|---:|
| 1,089 | 380 | 14.4 [14.1, 14.6] | 984.7 [962.6, 984.7] | 970.4 [947.4, 970.5] |
| 1,281 | 219 | 15.6 [14.0, 15.8] | 1,135.6 [1,107.9, 1,151.6] | 1,119.8 [1,093.9, 1,135.9] |
| 1,665 | 540 | 17.5 [16.9, 17.8] | 1,474.2 [1,464.6, 1,499.8] | 1,458.3 [1,447.1, 1,481.8] |
| 2,049 | 306 | 17.6 [17.4, 18.1] | 1,692.3 [1,631.9, 1,699.4] | 1,674.8 [1,615.0, 1,681.0] |
| 2,433 | 1,366 | 19.7 [18.8, 20.4] | 2,048.3 [2,007.5, 2,152.1] | 2,029.7 [1,987.1, 2,132.4] |

Weighting each pair's median differences by the quiet trace's 2,811 graph sizes gives an estimated 4.765 [4.585, 4.810] s added at entry for that many synthetic replays. The estimated increase for the entire stream sequence, including entry, is 5.865 [5.680, 5.905] s. These estimates illustrate how profiling can affect a run. They cannot correct the original serving measurements. The original host waits include launch and scheduling work outside this test, and the [event-only runs](../graph_gaps/README.md) also saw occasional long waits.

## What the clocks measure

[markers.py](markers.py) captures graphs with only kernel nodes. A [one-thread kernel](marker.cu) reads the GPU global timer on the worker stream immediately before graph submission. The first graph kernel takes another reading. The interval includes the rest of the first marker, host submission delay, and startup through the second reading. The host timer measures the call to replay. Ordinary CUDA events around the whole sequence measure total stream time. Those intervals overlap and must be kept separate.

Each graph has one timing kernel, 256 in-place additions over the same 128 MiB array and enough single-element additions to match a node count in the [quiet decode run](../../results/commit_time/dq2.json). The number of nodes is one plus 14 fixed operations per layer and three per attention group across 64 layers. The CPU tables check the resulting histogram against the independently counted graph nodes. The arrays have synthetic values. The exact kernels, weight footprint, graph dependencies and CPU preparation differ from serving.

Every arm gets a fresh process, warms up each captured graph, then follows the same shuffled replay order as its partner. Traced arms use the [original collector](../../commit_time/trace.cpp) after graph warmup. The benchmark checks the arithmetic, both timestamps per replay, the exact number of graph nodes and the absence of dropped or invalid records. Raw CUPTI files stay local.

## Running it

From `accounting_protocol`, run the public checks on a CPU using Python and NumPy.

```bash
python interrupt_lab/graph_probe/tables.py
```

For new measurements use the [job environment](../../commit_time/README.md) and a fresh output directory. Set `GPU` to the scheduled device index and export its `POE_BOARD_LABEL`. Run each job separately. Check the reduced memcheck result before timing.

```bash
out=$(mktemp -d)
lab=interrupt_lab/graph_probe
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
    python -u "$lab/markers.py" "$out/check01.json" --check
live/job.sh "$GPU" python -u "$lab/markers.py" "$out/pairs01.json"
```

## Differences from the measured code

Two preliminary jobs used [external CUDA event nodes](bench.py). An event before the first graph kernel in [pilot01](../../results/interrupt_lab/graph_probe/pilot01.json) can occur before a long gap. Moving it after the first kernel in [pilot02](../../results/interrupt_lab/graph_probe/pilot02.json) moved the gap inside replay. The tables check both versions by reconstructing the earlier capture, which omitted the initial `small.add_(1)` and used `range(nodes)`. To rerun the second pilot use `live/job.sh "$GPU" python -u "$lab/bench.py" "$out/pilot02.json" --pairs 1 --repeats 2 --mib 4`. These diagnostics are excluded from the paired results. The final experiment uses the measured marker sources and no event inside the graph.
