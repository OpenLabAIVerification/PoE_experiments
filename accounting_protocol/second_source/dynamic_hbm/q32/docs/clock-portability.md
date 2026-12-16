# Which part of the honest response was late?

A retrospective audit of the first 1,800 seconds of the original long-context runs, using random probes and the frozen GPU 0 deadline for each recipe. The all-local comparison on GPU 2 had an unusually high late fraction. This prompted the analysis and the choice of a 1 ms diagnostic threshold. Neither was a predeclared test. The results describe clocks and associations. They cannot establish why a host process took a particular amount of time.

## Four clocks

The original experiment recorded a monotonic time on a separate local witness process, a host-call duration inside the worker, and two CUDA event durations during that call. Work starts at the end of inference for a step, after sending its commitment. The witness chooses a fresh nonce and times the reply. The earlier wait for a step boundary is separate. All events are in the same execution order.

| Quantity | Computation |
| --- | --- |
| Main GPU work | CUDA event time for the lane kernel and queue operations |
| Remaining GPU work | Event time through the GPU hash minus main GPU time |
| Local time outside the GPU events | Local host-call duration minus event time through the GPU hash |
| Witness time outside the call | Nonce-to-reply time minus local host-call duration |

Their sum equals the nonce-to-reply time for each observation. The calculation checks this before aggregating. Medians over different clock components need not add. Host and GPU clocks need not agree to the nanosecond. The event durations characterize the measured stream. They do not measure memory-bus occupancy.

The [local wrapper](../src/hbm32/engine.py) checks storage handles and the stream, derives keys, submits commands, copies the digest and synchronizes. Some of these costs can overlap execution. Time outside the GPU events is a residual, with no individual timestamp per operation. Differences can involve CPU scheduling, runtime behavior, caching or other causes. Nothing in these logs singles out one mechanism.

## How to read the figures

Each study uses the first 1,800 seconds, including startup. The first random probe has no previous random issuance and is omitted from the gap comparison only. The gaps are measured between consecutive issuances, not the scheduled timer arrivals. For the live placement run this audit includes its normal initial period. The primary [paired placement analysis](serving-kv.md) has different eligibility rules and remains separate.

For a sensitivity calculation only, set each observation’s local residual to the median for its recipe on the original reference run, leaving all other clock components and the frozen limits unchanged. This means asking how many observed responses would have exceeded their limit with that single contribution held fixed. No such corrected times enter a score. A worker cannot be allowed to reduce its charge by reporting that it spent more time on scheduling.

For a deployment, calibration must use realistic end-to-end paths and separate held-out local checks. A threshold that accepts nearly all local replies can also accept many nonlocal responses. A threshold with frequent local violations cannot justify a conclusion about physical placement.

[Audit program](../scripts/audit_clocks.py) · [Clock measurements](../results/clock_analysis.json)
