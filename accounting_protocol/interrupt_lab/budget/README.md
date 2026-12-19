# Where inference can delay a challenge

[Offline report](../../results/interrupt_lab/budget/report.html) · [All tables](../../results/interrupt_lab/budget/tables.md) · [Summary CSV](../../results/interrupt_lab/budget/summary.csv)

How long can work continue before the prover can answer? How much does interruptibility cost when no challenge arrives? These are different questions. A rare long operation can matter to an individual reply even when it barely affects total inference time.

## What stands out

* **Prefill.** Substituting the later microbenchmarks into the quiet serving trace gives an estimated **4.14% reduction in elapsed time**. The fused activation and gate-up projection account for most of it. An alternative measured baseline for the original GEMMs gives a **6.35% reduction**. QKV and gate-up trade a longer first pause for lower cost and an interruptible continuation. The other cooperative variant is preferable when the shortest possible first pause matters more.
* **Decode.** The new output projection and imported-record kernels together give an estimated **0.068% increase in elapsed time**. The sustained output projection costs 8.60% more by itself. It accounts for 1.046% of the original traced role. Most decode time goes into other operations.
* **Transfers.** In prefill, 873 of 2,192 groups of copies took at least 1 ms from first copy to gate. In decode, 1,272 of 2,496 did. The longest single copy in either trace took 640.5 µs. Measuring only kernel or copy durations misses this exposure.
* **Publication.** The original final gate remains a critical boundary. The warmed confirmation saw an 8.616 ms wait for commitment. The new hashing microbenchmarks park inside a staged calculation. The live responder still needs a way to answer against the appropriate state during that work. The projected compute saving does not imply a corresponding reduction in witness latency.

The [combined serving experiment](../../live/COMBINED.md) already used the original cooperative prefill GEMMs, interruptible FA3, grouped decode attention, reset gates, transfer gates and the two-lane challenge. The projections above are incremental to that design. The complete proposed combination has no measured end-to-end time.

## Reading the tables

The summary distinguishes three clocks. A **run** is one actual GPU activity. A **window** includes everything on the critical stream between two specified points, often several launches and gaps. A **park** is the observed delay from setting the request flag until acknowledgment. A request can arrive anywhere inside the window. An interrupted kernel can end early, and a late request can miss a gate. The measured maximum for any of these clocks is a sample statistic.

The CPU analysis uses the existing quiet traces on board c to apportion serving time. It assigns each nanosecond to the earliest active launch on the stream, a gap between activities or the interval outside the trace edges. The reducer checks per-step imports against transferred bytes, verifies the projection and attention launch order, and reconciles every activity with the public totals. Each operation includes its own gates in the serving share. Its longest launch excludes those gates. Every percentage in the time ledger is relative to that role alone.

The new-cost tables show the local reference, the paired change and two contributions in percentage points of quiet elapsed time. The estimated time change against the demo uses the stage's covered share times its candidate-to-live ratio minus the covered share. The comparison against the local reference uses the same candidate time divided by the candidate-to-reference ratio to infer reference time. The projected share divides each updated time by the updated total. The tables keep the live schedule and gaps fixed. Clock, batching, fusion and memory-pressure changes in a real run could affect the result.

Only the measured full prefill steps receive the new projection, activation and new-record ratios. The ledger leaves the partial step unchanged. Imports use the held-out median over placements. Decode uses the sustained batch-weighted projection ratio. The separate grouped-layer calculation maps synthetic probe sizes to the same padded graph sizes. It cannot isolate the cost of each gate. The long-context FA3 comparison is illustrative. Neither the layer nor the FA3 scenario is added again to the estimate.

The [commitment measurements](../../commit_time/README.md) include separate event-timed calls and CUPTI runs. The [tail diagnostics](../../tails/README.md) isolate pickup, launch, polling, retries and completion. The witness used local communication. Remote network delay and independent replay are outside this scope. [Neighboring-job interference](../../interference_lab/README.md) can also delay CUDA allocation or memory queries. It has no assigned cost in these runs because the trace cannot establish that cause.

## Running it

From the repository root with Python and NumPy, keep assertions enabled.

```bash
python accounting_protocol/interrupt_lab/budget/tables.py
python accounting_protocol/interrupt_lab/budget/tables.py --write
```

The first command prints the tables. The second regenerates the Markdown, CSV and standalone HTML in [the results directory](../../results/interrupt_lab/budget). [measurements.py](measurements.py) reads the operation and witness rows, [tables.py](tables.py) performs the projections, and [render.py](render.py) formats the derived views. The final table lists the job IDs. The source studies describe their measured kernels, controls and implementation details.

The optional [reducer](reduce.py) needs the private directories `pq2` and `dq2` from the existing trace jobs under `CT`. It reads only local files. Use a fresh destination. The public [aggregate](../../results/interrupt_lab/budget/quiet.json) includes the source row hashes and the reducer and parser hashes.

```bash
out=$(mktemp -d)
python accounting_protocol/interrupt_lab/budget/reduce.py "$CT" "$out/quiet.json"
cmp "$out/quiet.json" accounting_protocol/results/interrupt_lab/budget/quiet.json
```

## Differences from the measured code

This is a CPU reanalysis. The original measurements, inference, challenge and verifier code are unchanged. The additional gate windows and time allocation come from the original timestamps. The projected shares use separate microbenchmarks. No new GPU experiment or network test was run.
