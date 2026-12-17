# Where the long witness replies came from

The original witness measured six replies above 10 ms in 1,480 challenges. In those six, the GPU challenge took **1.865–2.136 ms**. Three requests waited for the listener, two arrived during the first prefill commit, and one arrived as the decoder entered a larger batch. The [interactive breakdown](../results/tails/report.html) shows the original replies and the follow-up runs. All times below are measured milliseconds unless stated otherwise.

**Practical change.** Before the first nonce, exercise the commit gate and record kernel, and warm the decoder up to the largest batch-size group it uses. On this host, also bind the worker's host allocations to the GPU-local NUMA node with enough free RAM. The [opt-in launcher](warm.py) implements both warmups for the demo workload. The [commands below](#reproduction) specify the memory binding for that process only. The original demo defaults are unchanged.

## Check at the demo rate

After the diagnostics we removed the additional tracing and returned to **4 Hz**. The worker used the original responder source, GPU kernels, inputs and memory calibration. Both runs matched the original live output digests and had zero releases before the challenge started. These are one fresh run per role with new arrival times. They check that the settings work together. They cannot establish a latency bound.

| Role | Replies | Median | p95 | p99 | Max reply | Max GPU | Above 10 ms | Serving time, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Prefill](../results/tails/confirm/pf1.json) | 279 | 2.054 | 2.608 | 4.165 | 10.757 | 2.538 | 1 | 75.525 |
| [Decode](../results/tails/confirm/df1.json) | 449 | 2.111 | 2.328 | 3.078 | 3.456 | 2.126 | 0 | 113.116 |

Of 728 replies, only prefill challenge 28 took more than 10 ms. It arrived after step 6's final gate, waited **8.616** for commitment and spent **1.948** on the GPU challenge. That step had 24,576 incoming KV rows and 8,192 new rows. The stream timer for resetting the ledger and hidden digests measured just 0.063. The [endpoint rows](../results/tails/endpoints) put the maximum time to pick up a nonce in the interval 0.048–0.087 for prefill and 0.044–0.088 for decode, rounded to the nearest microsecond.

Fresh verifier processes reproduced **all six targeted replies**. The [prefill replay](../results/tails/audits/pf1.json) checked the first reply, the slowest reply and a reset after 6,144 of 35,840 slots. The [decode replay](../results/tails/audits/df1.json) checked a partial KV transfer, the first larger batch and the slowest reply. These checked 119,402 and 589,983 records respectively, counting repeated checks in overlapping windows. They do not verify every response.

During offline prefill replay the PyTorch caching allocator [warned once](../results/tails/allocations.json) about a failed 800 MiB allocation with 406.56 MiB free. That process recovered and finished successfully. Neither serving worker nor the decode verifier issued that warning. Leave room for verifier allocations when repeating the experiment.

## Original cases

| Run and challenge | Reply | Measured delay | What the follow-up suggests |
|---|---:|---|---|
| pl1 · 18 | 15.365 | ≥13.309 before pickup | Listener busy in Linux |
| pl1 · 25 | 16.835 | ≥14.732 before pickup | Same |
| dl2 · 79 | 15.181 | ≥13.006 before pickup | Same |
| pl1 · 5 | 25.661 | 20.832 in launch and gate interval | First-use ordering stalled the challenge after a park |
| pl2 · 4 | 43.231 | ≥3.443 before pickup, 35.015 in launch and gate interval | Same startup stall, with a separate pickup delay |
| dl1 · 10 | 11.431 | About 8.831 before the final launch returned, then 0.527 to park | Launch blocked during the first step with a batch of 25 |

The [demo rows](../results/combined/rounds) identify the stages. Those workers did not record per-call or scheduler traces. Individual historical causes are inferences from the new workers. In particular, the decode residual before launch return includes possible earlier attempts.

## Controlled prefill runs

Fresh processes ran the same Qwen3-32B workload, original bank and accounting profile on the same 400 W H100 NVL. For diagnostics the witness drew exponential gaps at **48 Hz** instead of the original **4 Hz**, with a fresh stream per worker. This increases the chance of hitting a short window and the load on the worker. Compare the instrumented runs to each other. The original measurements stand.

| Run | Host memory policy | Extra warmup | Replies | Median | p95 | p99 | Max reply | Max poll gap | Gaps ≥5 ms | Replies >10 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pa1 | Default | Off | 4,001 | 2.043 | 4.758 | 7.589 | 37.059 | 20.295 | 10 | 7 |
| pb1 | Local binding | On | 3,984 | 2.048 | 4.478 | 6.637 | 14.724 | 0.663 | 0 | 2 |
| pc1 | Default | On | 4,067 | 2.053 | 4.680 | 6.808 | 16.690 | 22.315 | 11 | 7 |
| pd1 | Local binding | Off | 4,037 | 2.056 | 4.761 | 7.430 | 43.774 | 0.671 | 0 | 2 |
| pe1 | Local binding with balancing re-enabled | On | 4,006 | 2.054 | 4.992 | 7.799 | 20.828 | 18.404 | 24 | 12 |

The first four runs cover each combination once. Across the two interleaved rounds per memory policy, the median of the maximum polling gaps was **21.305 [20.295, 22.315]** by default and **0.667 [0.663, 0.671]** with binding. Brackets give the range. Median p99 reply times were 7.198 [6.808, 7.589] and 7.034 [6.637, 7.430]. The largest gaps are rare enough that p99 barely reflects them.

### Listener CPU time

The evidence points to **Linux automatic NUMA balancing**. The first run had 11 intervals with at least 5 ms of listener system CPU time. None involved a context switch. Some interrupted polling. Others fell between issuing the GPU go signal and observing completion. In pe1 challenge 946, that interval was 20.689 and the GPU challenge took 1.875. The same listener can be delayed at either point.

The local memory policy applied only to the worker and its children. The two bound runs had no such long system intervals. Re-enabling balancing with the same binding brought back 27, all without a context switch. The independent page-table counter advanced during only 3 of those 27 intervals and during neither set of controls shifted by 100 ms. A scan can traverse mappings without changing their entries. A process-wide sequence change marks a completed pass. The [Linux virtual memory walk](https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c#L3546-L3606) can stop and resume many times within a pass.

We tested a timing hypothesis derived from the [Linux 7.0 scheduler](https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c#L3416-L3429), its [runtime charge](https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c#L3608-L3617) and the [per-thread period](https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c#L3670-L3699). On this 1,000 Hz kernel, estimate the next start in listener CPU time using the initial 1,000 ms period, two ticks, and 32 times the number of whole ticks from the nearest tick at gap start through the gap's end. Use every adjacent pair of polling gaps of at least 5 ms and allow 2 ms error. This is a fixed-period approximation. Linux can change the period, a different thread can do the work, and a pause inside a reply is absent from the polling series.

The fit was exploratory in pa1 (5/9) and pc1 (10/10). It weakened in the subsequent reversal pe1 (6/23) and missed every pair in da1 (0/15). The policy reversal is the stronger evidence. There is no reliable schedule for subtracting or hiding these costs.

### The first commit

In pa1 and pd1, the initial launch had returned and the forward parked **0.037 and 0.039** after nonce pickup. The waiting challenge had yet to start. After the 2 ms guard the responder released the forward. It observed the challenge starting only at **31.730 and 38.538**, by which point the commit gate had passed. It ended that attempt, waited for the commitment, and answered with a fresh launch. The active GPU challenge itself took 2.126 and 2.113. This is consistent with ordering from first use of CUDA kernels under lazy loading. We exercised the commit gate and record kernel together, so we cannot assign the effect to one particular kernel or internal driver operation.

For a direct comparison, count nonces picked up after the host submitted the first step's record kernels and before the stream synchronization returned. Both unprimed workers saw one. The warmed pb1 worker saw none. The other two warmed workers saw two and four respectively, with **2.048–2.418** replies at forward gates. No warmed worker had to release a park before the challenge started.

### The remaining commit wait

The first four workers had 18 replies above 10 ms. Eight overlapped long intervals of Linux CPU time, two released the forward before the first challenge launch could run, and eight waited for a commitment after its gate had passed. The protocol finishes that commitment before answering. In pb1 challenge 1259 there were 32,768 incoming KV rows, 8,192 new rows and no reset. From pickup it took 12.190 to reach stream synchronization, out of 12.637 spent waiting for handoff. The GPU challenge took 1.950. The worker's GPU work and the host's delay in seeing it finish are combined in the synchronization time. This is the next interval to instrument for a tighter deadline.

## Decode and CUDA launch contention

In the original dl1 challenge 10, step 25 was the first batch of 25, importing 8,192 KV rows. The usual six-request setup had exercised smaller batches. In the first traced run, da1, steps 9, 17 and 25 all contained long challenge launches. They took 29.287, 40.220 and 33.971. Each used less than 0.1 of listener CPU time and had one voluntary context switch. They began **after** the engine's model replay call had returned and ended just before it submitted the commit gate.

We crossed host memory policy with the number of short requests served during setup. In each pair the second worker warmed the larger batches. Every worker except da1 also primed the commit kernels. The second pair includes CUPTI tracing. The first pair times host calls without CUPTI.

| Run | Host memory | Warm requests | Replies | Median | p95 | p99 | Max reply | Max poll gap | Replies >10 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| da1 | Default | 6 | 6,066 | 2.050 | 2.331 | 3.190 | 42.947 | 19.438 | 11 |
| db1 | Local | 25 | 5,903 | 2.040 | 2.292 | 3.140 | 7.342 | 0.269 | 0 |
| dc1 | Local | 6 | 6,076 | 2.061 | 2.335 | 3.159 | 49.127 | 0.264 | 2 |
| dd1 | Default | 25 | 6,174 | 2.052 | 2.325 | 3.150 | 17.146 | 18.347 | 2 |

The driver trace in dc1 caught **`cuKernelSetAttribute`** on the engine thread taking 39.641, 50.641 and 40.456 at those three steps. Two challenge launches lasting 34.640 and 46.503 overlapped those calls for 34.568 and 46.433. Both answered at the commit gate. A shorter 5.910 launch overlapped the actual model replay at step 25. This locates the contention in CUDA. The experiment does not identify a particular driver lock or which caller requested the attributes.

After warming the larger batches in dd1, no such attribute call reached the 0.5 ms recording threshold during the ramp. Across both rounds the time from replay returning to commit-gate submission at the three transitions fell from a median **44.130 [40.280, 53.350]** to **0.312 [0.283, 0.327]**. Time to ready, including startup, was 86.933 [86.660, 87.206] s with the ordinary warmup and 93.301 [91.224, 95.379] s with the expanded one. This includes other startup variability. Median per-run p99 changed from 3.174 [3.159, 3.190] to 3.145 [3.140, 3.150].

The default-memory dd1 worker still had two replies above 10 ms. One waited for pickup. The other spent 16.913 between the go and done markers with only 1.861 measured on the GPU. The fixed scan-spacing prediction above matched 1/12 pairs here. The combination of both warmups and local memory binding in db1 had no replies above 10 ms in this sample.

## Accounting for the diagnostic tail

Across nine traced runs the witness timed **44,314 replies**. The longest GPU challenge was 3.204. We classified every reply over 10 ms using the criteria below. No reply met multiple criteria.

| Observation | Count |
|---|---:|
| Listener interval with ≥5 ms system CPU time intersected pickup or servicing | 26 |
| Explicit commit wait >5 ms | 11 |
| Challenge launch calls took >5 ms | 5 |
| Forward released before challenge started | 3 |
| Total above 10 ms | 45 |

Among the 26 host cases, 17 interrupted socket polling and 9 fell inside an answer. None had a context switch in the measured interval. These observations concern the local listener. The network RTT experiments suggested the memory-policy test. There is no need to assume a network delay or a periodic preemption to explain these cases.

## How to read the timings

The [combined serving experiment](../live/COMBINED.md) uses a local witness process and a native listener in the inference process. The witness chooses each nonce. Its response clock starts when it issues the challenge, even when the listener is busy. All replies count. There is no network hop. The verifier's later replay happens outside this clock.

The original runs have host stage timestamps and device elapsed time. The witness and the listener use the same local monotonic clock with different origins. [Causality bounds](../live/combined_endpoints.py) give separate lower limits on the delays before pickup and after the listener observes completion. The reported uncertainty is shared by those two endpoints. The listener records time spent waiting for a commit as a duration. Subtracting it leaves a launch and gate interval which can include a release, a drain and another attempt. The original start and park counters are relative to the **last** launch's return.

For the follow-up, [instrument.py](instrument.py) inserts timestamps into the host part of the existing native responder. It checks that the device source is byte-for-byte unchanged. [listener.h](listener.h) records wall time, thread CPU time, Linux system time, switches, faults and migrations. An interval charged as thread CPU time includes execution of Linux kernel code on behalf of the thread. The GPU clock covers the actual challenge from observing the go signal to publishing the result. A delay in the host observing completion can lengthen the measured answer even when that GPU interval is short.

The polling trace compares consecutive samples taken around nonblocking socket reads. It approximates the boundaries of a stall. A nonce can arrive partway through one. For each gap we intersect it with the conservative interval from the latest possible issue time through pickup. We also examine successive markers within each reply. A separate [process observer](watch.py) brackets changes of the process-wide NUMA scan sequence. A [second observer](vm.py) samples the host-wide count of NUMA page-table updates. Each change could have happened anywhere from the start of the previous read through the end of the current read. Other processes contribute to the host counter.

[probe.py](probe.py) also times the engine's calls to the commit gate, metadata resets, record and root kernels, stream synchronization and commitment send. The optional warmup runs the existing commit gate with step zero and computes one record at slot zero before the witness starts. It restores the ledger and hidden digest for that slot and checks both against saved bytes. The KV cache is read only during this call. The same warmup checks the gate words remain clear. No setting changes the wire format, the schedule of legal gates or the verifier.

## Files

* The [public rows](../results/tails/runs) contain timings, counter differences, run metadata and digests. [export.py](export.py) verifies the witness log and retains only relative timings. It excludes host and CPU identifiers, absolute event times, raw counters, keys, nonces and private inference data.
* In each row, `ns` holds per-challenge durations in challenge order. `cases` adds details for long replies, first-window challenges and releases before start. Each `intervals_ns` entry contains elapsed, CPU and system time between adjacent named markers. `spans` contains polling gaps and intervals of elevated system time. `ptes` and `scans` give changes in the earlier control, actual interval and later control. A null value means no measurement.
* In `first.calls_ns`, the columns are the position in `probe.PHASES`, start relative to commit-gate submission, host duration and CPU time. Nested calls overlap. The image commit includes waiting for the forward's tail as well as running the commit.

## Job records

| Row | Job |
|---|---|
| [san01](../results/tails/checks/san01.json) | local-20261217-103259-2828503 |
| [proto01](../results/tails/checks/proto01.json) | local-20261217-103553-2828819 |
| [pa1](../results/tails/runs/pa1.json) | local-20261217-103707-2829087 |
| [pb1](../results/tails/runs/pb1.json) | local-20261217-104035-2831241 |
| [pc1](../results/tails/runs/pc1.json) | local-20261217-104408-2832720 |
| [pd1](../results/tails/runs/pd1.json) | local-20261217-104737-2834420 |
| [pe1](../results/tails/runs/pe1.json) | local-20261217-105111-2836260 |
| [da1](../results/tails/runs/da1.json) | local-20261217-105435-2838162 |
| [db1](../results/tails/runs/db1.json) | local-20261217-105839-2839966 |
| [dc1](../results/tails/runs/dc1.json) | local-20261217-110257-2841588 |
| [dd1](../results/tails/runs/dd1.json) | local-20261217-110701-2844182 |
| [pf1](../results/tails/confirm/pf1.json) | local-20261217-111108-2845938 |
| [df1](../results/tails/confirm/df1.json) | local-20261217-111433-2847245 |
| [prefill verifier](../results/tails/audits/pf1.json) | local-20261217-111831-2848531 |
| [decode verifier](../results/tails/audits/df1.json) | local-20261217-112015-2849536 |

## Reproduction

Run `python accounting_protocol/tails/tables.py` from the repository root on a CPU to check the published rows. Collecting new rows requires Linux with the scheduler counters, a prepared private bank and the environment and GPU reservation in the [combined demo](../live/COMBINED.md#reproducing-the-comparison). Start from `accounting_protocol` with `GPU`, `LOCAL` (the GPU-local NUMA memory node) and `BANK` set. Check the node has room for the host KV bank. Memory policy applies only to the launched process tree. The shell uses the local job launcher. Stop after any GPU fault.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/live:$PWD/src"
scratch=$(mktemp -d "$POE_SCRATCH/latency.XXXXXXXX")
rows="$scratch/rows"
mkdir -p "$rows/checks" "$rows/runs"
live/job.sh "$GPU" compute-sanitizer --tool memcheck --error-exitcode 77 \
  python -u tails/check.py "$rows/checks/san01.json"
live/job.sh "$GPU" python -u tails/check.py "$rows/checks/proto01.json" --protocol
run_probe() {
    local label=$1 role=$2 policy=$3 warm=$4 rate=$5
    local entry=probe ref=pc02 dst="$scratch/$label"
    local -a bind=() extra=() args=(--requests 64 --submission-window 2)
    if [[ $role == decode ]]; then
        entry=decode
        ref=dc01
        args=(--requests 48)
        case "$label" in
          db1) entry=expand ;;
          dc1) entry=api ;;
          dd1) entry=api; extra=(--expand) ;;
        esac
    fi
    case "$policy" in
      bound) bind=(numactl --membind="$LOCAL") ;;
      balanced) bind=(numactl --balancing --membind="$LOCAL") ;;
      default) ;;
      *) return 2 ;;
    esac
    live/job.sh "$GPU" "${bind[@]}" python -u "tails/$entry.py" "${extra[@]}" --prime "$warm" "$BANK" "$dst" \
      --mode live --combined --unit "$role" "${args[@]}" --rate "$rate" --account profile \
      --calibration "results/combined/reference/$ref.json" >"$scratch/$label.log" 2>&1 &
    local pid=$!
    if [[ $label != pa1 ]]; then
        python -S tails/vm.py "$dst" "$pid"
    fi
    wait "$pid"
    python tails/export.py "$dst" "$rows/runs" --policy "$policy"
}
run_probe pa1 prefill default none 48
run_probe pb1 prefill bound both 48
run_probe pc1 prefill default both 48
run_probe pd1 prefill bound none 48
run_probe pe1 prefill balanced both 48
run_probe da1 decode default none 48
run_probe db1 decode bound both 48
run_probe dc1 decode bound both 48
run_probe dd1 decode default both 48
```

[decode.py](decode.py) times the model's PyTorch graph replay call. [expand.py](expand.py) changes only the number of short decoder requests during setup. In the last two runs [api.py](api.py) builds a host-only [CUPTI subscriber](api.cpp) using the environment's CUDA runtime and CUPTI headers. It records runtime and driver calls of at least 0.5 ms through step 32. The two levels can wrap the same call. Never sum their durations. The subscriber stays registered with recording disabled until serving ends. Timings can include observer overhead. The observer of host-wide page-table updates was added after pa1. During pa1 we also inspected the worker's scheduler statistics and read its memory map once. Treat these runs as diagnostics.

For the original-rate checks use [warm.py](warm.py), which takes the same arguments as the live worker. To reproduce the CPU scheduler settings record, save the upstream [Linux source](https://github.com/torvalds/linux/blob/v7.0/kernel/sched/fair.c) as `$FAIR` and run the host script on the measurement machine. Keep raw logs private. Retain the witness receipts separately before auditing. Choose challenge IDs from each fresh log. The shipped selections are targeted checks and the same IDs in a new run may correspond to different events.

```bash
python tails/host.py "$FAIR" "$rows/host.json"
warm_worker() {
    local label=$1 role=$2 ref=$3
    shift 3
    live/job.sh "$GPU" numactl --membind="$LOCAL" python -u tails/warm.py "$BANK" "$scratch/$label" \
      --mode live --combined --unit "$role" "$@" --rate 4 --account profile \
      --calibration "results/combined/reference/$ref.json" >"$scratch/$label.log" 2>&1
    python live/filler_rows.py "$rows/confirm" "$scratch/$label"
}
warm_worker pf1 prefill pc02 --requests 64 --submission-window 2
warm_worker df1 decode dc01 --requests 48
python live/combined_endpoints.py "$rows/endpoints" "$scratch/pf1" "$scratch/df1"
mkdir -p "$rows/audits"
audit_worker() {
    local label=$1 role=$2 ref=$3 receipt=$4
    shift 4
    live/job.sh "$GPU" python -u live/audit.py "$scratch/$label" "$rows/audits/$label.json" \
      --unit "$role" --bank "$BANK" --receipt "$receipt" \
      --calibration "results/combined/reference/$ref.json" --cid "$@" >"$scratch/audit-$label.log" 2>&1
}
audit_worker pf1 prefill pc02 "$prefill_receipt" "${prefill_ids[@]}"
audit_worker df1 decode dc01 "$decode_receipt" "${decode_ids[@]}"
python tails/allocations.py "$scratch" "$rows"
export POE_TAIL_ROWS="$rows"
python tails/tables.py
python tails/report.py "$rows/report.html"
```

## Differences from the measured code

All measured code is retained. The analytical scripts, report and documentation can be regenerated without a GPU. The reference scheduler source describes the upstream release. The host settings row records the local release, tick rate and balancing setting. Distribution-specific scheduler changes and the exact code running in each long interval were not observed.
