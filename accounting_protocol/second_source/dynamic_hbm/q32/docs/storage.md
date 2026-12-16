# Which memory claim follows from a timely reply?

This note uses the [long-context run](extended.md), [byte budget](../results/extended_budget.json), [measured allocations](../results/map_analysis.json) and [time-weighted byte counts](../results/extended/coverage.json). It concerns a single BF16 Qwen3-32B replica on one H100 NVL. Compression is outside the experiment.

## Three different observations

1. **A value is prescribed.** At a settled cut every position of the image has one source. A parameter comes from the approved packing. A KV slot takes its last write, even after release. An unwritten slot and the separate pad take issuer bytes. No live request ID is needed to address the physical position.
2. **A response matches.** The witness gets only the answer digest, under a seed that binds the cut, nonce, recipe and scope length. A private development replay checks the value. Treat exact correctness as an additional premise when interpreting the byte budget.
3. **Storage is necessary.** A resident image suffices for correct responses. In the placement studies, prescribed bytes in system memory or on a peer can also contribute to correct responses. Inferring necessity requires an independent restriction on how the service can obtain the answer.

The three measurements address different questions. A time-weighted average of KV demand cannot establish that the KV remained in HBM, or that the GPU performed only declared work between observations.

## A byte budget for one settled cut

Let C count the capacity under consideration and I the disjoint prescribed image. Let A be a verified simultaneous minimum for other unavoidable allocations outside I. Set A to zero for the primary calculation. No observed allocator peak qualifies as a minimum. Let m be an upper bound on the number of bytes of I that need not be resident when the nonce arrives.

A bound on space potentially available for other work is

```text
R = C − I − A
upper bound = min(C − A, R + m)
```

All terms refer to the same hardware, denominator and moment. R already includes free bytes, gaps in allocation slabs, workspace and driver memory that get no separate credit. It should not be called free memory. Count a missing byte at most once. For separate evidence on weights, KV and fill at the same instant, add their missing-byte allowances, cap at I and use a union bound for failures of the premises. Independent errors are unnecessary. If one category has no supporting evidence, allow it to be entirely missing. Two replies collected at different times do not establish simultaneous residence.

| What receives logical assignment | Mean remaining CUDA bytes over 30 minutes |
| --- | ---: |
| Weights alone | 34,427.5 MB |
| Weights and active KV | 7,171.1 MB |
| Weights and all KV with a recorded writer | 1,466.7 MB |
| Also include original bytes in unwritten KV slots | 1,007.2 MB |
| Also include 48 MiB separate fill | 956.9 MB |

This is a sequence of accounting choices at settled cuts. The first 30 minutes include initial fill and warmup. Treating every changing row as uncredited over the whole possible write interval raises the last number to 978.6 MB on average and 990.5 MB at the largest step. The original run collected replies only at settled steps. The in-flight calculation is a sensitivity check on the logical assignment. The separate [layer experiment](layer-pause.md) examines a pause during a forward.

## What would it take to establish a sub-GB claim?

In the most favorable case, assume every missing byte of a bulk response must cross a link after the nonce becomes known, in its original size. Impose a simultaneous aggregate limit B bytes/s across all possible sources. Exclude prior knowledge of the nonce, local regeneration, and partial computation elsewhere. Assume correct execution covering the entire image. These are assumptions the benchmark cannot establish. Allow all transfers to overlap computation. With deadline D the conditional allowance is at most B × D. Counting only the excess over the fastest all-local reply would require a separate serialization argument.

For the live bulk p99 of **64.990024 ms** from the original long-context run, the table gives how many more bytes would fit under each target. The last column is the corresponding required upper limit on B for the 1 GB target. The exact inequalities use the numbers in the linked budget. Equality at the limit is insufficient for a strict target.

| Case | R | Margin to 1 GB | Margin to 500 MiB | Required B for 1 GB |
| --- | ---: | ---: | ---: | ---: |
| Settled, CUDA capacity | 956.9 MB | 43.1 MB | −432.6 MB | below about 0.663 GB/s |
| Largest in-flight charge, illustrative | 990.5 MB | 9.5 MB | −466.2 MB | below about 0.147 GB/s |
| Board capacity including NVML reserve | 1,490.2 MB | −490.2 MB | −966.0 MB | already over |
| Settled, deduct observed clean CUDA context | 404.5 MB | 595.5 MB | 119.8 MB | below about 9.163 GB/s |

The clean CUDA context measured 552,402,944 bytes. Treating this as an unavoidable minimum also requires it to remain separate from the assigned image in every admissible implementation. Under that extra premise a 500 MiB target would still require B below about 1.843 GB/s at the settled cut. Even then the 250 MB stretch target is out of reach with these assignments. No such link limit or context minimum was established here.

A one-second-average timer supplies **opportunities to observe**. It cannot turn these conditional statements into a continuous guarantee. Latency thresholds have false alarms even in genuine operation, and successive windows share observations. In particular, a 1% per-reply false alarm rate is not a 1% false alarm rate across a thirty-minute service.

## Implication for one extra batch element

The example of 500 MiB comes from exactly 2,000 positions at 262,144 bytes each. A request at an early stage, a sequence with a shared prefix or a request using an existing allocation can require much less. Even establishing a sub-GB residence bound would leave the separate question of whether every scheduled request and output was authorized. The experiment does not run extra inference in the diagnostic buffer.
