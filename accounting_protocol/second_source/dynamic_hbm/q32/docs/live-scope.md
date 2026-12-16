# Live comparison of whole-image and non-weight probes

Protocol fixed at 13:37 CET on 14 December, before the live scope comparison, any measurements on the high-demand snapshot, and completion of the original live placement test. The low-demand snapshot deadlines had failed to transfer to ordinary service. A live test can separate the effect of concentrating the same sparse work on KV from the effect of changing timing conditions. This supplements the original studies. It uses no proof machinery.

## Scope and setup

Run the same BF16 model, eager vLLM profile, native KV and 48 MiB pad, batch 16 and long-context seed 8350. Use the same regular directory every 128 steps and the original witness, with random exponential arrivals at 1 Hz on average and the same 1:10:19 recipe probabilities. Each arrival gets **one** response. The low bit of the first nonce byte chooses the whole image when zero and KV plus pad when one. This policy is included in the initial setup commitment. The nonce never arrives before the serving process has committed its cut. Both scopes use the same nonce, key derivation and authenticated cut. The length in the recipe header separates the two address spaces. The prover cannot choose a scope, address or seed. The witness needs no information about token identities, positions in use or the earlier contents of the image.

Each response is synchronous. The two scopes share scratch space and use views of the same indexed table. Both check the same storage handles. During the independent private replay build the non-weight table directly from native tensor addresses. Require the regenerated commitments, all token outputs, all KV writes, every response and terminal checks to agree. Check each online scope label against the witness nonce. Exclude read controls and any fixed queries.

## Collection order

1. On GPU 2, collect one independent, fully local long-context run with this rule and the [same backing implementation](../scripts/serve_kv.py) used for the placement trial. No physical switches. Use the first 1,800 seconds of the local run including startup as the calibration. Freeze the six separate nearest-rank p99 limits on nonce-to-answer time and their digest before starting placement. The remaining local observations provide one time-transfer diagnostic. Do not select or refit the limits afterward.
2. On the same GPU, repeat with 500 MiB placed in host RAM during one of two consecutive 1,024-step intervals. Use 20 pairs after a local 1,024-step warmup, reversing the earlier order within each pair. The two conditions then receive complementary portions of the same synthetic request stream across the two live studies. Keep the final drain local. Maintain the independent extra 500 MiB GPU allocation in the host condition. No stop based on latency, clock speed or apparent effect.
3. Independently replay both recordings on fully local memory. Reconcile all scheduled replies including warmup and drain. Check the active workload again using the complete private journals. Require a complete reference and comparison on the same board. Record failed trials separately. Only the two scopes within this new comparison are directly randomized against each other.

## Evaluation

Assign each answer to the condition that served its cut, including delayed arrivals. Use the original distinctions between queued time and the nonce clock. The primary endpoint is the probability that a random host observation takes longer than a random local observation of the same recipe and scope, giving a tie half weight. Report the difference between KV plus pad and whole-image probabilities. Also report raw medians, calibration counts, held-out late fractions and the difference in excess lateness after subtracting the corresponding all-local fraction in each scope. Use the expectation under the stated recipe law for a descriptive combination of late rates. Do not pool raw durations from different recipes.

Resample paired blocks as units, retaining the two order strata and using identical draws for both scopes and all recipes. Report 95% intervals and the number of resamples with all cells present. Fewer bulk receipts are expected. Suppress any comparison with an empty observed cell. These intervals describe variation on this trace. They do not imply independence of replies or certification of a maximum hidden byte count. The two-scope experiment also halves the expected opportunities to inspect weights, including through bulk probes. Report the measured wait between whole-image bulk arrivals.

[Recording and independent replay](../scripts/serve_scopes.py) · [Nonce rule](../src/hbm32/routing.py) · [Analysis](../scripts/analyze_live_scope.py)

## Locked limits

The [calibration](../results/routed_limits.json) was frozen at 15:52:33 CET on GPU 2, after the [local recording](../results/routed_reference/record.json) and before starting placement. Its SHA-256 is `120d99497aa306857786808255750ec79449a7d68d72627c527b0fe198cd6f43`. Total calibration volume was 1,756 random probes in 1,800 seconds. Bulk has fewer than 100 observations per scope, so each bulk p99 is the slowest calibration reply in that scope.

| Recipe | Whole-image observations | Whole-image limit | KV + pad observations | KV + pad limit |
| --- | ---: | ---: | ---: | ---: |
| Bulk | 32 | 60.850422 ms | 26 | 22.027162 ms |
| Scatter | 285 | 4.695688 ms | 310 | 5.014923 ms |
| Checkpointed chunk | 586 | 3.638768 ms | 517 | 3.548057 ms |
