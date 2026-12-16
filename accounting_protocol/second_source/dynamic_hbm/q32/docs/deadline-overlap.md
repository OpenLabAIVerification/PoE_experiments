# How much could better deadlines change the live result?

This is a retrospective sensitivity check. Added at 15:22 CET on 14 December after seeing the [original live comparison](serving-kv.md) and before the second placement trial. The actual tests keep their original, frozen limits. The calculation uses existing logs, keeps the full paired population and requires the original timing checks and completed all-local replay.

## Question

Suppose we knew the true placement of every reply when choosing deadlines. For a fixed number of local replies we are willing to reject, how many of the replies produced with 500 MiB off device could we have rejected **on those same observations**? This gives the greatest possible count for a particular family of rules even with the unfair advantage of hindsight. A small count would show that selecting a different percentile alone cannot do much on these data. A large count would only motivate a new, independent test.

Allow a different fixed time limit for every recipe and, where used, every scope. A reply is late exactly when its time exceeds the limit. Allow the local rejections to be distributed in any way among the recipes. Report budgets of 0%, 1%, 5% and 10% of all eligible local replies rounded down to whole observations. Also ask how many local replies must be rejected to reach at least 50% or 90% of the mixed replies. Use observed counts without reweighting. The two clocks are evaluated separately.

* **Nonce to answer** uses elapsed time on the witness, starting on issuance.
* **Timer to answer** includes the wait for the witness to receive the next committed cut.

## Exact calculation

For one recipe, move the threshold down through the distinct local times, then to zero. A threshold strictly between two local times can always be lowered to the smaller one without losing another local reply. This can only increase the number of mixed replies above the threshold. Ties are kept together. Include the option of accepting everything.

For each possible number of rejected local replies, keep the highest attainable count of rejected mixed replies. Combine recipes one at a time by considering every way to divide the budget between the new recipe and the previously combined set. Take a running maximum across all smaller budgets. Recount each recipe from the raw witness records and check the counts at the original nonce limits against the placement reports.

This is an exact empirical limit for deterministic rules that look only at the current time, recipe and scope. It says nothing about rules that combine several probes, exploit other information or choose a threshold based on past replies. It supplies no forecast, confidence bound, new calibration, or general limit on storage. No late reply establishes why the delay occurred.

[Calculation](../src/hbm32/overlap.py) · [Receipt audit](../scripts/audit_overlap.py) · [Results](../results/deadline_overlap.json)
