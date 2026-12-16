# Which changed bytes did the response actually read?

Supplementary diagnostic chosen at 17:57 CET on 14 December after observing the feasibility of the short layer pilot and before the main layer recording. The pilot reached 34 interior gates and replayed all 40 replies. All scheduled layer pieces had different old and new values in that replay. No partial-row intervention or hit measurement had yet been made. This diagnostic is confined to the separate private replay. It does not change the timed response, arrival schedule or inference state.

## Fixed substitution

Use every full-run reply in a forward for which at least four layers have completed. Take the **first slot in the worker's announced order**. Leave the nonce, stopping position, target, weights, other slots and recipe fixed. Replace that slot's most recent four completed layers with the pre-forward version. That is a 16 KiB region of one token position. This is a fixed stale write test. The slot is independent of the challenge addresses. Do not select the slot after inspecting the read pattern.

For each reply first reproduce the honest answer using the original kernel and unmodified KV. Use a private copy of the page table and four 256 KiB pages. Each copied page contains 64 positions of one layer, of which exactly one 4 KiB position is replaced with old bytes. Run the same kernel on the alternate table and compare its digest with the receipt. The original table and all serving allocations stay unchanged. Count all attempted substitutions, those with actual byte differences, changed digests and any cases where a changed sector was read but the digest did not change. Steps stopped before layer 0 and terminal receipts have no completed group.

## Independent read accounting

For each sparse reply in a forward, repeat the calculation on the real image with a diagnostic version of the kernel. Change only the optional address trace output. Instead of retaining every address, set one bit per 128-byte sector in the scheduled destinations. Use a 32-bit mask per slot per layer, marking each of the eight sectors in a 1 KiB draw. Require the digest to agree with the unmodified kernel. For bulk the whole image is read. Cross-check the masks against ordinary flat traces on small controlled inputs.

Compare the old and new bytes on the CPU to identify sectors in which any byte changed. Count touched 4 KiB pieces, slot rows and affected scheduled suffix bytes at each pause. Separately count the intersection with changed sectors in the fixed substitution. The trajectories depend on previous data. Until the first read of a changed sector both trajectories coincide, so a miss in the original trace predicts an identical digest on the substituted image. A hit allows the paths to diverge. Measure whether the final digests actually diverged.

These tests answer what data a response depends upon in this experiment. **An omitted read and a slow read are different problems.** The substitution changes contents. Placing correct KV on a host changes where those bytes come from. One sequence can span thousands of token positions. These controls do not establish how much covert work is possible. Any estimate for retaining only touched bytes excludes data needed for authentication and the online cost of making a copy.
