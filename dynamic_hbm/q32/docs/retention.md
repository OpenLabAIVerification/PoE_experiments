# What must survive if the witness draw arrives later?

Two kinds of information can expire at different times. **A digest and owner tell us which KV should be present. The old bytes let us open a read of KV that has since changed.** Advancing the accounting log can release old bookkeeping while an outstanding challenge still needs old bytes.

## Restarting the accounting

Inspired by the pruning step in [Claude's harness](claude-comparison.md), reopen the original long-context run from a private checkpoint at every committed directory boundary. The first state comes from the independently checked issuer corpus. The subsequent states come from the previous authenticated transitions. The CPU implementation keeps the original journals intact for reproducibility.

Each checkpoint encodes the preceding step root, step number, live request blocks, lengths, token sequences, goals and the directory in physical slot order. All 127,488 entries are 64 bytes each. A new session checks the expected step and recomputes the directory commitment before using the checkpoint. A changed owner, active position, token or KV digest changes the committed state. Continue with at most 128 journal events, checking every step root against the original witness, then discard the in-memory session. The last interval ends with the terminal release.

All **415 intervals**, including 414 restarts after setup, reached their recorded roots. In 413 intervals, at least one entry on arrival already referred to a write at least 128 steps old. The accounting can proceed because a validated directory carries those records forward.

| Consecutive windows kept | Maximum updates | Peak serialized input |
| ---: | ---: | ---: |
| 1 | 128 | 9,818,823 B |
| 2 | 256 | 11,033,099 B |
| 4 | 512 | 13,221,949 B |
| 8 | 1,024 | 16,497,587 B |
| 32 | 4,096 | 34,298,383 B |

These are measured sizes of the earliest needed checkpoint plus journals, taking the maximum over concrete intervals. The directory contributes 8,159,232 bytes per checkpoint. The full journal alone was 295,992,184 bytes. The table excludes the fixed plan and key, public log, issuer corpus, transient deserialization, active GPU allocation, snapshots, opening data and any current online session. Longer retention cases are calculated from the exact lengths of the same serialized windows.

**The retirement condition matters.** Every earlier transition must have been checked, or the corresponding evidence must remain available, before the sole copy of that interval can be discarded. If an auditor can later demand an arbitrary past interval, the prover needs an archive or a way to reconstruct it. A checkpoint binds the claimed state. It cannot certify the omitted history on its own. This is a private CPU accounting test. It never gives the witness the raw data.

## Letting inference resume before the evidence draw

Suppose the witness has the digest. The service wants to start the next forward before learning which parts of the reply it must open. Consider a conservative strategy for **one** outstanding draw.

1. Save the reply's lane records or checkpoints wherever they will survive subsequent challenges.
2. Before each KV overwrite, save the old layers of any affected slot that could still be requested. Keep only the first version from that snapshot. For a pause after layer 24, the remaining 40 layers of each current destination are at risk before this forward even finishes.
3. When the evidence selection is known, retain the requested bytes, proofs of ownership and any supporting data until the audit obligation is discharged. Release the rest.

For the first two steps the analysis pessimistically treats every KV location as potentially needed. It counts the union of layer pieces overwritten from a given answer through the named number of subsequent complete forwards. For an interior pause it also counts the suffix written on resuming the interrupted forward. Near shutdown it counts only writes actually made. It never doubles the charge if two writes touch the same layer of the same slot. We replay the overwrite schedule for every answer, including forced probes. This estimates bytes to preserve, without implementing an asynchronous network exchange or measuring the copy cost.

| Additional complete forwards | Mean KV at risk per settled answer | Maximum |
| ---: | ---: | ---: |
| 0 | 0 MiB | 0 MiB |
| 1 | 20.59 MiB | 32 MiB |
| 2 | 41.07 MiB | 64 MiB |
| 4 | 81.77 MiB | 128 MiB |
| 8 | 162.29 MiB | 256 MiB |

The checkpointed response has a further 4,224 × 300 × 16 = 20,275,200 bytes of lane records. Static weights and issuer fill do not change here. Other mutable challenge regions would require their own protection. Saving overlapping snapshots for several outstanding challenges could require more memory. These data do not establish a minimum. A service that remembers the touched addresses may avoid some copies. To bound space in advance it could limit outstanding draws and stall if the witness or logging pipeline falls behind. Any GPU reservation used for preserving bytes would itself need accounting.

[Original interval measurements](../results/extended/retention.json) · [Restart implementation](../src/hbm32/rolling.py) · [Trace analysis](../scripts/rolling.py) · [Mutation tests](../tests/test_rolling.py)
