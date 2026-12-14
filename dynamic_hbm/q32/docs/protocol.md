# From a running inference to a private check

A witness records commitments in time order and issues unpredictable questions. A prover runs the model and keeps the private information needed to open some of those commitments. A CPU verifier later receives an authenticated statement and zero-knowledge proofs. This experiment runs the witness as a separate local process. We pin its records for testing. A deployment needs an independent witness clock, authenticated records and a separate authority for the work.

## What is in memory?

The model is Qwen3-32B, BF16, one replica on one H100 NVL. Under the measured vLLM layout, one token contributes 4,096 bytes per layer. For each of eight KV heads the 128 BF16 keys precede the 128 BF16 values. Sixty-four layers give a 262,144-byte token row. The row is logical. Its 64 pieces are in different layer allocations or in views of a large backing. Blocks group 16 positions. A block can contain values from different previous occupants.

We serialize every distinct weight tensor once and compare it with a separate packing of the approved model. The challenge visits the large weight tensors in order, then KV, an independent pad, then the small weight tensors. This order gives a fixed page table at setup. Device code reads the live tensors through it. The serving system does not need another full-size copy. The specialized first-layer proof exchanges positions 0 and 32 in the **challenge order** and commits that permutation in advance. The native data stay in place.

Before the first request the issuer supplies a committed, dense 32 GiB corpus. The required prefix initializes the entire KV arena and the pad. The experiment generates this corpus using the host OS. A deployment must substantiate the independence of its issuer. A released slot keeps its last contents. A partial reuse changes exactly the written positions. Every committed position has a single intended origin.

| State at a cut | Prescribed content | Counts as inference work in the private inventory? |
| --- | --- | --- |
| Active | Latest KV row for a still-live prefix | Yes, once per physical position |
| Stale | Latest KV row, after its request released the slot | Yes, separately reported |
| Never written | Original issuer bytes at that offset | No |
| Separate pad | Original issuer bytes after the KV prefix | No |
| Workspace, driver allocations, slack and free memory | No general commitment | No |

A ledger may assign the same value to two different positions. This assignment gives no guarantee of physical multiplicity. Likewise an activation peak in a previous forward cannot be added to minimum occupancy at the present cut.

## What the witness receives

The [state machine](../src/hbm32/state.py) binds the public profile and layout, a private request-plan commitment, the directory cadence and a private session secret. After a step, a worker hashes **every changed row** directly across the 64 native views and also hashes final hidden states. An entry has a 32-byte header and a 32-byte keyed row digest. Header words specify slot, step, request identifier, logical position, token identifier and three reserved zeros. Worker order matters.

The service submits the step root after the forward and output acceptance. A step root commits to the previous root, the ordered batched entries and a digest over the event, accepted tokens and hidden evidence, with separate BLAKE3 domains. Batched entries are padded in groups of 16. A regular boundary additionally commits to a directory of all current entries and a digest of active request context. This boundary replaces the previous root for the next step. Releases change the active set. They do not erase or legitimize arbitrary replacements of old data.

The [latest-write experiment](fresh.md) adds one hiding commitment per step to its authoritative list of write destinations. For a queried position the verifier can check the latest index in the retained interval and require the payload at precisely that index. The earlier origin test established that a write once occurred. A separate [four-step test](../results/cached/restart.json) opens every update in a shorter interval and checks selected leaves of the resulting directory. Neither check establishes the validity of every event in every window.

## Who chooses what to read?

1. A local witness samples a timer with exponential interarrival times of mean one second. It withholds the nonce until it receives the first settled cut after an arrival. Multiple arrivals can queue. It records scheduled, issue and completion times. The inference worker waits for the replies to complete before proceeding. There is no hard preemption.
2. The witness chooses bulk, scatter or the two-round checkpointed chunk chain with probabilities 1/30, 10/30 and 19/30. The fixed bootstrap receipts in development runs are labeled separately. The recipe header, cut root and 32-byte nonce determine a seed.
3. Bulk assigns every contiguous 2 KiB tile once. Each sparse chain has 4,224 lanes, 600 rounds and eight disjoint logical slices. Lane number modulo eight fixes the slice. Each round draws either sixteen 128-byte sectors or one aligned KiB. The first draw follows from public data. Later addresses follow from the previous private lane state. The witness does not precompute the contents or these later addresses.
4. The [GPU implementation](../src/hbm32/kernels.cu) combines a floating-point matrix calculation and an integer calculation on the original bytes. Both contribute to the next address. The checkpointed variant records 16 bytes per lane every second round, or 20,275,200 bytes in total. The GPU hashes the ordered records with keyed BLAKE3. Only a 32-byte digest is returned on the timed path. The read control uses a cheaper dependency and returns a sink. A read control cannot serve as a valid proof response.
5. The witness records the answer time **before** drawing the sample. In the first-layer study it enumerates eligible lanes from the first address alone. The sampled lane and head pair are independently reconstructed from the witness data. The next address remains private. The prover commits to inference intermediates, then the witness draws eight of the 256 V coordinates in that first KiB.

Parallel lanes are retained from [the published lane chain](https://github.com/ai-verification-observatory/PoE_experiments/tree/7480827eeaf2b2c1ef1c8ccb7821154820a91166/memory_challenges/lane_chain). Hardware scheduling is allowed to favor a logical slice, while the result and all addresses are independent of which SM claims a lane. The published finite-E4M3 path excludes byte patterns that occur in the BF16 image. This study uses its own all-byte conversion, fold and response commitment. Its [measurements](../results/rates_analysis.json) apply to this recipe only. No ASIC cost claim follows from using a tensor instruction.

## What is proved and what remains private?

The circuit checks the opening of a lane record, recomputes two rounds, derives the second address and opens both selected chunks against row digests and the committed directory. For an interior segment the incoming record is opened too. A separate proof variant follows two unwritten reads into the original issuer corpus. The live first-layer experiment ties eight V scalars, the input embedding and first RMSNorm to the same committed data. It uses a specialization of the [decode proof code](https://github.com/NaciCankaya/hardware_rounding_error_zkp_poc/tree/a4b97bd33fff38df550dbd01f1f7157100c27060) to the observed 5,120-wide normalization and 16-position proof format.

The public sample contains no plaintext token, KV tensor, hidden state, raw read-control output or address trace. The verifier learns the profile, geometry, sample timing, public draws and commitments, including any locations directly deducible from those draws. Timing, traffic and eligibility can reveal information. No end-to-end privacy theorem or production setup ceremony is claimed. Failure, lateness and unavailable openings must be counted. A witness must enforce the selection policy and reject substitutions or missing responses.

A private validator separately replays complete development traces to check accounting. These replays supply ground truth to the researcher. They are never provided to the public verifier. A single sample cannot prove an entire response, complete authorized inference, or continuous physical occupancy. See the [uncertainty argument](argument.md) for what additional premises a byte bound requires.
