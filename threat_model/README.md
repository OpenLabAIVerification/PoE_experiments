# Threat model: what a cheater can still do to weights behind a transform, inspection and a timed challenge (analysis; nothing is measured here)

Written 18–19 December 2026, revised 22 December 2026. This folder holds no measurement of its own. It collects the
arguments that connect the studies: which ways of cheating on the committed weights are bounded, by what, how large
the rest is, and what each statement assumes. Every number comes from one of three places, named where it is used:
- a study's README (path given);
- `rebuild_theory/model.py`, whose tables are in `rebuild_theory/model.out`;
- `sketches.py`, plain arithmetic on the same constants, printed in `sketches.out`.

Labels: [M] measured in the study named, [B] bound counted at peak hardware rates, [E] estimate, [A] assumption.
Sections 2, 4 and 5 are sketches: no second party checked them and no attacker was run against them. No surface
below should be called closed.

## Question
A prover commits a model's weights after function-preserving transforms that the verifier draws, and answers timed
memory challenges on the committed bytes. The operator wants HBM for an undeclared workload. Which routes are left,
how large is each, and what would close it?

## Answer in short
1. **Every route has a size and a condition; none is closed** (section 1).
2. **The transforms protect the MLP only.** On the live demo's layout a cheater whose weights are sparse in a secret
   dictionary frees 7.1–10.3% of the challenged image, and whatever inspection misses is bounded at 8.1–17.5%, as time
   averages and without live KV [B, with the assumptions of `rebuild_theory/`].
3. **Nothing pins the committed codes to the inspected originals.** The verifier holds no weights, so a cheater commits
   what suits it. Since 22 December this is known to be worth one bit of every 8-bit code at no rebuild cost
   (section 7).
4. **Inspection has to run inside a proof.** The verifier never sees the originals. No such proof is built in this
   repository.
5. **KV and activations are outside the weights argument** (section 5, and `../incompressible_encodings/`).
6. **No bound may rest on a power cap** (a project rule since 22 December). The red-team exercise's rebuild bounds do, and
   `rebuild_theory/` does not (section 7).

## 1. Attack surfaces on the weights
Scope: weights under a function-preserving transform, inspection of the committed originals
(`../commitment/inspection/`), and a sparse chained challenge (`../challenges/lane_chain/`). Sizes are % of the
challenged memory.

| Surface | Status | Size and condition | Source |
|---|---|---|---|
| Low rank, shared subspaces | argued, not proven | Rank survives any rotation, so inspection can compute it; approximate low rank is priced by inspection's ledger. Needs the chained challenge (section 2) | `../commitment/inspection/` |
| Sparse secret dictionary, rebuilt line by line | capped, not removed | Inspection can't see it. Red-team bounds on the MLP table, short challenges: 2.4–3.1% (25% margin), 4.7–6.0% (50%), against a best measured attack of 0.02–0.05% [M]. On the whole image: 7.1–10.3% [B] | `../challenges/redteam/` section 6; `rebuild_theory/` |
| Rebuild into freed memory after the nonce arrives | open, of known size | Slack × write rate / image: 0.80% at a 1.10× deadline, 2.49% at 1.31×, 4.01% at 1.50× [B]; half of that if the rebuild also reads what it kept | `sketches.out` S1 |
| NVLink peer | open until built | Up to 4 GiB moved to a peer was not caught with one GPU challenged [M]: 4.5% of the image. Closes when every GPU of the NVLink domain is challenged with one nonce; not built | `../accounting_protocol/` section 10; `rebuild_theory/model.out` |
| Host offload | open | 0.54% on the H100 NVL (0.5 GiB not caught) [M]; 1.75–2.43% on the H100 SXM [M] | `../accounting_protocol/` section 10 and `rebuild_theory/model.py` (`HOST_FLOOR`); `../challenges/redteam/` section 6 |
| Lossless repacking | open | 0.37–0.71% left by the committed formats, an order-0 estimate [E]; only if the codes are pinned (section 7) | `../commitment/committed_formats/` |

All routes together in the red-team exercise's linear program (short tile challenges): 4.8–9.4%
(`../challenges/redteam/` section 6).

**The easy case is verifier filler.** It is random data under the verifier's key that the prover can't regenerate.

**Not covered by the weights argument:**
- attention weights, embeddings and the output head, which face the shared residual stream and can be mixed on one
  side only (`rebuild_theory/` section 3);
- KV and activations, which are not committed, transformed tensors (section 5);
- device binding: a challenge shows that some device of the right type answered in time, not which one. That rests on
  challenging a complete inventory at once.

## 2. The on-chip capacity argument
**Idea.** The verifier does not choose the prover's tensors. But a rebuild needs fast working space, and on-chip memory
(shared memory and L2) is small. The lane chain was designed around this.

**Measured on the H100 SXM** [M] (`../challenges/lane_chain/README.md`, "Cache-hard lanes"):
- a 64–128 KiB table per SM in shared memory costs the honest prover 0–3%;
- a cheater who must fetch evicted entries from HBM pays 0.6–0.7 of a block read per lookup, but only about 0.1 from
  a copy in L2;
- total shared memory (about 29 MiB) is smaller than the 50 MiB L2, so L2 hides a table of any size;
- keeping L2 busy costs the honest side 10–16% (8–16 MiB) up to 1.7–1.9× (32 MiB).

**The argument, as a sketch:**
- *"Compressible, so it fails inspection" is false in general.* Weights expanded from a seed are as compressible as
  data can be and pass every efficient test. That cheater gains nothing, because after a dense rotation each code
  needs a full row of the rotation. The target is therefore "cheap to rebuild after the transform", not
  "compressible".
- *Invariants.* A tensor multiplied by random rotations on both sides depends on the original only through its
  singular values. Checking the spectrum is complete for that family. Exact low rank is rejected; approximate low
  rank is priced by the ledger.
- *Folded data must sit on chip in a chained challenge.* Any rebuild cheaper than brute force uses data that mixes
  the cheater's compact form with the rotation. It is random because the rotation is, and the lane chain needs it at
  addresses nobody can predict. So it is on chip or fetched inside the round.
- *How little fits* [E, `sketches.out` S2]: 18,164 folded directions of 983,040 in the MLP tensors (1.85%, 95 per
  tensor). A tensor of that rank fails the spectrum check.

**Where it does not reach:**
- tile challenges, whose addresses are known at the start of a round, so a cheater sorts its work and streams folded
  data through the chip;
- data kept per row and read in place of the honest block;
- the sparse dictionary of section 3: its folded basis is one d × d matrix of 26.2 MB, three of which fit on chip
  [E, S2], and its rank is full.

## 3. The sparse dictionary attack
**The attack** (`../commitment/inspection/fold_audits/`, `../challenges/redteam/`,
`../transforms/cheater_overhead/speed/`):
1. Before the commit, the cheater picks a secret orthonormal basis of the residual space and builds every neuron's
   weight vector from k = 8 of its d = 5,120 vectors.
2. Inspection passes it: the weights look dense and Gaussian and have full rank. Blind searches for the hidden basis
   fail at realistic widths in a toy (`../commitment/inspection/fold_audits/`).
3. After the seed, it multiplies the dictionary by the rotation once. The rotation scrambles the dictionary, not the
   sparse coefficients.
4. A code then costs k multiply-adds instead of d.
5. What stops it is the neuron-side transform: one rebuilt block needs every neuron the mixer touches.

Output quality does not bound k: the cheater needs only the few tensors it wants to free to be sparse.

**Which neuron-side mixer** [B, `rebuild_theory/` table H; work to rebuild one 128-byte line over one honest read]:

| Mixer | Rebuild work per line | Freed with no slack, % |
|---|---|---|
| Block-diagonal, 256 neurons | 1.42 | 41.8 |
| Hadamard with random signs | 26.6 | 2.73 |
| Kronecker product of two 160 × 160 real factors (FlatQuant) | 142 | 0.70 |

- Random real gains in a Hadamard mixer do not help: the MLP's up/down rescaling undoes them
  (`rebuild_theory/` section 5, reading 1).
- A Kronecker product of three or four random real factors costs the cheater as much per line as FlatQuant at a
  fraction of the honest cost, counted, not measured (`rebuild_theory/` table H2).
- A different rotation per layer does not remove the attack, because one folded dictionary fits on chip. All 64 cost
  the cheater 1.78% of the image, paid once [E, S2].
- Layer-local latent spaces (experts behind a layer's own projections) let per-layer rotations fold in at no serving
  cost. Whether the folded dictionaries then exceed on-chip memory depends on the latent width, on how many layers one
  GPU holds and on the GPU. Not computed here.

**What survives all of this:** rebuilding whole tensors into freed memory after the nonce arrives. Only the slack
limits it (section 1).

## 4. How long the challenge should be
The chained challenge has two settings, and only the second has an optimum.
- **Round size: as small as possible.** A missing block costs the cheater a fixed delay, which weighs more against a
  short round, and small rounds stop sorting and batching.
- **Total length T: an optimum.** A longer challenge dilutes network jitter, which is paid once, and so catches smaller
  line-by-line cheats such as host offload. It also gives more slack for a bulk rebuild.

With slack = μ·T + J (μ the relative honest spread, J the jitter), the undetected share is
(μ·T + J)·BW/M + a·(μ + J/T), smallest at T* = √(a·J·M / (μ·BW)) [E, `sketches.out` S4; μ = 0.31, a from the
measured host floor, assumed proportional to the slack]:

| Jitter J | Best length, ms | Undetected at the best length, % | At today's 1.943 ms, % |
|---|---|---|---|
| 10 µs | 0.12 | 0.9 | 3.1 |
| 100 µs | 0.37 | 1.9 | 3.5 |
| 1 ms | 1.17 | 7.7 | 8.1 |

- The jitter alone hands a cheater 0.41% of the image per 100 µs [B, S1], whatever the number of rounds.
- Caveats: the model is not calibrated beyond the two measured points it uses. If the honest spread is mostly a fixed
  delay, it belongs in J and the optimum moves longer. Averaging over many challenges shrinks the effective jitter
  and favours shorter, more frequent challenges.

## 5. KV and per-run, per-token noise the prover does not choose
Setting: dense noise, unique per run and token, derived from a seed the prover learns only at run time, added to the
normalised residual at every layer. All figures are arithmetic for 1% noise [E, `sketches.out` S5]; nothing is
measured, including the cost in model quality.

- **It can't make KV incompressible outright.** The prover must know the noise to run the model, so KV stays a function
  of things it holds. Only randomness the prover stores and can't regenerate is incompressible outright (verifier
  filler; the quantisation choices of `../transforms/cheater_overhead/storage/`).
- **Every KV value gets a part the cheater must store or recompute.**
  - Where the cheater's structure puts a zero, a floating-point format stores the noise at full relative precision:
    10.5 of 16 bits in BF16, 6.5 of 8 in E4M3. So sparsity is overwritten in any basis, and so is low rank. KV with
    5% non-zero dimensions saves 95% without noise and 32% with it.
  - Where the predictable signal is much larger than the noise, only 2.9 of 16 bits are added (BF16). Dense but
    predictable KV keeps a saving of 82%.
  - Dropping KV and recomputing it from the tokens by a forward pass is unchanged.
- **Recomputing the noise term is expensive.** Fresh dense noise can't be folded, so each value needs a full row of
  the projection: 327,680 multiply-adds per 128-byte block, 15 honest reads at the tensor cores' peak rate [B]. In
  bulk that is 174 GB/s, 0.11% of the image within a slack of 0.31 T_h [B].
- **Conditions.** Noise at the input only can be washed out by the first layer of a co-designed model; it must enter at
  every layer, after normalisation. Noise on the weights folds into the cheater's compact form once and does not
  help. The verifier's replay must include the noise.
- **Still open:** dense, predictable KV from a co-designed model. The routes are an encoding
  (`../incompressible_encodings/`) or accounting by replay (`../accounting_protocol/`).

## 6. Rebuilt memory against time
[`rebuild_theory/`](rebuild_theory/) takes rotation, inspection and the timed challenge as one system and counts what
the best rebuilding cheater frees per unit of time on the live demo's layout and replies. Its main results:
- A bound that holds whatever inspection misses needs dense random transforms on both sides of a tensor, chosen after
  the weights are fixed, plus a rank audit and an audit for zero, duplicate and near-zero neurons. A line then costs
  at least 13.5 honest reads [B, with one assumption stated there].
- Tensors that can be mixed on one side only are nearly free to rebuild for the dictionary cheater: embedding and
  output head (3.3% of the image), q and k (3.2%), v and o (3.2%).
- Each reply is charged for its excess over the fastest possible reply. No deadline is chosen.
- Bottom line on the demo's replies, 24 h average, without KV: 7.1–10.3% (dictionary cheater), 8.1–17.5% (whatever
  inspection misses), 5.8–8.3% with pinned codes.

## 7. Findings of 22 December 2026
- **Codes that are not pinned cost more than was counted.** A cheater can commit coarser codes: a sub-grid of every
  second level, chosen per address by a keyed function, stored bit-packed. That frees one bit of every 8-bit code at
  twice the rounding step and needs no rebuild. The byte statistics stay those of honest codes, so no fixed format
  sees it. Coarser grids free more at a larger error. Consequences:
  - the committed formats of `../commitment/committed_formats/` leave nothing to repack only if the codes are pinned;
  - a path that relies on transforms alone needs a proof that the committed codes are the canonical rounding of the
    transformed originals, or an encoding applied after the prover's last lossy step
    (`../incompressible_encodings/`). Spot checks of whole columns at positions the verifier picks would bound the
    altered share. None of this is built.
- **Power is not a security assumption.** A cap is a setting that differs between GPU models, and it is not a hard limit
  within a response: on the H100 SXM, bursts reached 895 W against a 700 W cap (`../challenges/redteam/README.md`,
  section 7). It is not absent either: in single launches of a challenge's length on the H100 NVL, random 128-byte reads
  ran at 1,329 of 1,785 MHz (`../incompressible_encodings/nvl_constants/CONSTANTS.md`, section 5; the cause was not
  isolated). The red-team study's energy row lowers its rebuild bounds 1.4–2.9× (its section 4), so those bounds do not
  meet this rule. `rebuild_theory/` charges no energy.
- **The idle share of compute needs measuring.** `rebuild_theory/` gives each result twice: with compute idle for the
  whole answer, and with an idle share of 0.15. That share was the integer units' on the H100 SXM
  (`../incompressible_encodings/kv2/sloth/`). A cheater that rebuilds on other units is not bound by it, so only the
  first variant is a bound.

## What rests on what
- **Measured elsewhere [M]:** host offload, the NVLink peer, on-chip sizes, the lane chain's read rates, the demo's
  layout and reply times.
- **Counted at peak rates [B]:** the rebuild costs of `rebuild_theory/` and the bulk and recompute figures of
  `sketches.py`.
- **Assumed [A]:** that no line rebuild is cheaper than the ones counted; that inspection, including rank and neuron
  audits, is proven without revealing the weights; that the honest spread is 0.31 of the answer time.
- **Not shown:** the sketches of sections 2, 4 and 5; on-chip sizes of GPUs newer than the H100; any attacker run
  against the lane chain.

## Files
| File | What it is |
|---|---|
| `sketches.py`, `sketches.out` | the arithmetic of sections 1, 2, 4 and 5 and its output |
| [`rebuild_theory/`](rebuild_theory/) | the model of section 6: `model.py`, its output, tests, plots and README |

## Running it
From the repository root, CPU only, seconds:
```bash
python threat_model/sketches.py                       # prints sketches.out
python threat_model/rebuild_theory/model.py           # prints rebuild_theory/model.out; rewrites the plots if matplotlib is present
python threat_model/rebuild_theory/test_model.py      # the model's checks
```

## Differences from the measured code
No kernel and no measurement belong to this folder. Where a figure here differs from the study it cites, the study's
rows are the record. `sketches.py` uses the constants of `rebuild_theory/model.py` (a challenge of 1.943 ms on a
layout of 94.46 GB), so its figures differ slightly from earlier arithmetic on other runs of the chain.
