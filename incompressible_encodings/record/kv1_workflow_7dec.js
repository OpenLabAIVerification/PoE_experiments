export const meta = {
  name: 'encodings-kv-round1-theory',
  description: 'Incompressible encodings for KV cache, round 1: idea cards from four angles, independent refutation, ranked synthesis (theory only, no GPU)',
  phases: [
    { title: 'Ideate', detail: 'four KV angles, 2-3 cards each' },
    { title: 'Referee', detail: 'one independent referee per angle' },
    { title: 'Synthesis', detail: 'rank survivors, plan KV microbenchmarks' },
  ],
}

const BRIEF = '<private-repo>/rotation/encodings/KV1_BRIEF.md'
const SCRATCH = '<private-repo>/rotation/encodings/kv1/scratch'

const CARD = {
  type: 'object',
  properties: {
    cards: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' }, family: { type: 'string' }, construction: { type: 'string' },
          encode_cost: { type: 'string' }, decode_cost: { type: 'string' }, partial_blocks: { type: 'string' },
          challenge_pairing: { type: 'string' }, verifier_knowledge: { type: 'string' },
          cheater_cost: { type: 'string' }, best_attack: { type: 'string' }, formal_argument: { type: 'string' },
          risks: { type: 'string' }, microbenchmarks: { type: 'string' },
          est_decode_multiplier: { type: 'string' }, est_prefill_multiplier: { type: 'string' },
          est_cheater_slowdown: { type: 'string' },
          confidence: { type: 'string', enum: ['low', 'medium', 'high'] },
        },
        required: ['name', 'family', 'construction', 'encode_cost', 'decode_cost', 'partial_blocks', 'challenge_pairing',
          'verifier_knowledge', 'cheater_cost', 'best_attack', 'formal_argument', 'risks', 'microbenchmarks',
          'est_decode_multiplier', 'est_prefill_multiplier', 'est_cheater_slowdown', 'confidence'],
      },
    },
    notes: { type: 'string' },
  },
  required: ['cards', 'notes'],
}

const VERDICT = {
  type: 'object',
  properties: {
    verdicts: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' }, survives: { type: 'boolean' }, fatal_flaws: { type: 'string' },
          corrections: { type: 'string' }, strongest_attack: { type: 'string' }, revised_estimates: { type: 'string' },
          notes: { type: 'string' },
        },
        required: ['name', 'survives', 'fatal_flaws', 'corrections', 'strongest_attack', 'revised_estimates', 'notes'],
      },
    },
  },
  required: ['verdicts'],
}

const SYNTH = {
  type: 'object',
  properties: {
    ranking: {
      type: 'array',
      items: {
        type: 'object',
        properties: { name: { type: 'string' }, rank: { type: 'number' }, rationale: { type: 'string' },
          microbenchmarks: { type: 'string' } },
        required: ['name', 'rank', 'rationale', 'microbenchmarks'],
      },
    },
    reuse_from_weights_phase2: { type: 'string' },
    rejected: { type: 'string' },
    open_questions: { type: 'string' },
    report_markdown: { type: 'string' },
  },
  required: ['ranking', 'reuse_from_weights_phase2', 'rejected', 'open_questions', 'report_markdown'],
}

const ANGLES = [
  {
    key: 'kv-keystream',
    focus: `Locality keystreams shaped for KV (the SASH and TBK family). Block shapes over (layer, head, token,
dim) that align with paged layouts and attention tiles; the pad bound to token position, sequence and an epoch or
verifier nonce; encode on write in prefill and decode; decode fused into the attention kernel and its cost per KV byte
at long context. The partial-block problem: fixes such as re-encoding the tail as it fills, padding with keyed filler,
cross-block dependencies that survive the pair-hub attack, or accounting the tail separately. Freed and stale KV.`,
  },
  {
    key: 'kv-asymmetric',
    focus: `Use the gap between the budgets: a few hundred integer ops per byte at write time, about 5 at read time.
Find encodings whose encode cost fits the write budget and decode the read budget, with regeneration provably expensive
for one challenge type: small-field Sloth or permutation-polynomial variants that survive the rational-reconstruction
hint attack (phase 1 found one Sloth layer leaks half its memory to a hint), lattice or rounding-based maps, keyed
sequential chains per page, and combinations with a keystream. Generalise the hint attack: for which algebraic
encodings does a short hint plus cheap work recover the stored bytes?`,
  },
  {
    key: 'kv-attention-native',
    focus: `Encodings consumed directly by attention, paying per query vector instead of per KV byte: K and V stored as
transformed or masked matrices, with q.K^T and P.V computed as products with the stored form plus cheap corrections
(the per-activation idea of phase 1b, adapted: K behaves like a weight matrix in decode attention, multiplied by each
new query; V by the softmax row). RoPE, GQA head sharing, FP8/BF16 attention numerics and softmax sensitivity; whether
the stored bytes get full entropy for all-zero or low-rank KV; the cheater's regeneration cost and the conditioning-
locality tension found for weights (read phase1b/ if present).`,
  },
  {
    key: 'kv-challenge-attribution',
    focus: `Co-design of KV challenges with encodings: sparse multi-round chains over KV pages; how the verifier knows the
expected bytes (recompute from committed logs, commitments on write, sampled recomputation) and what each costs the
verifier and the prover; binding KV to time (the KV of a page written after the challenge key arrived must not be
pre-computable or replayable); the partial-block and freed-KV problems from the challenge side (challenge only complete
blocks and account the tail separately; claimable stale pages); short-context regimes where KV is a small fraction of
memory; and what an honest serving engine (vLLM, paged attention, prefix caching, offload) changes. Propose the
challenge rules a KV encoding should be judged by.`,
  },
]

phase('Ideate')
const results = await pipeline(
  ANGLES,
  (a) => agent(
    `You are a research agent in KV round 1 (theory only) of a study on incompressible encodings for GPU memory
challenges. First read the brief ${BRIEF} completely and the files it names, and follow its rules (no GPU, no torch,
no installs or downloads, write only under ${SCRATCH}/${a.key}/).

Your angle: ${a.focus}

Produce 2-3 idea cards with every field the brief asks for, using its measured constants. Do the arithmetic
explicitly (operations per byte by unit type at write and at read, bytes moved, dependent latency) and check it with a
short numpy or plain Python calculation where useful (CUDA_VISIBLE_DEVICES="" set). Compare with SASH's KV butterfly
(L = 8) on the same terms. Be your own first critic: the best attack on each card and what it buys. In "notes", list
anything in the brief you think is wrong or missing.`,
    { label: `ideate:${a.key}`, phase: 'Ideate', schema: CARD, model: 'opus' }),
  (ideas, a) => agent(
    `You are an independent referee in KV round 1 (theory only) of a study on incompressible encodings for GPU memory
challenges. Read the brief ${BRIEF} completely and the files it names, and follow its rules (write only under
${SCRATCH}/referee-${a.key}/). You did not write the cards below; refute them. Default to "does not survive" when a
claim is unsupported.

Lenses: (1) cheater: the cheapest way to answer the challenge the card pairs with without keeping the encoded KV
(partial blocks, stale pages, precomputation before the challenge key, hints and partial storage, L2 and shared memory,
host memory over 55 GB/s, the pair-hub and hint attacks of phase 1), the memory saving it buys and its slowdown
against the 3x gate; (2) honest cost: recompute encode cost at write and decode cost inside attention at long context
against the measured constants and the 700 W cap; tier 1 (all-zero or low-rank KV); (3) verifier: is the assumed
knowledge of expected KV realistic and what does it cost; (4) formal: do the claimed bounds follow from the stated
assumptions?

Cards (JSON):
${JSON.stringify(ideas ? ideas.cards : [], null, 1)}

Return one verdict per card.`,
    { label: `referee:${a.key}`, phase: 'Referee', schema: VERDICT, model: 'opus' })
    .then((v) => ({ angle: a.key, cards: ideas ? ideas.cards : [], notes: ideas ? ideas.notes : '', verdicts: v ? v.verdicts : [] })),
)

phase('Synthesis')
const all = results.filter(Boolean)
const synthesis = await agent(
  `You synthesise KV round 1 (theory only) of a study on incompressible encodings for GPU memory challenges. Read the
brief ${BRIEF} and follow its rules (write only under ${SCRATCH}/synthesis/). Below are the cards of four angles with
an independent referee's verdicts.

Tasks: merge duplicates; drop killed cards unless corrections leave a viable design; rank survivors by honest cost
(decode inside attention at long context, prefill encode) subject to the 3x gate for the challenge each pairs with,
tier 1, the partial-block problem, and what the verifier must know; propose the KV challenge rules; list what the
weights' phase 2 (enc_pipe, enc_chain, enc_tbk64; see ${'<private-repo>/rotation/encodings/PHASE2_CONTRACT.md'}) can
be reused for; specify microbenchmarks and smoke tests for the top 2-4; open questions and rejections (one line
each). Write "report_markdown" for the author (about 1-2 pages), plain language, units, estimate or bound.

Input (JSON):
${JSON.stringify(all, null, 1)}`,
  { label: 'synthesis', phase: 'Synthesis', schema: SYNTH, model: 'opus' })

return { angles: all, synthesis }
