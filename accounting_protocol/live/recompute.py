"""Private, one-step V1 model replay (SPEC §§7–8) on a dedicated vLLM worker.

No request admission or scheduler stepping. The caller chooses the requests
needed at a challenge, restores their context KV, and supplies committed rows
in the original runner order. The other requests contribute *shape* only:
same positions/query lengths, token zero, a null read table and no KV writes.
These inert rows keep GEMM and FlashAttention dispatch identical. They still
cost compute, but they require no lookback into unrelated request histories.
Only the caller evaluates the records, steps and challenge response.
"""

import numpy as np
import torch


def _inputs(rows, tables, keep, *, max_tokens, max_reqs, max_context, vocab, blocks, block_size):
    """Validate device-facing indices before passing them to CUDA."""
    rows = np.asarray(rows)
    if (rows.dtype.kind not in "iu" or rows.ndim != 2 or rows.shape[1] != 4
            or not 1 <= len(rows) <= max_tokens or rows.min() < 0 or rows.max() >= 2**32):
        raise ValueError("invalid replay rows")
    req, pos, tok, slot = rows.astype(np.int64, copy=False).T
    if tok.max() >= vocab or pos.max() >= max_context or slot.max() >= blocks * block_size:
        raise ValueError("replay token, position or slot out of range")
    offsets = np.r_[0, 1 + np.flatnonzero(req[1:] != req[:-1]), len(req)].astype(np.int32)
    starts = offsets[:-1]
    ids = req[starts]
    if len(ids) > max_reqs or len(np.unique(ids)) != len(ids):
        raise ValueError("invalid replay request groups")
    lengths = np.diff(offsets)
    initial = pos[starts].astype(np.int32)
    if not np.array_equal(pos, np.arange(len(pos)) + np.repeat(initial - starts, lengths)):
        raise ValueError("positions not consecutive in replay request")
    final = initial + lengths
    needed = (final + block_size - 1) // block_size
    pages = np.zeros((len(ids), int(needed.max())), dtype=np.int32)
    selected = np.ones(len(ids), dtype=bool)
    for i, rid in enumerate(ids.tolist()):
        if keep is not None and rid not in keep:
            selected[i] = False
            continue
        if rid not in tables:
            raise ValueError("missing replay block table")
        count = int(needed[i])
        b = np.asarray(tables[rid][:count])
        if b.dtype.kind not in "iu" or b.shape != (count,) or b.min() <= 0 or b.max() >= blocks:
            raise ValueError("invalid replay block table")
        pages[i, :count] = b
    live = np.repeat(selected, lengths)
    if not live.any():
        raise ValueError("no selected requests in forward")
    actual = pages[np.repeat(np.arange(len(ids)), lengths), pos // block_size] * block_size + pos % block_size
    if (not np.array_equal(actual[live], slot[live])
            or np.unique(slot[live]).size != live.sum()):
        raise ValueError("replay slots alias or disagree with the block tables")
    return (np.where(live, tok, 0).astype(np.int32), np.ascontiguousarray(pos),
            np.where(live, slot, -1), pages, offsets, initial, final)


class Recompute:
    """Replay on a fresh, idle V1 runner of the same model and software profile.

    The verifier must use its own runner. Its persistent input buffers are
    overwritten, including those captured by vLLM's CUDA graphs.
    """

    def __init__(self, runner):
        r = self.runner = runner
        if (len(r.kv_cache_config.kv_cache_groups) != 1
                or len(r.attn_groups[0]) != 1 or r.attn_groups[0][0].backend.get_name() != "FLASH_ATTN"
                or r.parallel_config.world_size != 1 or r.parallel_config.data_parallel_size != 1
                or r.cascade_attn_enabled or r.speculative_config is not None
                or r.cache_config.kv_sharing_fast_prefill):
            raise ValueError("expected single-GPU V1 FlashAttention with cascade and speculation disabled")
        self.table = r.input_batch.block_table[0]
        if self.table.use_hybrid_blocks:
            raise ValueError("unsupported physical block split")
        for layer in r.get_model().modules():
            method = getattr(layer, "quant_method", None)
            key = getattr(method, "activation_quant_key", None)
            if key is not None and not key.scale.static and key.scale.group_shape.row != 1:
                raise ValueError("batch-dependent activation quantization prevents subset replay")
        self.limits = dict(max_tokens=r.max_num_tokens, max_reqs=r.max_num_reqs,
                           max_context=r.max_model_len, vocab=r.model_config.get_vocab_size(),
                           blocks=r.kv_cache_config.num_blocks, block_size=self.table.block_size)

    @torch.inference_mode()
    def forward(self, rows, tables, keep=None):
        """Return hidden rows, writing KV in place. Only rows in keep are valid.

        rows: unpadded (request, position, token id, physical slot) per forward
              token, including unrelated requests and excluding injected rows.
        tables: request ID -> physical blocks in logical order for kept requests.
        keep: set of request IDs, or None for all. Skip entirely unrelated steps.
        Result is a view. Consume it before another forward.
        """
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import set_forward_context

        r = self.runner
        tokens, positions, slots, pages, offsets, initial, final = _inputs(
            rows, tables, keep, **self.limits)
        counts = np.diff(offsets)
        max_q, n, b = int(counts.max()), len(tokens), len(counts)
        mode, desc, ubatch, dp, _ = r._determine_batch_execution_and_padding(
            num_tokens=n, num_reqs=b, num_scheduled_tokens_np=counts,
            max_num_scheduled_tokens=max_q, use_cascade_attn=False)
        if ubatch or dp is not None:
            raise ValueError("distributed execution is not supported")
        padded = desc.num_tokens
        pad_attn = mode == CUDAGraphMode.FULL
        padded_reqs = desc.num_reqs or b
        self.last_dispatch = dict(mode=mode.name, padded_tokens=padded, padded_reqs=padded_reqs)

        # Use the runner's graph-captured pointers, including the block and
        # slot buffers. CPU staging buffers may be reused on the next call.
        r.input_ids.gpu[:n].copy_(torch.from_numpy(tokens))
        r.input_ids.gpu[n:padded].zero_()
        r.positions[:n].copy_(torch.from_numpy(positions))
        r.positions[n:padded].zero_()
        r.query_start_loc.np[:b + 1] = offsets
        r.query_start_loc.np[b + 1:].fill(n)
        r.query_start_loc.gpu.copy_(r.query_start_loc.cpu)
        r.optimistic_seq_lens_cpu[:b].copy_(torch.from_numpy(final))
        r.optimistic_seq_lens_cpu[b:].zero_()
        r.seq_lens.copy_(r.optimistic_seq_lens_cpu)
        r.input_batch.num_computed_tokens_cpu[:b] = initial
        r.input_batch.num_prompt_tokens_cpu_tensor[:b].copy_(torch.from_numpy(final))
        self.table.block_table.gpu[:b, :pages.shape[1]].copy_(torch.from_numpy(pages))
        self.table.slot_mapping.gpu[:n].copy_(torch.from_numpy(slots))

        separate = not r.attn_groups[0][0].backend.forward_includes_kv_cache_update
        by_group, by_layer = r._get_slot_mappings(
            num_tokens_padded=padded if pad_attn or separate else n,
            num_reqs_padded=padded_reqs if pad_attn or separate else b,
            num_tokens_unpadded=n)
        metadata, _ = r._build_attention_metadata(
            num_tokens=n, num_tokens_padded=padded if pad_attn else None,
            num_reqs=b, num_reqs_padded=padded_reqs if pad_attn else None,
            max_query_len=max_q, slot_mappings=by_group)
        with set_forward_context(
            metadata, r.vllm_config, num_tokens=padded, cudagraph_runtime_mode=mode,
            batch_descriptor=desc, slot_mapping=by_layer,
        ):
            hidden = r._model_forward(
                input_ids=r.input_ids.gpu[:padded], positions=r.positions[:padded],
                intermediate_tensors=None, inputs_embeds=None, **r._init_model_kwargs())
        return hidden[:n]
