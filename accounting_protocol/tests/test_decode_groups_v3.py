"""Compare decode metadata with fresh schedules from the installed FA3 builder."""
from types import SimpleNamespace as NS

import torch

from accounting_protocol.kernels import cut_v3, schedule_v3 as s3


class AlwaysBuild(cut_v3.Cut):
    def _can_reuse(self, *args):
        return False


def test_decode_groups_v3():
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    class Builder:
        device = torch.device("cuda:0")
        vllm_config = NS(scheduler_config=NS(max_num_seqs=64))
        max_cudagraph_size = 64
        cache_config = NS(cache_dtype="fp8")
        num_heads_q, num_heads_kv, headdim = 64, 8, 128
        dcp_world_size, block_size = 1, 16
        aot_sliding_window = (-1, -1)
        builds = 0

        def _get_scheduler_metadata(self, **kw):
            self.builds += 1
            return FlashAttentionMetadataBuilder._get_scheduler_metadata(self, **kw)

    ref, new = (cls(s3.COVERAGE["decode"]) for cls in (AlwaysBuild, cut_v3.Cut))
    a, b = Builder(), Builder()
    buffers = new._buffers(b)
    ptr = buffers["md"].data_ptr()

    def compare(lengths, active, *, splits=32, schedule=True):
        B = len(lengths)
        md = NS(causal=True, max_num_splits=splits, max_seq_len=int(lengths.max()),
                scheduler_metadata=True if schedule else None)
        cm = NS(num_reqs=B, seq_lens_cpu_upper_bound=lengths,
                query_start_loc_cpu=torch.arange(B + 1, dtype=torch.int32).clamp_max_(active))
        expected = ref._groups(a, md, cm)
        before = b.builds
        actual = new._groups(b, md, cm)
        assert buffers["md"].data_ptr() == ptr
        for g, (x, y) in enumerate(zip(expected, actual, strict=True)):
            assert torch.equal(x.query_start_loc, y.query_start_loc)
            assert torch.equal(x.seq_lens, y.seq_lens)
            assert y.query_start_loc.data_ptr() == buffers["dev"][g].data_ptr()
            assert y.seq_lens.data_ptr() == buffers["dev"][g, B + 1:].data_ptr()
            if not schedule:
                assert x.scheduler_metadata is y.scheduler_metadata is None
                continue
            old, fresh = x.scheduler_metadata, y.scheduler_metadata
            assert fresh.data_ptr() == buffers["md"][g].data_ptr()
            # Each vector has B defined entries and is aligned to four words.
            width = (B + 3) // 4 * 4
            assert old.shape == fresh.shape == (3 * width + 1,)
            assert torch.equal(old[:-1].view(3, width)[:, :B], fresh[:-1].view(3, width)[:, :B])
            assert old[-1].item() == fresh[-1].item() == 0
            assert not buffers["md"][g, len(fresh):].any().item()
        # Simulate a launch mutating the semaphore and scratch space.
        buffers["md"].fill_(-1)
        return b.builds - before

    for B in (64, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64):
        lengths = torch.arange(1, B + 1, dtype=torch.int32) * 96 - 1
        groups = (B + 3) // 4
        assert compare(lengths, B) == groups
        assert compare(lengths + 1, B) == 0  # exact lengths change inside a tile
        lengths[0] += 2
        assert compare(lengths, B) == 1
        assert compare(lengths, B, splits=16) == groups
        assert compare(lengths, B, schedule=False) == groups
        assert compare(lengths, B, splits=16) == groups  # returning from the general path
        if B >= 8:
            lengths[-5:] = 0
            assert compare(lengths, B - 5) == groups  # includes an empty group
            assert compare(lengths, B - 5) == 0
            lengths[-5] = 1
            assert compare(lengths, B - 4) == groups  # changed offsets in the same padded batch
            lengths[-5:] = torch.arange(32764, 32769, dtype=torch.int32)
            assert compare(lengths, B) == groups
    print("Schedule snapshot bytes", buffers["clean"].nbytes)
    print("FA3 decode metadata matches fresh schedules across padding, tile and batch changes")


if __name__ == "__main__":
    test_decode_groups_v3()
