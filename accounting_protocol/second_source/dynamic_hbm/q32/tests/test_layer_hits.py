"""Cross-check replay-only read counts against ordinary flat traces on synthetic inputs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hbm32.engine import AUDIT, BIG, BULK, SCATTER, Engine
from hbm32.layer_hits import Probe, compare_hits, descriptor, expand


def test_descriptors():
    words = descriptor(2 * BIG, 128, [64, 127, 0, 63])
    assert words[:2].tolist() == [4096, 128]
    assert np.flatnonzero(words[2:]).tolist() == [0, 63, 64, 127]
    assert words[[66, 129, 2, 65]].tolist() == [1, 2, 3, 4]
    for args in (
        (1, 128, [0]),
        (0, 127, [1]),
        (0, 128, [0, 0]),
        (0, 128, [-1]),
        (0, 128, [128]),
        (0, 128, []),
    ):
        with pytest.raises(ValueError):
            descriptor(*args)


def test_sectors():
    masks = np.zeros((2, 64), np.uint32)
    masks[0, 0] = 0x80000001
    masks[1, 63] = 0x100
    bits = expand(masks)
    assert np.argwhere(bits).tolist() == [[0, 0, 0], [0, 0, 31], [1, 63, 8]]
    old = np.zeros((2, 64, 4096), np.uint8)
    new = old.copy()
    new[0, 0, 4095] = 2
    new[0, 1, 1] = 1
    new[1, 63, 4095] = 3
    r = compare_hits(4, masks, old, new, True)
    assert r["affected_rows"] == 1 and r["modified_sectors"] == 2
    assert (r["read_sectors"], r["read_rows"], r["read_pieces"]) == (3, 2, 2)
    assert r["suffix_sectors"] == r["suffix_chunks"] == r["suffix_pieces"] == 1
    assert r["read_differences"] == 1 and r["distinct_pieces"] == 3
    assert compare_hits(0, masks, old, new, None)["suffix_sectors"] == 3
    assert compare_hits(64, masks, old, new, False)["suffix_chunks"] == 0
    with pytest.raises(ValueError):
        compare_hits(0, masks, old, new, False)
    with pytest.raises(ValueError):
        compare_hits(8, masks, old, new, True)
    with pytest.raises(ValueError):
        compare_hits(4, masks, old, new, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM90 integration test")
@pytest.mark.parametrize("recipe", [BULK, SCATTER, AUDIT])
def test_flat_trace_matches_masks_and_copy(recipe):
    r = replace(recipe, lanes=128, steps=0 if recipe == BULK else 48)
    first, capacity = 2 * BIG, 128
    pad = torch.zeros(first, device="cuda", dtype=torch.uint8)
    extra = torch.full((BIG,), 123, device="cuda", dtype=torch.uint8)
    data = torch.randint(256, (64, capacity, 4096), device="cuda", dtype=torch.uint8)
    ref = data.clone()
    salt, target, nonce = (bytes([k]) * 32 for k in (3, 1, 2))

    def engine(x):
        return Engine(first + x.nbytes + BIG, salt, large=(pad, x, extra), max_records=4096)

    e = engine(data)
    other = engine(ref)
    probe = Probe(
        SimpleNamespace(
            engine=e,
            native=data.view(torch.bfloat16).unbind(),
            profile=dict(big=first, slots=capacity),
        )
    )
    pages = e.table.clone()
    result = e.run(r, target, nonce, trace=True)
    order = [127, 0, 63, 64, 13, 9, 65]
    expected = np.zeros((64, capacity, 32), dtype=bool)
    ids = result["indices"].astype(np.int64).ravel() - first // 128
    valid = ids[(ids >= 0) & (ids < expected.size)]
    expected.reshape(-1)[valid] = True
    masks = probe.masks(r, order, result["answer"])
    assert np.array_equal(expand(masks), expected[:, order, :].transpose(1, 0, 2))
    if recipe == AUDIT:
        assert np.all(expand(masks).reshape(len(order), 64, 4, 8).sum(axis=3) % 8 == 0)
    # Copy pages into scratch and compare with a second full synthetic fixture.
    for slot, k in ((127, 4), (0, 64), (63, 24), (64, 44)):
        old = (data[:, slot].cpu().numpy() ^ 0xFF).copy()
        alt = probe.alternative(r, slot, k, old)
        ref.copy_(data)
        ref[k - 4 : k, slot].bitwise_not_()
        assert alt == other.run(r, target, nonce)["answer"]
        row = order.index(slot)
        assert bool(masks[row, k - 4 : k].any()) == (alt != result["answer"])
        assert torch.equal(e.table, pages)
        assert e.run(r, target, nonce)["answer"] == result["answer"]
