from dataclasses import replace

import numpy as np
import pytest
import torch
from hbm32.engine import AUDIT, BULK, CHUNK, SCATTER, Engine, Recipe, fixture
from hbm32.placement import PAGE, MappedImage, granules
from hbm32.reference import emulate

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM90 integration test")
root, nonce, blind = [bytes([i]) * 32 for i in [3, 5, 11]]


def test_bad_recipes():
    for r in [
        Recipe("bulk"),
        replace(CHUNK, steps=0),
        replace(SCATTER, slices=7),
        replace(BULK, lanes=64),
        replace(AUDIT, stride=7),
        replace(CHUNK, lanes=127),
        replace(AUDIT, steps=2**32),
        replace(CHUNK, lanes=True),
    ]:
        with pytest.raises(ValueError):
            r.header(1 << 28)
    with pytest.raises(ValueError):
        SCATTER.header((1 << 28) + 1024)
    assert AUDIT.seed(1 << 22, root, nonce) != CHUNK.seed(1 << 22, root, nonce)


def test_disjoint_granules():
    for layout in ("tail", "front", "dispersed"):
        for pages in (1, 9, 40, 47, 520, 46000):
            levels = (
                [0, PAGE, pages // 2 * PAGE, pages * PAGE]
                if pages < 1000
                else [i << 20 for i in (0, 100, 250, 500, 1024, 2048)]
            )
            rows = granules(pages * PAGE, levels, layout)
            assert all(a[0] + a[1] == b[0] for a, b in zip(rows, rows[1:], strict=False))
            assert rows[0][0] == 0 and sum(x[1] for x in rows) == pages * PAGE
            for n in levels:
                assert sum(size for _, size, lim in rows if 0 < lim <= n) == n


@cuda
@pytest.mark.parametrize("recipe", [BULK, SCATTER, CHUNK, AUDIT])
@pytest.mark.parametrize("read", [True, False])
def test_addresses_and_hash(recipe, read):
    r = replace(recipe, lanes=128, steps=0 if recipe == BULK else 22)
    # Distinct unaligned slice sizes and a non-power-of-two hash tree.
    a = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(1024)
    b = torch.randint(256, (2 << 20,), dtype=torch.uint8, device="cuda")
    c = torch.randint(256, (3 * 2048,), dtype=torch.uint8, device="cuda")
    data = torch.cat((a, b, c)).cpu().numpy()
    eng = Engine(data.size, blind, large=(a, b), small=(c,), max_records=4096)
    expected = emulate(r, data.size, root, nonce, blind, data=data, read=read, trace=True)
    for schedule in [True, False]:
        got = eng.run(r, root, nonce, read=read, schedule=schedule, trace=True)
        assert np.array_equal(got["indices"], expected["indices"])
        assert got["records"] == expected["records"]
        assert got["answer"] == expected["answer"]
        assert eng.run(r, root, nonce, read=read)["answer"] == expected["answer"]
    if recipe == BULK:
        assert np.array_equal(expected["indices"], np.arange(data.size // 128))
    else:
        loc = expected["indices"].reshape(r.lanes, -1)
        n = data.size // (128 if r.width == 16 else 1024)
        scale = 16 // r.width
        for sl in range(r.slices):
            piece = loc[sl :: r.slices] // (8 if scale == 2 else 1)
            assert piece.min() >= sl * n // r.slices
            assert piece.max() < (sl + 1) * n // r.slices
        with pytest.raises(ValueError):
            Engine(a.nbytes * 2, blind, large=(a, a))


@cuda
def test_shortfalls_bit_exact():
    peer = torch.cuda.device_count() > 1 and torch.cuda.can_device_access_peer(0, 1)
    n = 48 << 20
    r = replace(AUDIT, steps=10, lanes=128)
    expected = emulate(r, n, root, nonce, blind, trace=True)
    with MappedImage(n, [PAGE, 4 * PAGE], "dispersed", allow_peer=peer) as image:
        fixture(image.base, n)
        e = Engine(n, blind, direct=image)
        for loc, limit in [
            ("local", 0),
            ("host", PAGE),
            ("peer" if peer else "host", 4 * PAGE),
            ("local", 0),
        ]:
            layout = image.relocate(loc, limit)
            assert layout["local"] == n - limit
            got = e.run(r, root, nonce, trace=True)
            assert got["answer"] == expected["answer"]
            assert np.array_equal(got["indices"], expected["indices"])


@cuda
def test_nonce_routing_matches_independent_engines(monkeypatch):
    from types import SimpleNamespace

    from hbm32 import routing

    weights, a, b, pad = [
        torch.randint(256, (2 << 20,), dtype=torch.uint8, device="cuda") for _ in range(4)
    ]
    small = torch.randint(256, (1 << 12,), dtype=torch.uint8, device="cuda")
    w = weights.nbytes
    monkeypatch.setattr(routing, "KV_BYTES", 2 * w)
    full = Engine(4 * w + small.nbytes, blind, large=(weights, a, b, pad), small=(small,))
    dyn = Engine(3 * w, blind, large=(a, b, pad))
    data = SimpleNamespace(
        engine=full,
        native=(a, b),
        pads=(pad,),
        profile=dict(
            order=["large_weights", "kv", "pad", "small_weights"],
            kv=2 * w,
            pad=w,
            big=w,
            total=full.nbytes,
        ),
    )
    for rebuild in (False, True):
        router = routing.Routed(data, rebuild=rebuild)
        for i, standalone in enumerate((full, dyn)):
            field = bytes([i]) + nonce[1:]
            for recipe in (BULK, SCATTER, AUDIT):
                r = replace(recipe, lanes=128, steps=0 if recipe == BULK else 22)
                expect = standalone.run(r, root, field, schedule=False)
                out = router.run(r, root, field)
                assert out["scope"] == ("joint", "dynamic")[i]
                assert out["answer"] == expect["answer"]
    data.native = (b, a)
    with pytest.raises(ValueError, match="independent"):
        routing.Routed(data, rebuild=False)
