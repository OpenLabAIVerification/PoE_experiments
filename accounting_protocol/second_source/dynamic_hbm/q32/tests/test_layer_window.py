"""Private CPU interval checks and their witness boundary."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from blake3 import blake3
from hbm32.layer_packet import export, open_packet
from hbm32.layer_window import advance_memory, opened_rows
from hbm32.rows import OUT

from kvproof.ledger import derive, encode

PUBLIC = Path(__file__).resolve().parents[1] / "results/layers_pilot"
RECEIPT = "013dde8b5e00e290d4c98ec93d38f9776138eb48fd451e85712b366b85375cb5"


def test_public_packet():
    data, pin = export(PUBLIC, 384, receipt=RECEIPT)
    packet = open_packet(data, pin)
    assert packet["anchor"]["i"] == 384
    assert len(packet["rows"]) == 128
    assert sum(len(row["replies"]) for row in packet["rows"]) == 5
    with pytest.raises(ValueError):
        export(PUBLIC, 384, receipt="aa" * 32)
    with pytest.raises(ValueError):
        open_packet(data, "aa" * 32)
    for start in [-128, 385, 896]:
        with pytest.raises(ValueError):
            export(PUBLIC, start, receipt=RECEIPT)
    changed = json.loads(data)
    changed["rows"][51]["begin"]["i"] += 1
    bad = encode(changed)
    with pytest.raises(ValueError):
        open_packet(bad, hashlib.sha256(bad).hexdigest())
    packet["rows"][0]["begin"]["schedule"] = "33" * 32
    with pytest.raises(ValueError):
        open_packet(encode(packet), pin)


def test_progressive_writes():
    kv = np.arange(64 * 32 * 8).reshape((64, 32, 8))
    old = kv.copy()
    slots = [15, 3, 21]
    new = -np.ones((3, 64, 8))
    seen = []

    def check(q):
        k = q["k"]
        seen.append(k)
        assert np.all(kv[:k, slots] == -1)
        assert np.array_equal(kv[k:, slots], old[k:, slots])
        assert np.array_equal(kv[:, 4], old[:, 4])

    advance_memory(kv, slots, new, [{"k": k} for k in (0, 4, 48, 64)], check)
    assert seen == [0, 4, 48, 64]
    with pytest.raises(ValueError):
        advance_memory(kv, slots, new, [{"k": 40}, {"k": 4}], lambda q: None)
    advance_memory(kv, slots, new + 3, [], check)
    assert np.all(kv[:, slots] == 2)


@pytest.mark.parametrize("change", ["hidden", "slots", "tokens", "kv"])
def test_opened_rows(tmp_path, change):
    blind = b"q" * 32
    kv = np.zeros((2, 64, 4096), np.uint8)
    hidden = np.zeros((2, 10240), np.uint8)
    batch = np.zeros(2, dtype=OUT)
    batch["slot"] = [5, 2]
    batch["token"] = [239, 16]
    for name, kind, array in [("kv", "row", kv), ("hidden", "hidden", hidden)]:
        key = derive("q32/v1/" + kind, blind)
        batch[name] = [blake3(row, key=key).digest() for row in array]
    path = tmp_path / "opening.npz"
    contents = dict(slots=batch["slot"].copy(), tokens=batch["token"].copy(), kv=kv, hidden=hidden)
    np.savez(path, **contents)
    assert np.array_equal(opened_rows(path, batch, blind), kv)
    contents[change].flat[-1] += 1
    np.savez(path, **contents)
    with pytest.raises(ValueError):
        opened_rows(path, batch, blind)
