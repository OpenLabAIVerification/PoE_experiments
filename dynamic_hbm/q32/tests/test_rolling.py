from copy import deepcopy

import msgspec
import numpy as np
import pytest
from hbm32.rolling import preservation, resume, serialize, sizes
from hbm32.rows import OUT
from hbm32.state import ZERO, Session, init_table, setup

from kvproof.workloads import Request


class Cuts:
    def __init__(self):
        self.rows = {}

    def check(self, i, prior, value):
        if self.rows.get(i) != (prior, value):
            raise ValueError("unapproved restart")


def transition(i):
    event = dict(
        step=i,
        us=i,
        release=[],
        bind=[[1, 0, 1]] if i == 1 else [],
        write=[[1, i - 1, 1]],
        clear=[],
        restore=[],
    )
    rows = np.zeros(1, OUT)
    rows["slot"] = 15 + i
    rows["token"] = i
    rows["kv"] = bytes([i]) * 32
    return event, [[1, 4]] if i == 3 else [], rows


def sample():
    blind = bytes([17]) * 32
    req = [Request(1, 0, (1, 2, 3), 1)]
    meta, _ = setup(dict(prefix=False), dict(slots=32), blind, req, 2)
    s = Session(meta, blind, req, init_table(np.zeros(32, dtype="V32")))
    record = Cuts()
    record.rows[0] = (s.setup, s.root)
    s = resume(serialize(s), meta, blind, req, 0, record)
    s.advance(*transition(1))
    with pytest.raises(ValueError):
        serialize(s)
    record.rows[2] = s.advance(*transition(2))
    return s, record, meta, blind, req


def test_resume():
    s, r, meta, blind, req = sample()
    t = resume(serialize(s), meta, blind, req, 2, r)
    assert t.context() == s.context()
    assert np.array_equal(t.table, s.table)
    assert t.advance(*transition(3)) == s.advance(*transition(3))
    assert np.array_equal(t.table, s.table)
    other = deepcopy(r)
    other.rows[2] = (ZERO, r.rows[2][1])
    s, _, _, _, _ = sample()
    with pytest.raises(ValueError):
        resume(serialize(s), meta, blind, req, 2, other)


@pytest.mark.parametrize(
    "damage",
    [
        "prior",
        "alias",
        "wrong_step",
        "partial",
        "slot",
        "tokens",
        "key",
        "profile",
        "position",
        "hash",
    ],
)
def test_damage(damage):
    s, r, meta, blind, req = sample()
    prior, (i, active), directory = msgspec.msgpack.decode(serialize(s))
    at = 2
    if damage == "prior":
        prior = ZERO
    elif damage == "alias":
        active.append(active[0])
    elif damage == "wrong_step":
        i = 0
    elif damage == "partial":
        directory = directory[:-1]
    elif damage == "slot":
        directory = bytes([7]) + directory[1:]
    elif damage == "tokens":
        active[0][1][2][-1] += 1
    elif damage == "key":
        blind = ZERO
    elif damage == "profile":
        meta["profile"]["prefix"] = True
    elif damage == "position":
        at = 0
    elif damage == "hash":
        directory = directory[:-1] + bytes([77])
    bad = msgspec.msgpack.encode([prior, [i, active], directory])
    with pytest.raises(ValueError):
        resume(bad, meta, blind, req, at, r)


def test_lag():
    sample = [
        dict(anchor=a, journal=b, start=i * 2, end=i * 2 + 2)
        for i, (a, b) in enumerate([(10, 5), (21, 7), (30, 1)])
    ]
    costs = sizes(sample)
    assert [r["peak_bytes"] for r in costs] == [31, 29, 23, 23, 23]
    assert [r["steps"] for r in costs] == [2, 4, 6, 6, 6]


def test_preserve_one_paused_snapshot():
    row = 64 * 4096
    assert preservation([2, 4], 64, []) == 0
    assert preservation([2, 4], 24, []) == 2 * 40 * 4096
    assert preservation([2, 4], 0, []) == 2 * row
    assert preservation([2, 4], 24, [[3, 4], [4, 5]]) == 3 * row + 40 * 4096
    assert preservation([2, 4], 64, [[3, 4], [4, 5]]) == 3 * row
    with pytest.raises(ValueError):
        preservation([2, 2], 64, [])
