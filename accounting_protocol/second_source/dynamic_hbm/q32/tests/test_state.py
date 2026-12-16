from io import BytesIO

import numpy as np
import pytest
from hbm32.history import Recent
from hbm32.online import append_log, load_log
from hbm32.rows import OUT
from hbm32.spot import SPAN
from hbm32.state import ZERO, Session, init_table, setup

from kvproof.workloads import Request


def create():
    blind = b"b" * 32
    req = [Request(1, 0, (10, 11, 12), 1), Request(2, 1, (20,), 1)]
    profile = dict(prefix=False)
    m, root = setup(profile, {"slots": 32}, blind, req, 2)
    s = Session(m, blind, req, init_table(np.zeros(32, dtype="V32")))
    assert s.setup == root
    return s


def event(i, release=(), bind=(), write=()):
    return dict(
        step=i,
        us=100 * i,
        release=list(release),
        bind=list(bind),
        write=list(write),
        clear=[],
        restore=[],
    )


def rows(first, tokens):
    values = np.zeros(len(tokens), dtype=OUT)
    values["slot"] = np.arange(first, first + len(tokens))
    values["token"] = tokens
    for i, k in enumerate(tokens):
        values["kv"][i] = bytes([k]) * 32
        values["hidden"][i] = bytes([k + 1]) * 32
    return values


def initial():
    return event(1, bind=[[1, 0, 1]], write=[[1, 0, 3]]), [[1, 13]], rows(16, [10, 11, 12])


def test_partial_reuse_and_recent_bank():
    s = create()
    bank = Recent()
    s.on_commit = bank.append
    _, b = s.advance(*initial())
    assert b == ZERO and s.step == 1
    old = s.table.copy()
    cut, end = s.advance(event(2, [1], [[2, 0, 1]], [[2, 0, 1]]), [[2, 21]], rows(16, [20]))
    assert end != ZERO and cut != end
    assert s.table["rid"][16:20].tolist() == [2, 1, 1, 0]
    assert s.table["step"][16:20].tolist() == [2, 1, 1, 0]
    assert np.array_equal(old[17:], s.table[17:])
    assert set(s.active) == {2}
    h, w = bank.witness(s, [(0, 16, 0), (2, 17, 1)])
    assert len(w) == 4880 and len(h) == 32
    s.table["token"][17] += 1
    with pytest.raises(ValueError):
        bank.witness(s, [(0, 16, 0), (2, 17, 1)])
    s.table["token"][17] -= 1
    before = s.table.copy()
    s.advance(event(3, [2]), [], rows(0, []), final=True)
    assert np.array_equal(before, s.table) and not s.active
    assert bank.head == 3
    with pytest.raises(ValueError):
        bank.witness(s, [(0, 16, 0), (2, 19, 1)])


def test_age_limit():
    s = create()
    bank = Recent()
    s.on_commit = bank.append
    s.advance(*initial())
    for i in range(2, SPAN + 1):
        s.advance(event(i, [1] if i == 2 else []), [], rows(0, []))
    bank.witness(s, [(4, 16, 0), (0, 17, 0)])
    s.advance(event(SPAN + 1), [], rows(0, []))
    assert len(bank.rows) == SPAN and bank.max_bytes == SPAN * (1024 + 96)
    with pytest.raises(ValueError):
        bank.witness(s, [(4, 16, 0), (0, 17, 0)])


@pytest.mark.parametrize(
    "kind",
    [
        "wrong_slot",
        "wrong_input",
        "repeated_slot",
        "missing_output",
        "wrong_step",
        "skipped",
        "clear",
        "extra_output",
        "restore",
    ],
)
def test_worker_evidence(kind):
    ev, accepted, b = initial()
    if kind == "wrong_slot":
        b["slot"][0] = 30
    elif kind == "wrong_input":
        b["token"][2] = 10
    elif kind == "repeated_slot":
        b["slot"][2] = 16
    elif kind == "missing_output":
        accepted.clear()
    elif kind == "wrong_step":
        ev["step"] = 2
    elif kind == "skipped":
        ev["write"][0][1] = 1
    elif kind == "extra_output":
        accepted.append(accepted[0])
    else:
        ev[kind] = [1]
    with pytest.raises(ValueError):
        create().advance(ev, accepted, b)


def test_root_binds_hidden_and_accepted():
    original, _ = create().advance(*initial())
    e, a, b = initial()
    b["hidden"][0] = b"c" * 32
    changed, _ = create().advance(e, a, b)
    e, a, b = initial()
    a[0][1] += 1
    alt, _ = create().advance(e, a, b)
    assert len({original, changed, alt}) == 3


def test_private_framing(tmp_path):
    out = BytesIO()
    e, a, b = initial()
    append_log(out, e, a, b)
    path = tmp_path / "updates"
    data = out.getvalue()
    path.write_bytes(data)
    [(ev, answer, values)] = load_log(path)
    assert ev == e and answer == a and np.array_equal(b, values)
    for invalid in [data[:1], data[:3], data[:-1], bytes(4), b"\xff" * 4, data + b"\x00"]:
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            list(load_log(path))
