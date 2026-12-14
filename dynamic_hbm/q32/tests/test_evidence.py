import hashlib
import json
from pathlib import Path

import pytest
from hbm32.public import Pinned
from hbm32.second_draw import challenge
from hbm32.spot import History, Live, Spot, first_targets, select, spot_statement
from hbm32.window import capsule
from hbm32.witness import Endpoint, Record, encoded

from kvproof.ledger import encode

ROOT = Path(__file__).resolve().parents[1]
A = b"a" * 32
B = b"b" * 32


def sha(data):
    return hashlib.sha256(data).hexdigest()


def log_rows():
    return [
        dict(type="plan", mode="random", forced={}),
        dict(type="cut", i=0, last=False, received_ns=0, root=A.hex(), end=B.hex()),
        dict(type="cut", i=1, last=False, received_ns=50, root=B.hex(), end=""),
        dict(type="query", i=1, id=0, nonce=A.hex(), scheduled_ns=11, label="bulk", law="random"),
        dict(type="reply", i=1, id=0, digest=A.hex(), draw=B.hex(), issued_ns=52, done_ns=70),
        dict(type="cut", i=2, last=True, received_ns=95, root=A.hex(), end=B.hex()),
        dict(
            type="query", i=2, id=1, nonce=B.hex(), scheduled_ns=53, label="chunk_c2", law="random"
        ),
        dict(type="reply", i=2, id=1, digest=B.hex(), draw=A.hex(), issued_ns=97, done_ns=101),
    ]


def seal(rows):
    data = b"".join(encoded(row) for row in rows)
    return data + encoded(dict(type="close", steps=2, count=2, sha256=sha(data)))


def test_lag_and_close(tmp_path):
    p = tmp_path / "log"
    p.write_bytes(seal(log_rows()))
    r = Record(p)
    r.check(1, B, bytes(32))
    assert r.cuts[1]["received_ns"] == 50 and r.count == 2
    assert r.receipts[2][0]["scheduled_ns"] < r.receipts[1][0]["done_ns"]
    for raw in [
        p.read_bytes()[:-2],
        p.read_bytes() + b"{}\n",
        p.read_bytes().replace(b"bulk", b"scatter"),
    ]:
        p.write_bytes(raw)
        with pytest.raises(ValueError):
            Record(p)


@pytest.mark.parametrize(
    ("i", "change"),
    [
        (3, dict(scheduled_ns=0)),
        (6, dict(scheduled_ns=50)),
        (6, dict(scheduled_ns=96)),
        (6, dict(nonce=A.hex())),
        (7, dict(draw=B.hex())),
        (6, dict(law="fixed")),
        (4, dict(issued_ns=41)),
        (5, dict(received_ns=55)),
        (7, dict(done_ns=97)),
        (5, dict(end="")),
        (3, dict(i=0)),
        (7, dict(i=1)),
        (2, dict(i=True)),
        (7, dict(nonce=A.hex())),
        (3, dict(label="unknown")),
    ],
)
def test_bad_event_even_after_reseal(tmp_path, i, change):
    p = tmp_path / "bad"
    rows = log_rows()
    rows[i].update(change)
    p.write_bytes(seal(rows))
    with pytest.raises(ValueError):
        Record(p)


def test_only_post_answer_draw(tmp_path):
    p = tmp_path / "witness"
    stack = []

    def answer(step, root, kind, nonce):
        assert (step, root, kind) == (1, A, "chunk_c2")
        stack.append(("answer", nonce))
        return B

    def observe(step, root, kind, nonce, reply, scheduled, draw):
        assert stack == [("answer", nonce)]
        assert (step, root, kind, reply) == (1, A, "chunk_c2", B)
        stack.append(("draw", draw))

    t = Endpoint(p, "fixed", {1: "chunk_c2"}, observe=observe)
    t.send(0, B, B, answer)
    t.send(1, A, B, answer, last=True)
    t.close()
    r = Record(p)
    assert r.count == 1
    assert r.receipts[1][0]["draw"] == stack[1][1].hex()


@pytest.mark.parametrize(
    ("name", "kind", "pinfile"),
    [
        ("expanded/spot", Spot, "spot_pins.json"),
        ("live", Live, "live_pins.json"),
        ("history", History, "history_pins.json"),
        ("proof", Pinned, "pins.json"),
        ("cached", Pinned, "cached_pins.json"),
    ],
)
def test_relying_party_rebuild(name, kind, pinfile, tmp_path):
    folder = ROOT / "results" / name
    pins = json.loads((ROOT / "docs" / pinfile).read_bytes())
    p = kind(folder / "packet.json", pins["packet"])
    if kind is Pinned:
        expected = capsule(folder, 1088)
    elif kind in (Live, History):
        expected = select(folder, live=True, history=kind is History)
    else:
        expected = select(folder.parent)
    assert p.obj == expected
    t, roots, specs = challenge(p, folder / "roots.json", folder / "second.json", pins["second"])
    lane, seg, token, pair = p.selection()
    assert lane % 8 == 6 and 0 <= seg < 300 and t == token
    assert len(specs) == len(set(specs)) == 10
    assert all(v[-1] // 256 == pair for v in specs[2:])
    if kind in (Live, History):
        assert seg == 0 and len(spot_statement(p, roots)) == (332 if kind is History else 300)
        assert p.target()[:3] in first_targets(p.fields[2], p.fields[4])
    if kind is Spot:
        assert len(spot_statement(p, roots)) == 292
    altered = tmp_path / "other"
    for field in ("roots", "second", "packet"):
        altered.write_bytes((folder / (field + ".json")).read_bytes() + b" ")
        with pytest.raises(ValueError):
            if field == "packet":
                kind(altered, pins["packet"])
            else:
                challenge(
                    p,
                    altered if field == "roots" else folder / "roots.json",
                    altered if field == "second" else folder / "second.json",
                    pins["second"],
                )


def test_live_layout(tmp_path):
    q = json.loads((ROOT / "results/live/packet.json").read_bytes())
    q["meta"]["image"]["kv_layer_order"] = list(range(64))
    dst = tmp_path / "layout"
    dst.write_bytes(encode(q))
    with pytest.raises(ValueError):
        Live(dst, sha(dst.read_bytes()))


def test_follow_matches_sealed_record(tmp_path):
    import numpy as np
    from hbm32.follow import Follower
    from hbm32.online import append_log
    from hbm32.rows import OUT
    from hbm32.witness import ZERO

    w = tmp_path / "witness"
    w.write_bytes(seal(log_rows()))
    p = tmp_path / "private"
    with p.open("wb") as stream:
        for i in [1, 2]:
            append_log(stream, dict(step=i), [], np.zeros(1, OUT))
    r = Record(w)
    f = Follower(w, p)
    updates = f.updates()
    for cut in r.cuts:
        i = cut["i"]
        if i:
            assert next(updates)[0]["step"] == i
        f.check(i, bytes.fromhex(cut["root"]), bytes.fromhex(cut["end"]) if cut["end"] else ZERO)
        assert f.receipts[i] == r.receipts.get(i, [])
    assert f.count == r.count
    p.write_bytes(p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="changed during reference"):
        next(updates)
