import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hbm32.destinations import (
    BINARY,
    EMPTY,
    FORMAT,
    FRAME,
    SPAN,
    UNUSED,
    Destinations,
    aggregate,
    witnessed_root,
)
from hbm32.spot import Fresh, spot_statement
from hbm32.state import ENTRY, NULL
from hbm32.witness import INDEX_MODE, MODULUS, ZERO, Endpoint, Record, encoded

from kvproof.ledger import encode

ROOT = Path(__file__).resolve().parents[1]
A = b"a" * 32
B = b"b" * 32


def test_packet_roundtrip(tmp_path):
    p = tmp_path / "p"
    obj = json.loads((ROOT / "results/history/packet.json").read_bytes())
    obj["format"] = Fresh.format
    obj["initial"]["destinations"] = ZERO.hex()
    obj["cut"]["destinations"] = (b"h" * 31 + b"\x00").hex()
    obj["meta"]["profile"]["context"] = Fresh.context
    obj["meta"]["image"]["destination_index"] = FORMAT
    obj["destinations"] = bytes(32).hex()
    obj["observation"]["scheduled_ns"] += 180_000_000_000
    obj["observation"]["issued_ns"] += 180_000_000_000
    obj["observation"]["done_ns"] += 180_000_000_000
    obj["cut"]["received_ns"] += 180_000_000_000

    def parse():
        p.write_bytes(encode(obj))
        return Fresh(p, hashlib.sha256(p.read_bytes()).hexdigest())

    packet = parse()
    assert len(spot_statement(packet, dict(R1=A.hex(), R1key=B.hex()))) == 364
    for bad in [bytes(31), MODULUS.to_bytes(32, "little"), b"\xff" * 32]:
        obj["destinations"] = bad.hex()
        with pytest.raises(ValueError):
            parse()
    obj["destinations"] = bytes(32).hex()
    obj["meta"]["profile"]["context"] = 4096
    with pytest.raises(ValueError):
        parse()


@pytest.mark.skipif(not BINARY.exists(), reason="build q32/zk first")
def test_online_index(tmp_path):
    stream = Destinations()

    class Observation:
        def step_digest(self, i):
            return stream.get(i)

        def __call__(self, *args):
            pass

    f = tmp_path / "witness"
    endpoint = Endpoint(f, INDEX_MODE, {1: "chunk_c2"}, observe=Observation())
    try:
        endpoint.send(0, A, B, lambda *x: A)
        for i, k in enumerate([1, 15, 16, 19, 128, 0], 1):
            batch = np.zeros(max(16, 16 * ((k + 15) // 16)), ENTRY)
            batch["slot"][:k] = np.arange(k) + 127488 - k
            batch["slot"][k:] = NULL
            stream.append(i, batch)
            endpoint.send(i, A, B, lambda *x: B, last=i == 6)
        endpoint.close()
        root, buf = stream.witness(6)
        assert len(buf) == SPAN * FRAME.size
        assert buf[: (SPAN - 6) * FRAME.size] == EMPTY * (SPAN - 6)
        last = FRAME.unpack(buf[-FRAME.size :])
        assert all(i == UNUSED for i in last[1:])
        rec = Record(f)
        assert rec.mode == INDEX_MODE
        assert root == witnessed_root(rec, 6)
        assert root != witnessed_root(rec, 5)
        digests = subprocess.run(
            [BINARY, "destinations"], input=buf, stdout=subprocess.PIPE, check=True
        ).stdout
        assert len(digests) == 32 * SPAN
        assert aggregate([digests]) == root
        assert stream.summary()["commitment_B"] == 192
        with pytest.raises(ValueError):
            stream.get(3)
        rows = [json.loads(line) for line in f.read_bytes().splitlines()]
        for invalid in [None, "", MODULUS.to_bytes(32, "little").hex(), "0" * 128]:
            cut = next(r for r in rows if r.get("type") == "cut" and r["i"] == 2)
            if invalid is None:
                del cut["destinations"]
            else:
                cut["destinations"] = invalid
            raw = b"".join(encoded(row) for row in rows[:-1])
            rows[-1]["sha256"] = hashlib.sha256(raw).hexdigest()
            f.write_bytes(raw + encoded(rows[-1]))
            with pytest.raises(ValueError):
                Record(f)
    finally:
        stream.close()


@pytest.mark.skipif(not BINARY.exists(), reason="build q32/zk first")
def test_wrong_indices():
    d = Destinations()
    try:
        for i in (0, 11):
            with pytest.raises(ValueError):
                d.append(i, np.zeros(16, ENTRY))
        for slots in ([1, 1], [144000], [NULL, 1]):
            batch = np.zeros(16, ENTRY)
            batch["slot"][:] = NULL
            batch["slot"][: len(slots)] = slots
            with pytest.raises(ValueError):
                d.append(1, batch)
    finally:
        d.close()
