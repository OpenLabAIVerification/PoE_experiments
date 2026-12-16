"""Protocol failures and one direct cross-stream device test."""

import ctypes
import hashlib
import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from blake3 import blake3
from hbm32.door import Gate, build
from hbm32.engine import AUDIT, RECIPES, Engine, checked
from hbm32.layer_clock import (
    ANSWER,
    BEGIN,
    CUT,
    LABELS,
    PARK,
    ZERO,
    LayerLog,
    context,
    encoded,
    token,
    worker,
)
from hbm32.layer_service import LayerRecorder, announcement, check_rows, gather, split_check

from kvproof.ledger import derive

keys = [bytes([j]) * 32 for j in range(1, 10)]
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM90 integration test")


def test_announce():
    prior = dict(blocks=[2])
    state = SimpleNamespace(
        table=range(16 * 6),
        active={1: SimpleNamespace(**prior)},
        root=keys[0],
        blind=keys[1],
        step=2,
    )
    event = dict(
        write=[[1, 15, 2], [2, 0, 1]],
        release=[],
        bind=[[1, 1, 1], [2, 0, 5]],
        step=3,
        clear=[],
        restore=[],
        us=0,
    )
    digest, slots = announcement(state, event)
    assert slots == [47, 16, 80]
    assert prior["blocks"] == [2]
    assert announcement(state, event)[0] == digest
    for changes in (
        dict(write=event["write"][::-1]),
        dict(bind=[[1, 1, 0], [2, 0, 5]]),
        dict(write=[[1, 14, 2], [2, 0, 1]]),
    ):
        assert announcement(state, {**event, **changes})[0] != digest
    # Slot 47 may be handed to the next owner after a release.
    assert announcement(
        state, {**event, "release": [1], "bind": [[2, 0, 2]], "write": [[2, 15, 1]]}
    )[1] == [47]
    for changes in (
        dict(write=[[1, 15, 2], [1, 15, 1]]),
        dict(bind=[[1, 2, 1]]),
        dict(step=4),
        dict(write=[[1, 31, 2]]),
        dict(bind=[[1, 1, 6]]),
        dict(clear=[0]),
    ):
        with pytest.raises(ValueError):
            announcement(state, {**event, **changes})
    state.root = keys[2]
    assert announcement(state, event)[0] != digest


def test_hooks_follow_real_call_order(monkeypatch):
    seen = []
    layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(64))
    ns = SimpleNamespace
    table = ns(slot_mapping=ns(gpu=torch.tensor([16, 17])))
    batch = ns(num_computed_tokens_cpu=[0], req_ids=["r"], block_table=[table])
    model = ns(model=ns(layers=layers))

    def run():
        value = 1
        for i, layer in enumerate(layers):
            seen.append(("enter", i + 1))
            value = layer(value)
        return value

    runner = ns(input_batch=batch, get_model=lambda: model, _model_forward=run)
    runner.execute_model = lambda so: runner._model_forward()
    llm = ns(llm_engine=ns(vllm_config=ns(cache_config=ns(kv_offloading_size=None))))
    monkeypatch.setattr("kvproof.record.runner_of", lambda model: runner)
    sink = ns(
        begin=lambda event: seen.append(("begin", event)),
        layer=lambda k: seen.append(("pause", k)),
        after_forward=lambda event, slots: seen.extend([("end", event), ("slots", slots.tolist())]),
    )
    so = ns(
        new_block_ids_to_zero=[],
        scheduled_spec_decode_tokens=[],
        kv_cache_block_copies=[],
        kv_connector_metadata=None,
        scheduled_encoder_inputs=[],
        preempted_req_ids=set(),
        finished_req_ids=set(),
        scheduled_new_reqs=[ns(req_id="r", block_ids=([1],))],
        scheduled_cached_reqs=ns(req_ids=[], new_block_ids=[], resumed_req_ids=set()),
        num_scheduled_tokens={"r": 2},
        total_num_scheduled_tokens=2,
    )
    recorder = LayerRecorder(llm, sink)
    recorder.placement.ids["r"] = 9
    with recorder.installed():
        assert runner.execute_model(so) == 1
    assert seen[0][0] == "begin" and seen[0][1]["write"] == [[9, 0, 2]]
    assert seen[1] == ("pause", 0)
    for k in range(4, 65, 4):
        j = seen.index(("pause", k))
        assert seen[j - 1] == ("enter", k)
    assert seen[-2] == ("end", seen[0][1]) and seen[-1] == ("slots", [16, 17])
    assert runner._model_forward is run and recorder.placement.steps == 1
    seen.clear()
    runner.execute_model(so)
    assert seen == [("enter", k) for k in range(1, 65)]


@pytest.mark.parametrize("k", [0, 4, 24, 60, 64])
def test_split(k):
    old = np.zeros((2, 64, 4096), np.uint8)
    new = np.full_like(old, 77)
    new[0, 0] = old[0, 0]
    gate = old.copy()
    gate[:, :k] = new[:, :k]
    r = split_check(old, new, gate, k)
    assert (r["pieces"], r["same"], r["new"], r["old"]) == (128, 1, 2 * k, 128 - 2 * k)
    assert r["distinct_new"] + r["distinct_old"] == 127
    with pytest.raises(ValueError):
        split_check(old, new, gate, k - 4 if k else k + 4)
    for layer in (0, 63):
        wrong = gate.copy()
        wrong[-1, layer, -1] ^= 1
        with pytest.raises(ValueError):
            split_check(old, new, wrong, k)
    key = keys[1]
    ref = np.frombuffer(b"".join(blake3(r, key=key).digest() for r in new), dtype="V32")
    check_rows(new, ref, key)
    with pytest.raises(ValueError):
        check_rows(old, ref, key)
    with pytest.raises(ValueError):
        check_rows(new, ref, keys[0])


def mock_log(path):
    client, server = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with ThreadPoolExecutor(max_workers=1) as pool, client, server:
        future = pool.submit(worker, server, path, gaps=[1, 1, 1, 1])
        client.settimeout(4)
        assert client.recv(1) == b"O"
        client.send(b"Y")
        client.send(CUT.pack(b"I", 0, keys[0], keys[1]))
        assert client.recv(1) == b"P"
        # Pause may be requested between steps.
        client.send(BEGIN.pack(b"B", 1, keys[2]))
        for idx, (i, k) in enumerate(((1, 4), (1, 64), (2, 0), (2, 0))):
            client.send(PARK.pack(b"G", token(i, k)))
            n = client.recv(66)
            root, schedule = (keys[1], keys[2]) if i == 1 else (keys[5], ZERO)
            assert n[:1] == b"N" and n[1] in (0, 1, 2) and len(n) == 66
            assert n[2:34] == context(root, schedule, i, k)
            client.send(ANSWER.pack(b"R", keys[3], 500, 700))
            if k == 64:
                client.send(CUT.pack(b"C", 1, keys[4], ZERO))
                client.send(CUT.pack(b"F", 2, keys[4], keys[5]))
            if idx < 3:
                assert client.recv(1) == b"P"
        assert client.recv(1) == b"D"
        future.result(timeout=3)


def test_log(tmp_path):
    p = tmp_path / "mock"
    mock_log(p)
    with pytest.raises(ValueError):
        LayerLog(p)
    log = LayerLog(p, testing=True)
    assert log.count == 4
    log.check(0, keys[0], keys[1])
    log.check(1, keys[4], ZERO)
    log.check(2, keys[4], keys[5])
    assert [q["k"] for q in log.receipts[1]] == [4, 64]
    assert [q["k"] for q in log.receipts[2]] == [0, 0]
    with pytest.raises(ValueError):
        log.check(1, keys[3], ZERO)
    with pytest.raises(ValueError):
        token(1, 3)
    with pytest.raises(ValueError):
        token(2**25, 0)
    with pytest.raises(ValueError):
        token(1, 68)
    p.write_bytes(p.read_bytes() + b"{}\n")
    with pytest.raises(ValueError):
        LayerLog(p, testing=True)


def test_ordinary_steps_get_no_witness_bytes(tmp_path):
    p = tmp_path / "quiet"
    client, server = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with ThreadPoolExecutor(max_workers=1) as pool, server, client:
        future = pool.submit(worker, server, p, gaps=[])
        client.settimeout(4)
        assert client.recv(1) == b"O"
        client.send(b"Y")
        client.send(CUT.pack(b"I", 0, keys[0], keys[1]))
        for i in range(1, 258):
            client.send(BEGIN.pack(b"B", i, keys[2]))
            client.send(CUT.pack(b"C", i, keys[3], keys[4] if i % 128 == 0 else ZERO))
        client.send(CUT.pack(b"F", 258, keys[5], keys[6]))
        # A single read suffices to drain the entire witness direction after setup.
        assert client.recv(256) == b"D"
        future.result(timeout=3)
    log = LayerLog(p, testing=True)
    assert len(log.cuts) == 259 and len(log.begins) == 257 and log.count == 0
    log.check(256, keys[3], keys[4])


def test_request_in_flight_at_boundary(tmp_path):
    p = tmp_path / "late"
    client, server = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with ThreadPoolExecutor(max_workers=1) as pool, server, client:
        future = pool.submit(worker, server, p, gaps=[1])
        client.settimeout(4)
        assert client.recv(1) == b"O"
        client.send(CUT.pack(b"I", 0, keys[0], keys[1]))
        # The responder becomes ready after the first step was announced.
        client.send(BEGIN.pack(b"B", 1, keys[2]))
        client.send(b"Y")
        assert client.recv(1) == b"P"
        client.send(CUT.pack(b"C", 1, keys[3], ZERO))
        client.send(BEGIN.pack(b"B", 2, keys[4]))
        client.send(PARK.pack(b"G", token(2, 0)))
        n = client.recv(66)
        assert n[:1] == b"N" and n[2:34] == context(keys[3], keys[4], 2, 0)
        client.send(ANSWER.pack(b"R", keys[6], 550, 570))
        client.send(CUT.pack(b"C", 2, keys[7], ZERO))
        client.send(CUT.pack(b"F", 3, keys[8], keys[4]))
        assert client.recv(1) == b"D"
        future.result(timeout=3)
    log = LayerLog(p, testing=True)
    assert log.count == 1 and log.queries[0]["i"] == 2


@pytest.mark.parametrize(
    "kind", ["early-gate", "cut-without-announce", "position", "repeated", "post-nonce"]
)
def test_online_invalid_order(tmp_path, kind):
    p = tmp_path / kind
    client, server = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with ThreadPoolExecutor(max_workers=1) as pool, server, client:
        future = pool.submit(worker, server, p, gaps=[1, 1])
        client.settimeout(4)
        assert client.recv(1) == b"O"
        client.send(b"Y")
        client.send(CUT.pack(b"I", 0, keys[0], keys[1]))
        assert client.recv(1) == b"P"
        if kind == "early-gate":
            client.send(PARK.pack(b"G", token(1, 0)))
        elif kind == "cut-without-announce":
            client.send(CUT.pack(b"C", 1, keys[3], ZERO))
        else:
            client.send(BEGIN.pack(b"B", 1, keys[2]))
            client.send(PARK.pack(b"G", token(1, 8) + (1 if kind == "position" else 0)))
            if kind != "position":
                assert client.recv(66)[:1] == b"N"
                if kind == "post-nonce":
                    client.send(CUT.pack(b"C", 1, keys[3], ZERO))
                else:
                    client.send(ANSWER.pack(b"R", keys[6], 600, 720))
                    assert client.recv(1) == b"P"
                    client.send(PARK.pack(b"G", token(1, 8)))
        with pytest.raises(ValueError):
            future.result(timeout=3)
    with pytest.raises(ValueError):
        LayerLog(p, testing=True)


@pytest.mark.parametrize(
    "change",
    [
        "gate",
        "clock",
        "label",
        "nonce",
        "announce",
        "reply",
        "step",
        "plan",
        "end",
        "truncated",
        "target",
        "boundary",
        "future",
        "reorder",
    ],
)
def test_corrupt_log(tmp_path, change):
    p = tmp_path / "mock"
    mock_log(p)
    rows = [json.loads(line) for line in p.read_bytes().splitlines()]

    def find(kind, idx=0):
        return [r for r in rows if r["type"] == kind][idx]

    if change == "gate":
        find("challenge")["k"] = 8
    elif change == "clock":
        find("challenge")["parked_ns"] = 0
    elif change == "label":
        find("challenge")["label"] = "unknown"
    elif change == "nonce":
        find("challenge", 1)["nonce"] = find("challenge")["nonce"]
    elif change == "announce":
        find("begin")["schedule"] = keys[5].hex()
    elif change == "reply":
        find("reply")["main_ns"] = 999
    elif change == "step":
        find("cut", 1)["i"] = 0
    elif change == "plan":
        rows[0]["law"]["spacing"] = 8
    elif change == "end":
        find("cut", 2)["last"] = False
    elif change == "truncated":
        rows.pop(-2)
    elif change == "target":
        find("challenge", 2)["target"] = keys[5].hex()
    elif change == "boundary":
        find("cut", 0)["end"] = ZERO.hex()
    elif change == "future":
        find("pause", 3)["scheduled_ns"] = find("cut", 2)["received_ns"] + 1
    elif change == "reorder":
        rows[3], rows[4] = rows[4], rows[3]
    body = b"".join(map(encoded, rows[:-1]))
    rows[-1]["sha256"] = hashlib.sha256(body).hexdigest()
    p.write_bytes(body + encoded(rows[-1]))
    with pytest.raises(ValueError):
        LayerLog(p, testing=True)


def test_derivation():
    api = build()
    for name in LABELS:
        recipe = RECIPES[name]
        for n in (128 << 20, 98994792448):
            key, seal = (ctypes.create_string_buffer(32) for _ in range(2))
            api.gate_keys(recipe.header(n), *keys[:3], key, seal)
            assert key.raw == recipe.seed(n, *keys[:2])
            assert seal.raw == derive("q32/v1/reply", key.raw, keys[2])


@cuda
def test_gate_gpu():
    data = torch.randint(256, (128 << 20,), dtype=torch.uint8, device="cuda")
    # Avoid loading an uninitialized CUDA kernel from the same thread that
    # must send the nonce while the device stream is paused.
    data[:1024].zero_()
    engine = Engine(data.nbytes, keys[0], large=(data,), max_records=AUDIT.records)
    refs = [
        engine.run(RECIPES[name], keys[1], keys[j + 2])["answer"] for j, name in enumerate(LABELS)
    ]
    g = Gate(engine)
    client, server = socket.socketpair(type=socket.SOCK_SEQPACKET)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, server, client:
            response = pool.submit(g.api.gate_pump, g.ctx, server.fileno())
            client.settimeout(6)
            assert client.recv(1) == b"Y"
            for j in range(len(LABELS)):
                client.send(b"P")
                start = time.monotonic()
                while not g.api.gate_requested(g.ctx):
                    if time.monotonic() - start > 3:
                        raise ValueError("unread request")
                    time.sleep(0.0001)
                g.layer(1, (j + 1) * 4)
                assert client.recv(5) == PARK.pack(b"G", token(1, 4 * (j + 1)))
                # Enqueue a write strictly behind this gate. A digest over the
                # overwritten image would differ from every reference above.
                if j == 2:
                    data.zero_()
                client.send(b"N" + bytes([j]) + keys[1] + keys[j + 2])
                packet = client.recv(49)
                if not packet:
                    raise ValueError(f"{LABELS[j]}: {response.result(timeout=3)!r}")
                tag, d, main, total = ANSWER.unpack(packet)
                assert tag == b"R" and d.hex() == refs[j] and 0 < main <= total
                torch.cuda.synchronize()
            client.send(b"D")
            checked(response.result(timeout=3))
            assert not torch.count_nonzero(data).item()
    finally:
        g.close()


@cuda
def test_gather():
    x = torch.randint(256, (64, 128, 4096), device="cuda", dtype=torch.uint8)
    native = x.view(torch.bfloat16).unbind()
    rows = [0, 63, 127]
    assert np.array_equal(gather(native, rows), x[:, rows, :].transpose(0, 1).cpu().numpy())


def test_one_allocator_permutation_for_two_services(tmp_path, monkeypatch):
    from pathlib import Path

    from hbm32.online import append_log
    from hbm32.rows import OUT

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_layers import compare_inputs

    def journal(path, mapping, *, offset=2, token=17, logical=0):
        with path.open("wb") as stream:
            for i, block in enumerate(mapping, 1):
                event = dict(
                    step=i, us=i, bind=[[i, logical, block]], release=[], write=[[i, 0, 1]]
                )
                batch = np.zeros(1, dtype=OUT)
                batch["slot"] = block * 16 + offset
                batch["token"] = token
                append_log(stream, event, [[i, 3]], batch)

    a, b = tmp_path / "left", tmp_path / "right"
    journal(a, [2, 3, 2])
    journal(b, [5, 4, 5])
    matched, placement = compare_inputs(a, b)
    assert matched == dict(steps=3, outputs=3, writes=3)
    assert placement == dict(blocks=2, same_id_blocks=0, identical_slot_writes=0)
    assert compare_inputs(a, a)[1]["identical_slot_writes"] == 3
    for blocks, options in [
        ([5, 4, 6], {}),
        ([5, 5, 5], {}),
        ([5, 4, 5], dict(offset=3)),
        ([5, 4, 5], dict(token=18)),
        ([5, 4, 5], dict(logical=1)),
    ]:
        journal(b, blocks, **options)
        with pytest.raises(ValueError):
            compare_inputs(a, b)
