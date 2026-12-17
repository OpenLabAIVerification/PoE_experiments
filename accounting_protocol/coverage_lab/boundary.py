"""CPU simulation of v3 pause boundaries on archived physical slot schedules.

Revalidate the original evidence. Then force every reset and transfer gate,
and check every model gate in the schedule against the expected layer count.
No timings, GPU execution, new witness replies or model replay.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import blake3
import numpy as np

import combined as cfg
import cut
import engine as e
import evidence
import fa3_replay
import ingress
import offline
from offline import BASE
import prefill_stop
import publication
import rowmeta
import seedfill
import verify
import witness_log

SOURCES = {k: BASE / f"results/commit_time/{k}.json" for k in ("p1", "d1")}


def model_states(plan):
    allowed = cut.legal_gates(plan, e.LAYERS, e.BATCH)
    expected = {804: 0, cfg.VOCAB_GATE: e.LAYERS}
    for l in range(1, e.LAYERS+1):
        for p in range(1, 805 if l < e.LAYERS else 804):
            expected[1000*l+p] = l
    assert allowed == set(expected) | set(cfg.RESET_IDS) | set(cfg.PULL_IDS)
    for gid, layers in expected.items():
        assert cfg.layers_written(gid) == layers
        assert cfg.label(gid) not in ("incoming KV", "reset")
        assert cfg.before_layer(gid, 3, 48, cfg.PULL_ROWS) == (3, 48)
    return len(expected)


def prefixes(s, counts):
    nr, ni = len(s.rs), s.ni
    width = cfg.PULL_ROWS
    np.testing.assert_array_equal(publication.reset_units(s.rs), seedfill.units(s.rs))
    assert not np.intersect1d(s.rows[:, 3], s.rs, assume_unique=True).size
    for k, (_, stop) in enumerate(e.chunks(nr, 64), 1):
        gid = cfg.RESET_BASE+k
        assert gid in cfg.RESET_IDS and cfg.layers_written(gid) == 0
        assert cfg.before_layer(gid, nr, ni, width) == (stop, 0)
        counts["reset_gates"] += 1
    lengths = s.inject[:, 2].tolist()
    if lengths:
        sources = []
        start = 0
        for i, n in enumerate(lengths):
            sources.append((i, s.rows[start:start+n, 3].astype(np.int64)))
            start += n
        slots = ingress.validate(sources, dict(enumerate(lengths)), e.BLOCKS*e.BS)
        np.testing.assert_array_equal(slots, s.rows[:ni, 3])
    copied = 0
    stops = []
    for pair, base, start, n, k in ingress.groups(lengths, width):
        assert base == sum(lengths[:pair]) and base+start == copied
        assert start+n <= sum(lengths[pair:pair+2])
        copied += n
        if k is None:
            counts["split_groups"] += 1
            continue
        gid = cfg.pull_gate(k)
        assert cfg.layers_written(gid) == 0 and cfg.label(gid) == "incoming KV"
        assert cfg.before_layer(gid, nr, ni, width) == (nr, copied)
        stops.append((k, copied))
        counts["incoming_gates"] += 1
        counts["extended_ids"] += int(k > 803)
    assert stops == [(k, b) for k, (_, b) in enumerate(e.chunks(ni, 32), 1)]
    assert copied == ni
    # The first model position, the vocabulary projection and all private
    # stages before publication retain the same full reset and import state.
    for gid in (804, cfg.VOCAB_GATE, -1):
        assert cfg.before_layer(gid, nr, ni, width) == (nr, ni)
    counts["reset_slots"] += nr
    counts["incoming_rows"] += ni
    counts["steps"] += 1
    counts["with_resets"] += int(nr > 0)
    counts["with_imports"] += int(ni > 0)
    counts["with_both"] += int(bool(nr and ni))


def attention(s, counts):
    fw = s.rows[s.ni:]
    offsets = np.r_[0, 1 + np.flatnonzero(np.diff(fw[:, 0])), len(fw)]
    lens = (fw[offsets[1:]-1, 1]+1).tolist()
    sizes = np.diff(offsets)
    counts["forward_rows"] += len(fw)
    if sizes.max() == 1:
        counts["decode_batches"] += 1
        counts["decode_requests"] += len(sizes)
    elif sizes.max() < 9:
        counts["short_query_batches"] += 1
    else:
        parts = prefill_stop.partition(offsets.tolist(), lens)
        groups = [(a, n, k) for _, a, n, k in parts]
        active = fa3_replay.active(groups)
        cursor = 0
        for (i, start, n, keys), tiles in zip(parts, active, strict=True):
            assert cursor == start and 1 <= n <= 256
            assert keys == int(fw[start+n-1, 1])+1 and start+n <= offsets[i+1]
            assert tiles == 8*((n+15)//16)
            cursor += n
        assert cursor == len(fw)
        counts["large_query_batches"] += 1
        counts["candidate_groups_per_layer"] += len(parts)
        counts["candidate_tiles_per_layer"] += int(active.sum())


def simulate(path, tag):
    r = json.loads(SOURCES[tag].read_bytes())
    role, steps = r["unit"], r["steps"]
    p = cfg.COVERAGE[role]
    secret = (path/"setup.key").read_bytes()
    kp = dict(keys={k: verify.derive(secret, k) for k in verify.KEY_NAMES})
    st = witness_log.state(witness_log.read(path/"witness.log", r["receipt"]))
    total = st["T"]
    assert total == len(steps["step"]) and not st["open"] and not st["pending"]
    history = evidence.Occupancy(role, 1)
    counts = Counter(dict.fromkeys(("reset_gates", "incoming_gates", "extended_ids", "split_groups",
                     "short_query_batches", "large_query_batches", "decode_batches"), 0))
    counts["distinct_model_ids"] = model_states(p)
    for s, root in evidence.window_files(path, 1, total, total):
        i = s.t-1
        assert s.ni == steps["incoming"][i] and len(s.rs) == steps["reset_slots"][i]
        assert len(s.rows)-s.ni == steps["forward"][i]
        prev = st["chain"][i]
        assert s.announcement(kp, prev) == st["sched"][s.t, 0]
        history.update(s, True)
        assert blake3.blake3(history.ledger, key=kp["keys"]["led"], max_threads=4).digest() == root
        assert s.commit(kp, prev, root) == st["chain"][s.t]
        prefixes(s, counts)
        attention(s, counts)
    # Force representative challenges through the full verifier window, too.
    t = int(np.argmax(steps["incoming"])) + 1
    n, nr = steps["incoming"][t-1], steps["reset_slots"][t-1]
    k = (n+31)//32
    windows = []
    for gate, done in ((1, 32), (cfg.pull_gate(k), n), (cfg.VOCAB_GATE, n)):
        w = evidence.Window(path, st, dict(T=t-1, pending=1, gate=gate), kp, role, 32, p)
        assert (w.resets_done, w.incoming_done) == (nr, done)
        windows.append(dict(t=t, gate=gate, resets=nr, imported=done))
    w = evidence.Window(path, st, dict(T=total, pending=0, gate=None), kp, role, 32, p)
    assert w.end == total and w.ledger_root == root
    return dict(unit=role, source_job=r["meta"]["job_id"], counts=counts, pending_windows=windows,
                final_window_steps=w.end-w.lo+1)


def main():
    parser = ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    files = [*rowmeta.src_files(), *SOURCES.values()]
    m = offline.start(__file__, "<ARCHIVE> <OUT>", files)
    data = []
    for tag in SOURCES:
        data.append(simulate(a.archive/tag, tag))
        print(data[-1], flush=True)
    offline.save(a.out, m, __file__, files, simulation="CPU schedule replay", rows=data)


if __name__ == "__main__":
    main()
