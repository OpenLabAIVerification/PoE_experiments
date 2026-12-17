"""Diagnostic: break each reply of a live run into host stages (prover clock) against the witness log.

Usage: python live/reply_stages.py [--json OUT] RUN [RUN ...]   (a run folder with witness.log and reply_stages.npy)
--json: also write the quantiles (median, p90, p99, max in ms, and n) per run (by folder name), reply group and stage.
Imported: stages(RUN), each reply's stages as arrays (live/filler_rows.py).
"""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
SIZES = [1, 2, 4] + list(range(8, 257, 8))         # vLLM's CUDA-graph batch sizes up to the demo's 256 requests


def first_gates(run, cids):
    """The first gate of the forward each reply's nonce found running or next (step T + 1 of its challenge): a nonce
    that arrives between forwards parks there. Without a cut, the gate after layer 1's attention op (1000); with one
    (cut.py), the first gate between attention groups (1001) if the decode batch, padded as vLLM pads it, makes more
    than one group, else the gate after the attention op."""
    import cut
    import witness_log
    from state import Step
    plan = json.loads(open(f"{run}/layout.json", "rb").read())["engine"].get("decode_attention_cut")
    if plan is None:
        return np.full(len(cids), 1000), 0
    after = plan.get("gate_after_attention", 0)    # 0: plans recorded before the renumbering
    T = {c["cid"]: c["T"] for c in witness_log.state(witness_log.read(f"{run}/witness.log"))["challenges"]}
    off = np.fromfile(f"{run}/index.bin", "<u8").tolist()
    data = open(f"{run}/steps.bin", "rb").read()
    out = []
    for c in cids.tolist():
        t = T[int(c)] + 1
        if t >= len(off):
            out.append(-1)
            continue
        st = Step.decode(t, data[off[t - 1]:off[t]])
        req = st.rows[st.ni:, 0]
        n = len(np.unique(req))
        if n != len(req) or n > SIZES[-1]:          # not a decode batch: no cut
            out.append(1000 + after)
            continue
        b = cut.bounds(plan, [1] * n + [0] * (next(x for x in SIZES if x >= n) - n))
        out.append(1001 if len(b) > 2 else 1000 + after)
    return np.array(out), after


def witness_times(log, commits=False):
    """Per challenge: the witness's nonce-to-reply time, and with commits=True also the commits the reply states."""
    nonce, reply, t = {}, {}, {}
    for line in open(log):
        d = json.loads(line)
        if d["type"] == "nonce":
            nonce[d["cid"]] = d["t_ns"]
        elif d["type"] == "reply":
            reply[d["cid"]] = d["t_ns"]
            t[d["cid"]] = struct.unpack_from("<Q", bytes.fromhex(d["reply"]))[0]
    times = {c: reply[c] - nonce[c] for c in reply}
    return (times, t) if commits else times


def stages(run):
    """Per reply: cid, the commits it states (t; the step in flight is t + 1), pending (a step announced), gate (-2:
    none), and each stage in ns (witness, before, lock, enqueued, gate_wait, answer, gpu, send).
    Legacy field before includes both endpoints outside the responder. See combined_endpoints.py."""
    s = np.load(f"{run}/reply_stages.npy")
    w, commits = witness_times(f"{run}/witness.log", commits=True)
    cid, pending, gate, t0, t1, t2, t3, t4, t5, gpu = s[:, :10].T
    wt = np.array([w[c] for c in cid], np.int64)
    return dict(cid=cid, t=np.array([commits[c] for c in cid], np.int64), pending=pending, gate=gate, witness=wt,
                before=wt - (t5 - t0), lock=t1 - t0,
                enqueued=t2 - t1, gate_wait=t3 - t2, answer=t4 - t3, gpu=gpu, send=t5 - t4)


def quantiles(x):
    x = np.asarray(x) / 1e6
    return [float(np.median(x)), float(np.percentile(x, 90)), float(np.percentile(x, 99)), float(x.max())]


def q(x):
    return "{:7.3f} {:7.3f} {:7.3f} {:8.3f}".format(*quantiles(x))


def main(args):
    out = None
    if args[:1] == ["--json"]:
        out, args = args[1], args[2:]
    rows = {}
    for run in args:
        s = np.load(f"{run}/reply_stages.npy")
        w = witness_times(f"{run}/witness.log")
        cid, pending, gate, t0, t1, t2, t3, t4, t5, gpu = s[:, :10].T
        wt = np.array([w[c] for c in cid])
        # Python listener (until 4928bb6) / native responder (responder.py): the same columns. Native: the gate wait
        # includes launching the challenge before the gates are armed; the answer starts with a host store at a gate.
        stages = {
            "witness: nonce sent -> reply received": wt,
            "outside the responder (witness - prover)": wt - (t5 - t0),
            "wait for the state lock": t1 - t0,
            "wait for the forward enqueued / the commit": t2 - t1,
            "wait for a gate (or the forward's end)": t3 - t2,
            "answer: launch or trigger, GPU, copy back": t4 - t3,
            "  of it the challenge on the GPU": gpu,
            "send the reply": t5 - t4,
        }
        # gates: 1000 * layer + position; the gate after the attention op at position 0 (no cut) or the plan's
        # gate_after_attention, the gates between its groups of requests at 1 .. (cut.py)
        with open(f"{run}/layout.json", "rb") as f:
            plan = json.load(f)["engine"].get("decode_attention_cut")
        if plan and plan.get("prefill"):
            import combined
            label = np.asarray([combined.label(int(g)) for g in gate])
            groups = {name: label == name for name in sorted(set(label))}
        else:
            first, after = first_gates(run, cid)
            pos = gate % 1000
            parked = (pending == 1) & (gate >= 0)
            layer = parked & (gate >= 1000)          # incoming-KV gates (1-999) come before the first layer
            groups = {"no step in flight": pending == 0, "at a gate": parked,
                      "  at an incoming-KV gate (1-999)": parked & (gate > 0) & (gate < 1000),
                      "  at the forward's first gate": layer & (gate == first),
                      "  at a later gate after the attention op": layer & (gate != first) & (pos == after),
                      "  at a later gate between attention groups": layer & (gate != first) & (pos > 0) & (pos < 800),
                      "forward finished (gate -1)": (pending == 1) & (gate == -1),
                      "commit gate passed, answered after the commit": (pending == 1) & (gate == -2)}
        print(f"\n{run}: {len(cid)} replies")
        row = rows[os.path.basename(os.path.normpath(run))] = dict(replies=len(cid), groups={})
        for g, m in groups.items():
            if not m.any():
                continue
            print(f"  {g}: n={m.sum()}   median / p90 / p99 / max, ms")
            row["groups"][g.strip()] = dict(n=int(m.sum()), **{k.strip(): quantiles(v[m]) for k, v in stages.items()})
            for k, v in stages.items():
                print(f"    {k:45s} {q(v[m])}")
            if s.shape[1] >= 12:                # native responder since its start diagnostics: launch -> start, -> park
                st, pk = s[m, 10], s[m, 11]
                if (st >= 0).any():
                    row["groups"][g.strip()].update({"challenge launch -> first kernel running": quantiles(st[st >= 0]),
                                                     "of them later than 0.1 ms": int((st > 100000).sum())})
                    print(f"    {'challenge launch -> first kernel running':45s} {q(st[st >= 0])}")
                    print(f"      {'of them later than 0.1 ms':43s} {int((st > 100000).sum()):7d}")
                both = (st >= 0) & (pk >= 0)
                if both.any():
                    d = st[both] - pk[both]
                    print(f"    {'launch -> park':45s} {q(pk[both])}")
                    print(f"      {'started after the park: n, then ms':43s} {int((d > 0).sum()):7d}"
                          + (f" {q(d[d > 0])}" if (d > 0).any() else ""))
    if out:
        with open(out, "x") as f:
            json.dump(dict(columns="median, p90, p99, max (ms)", runs=rows), f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
