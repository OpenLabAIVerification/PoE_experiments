"""Reduce a private probe to public durations and counter deltas. Run on CPU, from accounting_protocol."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("live", "src")]
from combined_endpoints import delays
from reply_stages import stages
import witness_log

# listener.h plus instrument.NAMES. Avoid importing the engine or CUDA here.
NAMES = ("", "gap_begin", "gap_end", "nonce", "launch", "launched", "armed", "park", "unstarted", "release",
         "drain", "running", "passed", "skip_done", "commit_wait", "handoff", "go", "done", "sent", "idle",
         "end", "start", "armed_end")
MS = 1_000_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def brackets(row, key):
    return np.asarray(row[key], dtype=np.int64).reshape(-1, 3)


def around(events, a, b):
    # A sampled change can be anywhere between the beginning of the old
    # read and the end of the new one. Use the same rule for shifted controls.
    if events is None:
        return None
    totals = []
    for shift in (-100*MS, 0, 100*MS):
        lo = np.searchsorted(events[:, 2], a+shift)
        hi = np.searchsorted(events[:, 1], b+shift, side="right")
        totals.append(int(events[lo:hi, 0].sum()))
    return totals


def interval(a, b, scans, vm):
    wall, cpu, system, preempt, voluntary, faults = (b-a)[3:9].tolist()
    return dict(phase="poll" if a[1] == 1 else NAMES[a[1]] + "/" + NAMES[b[1]],
                wall=wall, cpu=cpu, system=system, preempt=preempt, voluntary=voluntary, faults=faults,
                migrated=bool(a[9]!=b[9]), tick_ns=int((a[3] + MS//2) % MS - MS//2),
                scans=around(scans, a[3], b[3]), ptes=around(vm, a[3], b[3]))


def driver_calls(run, steps):
    """Only function names and durations. Match each call to the step in flight."""
    path = run / "api.txt"
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        start, end, name, engine = line.split()
        if not re.fullmatch("cu[A-Za-z0-9_]+", name):
            raise ValueError("unexpected event name")
        start, end = int(start), int(end)
        step = int(np.searchsorted(steps[:, 0], start))
        if 1 <= step <= 32:
            events.append((start, end, name, int(engine), step))
    return events


def model_overlap(run, launches, returns, ingress, batches, calls, steps):
    """Match slow calls to cudaGraphLaunch to concurrent host calls to replay the model."""
    if not (run / "graphs.npy").exists():
        return None
    graphs = np.load(run / "graphs.npy")
    if len(graphs) == 0:
        raise ValueError("no graph replay recorded")
    dt = graphs[:, 2] - graphs[:, 1]
    commit = calls[calls[:,1]==2, 2]
    api = driver_calls(run, steps)
    result = dict(count=len(graphs), max_ns=int(dt.max()), median_ns=float(np.median(dt)), slow=[])
    result["engine_api"] = [dict(step=step, name=name, duration_ns=end-start)
                            for start,end,name,engine,step in api if engine]
    result["ramp"] = [dict(step=int(step), batch=int(batches[step-1,4]), wall=int(t1-t0), cpu=int(cpu),
                           until_gate_call_ns=int(commit[step-1]-t1))
                      for step,t0,t1,cpu in graphs[graphs[:,0] <= 32]]
    for i in np.flatnonzero(returns[:, 3]-launches[:, 3] >= MS):
        a,b = launches[i], returns[i]
        overlap = np.maximum(0, np.minimum(b[3], graphs[:, 2]) - np.maximum(a[3], graphs[:, 1]))
        r = interval(a, b, np.empty((0,3)), None)
        for k in ("scans","ptes"):
            del r[k]
        step = int(np.searchsorted(steps[:, 0], a[3]))
        r.update(cid=int(a[0]), model_overlap_ns=int(overlap.sum()), step=step)
        matches = graphs[graphs[:,0] == step]
        if len(matches):
            r.update(since_replay_ns=int(a[3]-matches[-1,2]), until_gate_call_ns=int(commit[step-1]-b[3]))
        r["engine_api"] = [dict(step=k, name=name, duration_ns=y-x, overlap_ns=int(min(y,b[3])-max(x,a[3])))
                           for x,y,name,engine,k in api if engine and min(y,b[3])>max(x,a[3])]
        r["replays"] = [dict(step=int(step), duration_ns=int(end-start), cpu_ns=int(cpu),
                             incoming=int(ingress[ingress[:,0]==step,1].sum()))
                        for step,start,end,cpu in graphs[overlap>0]]
        result["slow"].append(r)
    return result


def extract(run, policy):
    summary = read(run / "summary.json")
    meta, work, protocol = summary["meta"], summary["work"], summary["protocol"]
    assert not meta["files_changed_during_run"] and summary["mode"] == "live"
    receipt = protocol["receipt"]
    entries = witness_log.read(run / "witness.log", receipt)
    n = np.load(run / "reply_stages.npy")
    trace = np.load(run / "listener.npy")
    calls = np.load(run / "calls.npy")
    steps = np.load(run / "step_clock.npy")
    batches = np.fromfile(run / "coverage.bin", "<i8").reshape(-1, 5)
    ingress = np.load(run / "ingress.npy")
    reset = np.load(run / "resets.npy")
    scans = read(run / "scans.json")
    seq = brackets(scans, "brackets")
    vm = read(run / "vm.json") if (run / "vm.json").exists() else None
    pte = brackets(vm, "changes") if vm else None
    obs = dict(samples=scans["samples"], scans=int(seq[:, 0].sum()), widths_ns=(seq[:, 2]-seq[:, 1]).tolist(),
               vm={k: vm[k] for k in ("command","samples","script")} if vm else None)
    if vm:
        assert vm["script"] == digest(HERE / "vm.py")
    phase = trace[:, 1]
    assert np.all(np.diff(trace[:, 3]) >= 0)
    assert np.array_equal(n[:, 0], np.arange(len(n))) and len(n) == protocol["challenges"]
    for k in (3, 17, 18, 20):
        assert np.array_equal(trace[phase == k, 0], n[:, 0])
    assert protocol["responder"]["released_before_start"] == int(np.sum(phase == 8))
    assert len(steps) == work["steps"] == protocol["commitments"] == len(batches) == len(reset)
    assert np.array_equal(reset[:, 0], np.arange(1, len(reset)+1))
    assert np.array_equal(calls[calls[:, 1]==2, 0], np.arange(1, len(steps)+1))
    e = delays(n, entries)
    s = stages(run)
    request, reply = np.array(e["request_min_ns"]), np.array(e["reply_min_ns"])
    assert np.array_equal(s["witness"], request + reply + e["width_ns"] + n[:, 7] - n[:, 3])
    start = n[:, 3] - request   # latest possible issue time
    s.update(pickup=request, delivery=reply, started=n[:, 10], parked=n[:, 11])
    # Calls are nested. The step-one reference is the start of commit_gate submission.
    z = calls[(calls[:, 0]==1)&(calls[:, 1]==2)][0, 2]
    first = calls[(calls[:, 0]==1)&(calls[:, 1]>=2)]
    info = dict(calls_ns=np.column_stack([first[:, 1], first[:, 2]-z, first[:, 3]-first[:, 2],
                                          first[:, 4]]).tolist(), sync_ns=int(steps[0, 1]-z))
    # Limit the exposure test to requests received after the initial record call(s).
    last_record = first[first[:, 1]==6, 3].max()
    first_window = (last_record <= n[:, 3]) & (n[:, 3] < steps[0, 1])
    info["in_window"] = n[first_window, 0].tolist()
    info["record_end_ns"] = int(last_record - z)
    spans = []
    # Exclude unobserved gaps between samples during ordinary polling. gap_begin
    # and gap_end bound consecutive listener samples. An in-flight phase starts
    # at its marker and ends at the next marker of the same reply.
    for a, b in zip(trace[:-1], trace[1:]):
        if a[1] in (2, 20, 21):
            continue
        if a[1] == 1:
            assert b[1] == 2
        else:
            assert a[0] == b[0]
            if b[5] - a[5] < 2*MS:
                continue
        r = interval(a, b, seq, pte)
        if a[1] == 1:
            i = np.searchsorted(n[:, 3], b[3])
            overlap = max(0, b[3] - max(a[3], start[i])) if i < len(n) else 0
            r.update(cid=int(i) if overlap else None, pickup_overlap=int(overlap))
        else:
            r["cid"] = int(a[0])
        r["offset_ns"] = int(a[3] - trace[0, 3])
        r["cpu_offset_ns"] = int(a[4] - trace[0, 4])
        spans.append(r)
    launches = trace[phase==4]
    returns = trace[phase==5]
    assert np.array_equal(launches[:, [0,2]], returns[:, [0,2]])
    graph = model_overlap(run, launches, returns, ingress, batches, calls, steps)
    launch_ns = np.zeros(len(n), np.int64)
    np.add.at(launch_ns, launches[:, 0], returns[:, 3]-launches[:, 3])
    s["launch"] = launch_ns
    late = []
    bounds = np.flatnonzero(phase==3)
    ends = np.flatnonzero(phase==20)
    special = (s["witness"]>10*MS) | first_window | np.isin(n[:, 0], trace[phase==8, 0])
    for i in np.flatnonzero(special):
        p = trace[bounds[i]:ends[i]+1]
        r = {k:int(v[i]) for k,v in s.items()}
        r["phases"] = [NAMES[k] for k in p[:, 1]]
        r["intervals_ns"] = np.diff(p[:, 3:6], axis=0).tolist()   # wall, cpu, system between markers
        r["commit1_offset_ns"] = int(n[i, 3]-z)
        if r["pending"] and r["gate"] == -2:
            k = r["t"]
            # The listener can reach the passed gate before the engine sees stream completion.
            r["commit"] = dict(forward=int(batches[k-1, 4]), incoming=int(ingress[ingress[:,0]==k, 1].sum()),
                               reset_slots=int(reset[k-1, 1]), meta_reset_ns=int(reset[k-1, 4]),
                               pickup_to_sync_ns=int(steps[k-1, 1]-n[i, 3]),
                               sync_to_commit_ns=int(steps[k-1, 2]-steps[k-1, 1]))
        late.append(r)
    if policy != "default":
        flag = "--balancing " if policy == "balanced" else ""
        meta["command"] = f"numactl {flag}--membind=<LOCAL> python " + meta["command"]
    else:
        meta["command"] = "python " + meta["command"]
    paths = [Path(__file__), HERE.parent / "live/combined_endpoints.py",
             HERE.parent / "live/reply_stages.py", HERE.parent / "src/witness_log.py"]
    derived = {str(f.relative_to(HERE.parent)):digest(f) for f in paths}
    return dict(meta=meta, derived_by=derived, policy=policy, unit=summary["unit"], profile=summary["profile"],
                warmup_requests=summary["warmup_requests"], ready_seconds=summary["ready_seconds"],
                module_loading=summary["module_loading"], account=summary["account"], bank=summary["bank"],
                work={k:work[k] for k in ("seconds","steps","requests","inputs_digest","outputs_digest")},
                receipt=receipt, responder=protocol["responder"], rate=protocol["rate_hz"],
                width_ns=e["width_ns"], model_replay=graph, observer=obs, first=info, spans=spans, cases=late,
                ns={k:s[k].tolist() for k in ("witness","gpu","pickup","delivery","launch","enqueued","gate_wait")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--policy", choices=("default", "bound", "balanced"), required=True,
                   help="actual launcher memory policy, including any external numactl prefix")
    a = p.parse_args()
    row = extract(a.run, a.policy)
    a.dest.mkdir(parents=True, exist_ok=True)
    with (a.dest / (a.run.name + ".json")).open("x") as f:
        print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
    print(a.run.name, row["meta"]["job_id"], row["responder"]["replies"], "replies")
