"""Emit an offline HTML report from the same validated rows as demo_tables.py."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import numpy as np

import demo_tables as t


FIELDS = ("cid", "t", "gate", "label", "witness", "ready", "gpu", "answer", "lock", "enqueued",
          "gate_wait", "pickup", "return", "uncertainty", "parked")


def job(row):
    return row["meta"]["job_id"]


def pack(key, data, audits):
    row, a, d, replay = data[key]
    w = row["work"]
    out = dict(id=key, job=job(row), mode=row["mode"], seconds=w["seconds"], throughput=w["tokens_per_second"],
               steps=w["steps"], requests=w["requests"], generated=w["generated_tokens"],
               forward=w["forward_tokens"], incoming=w["injected_tokens"], context=w["max_context"],
               clients=w["max_concurrent"], runner=row["runner"])
    if a is None:
        return out
    p = row["protocol"]
    extra = {v["cid"]: v["records"] for v in audits.get(key, {}).get("verified", [])}
    ing = dict(zip(d["ingress"]["t"], d["ingress"]["rows"], strict=True))
    replies = []
    for i, v in enumerate(replay["verified"]):
        T = v["T"]
        point = [a[k][i].item() for k in FIELDS]
        progress = None
        if v["gate"] is not None:
            progress = [v["resets_done"], d["resets"]["slots"][T], v["incoming_done"],
                        ing.get(T+1, 0), v["layers_written"]]
        replies.append([*point, progress, extra.get(i)])
    clocks = {k: np.percentile(x/1e6, [50, 99, 100]).tolist() for k, x in t.step_clocks(row, d).items()}
    out.update(rows=p["rows"], resets=p["reset_slots"], rate=p["rate_hz"], verify=job(replay),
               replay=replay["replay_seconds"], memory=t.memory(row), replies=replies, clocks=clocks,
               verified=len(replies), pulls=p["ingress"]["steps"], reset_steps=p["resets"]["steps"],
               entry=p["responder"].get("entry_replies", 0), retry=row["dispatch_check"]["prefill"].get("repeated_chunks", 0),
               totals=dict(gpu=float(a["gpu"].sum()/1e9), before=p["total_before_ms"]/1000,
                           after=p["total_after_ms"]/1000, pull=sum(d["ingress"]["gpu_ns"])/1e9,
                           reset=p["resets"]["kv_gpu_total_s"]))
    if key in audits:
        au = audits[key]
        out.update(audit=job(au), sampled=[v["cid"] for v in au["verified"]], random=au["random_ids"])
    return out


def role_info(role, data, audits):
    names = t.ORDER[role].split()
    runs = [pack(k, data, audits) for k in names]
    ref = pack(t.REF[role], data, audits)
    stock = [r for r in runs if r["mode"] == "bare"]
    live = [r for r in runs if r["mode"] == "live"]
    base, current = [data[g[0]["id"]][0]["work"]["output_hashes"] for g in (stock, live)]
    same = sum(x == y for x, y in zip(base, current, strict=True))
    deltas = [100*(r["throughput"]/s["throughput"]-1) for r, s in zip(live, stock, strict=True)]
    out = dict(name=t.ROLES[role], runs=runs, reference=ref, matches=same, delta=deltas)
    if t.ROOT.resolve() == t.BUNDLED:
        import demo_cost
        with redirect_stdout(io.StringIO()):
            out["history"] = demo_cost.historical(role, data, t.read, t.spread)
    return out


def make(data, audits, controls):
    r = next(iter(data.values()))[0]
    meta = r["meta"]
    control = {}
    base = data["db2"][0]["work"]["output_hashes"]
    for k, row in controls.items():
        stock = sum(x == y for x, y in zip(base, row["work"]["output_hashes"], strict=True))
        control[k] = dict(stock=stock, live=row["agreement"]["matched"], job=job(row),
                          seconds=row["work"]["seconds"], tokens=row["agreement"]["tokens_before_first_difference"])
    payload = dict(fields=[*FIELDS, "progress", "checked"], controls=control, modelGates=t.model_gates(data),
                   roles={key: role_info(key, data, audits) for key in t.ROLES},
                   model=r["profile"]["model"], gpu=meta["gpu"], power=meta["power_cap_w"],
                   chunk=r["profile"]["max_num_batched_tokens"], version=meta["vllm"])
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_name("demo_template.html").read_text()
    assert html.count("@@DATA@@") == 1
    return html.replace("@@DATA@@", text).rstrip()


if __name__ == "__main__":
    with redirect_stdout(io.StringIO()):
        data = t.read_all()
        audits = {k: t.read(t.ROOT/"audits"/(k+".json")) for k in data if k[1] == "l"}
        controls = {k: t.read(t.ROOT/"controls"/(k+".json")) for k in t.CONTROLS}
    print(make(data, audits, controls))
