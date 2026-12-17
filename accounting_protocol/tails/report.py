"""Generate a standalone timing chart from the public rows on a CPU."""
from html import escape
from pathlib import Path
import sys

import numpy as np

from tables import MS, ORIGINAL, ROOT, cases, read, system_spans

CSS = """
*{box-sizing:border-box}body{margin:0;color:#15323a;background:#f5f7f4;font:16px/1.53 system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:32px 16px;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(25px,4.2vw,37px);line-height:1.16}h2{font-size:20px}
section{padding:18px;margin:20px 0;background:white;border:1px solid #dfe7e5;border-radius:8px}
small,p{color:#405964}small{display:block;font-size:13px}b{color:#173740}
.kicker,th{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:#466167;font-weight:650}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;margin:15px 0}
i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}
summary{cursor:pointer;list-style-position:inside;color:#27484f}
summary:hover{background:#f5f7f4}
.row{display:grid;grid-template-columns:130px minmax(0,1fr) 68px;align-items:center;font-size:14px;min-height:32px;gap:6px}
.row span:last-child{text-align:right}.bar{height:16px;background:#eff2f1;display:flex;border-radius:3px;overflow:hidden}
details p{font-size:14px;padding:8px;background:#f5f7f4;margin-top:3px}
.strip{height:20px;background:#eff2f1;position:relative}
.dot{position:absolute;height:100%;width:4px;background:#b15532;border-radius:2px}
.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:7px;border-bottom:1px solid #e6eceb}
th:first-child,td:first-child{text-align:left;padding-left:0}tr:last-child td{border-bottom:0}
@media (max-width:520px){main{padding:18px 7px}section{padding:10px}.row{grid-template-columns:111px minmax(0,1fr) 59px;font-size:12px}}
"""
PALETTE = {"Pickup minimum":"#b15532", "Launch and gate":"#346896", "Commit wait":"#d99a2c",
           "GPU challenge":"#087c73", "Other":"#b6c3cb"}


def original():
    text = ['<div class="legend">']
    for label, color in PALETTE.items():
        text.append(f'<span><i style="background:{color}"></i>{label}</span>')
    text.append('</div>')
    for name in ("pl1","pl2","dl1","dl2"):
        r = read(ORIGINAL / f"rounds/{name}.detail.json")["replies"]
        e = read(ORIGINAL / f"endpoints/{name}.json")
        for i, dt in enumerate(r["witness"]):
            if dt <= 10*MS:
                continue
            values = [e["request_min_ns"][i], r["gate_wait"][i], r["enqueued"][i], r["gpu"][i]]
            values.append(dt-sum(values))
            assert 0 <= values[-1] and sum(values) <= 45*MS
            bars, labels = [], []
            for (label,color), ns in zip(PALETTE.items(), values):
                labels.append(f"{label} {ns/MS:.3f} ms")
                bars.append(f'<span style="background:{color};width:{100*ns/(45*MS):.5f}%"></span>')
            text.append(f'<details><summary class="row"><b>▸ {name} · {i}</b><span class="bar">{"".join(bars)}</span>'
                        f'<span>{dt/MS:.3f}</span></summary><p>{", ".join(labels)}. '
                        f'Gate {r["gate"][i]}, {r["t"][i]} completed steps.</p></details>')
    return "".join(text)


def probes(rows):
    end = max(r["work"]["seconds"] for r in rows.values())
    text = [f'<small>Elapsed time from 0 to {end:.1f} s. Each mark is one gap of at least 5 ms. Nearby marks can overlap.</small>']
    table = []
    for name, row in rows.items():
        gaps = [p for p in row["spans"] if p["phase"]=="poll" and p["wall"]>=5*MS]
        policy = {"default":"Default","bound":"Bound","balanced":"Re-enabled"}[row["policy"]]
        dots = "".join(f'<span class="dot" style="left:{100*p["offset_ns"]/1e9/end:.4f}%" '
                       f'title="{p["wall"]/MS:.3f} ms at {p["offset_ns"]/1e9:.3f} s"></span>' for p in gaps)
        text.append(f'<div class="row"><b>{escape(name)} · {policy}</b><div class="strip">{dots}</div>'
                    f'<span>{len(gaps)} gaps</span></div>')
        s = row["ns"]
        top = max((p["wall"] for p in row["spans"] if p["phase"]=="poll"), default=0)
        linked = {p["cid"] for p in system_spans(row)}
        hits = sum(c["cid"] in linked for c in cases(row))
        table.append(f'<tr><td>{name} · {row["unit"]}</td><td>{"yes" if row["meta"]["prime"]=="both" else "no"}</td>'
                     f'<td>{row["warmup_requests"]}</td><td>{len(s["witness"]):,}</td><td>{top/MS:.3f}</td><td>{max(s["gpu"])/MS:.3f}</td>'
                     f'<td>{max(s["witness"])/MS:.3f}</td><td>{len(cases(row))}</td><td>{hits}</td></tr>')
    return "".join(text)+"""<div class="wrap"><table><thead><tr><th>Worker</th><th>Primed</th><th>Warm requests</th><th>Replies</th>
<th>Max gap</th><th>Max GPU</th><th>Max reply</th><th>&gt;10 ms</th><th>Linux overlap</th></tr></thead>
<tbody>"""+"".join(table)+"</tbody></table></div>"


def confirmation():
    text = []
    for f in sorted((ROOT / "confirm").glob("*.detail.json"), reverse=True):
        name = f.name.split(".")[0]
        row = read(f.with_name(name+".json"))
        r = read(f)["replies"]
        dt = np.asarray(r["witness"])/MS
        text.append(f'<tr><td>{name} · {row["unit"]}</td><td>{len(dt)}</td>'
                    + "".join(f'<td>{x:.3f}</td>' for x in np.percentile(dt,[50,95,99,100]))
                    + f'<td>{int(np.sum(dt>10))}</td></tr>')
    if not text:
        return ""
    return """<section><h2>Follow-up at 4 Hz</h2>
<p>Same workload and original responder, with local host memory binding and setup warmup.
Each worker used a fresh stream of challenges. One run per role cannot establish a deadline.</p>
<div class="wrap"><table><thead><tr><th>Worker</th><th>Replies</th><th>Median</th><th>p95</th>
<th>p99</th><th>Max reply</th><th>&gt;10 ms</th></tr></thead><tbody>"""+"".join(text)+"</tbody></table></div></section>"


def page():
    rows = {p.stem: read(p) for p in sorted((ROOT / "runs").glob("*.json"))}
    rows = dict(sorted(rows.items(), key=lambda pair: pair[1]["meta"]["date_utc"]))
    assert all(r["rate"]==48 for r in rows.values())
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Where the witness waited</title><style>{CSS}</style><main>
<p class="kicker">Qwen3-32B · H100 NVL · local witness · milliseconds</p>
<h1>Where the witness waited</h1>
<p>In the original demo, six replies took over 10 ms. The GPU challenge took about 2 ms in each.</p>
<section><h2>Original demo at 4 Hz</h2>
<p>Choose a run and challenge ID to see the breakdown. Each bar uses the same 45 ms scale.</p>
{original()}
<small>These are contributions to elapsed time. The launch interval can span more than one attempt.
Other includes both endpoint uncertainty and time outside the named stages. Gate −2 means a reply between steps.
Gate −1 marks the last pause before commit.</small></section>
{confirmation()}
<section><h2>Polling gaps during the 48 Hz diagnostic</h2>
<p>Memory binding restricted host allocations to the GPU-local node. The reversal kept that binding and
re-enabled automatic NUMA balancing. Priming exercised the commit gate and record kernel before serving.
The warm request count determines which batch sizes the decoder sees before timing starts.</p>
{probes(rows)}
<small>Each maximum is independent. Linux overlap counts long replies that met a polling gap or reply phase
with at least 5 ms of listener system CPU time. The polling chart excludes interruptions inside a reply.</small></section>
<section><h2>What changed at the first prefill commit</h2>
<p>In both cold runs the forward parked in under 0.04 ms. The challenge had yet to start. The responder
released the forward after 2 ms, waited for the queue to drain and answered after commit.</p>
<p>The warmed workers that received a challenge in this window answered while the forward was paused.
A request arriving after the last gate still has to wait for the commitment.</p>
<h2>Why larger decode batches matter</h2>
<p>While the batch grew, calls to set a CUDA kernel attribute overlapped two blocked challenge launches.
The expanded warmup exercised those sizes before serving. Binding host memory also reduced long gaps in polling.</p>
<small>Fresh witness draws, one worker at a time. These observations give no worst-case guarantee.</small></section>
</main></html>"""


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        print(page(), file=f)
