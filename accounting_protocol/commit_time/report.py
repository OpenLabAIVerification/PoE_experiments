"""Generate an offline, searchable launch table and commitment chart from the public rows."""
import argparse
from html import escape
from pathlib import Path

import numpy as np

from kernel_tables import MS, ORDER, ROOT, TRACES, load, validate
from tables import data, groups

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#152f39;font:16px/1.48 system-ui,sans-serif}
main{max-width:1070px;margin:auto;padding:28px 16px 70px;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(28px,4vw,39px);line-height:1.13}
h2{font-size:21px}p,small{color:#405761}small{display:block;font-size:13px}
section{padding:18px;margin:20px 0;background:white;border:1px solid #dfe5e7;border-radius:10px}
nav,.legend{display:flex;flex-wrap:wrap;gap:8px 17px;margin:18px 0;font-size:14px}
a{color:#006c71}summary{cursor:pointer;padding:9px 0;font-weight:600}
details{border-top:1px solid #dde4e8}details[open]{padding-bottom:10px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;min-width:685px}
th,td{text-align:right;white-space:nowrap;border-bottom:1px solid #e6eced;padding:6px 9px}
th{color:#425965;background:#f3f6f7;font-size:12px}th:first-child,td:first-child{text-align:left}
td:first-child{max-width:290px;white-space:normal;overflow-wrap:anywhere}
code{font-size:11px;color:#516c77;display:block}
.long{color:#a34818;font-weight:700}
.row{display:grid;grid-template-columns:190px minmax(0,1fr) 78px;align-items:center;font-size:14px;gap:10px;margin:8px 0}
.row b{text-align:right}.bar{height:16px;background:#eef2f4;display:flex;overflow:hidden;border-radius:2px}
i{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px}
.eyebrow{letter-spacing:.08em;text-transform:uppercase;font-size:12px;font-weight:700;color:#326279}
@media(max-width:610px){main{padding:18px 8px}section{padding:12px}.row{grid-template-columns:127px minmax(0,1fr) 65px;gap:5px;font-size:12px}}
"""
COLORS = ("#26518b","#07847c","#cf773b","#a7b9c3")
GROUPS = {"worker":"Worker kernels without response overlap", "overlap":"Worker kernels overlapping a response",
          "response":"Responder kernels", "memory":"Copies and memsets without response overlap",
          "memory_overlap":"Copies and memsets overlapping a response", "memory_response":"Responder copies and memsets"}
TITLES = {"imported":"Incoming KV records", "new":"New token records", "ledger_chunks":"Ledger chunks",
          "ledger_reduce12":"Ledger reduction to 12", "ledger_reduce1":"Ledger final reduction",
          "fill":"KV reset", "memcpy_1":"Host → device", "memcpy_2":"Device → host", "memcpy_8":"Device → device",
          "gate_kernel":"Pause gate", "rsp_commit_gate":"Final gate", "rsp_chain":"Challenge chain"}


def title(name):
    if "silu_slice" in name:
        return "Fused SiLU and FP8 quantization"
    if name.startswith(("gemm_", "fa3_", "resume_")):
        return name.replace("_"," ").replace("gemm","GEMM").replace("fa3","FA3").replace("qkv","QKV")
    return TITLES.get(name,name)


def chart(events):
    yield '<section><h2>Time inside the commitment window</h2>'
    yield '<p>Both event runs per role used a 4 Hz witness. Bars show the mean stream time over matching steps in the two runs. Each segment shows the mean time spent in that part of the commitment. The CPU chain follows this interval.</p>'
    yield '<div class="legend">'
    for c,label in zip(COLORS,("Imported records","New records","Ledger root","Metadata, copies and gaps")):
        yield f'<span><i style="background:{c}"></i>{label}</span>'
    yield '</div>'
    rows = []
    for role in ("prefill","decode"):
        runs = [v for v in events if v["unit"] == role]
        for label,mask in groups(runs[0]):
            if not (label.startswith("import ") or label in ("full, no import","all, no import")):
                continue
            d = [data(r,mask) for r in runs]
            ms = np.mean([s["stream"] for s in d])
            shares = [np.mean([s[k] for s in d])/ms for k in ("incoming","forward","ledger")]
            shares.append(1-sum(shares))
            label = label.replace("full, no import","new only").replace("all, no import","new only")
            rows.append((role.capitalize()+" · "+label, ms, shares))
    maximum = max(x[1] for x in rows)
    for label,ms,shares in rows:
        bars = "".join(f'<span style="background:{color};width:{100*x*ms/maximum:.6f}%" title="{100*x:.1f}%"></span>'
                       for color,x in zip(COLORS,shares))
        yield f'<div class="row"><span>{label}</span><div class="bar">{bars}</div><b>{ms:.3f} ms</b></div>'
    yield '</section>'


def trace(key,r):
    a = validate(r)
    head = r["unit"].capitalize()+" · "+("No arrivals" if r["meta"]["quiet"] else "4 Hz")
    yield f'<section id="{key}"><h2>{head}</h2>'
    yield f'<p>{r["seconds"]:.3f} s of serving · {r["challenges"]:,} replies · {a["stats"]["entries"]:,} activities · {a["stats"]["dropped"]} dropped</p>'
    for group,heading in GROUPS.items():
        if group not in a["summary"]:
            continue
        s = a["summary"][group]
        state = " open" if group=="worker" else ""
        yield f'<details{state}><summary>{heading} · {s["n"]:,} total · {s["ge"][0]:,} ≥1 ms</summary>'
        yield '<div class="scroll"><table><thead><tr><th>Launch / symbol digest</th><th>Count</th><th>In graphs</th><th>Median µs</th><th>p99 µs</th><th>Max µs</th><th>≥1 ms</th><th>≥5 ms</th></tr></thead><tbody>'
        for v in sorted(a["variants"], key=lambda x:-x["max_ns"]):
            if v["group"] != group:
                continue
            style = ' class="long"' if v["max_ns"]>=MS else ''
            yield (f'<tr><td title="{escape(v["label"])}">{escape(title(v["label"]))}<code>{v["symbol"]}</code></td>'
                   f'<td>{v["n"]:,}</td><td>{v["graph"]:,}</td><td>{v["median_ns"]/1000:,.2f}</td>'
                   f'<td>{v["p99_ns"]/1000:,.2f}</td><td{style}>{v["max_ns"]/1000:,.2f}</td>'
                   f'<td>{v["ge"][0]:,}</td><td>{v["ge"][2]:,}</td></tr>')
        yield '</tbody></table></div></details>'
    yield f'<small>{escape(r["meta"]["job_id"])}</small></section>'


def page():
    events = [load(ROOT/(k+".json")) for k in ORDER]
    traces = {k:load(ROOT/(k+".json")) for k in TRACES}
    yield '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    yield f'<title>Serving kernel timings</title><style>{STYLE}</style><main>'
    e = events[0]
    yield f'<p class="eyebrow">{escape(e["profile"]["model"])} · {escape(e["meta"]["gpu"])} · {e["meta"]["power_cap_w"]:g} W</p>'
    yield '<h1>Which launches reach a millisecond?</h1>'
    yield f'<p>Local vLLM demo · {e["profile"]["max_num_batched_tokens"]:,} forward tokens per step at most · warmed workers</p>'
    yield '<nav>'
    for k,r in traces.items():
        label = "no arrivals" if r["meta"]["quiet"] else "4 Hz"
        yield f'<a href="#{k}">{r["unit"].capitalize()} · {label}</a>'
    yield '</nav>'
    yield from chart(events)
    yield '<h2>All GPU launches, longest first</h2>'
    yield '<p>These separate runs use CUPTI. Expand each section to inspect kernels or transfers. Counts include individual CUDA graph nodes. The same kernel can appear in several roles. Durations include any waiting inside a launch. Initial cooperative GEMMs and FA3 can stop early. Their full durations overstate how long a challenge must wait. A response overlap includes the time spent waiting for a gate.</p>'
    for key,r in traces.items():
        yield from trace(key,r)
    yield '</main></html>'


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    with p.parse_args().out.open("x", encoding="utf-8") as f:
        print("\n".join(page()), file=f)
