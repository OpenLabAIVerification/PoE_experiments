"""Generate a standalone, offline view of the measured rounds and replay checks."""
import argparse
from html import escape
from pathlib import Path
from statistics import median

import numpy as np

from combined_tables import ROOT, combined, primary, read

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f6f7f4;color:#142d34;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:980px;margin:auto;padding:35px 20px}
h1,h2,p{margin:0 0 12px} h1{font-size:clamp(24px,4vw,36px);line-height:1.2}
h2{font-size:19px;margin-top:22px}
p,small,summary{color:#405964} small{display:block;font-size:13px}
.kicker,th{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:#466167;font-weight:650}
.panel{display:none} .choices{margin:26px 0 14px;display:flex}
input{position:absolute;opacity:0}
label{border-bottom:3px solid #becac9;cursor:pointer;padding:9px 28px;font-weight:650;color:#485e61}
#prefill:checked~.choices [for=prefill],#decode:checked~.choices [for=decode]{color:#00625c;border-color:#087c73;background:#e1eeea}
#prefill:checked~.prefill,#decode:checked~.decode{display:block}
#prefill:focus-visible~.choices [for=prefill],#decode:focus-visible~.choices [for=decode]{outline:2px solid #2671cf}
.box,.stats{padding:18px;background:white;border:1px solid #dfe7e5;border-radius:8px;margin:12px 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:15px}
strong{font-size:26px;font-weight:630;line-height:1.35;display:block}
div.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #e6eceb;padding:8px}
td:first-child,th:first-child{text-align:left;padding-left:0}td:last-child,th:last-child{padding-right:0}
tr:last-child td{border-bottom:0}
.strip{display:flex;width:100%;height:13px;background:#eff2f1;min-width:145px;border-radius:2px;overflow:hidden}
.key{display:inline-block;width:10px;height:10px;margin:0 5px 0 0}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;margin:9px 0}
summary{cursor:pointer;font-weight:600;padding:6px 0}
details{margin-top:10px}svg{display:block;width:100%;min-width:480px}
svg text{font:13px system-ui;fill:#3e565c}svg path{fill:none;stroke-width:2.5}
@media print{.choices{display:none}.panel{display:block!important;break-before:page}.box{break-inside:avoid}}
"""
COLORS = ("#604893", "#da9550", "#087970", "#99bbd3")


def table(head, rows):
    def tr(tag, row):
        return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in row) + "</tr>"
    return ('<div class="wrap"><table><thead>' + tr("th", head) + "</thead><tbody>"
            + "".join(tr("td", row) for row in rows) + "</tbody></table></div>")


def legend(names, colors):
    return '<div class="legend">' + ''.join(
        f'<span><i class="key" style="background:{color}"></i>{name}</span>'
        for name, color in zip(names, colors, strict=True)) + '</div>'


def tail(witness, gpu):
    # Empirical survival curves on log axes. The last point represents one observed reply.
    xmax = max(50, np.max(witness)*1.07)
    x = lambda v: 64 + 718 * np.log(v)/np.log(xmax)
    y = lambda n: 16 + 204 * np.log(len(witness)/n)/np.log(max(len(witness), 1000))
    parts = ['<div class="wrap"><svg viewBox="0 0 800 268" role="img" aria-label="Fraction of replies reaching each duration">']
    for p in (100, 10, 1, .1):
        a = y(len(witness)*p/100)
        parts.append(f'<path d="M64 {a}h718" stroke="#edf1f0"/><text x="54" y="{a+5}" text-anchor="end">{p}%</text>')
    for ms in (1, 2, 3, 5, 10, 20, 50):
        parts.append(f'<text x="{x(ms)}" y="243" text-anchor="middle">{ms}</text>')
    parts.append('<text x="420" y="264" text-anchor="middle">Duration in milliseconds</text>')
    for a, color in ((witness, COLORS[0]), (gpu, COLORS[2])):
        points = [f'M64 {y(len(a)):.1f}']
        for left, duration in zip(range(len(a), 0, -1), sorted(a), strict=True):
            points.append(f'H{x(duration):.2f}')
            if left > 1:
                points.append(f'V{y(left-1):.2f}')
        parts.append(f'<path d="{"".join(points)}" stroke="{color}"/>')
    return ''.join(parts) + '</svg></div>'


def panel(unit, rows, audits):
    bare = [r for p, r in rows if r["mode"] == "bare"]
    live = [(p, r) for p, r in rows if r["mode"] == "live"]
    w = bare[0]["work"]
    assert len(bare) == len(live) == 2
    rate = lambda r: r["work"]["tokens_per_second"]
    pct = median(100*(rate(r)/rate(b) - 1) for b, (_, r) in zip(bare, live, strict=True))
    replies, verified = [], []
    for path, run in live:
        d = read(path.with_suffix(".detail.json"))["replies"]
        e = read(ROOT / "endpoints" / path.name)
        assert e["receipt"] == run["protocol"]["receipt"] and d["cid"] == e["cid"]
        for i, cid in enumerate(d["cid"]):
            gate = combined.label(d["gate"][i])
            wt, gpu = d["witness"][i], d["gpu"][i]
            endpoint = e["request_min_ns"][i] + e["reply_min_ns"][i] + e["width_ns"]
            wait = d["lock"][i] + d["enqueued"][i] + d["gate_wait"][i]
            assert endpoint + wait + d["answer"][i] == wt
            replies.append((wt/1e6, gate, f"{path.stem} / {cid}", gpu/1e6, endpoint, wait, d["answer"][i]-gpu))
        for check in audits.get(e["receipt"], []):
            gid = check["gate"]
            gate = combined.label(gid)
            if gate == "reset":
                step = check["pending_step"]
                gate += f' ({step["resets_done"]:,} of {step["resets"]:,})'
            assert check["response_match"]
            verified.append([f'{path.stem} / {check["cid"]}', gate, f'{check["records"]:,}',
                             f'{check["rebuild_seconds"]:.2f} s', "Match"])
    witness, gpu = [np.array([r[i] for r in replies]) for i in (0, 3)]
    def stats(x):
        return [f"{v:.3f}" for v in np.percentile(x, [50, 95, 99, 100])]
    items = [(f"{pct:+.2f}%", "Paired throughput change"),
             (f"{len(witness):,}", "Timed challenges"), (f"{np.median(witness):.2f} ms", "Median reply"),
             (f"{max(witness):.2f} ms", "Slowest reply")]
    cards = ''.join(f'<div><strong>{v}</strong><small>{k}</small></div>' for v, k in items)
    perf = []
    for path, r in rows:
        a = r["work"]
        same = sum(x == y for x, y in zip(w["output_hashes"], a["output_hashes"], strict=True))
        challenged = f'{r["protocol"]["setup_memory"]["challenged"]/2**30:.2f}' if "protocol" in r else "–"
        perf.append([escape(path.stem), "Stock" if r["mode"] == "bare" else "Live", f'{a["seconds"]:.2f}',
                     f'{rate(r):,.1f}', challenged, f'{same} / {w["requests"]}'])
    controls = []
    for path, r in primary("validation"):
        if r["unit"] == unit and "agreement" in r:
            info = r["agreement"]
            schedule = "Grouped and capped" if r["decode_attention_cut"] else "Default"
            controls.append([schedule, info["first_token_matches"], info["matched"],
                             f'{info["tokens_before_first_difference"]:,}'])
    diagnostic = ""
    if controls:
        diagnostic = ('<h2>Same V1 worker with accounting off</h2><div class="box">'
                      + table(["Attention", "First token matches", "Full matches", "Shared prefix tokens"], controls)
                      + '<small>Compared with the first live run. Shared prefix tokens sum each request up to the '
                        'first token that differed. Sequence agreement alone cannot establish generation quality.</small></div>')
    by_gate = []
    for g in sorted(set(r[1] for r in replies)):
        a = [r[0] for r in replies if r[1] == g]
        by_gate.append([g, len(a), *stats(a)])
    slow = []
    for wt, gate, cid, device, endpoint, wait, other in sorted(replies, reverse=True)[:8]:
        values = [endpoint/1e6, wait/1e6, device, other/1e6]
        bars = ''.join(f'<i style="width:{max(v,0)*100/max(witness):.3f}%;background:{col}"></i>'
                       for v, col in zip(values, COLORS, strict=True))
        slow.append([cid, gate, f'<div class="strip">{bars}</div>', *[f"{v:.2f}" for v in values], f"{wt:.2f}"])
    return f"""
<section class="panel {unit}">
<div class="stats">{cards}</div>
<h2>{unit.title()} throughput</h2>
<p>{w["requests"]} requests per run · {w["forward_tokens"]:,} forward tokens · Longest context {w["max_context"]:,} tokens</p>
<div class="box">{table(["Run","Worker","Seconds","Tokens/s","Challenged GiB","Matching outputs"],perf)}
<small>Matching outputs count complete token sequences identical to the first stock run. Stock uses its default scheduler.
Live uses synchronous V1 and includes commitments, resets, transfers and challenges.</small></div>
{diagnostic}
<h2>How often did replies take this long?</h2>
<div class="box">{legend(["Witness round trip","GPU challenge"],[COLORS[0],COLORS[2]])}
{tail(witness,gpu)}
<small>Both axes use a log scale. Each curve ends at the slowest observation. All live replies from both rounds are pooled.</small>
{table(["Time in ms","Median","p95","p99","Max"],[["Witness",*stats(witness)],["GPU",*stats(gpu)]])}
<details><summary>Break down witness times by pause point</summary>
{table(["Pause point","Replies","Median","p95","p99","Max"],by_gate)}</details></div>
<h2>Where the slowest replies spent time</h2>
<div class="box">{legend(["Both endpoints","Launch, pause and commit waits","GPU challenge","Rest of answer"],COLORS)}
{table(["Run / ID","Pause point","Duration","Ends","Wait","GPU","Rest","Total"],slow)}
<small>Milliseconds. Endpoint time covers nonce delivery and response return together. Waiting includes host scheduling
and CUDA launch delays. The GPU clock covers the challenge through the final root. Each bar uses the same scale.</small></div>
<h2>Independent plaintext replay</h2>
<div class="box">{table(["Run / ID","Pause point","Records","Rebuild","Response"],verified)}
<small>Each worker replays a random selection. Additional checks exercise specific pause points.
A match compares the rebuilt response with the witness log. Only the listed samples were replayed.</small></div>
</section>"""


def render():
    rows = sorted(primary("rounds"), key=lambda item: item[1]["start_utc_ns"])
    audits = {a["receipt"]: a["verified"] for _, a in primary("audits")}
    if len(rows) != 8 or any(r["protocol"]["receipt"] not in audits for _, r in rows if r["mode"] == "live"):
        raise ValueError("the report needs both pairs and a replay for every live run")
    m = rows[0][1]["meta"]
    title = escape(rows[0][1]["profile"]["model"].split("/")[-1])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Live accounting</title><style>{CSS}</style><main>
<p class="kicker">Proof of Exhaustion · Single-node experiment</p>
<h1>{title} under live memory challenges</h1>
<p>{escape(m['gpu'])} · {m['power_cap_w']:g} W · FP8 weights and KV · Two interleaved pairs per role</p>
<input type="radio" name="role" id="prefill" checked><input type="radio" name="role" id="decode">
<div class="choices"><label for="prefill">Prefill</label><label for="decode">Decode</label></div>
{''.join(panel(unit, [(p, r) for p, r in rows if r['unit'] == unit], audits) for unit in ('prefill','decode'))}
<small>Measurements from accounting_protocol/results/combined. Each role ran separately on one board.
See live/COMBINED.md for the workload, job IDs and limitations.</small></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("x") as f:
        print(render(), file=f)
