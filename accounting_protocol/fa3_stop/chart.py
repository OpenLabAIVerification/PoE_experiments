"""Offline summaries. The data and the names of the groups come from tables.py."""
from html import escape

import numpy as np


def svg(d, c):
    ink, gray = "#11273b", "#43586c"
    navy, blue, teal, amber = "#415b70", "#336fb5", "#007667", "#ad5b13"
    title = f'FA3 microbenchmark · {c["keys"]:,} keys · {c["queries"]:,} new queries'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="646" viewBox="0 0 960 646" '
           'role="img" aria-labelledby="headline detail">',
           '<title id="headline">' + title + '</title>',
           '<desc id="detail">Uninterrupted attention, time to park and full challenge reply. '
           'Shorter times are better. The bar is the median and the line extends to p99.</desc>',
           '<rect width="960" height="646" rx="14" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, string, size=14, color=ink, bold=False, right=False):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{"end" if right else "start"}" '
                   f'font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">'
                   f'{escape(str(string))}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        out.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    def group(y, caption, items, unit, decimals):
        label(26, y, caption, 17, ink, True)
        for x, name in [(735, "Median"), (826, "p99"), (925, "Max")]:
            label(x, y, name, 13, gray, True, True)
        scale = 393 / max(max(v) for _, _, v in items)
        for i, (name, color, values) in enumerate(items):
            h = y + 29 + i * 31
            mid, tail, worst = np.percentile(values, [50, 99, 100])
            label(26, h+5, name, 14, color, color == teal)
            line(225, h, 618, h, "#ebf0f3", 9)
            line(225, h, 225+scale*mid, h, color, 12)
            line(225+scale*mid, h, 225+scale*tail, h, color, 2)
            line(225+scale*tail, h-6, 225+scale*tail, h+6, color, 2)
            for x, value in [(735, mid), (826, tail), (925, worst)]:
                label(x, h+5, f"{value:.{decimals}f} {unit}", 13, ink, color == teal, True)

    label(26, 34, title, 21, ink, True)
    label(26, 59, f'{d["meta"]["gpu"]}  ·  {d["meta"]["power_cap_w"]:.0f} W  ·  '
          'Bars show medians. Thin lines extend to p99. Scales start at zero in each panel.', 13, gray)
    line(26, 77, 925, 77, "#dce4e8")
    gpu = {k: [r for r in c["p2"] if r["name"] == k] for k in ("vllm", "step1", "combined", "idle")}
    common = [("Stock chunks", navy, "vllm"), ("Original hook", amber, "step1"), ("One-wave hook", teal, "combined")]
    attention = [("Uncut stock", navy, "bare_uncut"), *common, ("Fast plain, no gate", blue, "bare_stagger")]
    group(104, "Uninterrupted attention",
          [(n, color, np.array(c["times_us"][key])/1000) for n, color, key in attention], "ms", 2)
    line(26, 278, 925, 278, "#dce4e8")
    group(305, "GPU request to chunk gate",
          [(n, color, [r["park_ns"]/1000 for r in gpu[key] if r["park_ns"] is not None
                       and 0 <= r["gate"] < len(c["steps"])]) for n, color, key in common], "µs", 1)
    line(26, 417, 925, 417, "#dce4e8")
    group(444, "GPU request to full p2 reply",
          [(n, color, [r["root_ns"]/1e6 for r in gpu[key]]) for n, color, key in
           [*common, ("Idle", blue, "idle")]], "ms", 3)
    line(26, 584, 925, 584, "#dce4e8")
    label(26, 607, f'{d["plan"]["rounds"]} paired timing rounds. '
          f'{d["plan"]["pauses"]} GPU requests per variant. Gate times cover chunk parks. All replies count.', 13, gray)
    label(26, 629, f'Synthetic inputs, prearmed challenge, {d["plan"]["threads"][0]} threads per p2 block. '
          f'Job {d["meta"]["job_id"]}.', 13, gray)
    return "\n".join(out + ["</g></svg>", ""])


def render(d):
    main = max(d["cases"], key=lambda c: c["keys"])
    pages = ["""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FA3 pause and resume</title>
<style>
body{background:#edf3f6;color:#10273a;font:16px/1.5 system-ui,sans-serif;margin:2.5rem auto;
max-width:970px;padding:0 12px} h1{font-size:1.55rem;margin:0}p{margin:.5em 0 1.2em}
input{position:absolute;opacity:0}label{border-radius:8px;display:inline-block;background:white;
padding:.5rem 1rem;margin:0 .25em .7rem 0;cursor:pointer}input:checked+label{background:#00695c;color:white}
input:focus-visible+label{outline:2px solid #3374ae;outline-offset:3px}
section{display:none;overflow:auto}svg{display:block;width:100%;height:auto;min-width:765px}
"""]
    for i, _ in enumerate(d["cases"]):
        pages.append(f'#pick{i}:checked~#panel{i}' + '{display:block}')
    pages.append("""</style><body><h1>How much does a fast attention pause cost?</h1>
<p>Choose a context length. The first panel times attention alone. The others show the wait for
a pause and the complete reply including that wait. Lower is faster.</p>""")
    for i, c in enumerate(d["cases"]):
        pages.append(f'<input type="radio" name="keys" id="pick{i}" {"checked" if c is main else ""}>'
                     f'<label for="pick{i}">{c["keys"]:,} keys</label>')
    for i, c in enumerate(d["cases"]):
        image = svg(d, c).replace("headline", f"headline{i}").replace("detail", f"detail{i}")
        pages.append(f'<section id="panel{i}">{image}</section>')
    pages.append("""<p>Fast plain runs the best unrestricted schedule from the screening runs. The one-wave hook
keeps the option to stop and resume. These are attention microbenchmarks. Network, serving and
live nonce processing lie outside the timed interval.</p></body></html>""")
    return {"attention.svg": svg(d, main), "attention.html": "\n".join(pages) + "\n"}
