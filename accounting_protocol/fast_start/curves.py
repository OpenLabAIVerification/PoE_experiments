"""Render the static README figure and the offline curve explorer from raw starts.
Requires only NumPy. Both tools use whole-trial quartiles, never pooled warps.
"""
import argparse
from html import escape
import json
import math
from pathlib import Path

import numpy as np

from metrics import ROOT, SHAPES, Row, require

HERE = Path(__file__).resolve().parent
TITLES = {"32k": "32k prefill", "40k": "40k prefill", "last": "40k short prefill", "d28": "Decode"}
TIMES = sorted(set(np.geomspace(1, 50000, 256).round(2).tolist() +
                   [1, 5, 10, 20, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 800,
                    1000, 2000, 5000, 10000, 20000, 40000, 50000]))


def bands(ordered, times=TIMES):
    # Right insertion counts all ties at a given timestamp.
    counts = [np.searchsorted(r, np.rint(np.array(times)*1000), side="right") for r in ordered]
    if not counts:
        return None
    return np.percentile(100 * np.array(counts) / ordered.shape[1], [25, 50, 75], axis=0).round(2).tolist()


def data():
    dataset = {}
    for name in SHAPES:
        a = Row(ROOT / "run" / (name + ".json"))
        entries = {}
        for case, span in a.spans.items():
            if case == "fa_short":
                continue
            t = a.traces(case)
            entries[case] = dict(n=len(t.records), total=len(span["rounds"]),
                                 sm=bands(t.by_sm), lane=bands(t.by_lane))
        dataset[name] = dict(name=TITLES[name], runs=entries)
    return dict(times=TIMES, shapes=dataset)


def svg(dataset):
    plots = [("32k", "stock", "32k prefill"), ("40k", "stock", "40k prefill"), ("d28", "stock", "Decode"),
             ("40k", "fa_piece", "Final attention piece"), ("40k", "gu_piece", "Gate-up piece"),
             ("40k", "gu_step", "Gate-up with step checks")]
    dark, muted, line, fill = "#102f45", "#486274", "#056f71", "#b9e6db"
    el = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 660" width="1110" height="660" '
          'role="img" aria-labelledby="title desc">',
          '<title id="title">Share of SMs that have started a challenge lane</title>',
          '<desc id="desc">The final attention piece waits much longer than the gate-up GEMM piece. '
          'The shaded area shows the middle half of observed trials.</desc>',
          '<rect width="1110" height="660" fill="#ffffff"/>',
          '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=13, color=muted, weight=400, anchor="start"):
        el.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                  f'text-anchor="{anchor}">{escape(text)}</text>')

    label(26, 39, "How quickly do SMs start a challenge lane?", 26, dark, 700)
    label(27, 66, "Share of all SMs with at least one lane claim after the stop request", 15)
    el.append(f'<rect x="751" y="46" width="42" height="18" rx="3" fill="{fill}"/>'
              f'<path d="M751 55H793" stroke="{line}" stroke-width="3"/>')
    label(804, 60, "Median and middle 50% of trials", 15, dark)
    label(26, 106, "STOCK CUT  /  LAYER REQUESTS", 14, line, 700)
    label(26, 369, "40K PREFILL  /  ISOLATED CALLS", 14, line, 700)
    for i, (name, case, title) in enumerate(plots):
        run = dataset["shapes"][name]["runs"][case]
        x, y = 81 + 360*(i % 3), 157 + (i // 3)*263
        w, h = 266, 134
        label(x-7, y-21, title, 16, dark, 700)
        label(x+w+7, y-21, f'n={run["n"]}', 12, muted, 400, "end")
        for pct in [0, 50, 100]:
            Y = y + h*(100-pct)//100
            label(x-11, Y+5, f"{pct}%", 13, muted, 400, "end")
            el.append(f'<path d="M{x} {Y}h{w}" stroke="#d7e1e4"/>')
        for q, tick in enumerate(["1", "10", "100", "1,000"]):
            X = x + w*q/3
            label(X, y+h+24, tick, 13, muted, 400, "middle")
            el.append(f'<path d="M{X} {y}v{h}" stroke="#d7e1e4" stroke-dasharray="3,4"/>')
        low, middle, high = run["sm"]

        def points(values):
            return [f"{x+w*math.log10(t)/3:.1f},{y+h*(100-v)/100:.1f}"
                    for t, v in zip(TIMES, values, strict=True) if t <= 1000]

        el.append(f'<polygon points="{" ".join(points(low) + points(high)[::-1])}" fill="{fill}" opacity=".72"/>')
        el.append(f'<polyline points="{" ".join(points(middle))}" fill="none" stroke="{line}" '
                  'stroke-width="3" stroke-linejoin="round"/>')
    label(555, 621, "Time since request in microseconds · log scale", 16, dark, 700, "middle")
    label(555, 645, "One H100 NVL · early launch · logged trials that reached a gate", 13, muted, 400, "middle")
    el.append("</g></svg>")
    return "\n".join(el) + "\n"


def interactive(dataset):
    page = (HERE / "explorer.template").read_text()
    require(page.count("@DATA@") == 1, "bad template")
    return page.replace("@DATA@", json.dumps(dataset, separators=(",", ":"), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    d = data()
    for path, content in ((HERE/"starts.svg", svg(d)), (HERE/"curves.html", interactive(d))):
        if args.write:
            path.write_text(content)
        require(content == path.read_text(), "stale " + path.name)
        print("verified", path.name)


if __name__ == "__main__":
    main()
