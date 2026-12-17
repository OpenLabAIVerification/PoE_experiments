"""Export a standalone, offline report and a compact CSV from the same tables."""
import csv
from html import escape
import io


PHASES = ("Overview","Prefill","Decode","Replies","Evidence")
TITLE = "Where inference can delay a challenge"
INTRO = (
    "Qwen3-32B · H100 NVL · 8,192-token prefill budget · batches of 1–27 in decode. "
    "Live includes the original pause gates. Projected substitutes the newer kernels only where measured. "
    "Negative time changes are faster. A launch duration describes work that could be in flight. "
    "Only a request-to-park observation directly measures how long a challenge waited."
)
METHOD = (
    "A local change of h on a previously unchanged stage taking s percent of the trace changes total time by s × h "
    "percentage points, with h expressed as a fraction. If the demo already used a different kernel, the multiplier is "
    "the candidate-to-demo ratio. Projected share divides the resulting stage time by the revised total. "
    "All other operations, gaps, publication work, arrival rates and scheduling are held fixed. No saving is credited "
    "for the 4,831-row partial prefill step except for imports. Percentages for direct comparisons against stock use "
    "the matched operation as the reference. Time in the original protocol has no stock-vLLM counterpart. "
    "The quiet trace is a single diagnostic run per role. Instrumentation affects clocks and graph timing. "
    "The two roles ran separately. No end-to-end response deadline follows from these estimates."
)


def ordered(sections):
    for group in PHASES:
        yield group,[s[1:] for s in sections if s[0]==group]


def markdown(sections):
    out = ["# "+TITLE,"",INTRO,"",METHOD,""]
    for phase,groups in ordered(sections):
        out.extend(["## "+phase,""])
        for title,note,columns,rows in groups:
            out.extend(["### "+title,"",note,""])
            out.append("| "+" | ".join(columns)+" |")
            out.append("|---|"+"---:|"*(len(columns)-1))
            for row in rows:
                out.append("| "+" | ".join(map(str,row))+" |")
            out.append("")
    return "\n".join(out)


def compact(sections):
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    first = True
    for role,title,_,headers,rows in sections:
        if title!="Delay and cost by operation":
            continue
        if first:
            writer.writerow(["Phase",*headers])
            first = False
        for row in rows:
            writer.writerow([role,*row])
    return buf.getvalue()


STYLE = """
*{box-sizing:border-box}
:root{--ink:#172e37;--muted:#455e67;--teal:#086858;--rust:#964023;--line:#d5e0e1}
body{margin:0;background:#f4f7f6;color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main,nav>div,header>div{max-width:1340px;margin:auto;padding:0 clamp(14px,3vw,40px)}
header{background:#102e36;color:white;padding:2.1rem 0 1.6rem}
header small,h2{letter-spacing:.11em;text-transform:uppercase;font-size:12px;font-weight:750}
header small{color:#83ded2} h1{font-size:clamp(28px,4vw,47px);letter-spacing:-.04em;margin:.4rem 0}
p{max-width:108ch;margin:.5rem 0;color:var(--muted)}header p{color:#d9ebe9}
nav{position:sticky;top:0;background:#fff;z-index:3;box-shadow:0 2px 6px #143d4915}
nav>div{display:flex;gap:14px;overflow:auto;align-items:center}
nav a{font-weight:650;display:block;padding:13px 5px;color:var(--teal);text-decoration:none;border-bottom:3px solid transparent}
nav a:focus,nav a:hover{border-color:var(--teal)}
button{cursor:pointer;background:white;color:var(--ink);font:inherit;font-weight:600;white-space:nowrap;display:inline-block;padding:6px 12px;border:1px solid var(--line);border-radius:5px}
nav button{margin-left:auto;font-size:13px}
h2{scroll-margin:72px;margin:2.3rem 0 .7rem;color:var(--teal)}
h3{font-size:21px;letter-spacing:-.025em;margin:.12rem 0}
article,details{margin:0 auto 1.2rem;background:white;border-radius:10px;border:1px solid var(--line);overflow:hidden}
article>div:first-child,details{padding:16px 21px}
summary{font-weight:650;cursor:pointer}
.wrap{overflow:auto}
table{width:100%;border-collapse:separate;border-spacing:0;font:13px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
td,th{text-align:right;white-space:nowrap;vertical-align:middle;border-top:1px solid #e5eceb;padding:8px 13px}
th{background:#e2eeed;color:#27474f;font-weight:700}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;z-index:1}
td{background:#fff}td:first-child{font-weight:550}
tr:nth-child(even) td{background:#f8faf9}tbody tr:hover td{background:#eff7ef}
td.neg{color:var(--teal);font-weight:700}td.pos{color:var(--rust);font-weight:700}
tr.total td{font-weight:750;background:#e5efee}
td.bar{background-image:linear-gradient(to right,#bde7dc var(--v),transparent var(--v))!important}
article p{font-size:14px}
footer{padding:0 0 35px;color:var(--muted)}
@media(max-width:720px){td,th{padding:7px 10px}td:first-child,th:first-child{max-width:137px;white-space:normal;overflow-wrap:anywhere}nav>div{gap:7px}article>div:first-child{padding:14px}}
@media print{body{background:white}nav{display:none}.wrap{overflow:visible}td,th{font-size:8px;padding:3px;white-space:normal}tr{break-inside:avoid}h2{break-before:page}td:first-child,th:first-child{position:static}}
"""


def html(sections):
    out = ['<!doctype html><html lang="en"><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>'+TITLE+'</title><style>'+STYLE+'</style><body><header><div>',
           '<small>Accounting protocol &nbsp; / &nbsp; Synthetic projections and serving traces</small>',
           '<h1>'+TITLE+'</h1><p>'+INTRO+'</p></div></header><nav><div>']
    out.extend(f'<a href="#{p}">{p}</a>' for p in PHASES)
    out.append('<button id="mode" hidden>Only summary tables</button></div></nav><main>')
    for phase,groups in ordered(sections):
        out.append(f'<h2 id="{phase}">{phase}</h2>')
        if phase=="Overview":
            out.append('<details><summary>How to read the projections</summary><p>'+METHOD+'</p></details>')
        for idx,(title,note,columns,rows) in enumerate(groups):
            attrs = ' class="supplement"' if idx>0 else ''
            out.append(f'<article{attrs}><div><h3>{escape(title)}</h3><p>{escape(note)}</p></div>')
            out.append('<div class="wrap" tabindex="0"><table><thead><tr>')
            out.extend('<th scope="col">'+escape(c)+'</th>' for c in columns)
            out.append('</tr></thead><tbody>')
            for row in rows:
                total = row[0]=="Total"
                out.append('<tr class="total">' if total else '<tr>')
                for col,v in zip(columns,row,strict=True):
                    value = str(v)
                    attrs = ''
                    if col in ("Live %","Projected %","Measured %","Covered %") and not total:
                        attrs = f' class="bar" style="--v:{min(100,2*float(v)):.1f}%"'
                    if col.endswith((" pp"," Δ %"," vs stock %")) or col.startswith("Est. change"):
                        if value.startswith(("-","+")):
                            attrs = ' class="neg"' if value.startswith("-") else ' class="pos"'
                    out.append(f'<td{attrs}>{escape(value)}</td>')
                out.append('</tr>')
            out.append('</tbody></table></div></article>')
    out.append("""<footer>Timings in ms or µs as labeled. Brackets give quartiles. pp means percentage points.</footer></main>
<script>
const mode = document.querySelector('#mode');
mode.hidden = false;
mode.addEventListener('click', () => {
  const hide = mode.textContent === 'Only summary tables';
  document.querySelectorAll('.supplement').forEach(t => t.hidden = hide);
  mode.textContent = hide ? 'Show all tables' : 'Only summary tables';
});
</script></body></html>""")
    return "\n".join(out)+"\n"
