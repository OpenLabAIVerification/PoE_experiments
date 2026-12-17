"""Rebuild the delay and cost tables using public rows only. Times are local."""
import argparse
from collections import Counter

import numpy as np

from measurements import (JOBS, RESULTS, activation, attention, challenge, decode_blocks, duration,
                          head, projections, read, records, replies, resets, traces)

SITES = ("qkv","out","gate_up","down")
NAMES = dict(qkv="QKV",out="Attention output GEMM",gate_up="MLP gate-up",down="MLP down",
             attention="FA3 attention",silu="SiLU × gate and FP8 quantization",head="Output to vocabulary",
             fused="Embedding, norms and other fused ops",kv_write="KV cache writes",
             ingress="Incoming KV transfer",reset="KV reset",reset_meta="Reset metadata",
             imported="Hash imported records",new="Hash new records",ledger="Ledger hashing and reductions",
             commit_io="Commit headers and copies",commit_gate="Final commit gate",
             io="Other transfers and memsets",other="Other kernels incl. sampling and metadata")
ORDER = ("reset_meta","reset","ingress","qkv","kv_write","attention","out","gate_up","silu","down",
         "fused","head","commit_gate","commit_io","imported","new","ledger","io","other")


def quant(x,ps=(50,99,100),digits=3):
    return " / ".join(f"{n:.{digits}f}" for n in np.percentile(x,ps))


def spread(x,digits=2):
    a,b,c = np.percentile(x,[50,25,75])
    return f"{a:.{digits}f} [{b:.{digits}f}, {c:.{digits}f}]"


def change(m):
    return spread((m["ratio"]-1)*100,3)


def pp(v):
    return f"{v:+.3f}" if abs(v)>=0.0005 else "≈0"


def waits(m):
    return quant(m["waits"],(99,100),1)


def share(t,ns):
    return 100*ns/t["wall_ns"]


def summary(sections,phase,title,note,columns,rows):
    assert rows and all(len(r)==len(columns) for r in rows),title
    sections.append((phase,title,note,columns,rows))


def rollup(t,models):
    """Scale traced time by relative costs and hold all gaps fixed."""
    updates = {}
    for k,(sample,weight,ratio) in models.items():
        old = share(t,duration(t,k))
        covered = share(t,weight)
        delta = covered*(ratio-1)
        ref = np.median(sample["ratio"])
        # Candidate minus local reference, expressed on the same live clock.
        effect = covered*ratio*(1-1/ref)
        updates[k] = (old,delta,effect)
    return updates


def build():
    sections = []
    def add(*params):
        summary(sections,*params)
    trace = traces()
    pre,dec = trace.values()
    old,coop,fast = projections()
    chosen = {**coop,**fast}
    acts,fa = activation(),attention()
    ph,dh,nh = [records(k) for k in ("ph01","dh01","nh01")]
    long,brief = head("vlong01"),head("vall01")
    def current(k):
        return np.median(coop[k]["ratio"])/np.median(coop[k]["relative_live"])
    p = {k:(chosen[k],duration(pre,k,True),np.median(chosen[k]["ratio"])/current(k)) for k in SITES}
    for k,m,full in (("silu",acts[8192],True),("imported",ph,False),("new",nh,True)):
        p[k] = (m,duration(pre,k,full),np.median(m["ratio"]))
    d = {k:(m,duration(dec,k),np.median(m["ratio"])) for k,m in (("head",long),("imported",dh))}
    models = dict(prefill=p,decode=d)
    updates = {role:rollup(trace[role],sub) for role,sub in models.items()}
    delta = {role:sum(v[1] for v in group.values()) for role,group in updates.items()}
    warm = {role:replies(role[0]+"f1") for role in trace}
    observed = {}
    for role in trace:
        runs = [replies(role[0]+"l"+str(i)) for i in (1,2)]
        observed[role] = {k:np.concatenate([r[k] for r,_ in runs]) for k in runs[0][0]}
    walls = []
    for role,t in trace.items():
        def seconds(mode):
            return np.array([read(f"combined/rounds/{role[0]}{mode}{i}")["work"]["seconds"] for i in (1,2)])
        stock,live = seconds("b"),seconds("l")
        walls.append([role.title(),quant(stock,(50,0,100)),quant(live,(50,0,100)),
                      pp(100*(np.median(live)/np.median(stock)-1)),f'{t["wall_ns"]/1e9:.3f}',
                      pp(delta[role]),pp(delta[role]*t["wall_ns"]/1e11)])
    add("Overview","Serving time and the proposed changes",
        "Qwen3-32B FP8 on a 400 W NVIDIA H100 NVL. Serving times are medians / min / max over two demo rounds. "
        "The separate quiet traces contained the first generation of pauses, resets and commitments. "
        "The last two columns model only the later changes on the quiet clock. Negative means less time. "
        "No serving job has run this entire set of replacements.",
        ["Role","Stock vLLM s","Live demo s","Live time vs stock %","Quiet trace s","Est. change vs quiet %","Est. change s"],walls)
    for role,t in trace.items():
        phase = role.title()
        group = updates[role]
        overview(add,role,t,group,delta[role],models[role],old,fa,brief)
        rows = []
        for k,(m,n,ratio) in models[role].items():
            active,diff,relative = group[k]
            label = NAMES[k]
            if role=="prefill" and k!="imported":
                label += " · full"
            rows.append([label, f"{m['base']/1000:.3f}",f"{m['test']/1000:.3f}", waits(m),change(m),
                         f"{share(t,n):.3f}",pp(relative),pp(diff)])
        add(phase,"New kernels and their projected cost",
            "The first two times are whole-operation medians without a request. Waits are request to park among hits. "
            "The micro column is paired time change, median [quartiles]. The reference for records is the original accounting kernel. "
            "Stock vLLM has no protocol records. Covered share includes matched gates. The last columns express estimated time differences "
            "in percentage points of the traced role. The local baseline and the live demo coincide for previously unchanged operations. "
            + ("Full means the 8,192-row steps only. The partial step retains the current path." if role=="prefill" else
               "Vocabulary uses the sustained, batch-weighted comparison. Its waits pool requests without weighting."),
            ["Operation","Reference ms","Candidate ms","Wait p99 / max µs","Micro Δ %","Covered %","vs local ref pp","vs live pp"],rows)
        ledger = []
        for k in ORDER:
            data = t["stages"][k]
            active = share(t,duration(t,k))
            diff = group.get(k,(0,0,0))[1]
            projected = 100*(active+diff)/(100+delta[role])
            ledger.append([NAMES[k],f'{data["n"]:,}',f'{data["max_ns"]/1e3:.1f}',
                           f'{share(t,data["gate_ns"]):.4f}',f'{active:.4f}',
                           pp(diff) if k in group else "—",f"{projected:.4f}"])
        for k,label in (("forward","Gaps inside forward"),("commit","Gaps in commit"),("other","All other gaps")):
            data = t["gaps"][k]
            active = share(t,data["sum_ns"])
            ledger.append([label,f'{data["n"]:,}',f'{data["max_ns"]/1e3:.1f}',"—",f'{active:.4f}',"—",
                           f"{100*active/(100+delta[role]):.4f}"])
        edge = share(t,t["edge_ns"])
        ledger.append(["Outside first and last activity","—","—","—",f"{edge:.4f}","—",
                       f"{100*edge/(100+delta[role]):.4f}"])
        assert abs(sum(float(x[-1]) for x in ledger)-100)<0.002
        assert abs(sum(float(x[-3]) for x in ledger)-100)<0.002
        ledger.append(["Total","—","—",f'{share(t,t["stages"]["gates"]["exclusive_ns"]):.4f}',
                       "100.0000",pp(delta[role]),"100.0000"])
        add(phase,"Where all the serving time goes",
            "Shares are fractions of elapsed time with no challenges. The gate column is already inside the measured share. "
            "Counts exclude those attached gates. Peak is one launch or one gap, including any interruptible work. "
            "A dash holds the time fixed. The projected column uses the revised total as its denominator. "
            f'The trace attributed {t["overlapping_ns"]/1e6:.3f} ms of overlapping timestamps to the earlier operation only. '
            "Other gaps include scheduling and step boundaries when the responder may already be free.",
            ["Stage","Count","Peak µs","Of which gates %","Measured %","Change pp","Projected %"],ledger)
        spans = []
        for k in ("reset","ingress","qkv","attention","out","gate_up","down","head"):
            body = t["spans"][k]
            def window(a):
                return " / ".join(f'{a[x]/1e3:.1f}' for x in ("median_ns","p99_ns","max_ns"))
            spans.append([NAMES[k], f'{body["total"]["n"]:,}',window(body["total"]),
                          body["total"]["ms"],window(body["prefix"]) if "prefix" in body else "—"])
        add(phase,"Time between pause opportunities in the original demo trace",
            "Forward windows start at the previous gate’s end or at the first embedding, and end when the named operation’s gate launches. "
            "They include intervening work and submission gaps. The prefix ends at the start of the named operation. "
            "A cooperative kernel can cut a window short. A whole window is not a measured wait. "
            "Transfer and reset windows start at the first copy or fill of the group. No window crosses a step boundary.",
            ["Ends after","Windows","Median / p99 / max µs","≥1 ms","Prefix median / p99 / max µs"],spans)

    projection_rows = []
    live_4hz = read("commit_time/pt1")["activity"]["variants"]
    def resume_max(label):
        return max(v["max_ns"] for v in live_4hz if v["label"]==label+"_after_pause")/1e3
    for k in SITES:
        m = chosen[k]
        projection_rows.append([NAMES[k],waits(old[k]),f'{resume_max("resume_"+k):.1f}',waits(m),
                                quant(m["resumed"],(99,100),1),change(old[k]),change(m)])
    add("Prefill","First interruption versus interrupting a resume",
        "The original cooperative first pass could stop quickly. Its continuation ran to completion. The old resume column is the "
        "longest actual continuation after a park in the 4 Hz serving trace. The other wait columns use separate native microbenchmarks. "
        "QKV and gate-up use the direct schedule, output and down the cooperative loop.",
        ["GEMM","Old first p99 / max µs","Old resume max µs","New all p99 / max µs","New resume p99 / max µs",
         "Old vs stock %","New vs stock %"],projection_rows)
    # The earlier cooperative timing job also provides a direct stock pair.
    # Transfer those ratios separately to expose sensitivity to the baseline.
    alternate = sum(share(pre,n)*(np.median(m["ratio"])/np.median(old[k]["ratio"])-ratio)
                    for k,(m,n,ratio) in p.items() if k in fast)+delta["prefill"]
    details = []
    for k in SITES:
        m = coop[k]
        details.append([NAMES[k],change(m),waits(m),spread(100*(m["relative_live"]-1)),
                        pp((current(k)-1)*100),pp((np.median(old[k]["ratio"])-1)*100)])
    add("Prefill","An alternative when short stops matter most",
        "The cooperative loop can be used for all four projections. The main estimate infers the demo cost by dividing the cooperative "
        "loop’s stock-relative ratio by its ratio to the older cooperative kernel in the same experiment. "
        f"Substituting the separate direct baseline for QKV and gate-up changes the estimated prefill time difference from "
        f"{pp(delta['prefill'])}% to {pp(alternate)}%. These are sensitivity scenarios, not a confidence interval.",
        ["GEMM","Coop loop vs stock %","Coop wait p99 / max µs","Loop vs live %","Implied live vs stock %","Separate live vs stock %"],details)
    rows = []
    active = share(pre,duration(pre,"attention"))
    for keys,m in fa.items():
        ratio = np.median(m["ratio"])
        rows.append([f"{keys:,}",f'{m["base"]/1e3:.3f}',f'{m["test"]/1e3:.3f}',change(m),waits(m),
                     quant(m["gpu"],(99,100),1),pp(active*(1-1/ratio))])
    add("Prefill","Attention already in the demo",
        f"One-wave FA3 took {active:.3f}% of the quiet trace including gates. The long contexts tested separately exceed the demo’s "
        f"maximum of {read('combined/rounds/pl1')['work']['max_context']:,} tokens. The final column is a hypothetical scale only, "
        "if all traced attention had the measured ratio. It is excluded from the new changes. "
        f"The longest FA3 continuation following a park ran for {resume_max('fa3_resume'):.1f} µs in the 4 Hz trace.",
        ["Keys","Uncut FA3 ms","One wave ms","vs uncut %","Host p99 / max µs","GPU p99 / max µs","Illustrative pp"],rows)

    cuts = decode_blocks(dec)
    rows = []
    for b,pad,ns,layer,group,both in cuts:
        gates = read("pause_lab/sweep_decode_cut_d"+str(b))["configs"]["gemm"]
        w = share(dec,ns)
        h = both["overhead_median"]
        rows.append([f"{b} → {pad}",f"{layer['per_layer_ms_median']:.3f}",quant(layer["pause_us"],(99,100),1),
                     quant(both["pause_us"],(99,100),1),pp(100*gates["overhead_median"]),pp(100*group["overhead_median"]),
                     spread((np.asarray(both["ratios"])-1)*100),f"{w:.3f}",pp(w*h/(1+h))])
    controls = [read("combined/validation/v1-"+name)["work"]["seconds"] for name in ("standard","grouped")]
    layer_delta = sum(share(dec,ns)*both["overhead_median"]/(1+both["overhead_median"])
                      for _,_,ns,_,_,both in cuts)
    add("Decode","Grouped attention and four projection gates",
        "Each batch used 20 paired rounds on board b. The earlier baseline only gates after attention. Costs use uncut "
        "layers as reference. The live plan also gates the four FP8 GEMMs. Those kernels have no internal stop. "
        "The last columns map the probe to matching padded sizes on board c, omitting sizes 1 and 2. "
        f"Applying those synthetic layer ratios gives {pp(layer_delta)} pp, a scenario already inside live. "
        f"Actual accounting-disabled V1 controls took {controls[0]:.3f} s and {controls[1]:.3f} s "
        f"({pp(100*(controls[1]/controls[0]-1))}% for grouping and the cap together, one run each, without GEMM gates). "
        "The grouping changed generated sequences. Context mix, reference and software path matter.",
        ["Batch → padded","Layer gate ms","Old p99 / max µs","Live plan p99 / max µs","Gates only Δ %","Groups only Δ %","Both Δ %","Layer share %","Illustrative pp"],rows)
    rows = []
    for label,m in (("31 rounds, all",brief),("241 rounds, all",long),("241 rounds, 1–16",head("vlong01",1,16)),
                    ("241 rounds, 17–27",head("vlong01",17))):
        rows.append([label,f'{m["base"]:.2f}',f'{m["test"]:.2f}',change(m),f'{len(m["waits"]):,} / {m["issued"]:,}',
                     waits(m),sum(v>=100 for v in m["waits"])])
    add("Decode","The final vocabulary projection",
        "The sustained result drives the estimate. The short run’s outlier is retained. The weights come from the serving "
        "batch histogram. Only issued requests with a park have a measured wait. The projection produces all logits before sampling.",
        ["Coverage","Stock µs","Gated µs","Micro Δ %","Parks / issued","p99 / max µs","≥100 µs"],rows)

    protocol(add,trace,observed,warm)
    detail(add,old,coop,fast,acts,fa,ph,nh,dh,long,brief)
    return sections



def protocol(add,trace,observed,warm):
    rows = []
    for role,(new,seconds) in warm.items():
        old = observed[role]
        for key,title in (("witness","Total at witness"),("inbound","Pickup, lower limit"),("lock","State lock"),
                          ("gate_wait","Launch, arm, park and retries"),("enqueued","Explicit commit wait"),
                          ("answer","Answer and completion poll"),("outbound","Return, lower limit"),
                          ("slack","Shared endpoint uncertainty"),("gpu","GPU answer inside answer interval"),
                          ("parked","Final launch return to park, hits")):
            x,y = old[key],new[key]
            x,y = x[x>=0],y[y>=0]
            rows.append([role.title(),title,len(x),quant(x),len(y),quant(y),f"{y.sum()/10/seconds:.4f}"])
    add("Replies","Witness latency before and after host warmup and memory placement",
        "Milliseconds, median / p99 / maximum. The original demonstration pooled two runs per role. One confirmation per role used "
        "commit and batch warmup plus GPU-local host memory, with the original kernels and fresh arrivals at 4 Hz. "
        "Last column sums the confirmation intervals over serving time. They can overlap inference and are not additive overhead. "
        "Only pickup through shared uncertainty partition a reply. Explicit commit waits include zeros. "
        "The local witness has no network hop. Sending releases the worker without waiting for verifier replay.",
        ["Role","Clock","Original n","Original ms","Warm n","Warm ms","Warm time %"],rows)
    rows = []
    names = [("meta_ns","Reset metadata"),("headers_ns","Headers and launch gaps"),("incoming_ns","Imported records"),
             ("between_ns","Between record calls"),("forward_ns","New records"),("copy_ns","Record copy and gaps"),
             ("ledger_ns","Final ledger hash"),("stream_ns","Entire measured stream"),("host_chain_ns","CPU commitment chain")]
    for role in trace:
        runs = [read("commit_time/"+role[0]+str(i)) for i in [1,2]]
        for k,title in names:
            x = [np.array(r["steps"][k])/1e6 for r in runs]
            times = np.concatenate(x)
            shares = [a.sum()/10/r["seconds"] for a,r in zip(x,runs)]
            rows.append([role.title(),title,int(sum(times>0)),quant(times[times>0]),quant(shares,(50,0,100),4)])
    add("Replies","Commitment after the final gate",
        "Separate 4 Hz jobs with CUDA events, two rounds per role. Call statistics pool positive calls. "
        "The stream row includes the six preceding entries and excludes the final root readback, synchronization and CPU chain. "
        "Stock vLLM does not commit. The live responder still waits for the step after it passes the final gate. "
        "The staged record kernels need integration with publication and replay before their sub-millisecond stops can help that path.",
        ["Role","Stage","Calls","Median / p99 / max ms","Time % median / min / max"],rows)
    stock,lean = challenge()
    rows = []
    for role in trace:
        r = read("commit_time/"+role[0]+"t1")
        for key,title in (("rsp_wait","Awaiting go"),("rsp_chain","Memory challenge"),("chunks_kernel","Hash checkpoints"),
                          ("reduce_kernel","Reduce challenge root"),("rsp_end","Publish and signal")):
            v, = [v for v in r["activity"]["variants"] if v["group"]=="response" and v["label"]==key]
            rows.append([role.title(),title,v["n"]," / ".join(f'{v[k+"_ns"]/1000:.2f}' for k in ("median","p99","max")),
                         f'{v["sum_ns"]/r["seconds"]/1e7:.4f}'])
    add("Replies","GPU work during a reply",
        f"An idle-board comparison over {len(stock)} rounds measured the original challenge kernel at {spread(stock,3)} ms "
        f"and two lanes per warp at {spread(lean,3)} ms ({pp(100*(np.median(lean)/np.median(stock)-1))}% by median). "
        "The idle comparison excludes hashing checkpoints into the root. The demo already uses the two-lane variant. "
        "The table measures actual responder launches in separate traced 4 Hz runs. "
        "Waiting can overlap a working GPU. These percentages must not be added to the quiet ledger. "
        "Hashing challenge checkpoints is distinct from hashing the step’s token records and ledger.",
        ["Role","Responder kernel","Launches","Median / p99 / max µs","Trace time %"],rows)
    rows = []
    for role,t in trace.items():
        rates,hold = resets(role)
        pcie,bf = [rates[k] for k in ("pcie","bf512")]
        rows.append([role.title(),spread(pcie),spread(bf),pp(100*(np.median(pcie)/np.median(bf)-1)),
                     quant(hold["pcie"],(50,0,100),1),quant(hold["bf512"],(50,0,100),1),
                     f'{share(t,duration(t,"reset")):.3f}'])
    add("Replies","Reset generation versus host refill",
        "Six reset-lab rounds on two H100 NVL boards. One board was unlabeled. Fixed bytes divided by the median rates give a time comparison "
        "against the former pinned-host reset. Ordinary vLLM has no verifier filler. Delay is the round median excess of a queued reply "
        "behind one 64-slot reset, reported as median / minimum / maximum over rounds. The trace already uses this reset and gates.",
        ["Role","Host GB/s","bf512 GB/s","Time Δ %","Host excess µs","bf512 excess µs","Quiet reset %"],rows)
    diagnostics(add)


def diagnostics(add):
    ctl = [read("combined/reference/pc0"+str(i)) for i in [1,2]]
    cells = []
    for role,tags in (("Prefill","pa1 pb1 pc1 pd1 pe1"),("Decode","da1 db1 dc1 dd1")):
        counts = Counter()
        n = 0
        peak = 0
        for name in tags.split():
            r = read("tails/runs/"+name)
            n += len(r["ns"]["witness"])
            peak = max(peak,max(r["ns"]["witness"]))
            for c in r["cases"]:
                if c["witness"]<=10e6:
                    continue
                system = any(e["cid"]==c["cid"] and min(e["system"],e["wall"])>=5e6 for e in r["spans"])
                flags = [system,c["enqueued"]>5e6,c["launch"]>5e6,"unstarted" in c["phases"]]
                assert sum(flags)==1
                counts[flags.index(True)] += 1
        cells.append([role,f"{n:,}",f"{peak/1e6:.3f}",sum(counts.values()),*[counts[i] for i in range(4)]])
    gaps = read("commit_time/dt1")["activity"]["long_waits"]
    hits = [v for v in gaps if v["gap_ends_at_graph"] and v["max_gap_ns"]>=1e6]
    add("Replies","Delays outside an individual inference kernel",
        "Separate 48 Hz stress diagnostics varied the host memory policy, commit warmup and largest warmed batch. "
        "The last four columns classify replies above 10 ms. The listener’s long system calls are consistent with NUMA balancing. "
        "Launch stalls included contention during first use of a batch size. Early releases required another attempt. "
        f"In the separate 4 Hz decode trace, {len(hits)} of {len(gaps)} GPU waits of at least 1 ms included a gap of at least "
        f"1 ms ending at a graph node. The largest such gap was {max(v['max_gap_ns'] for v in hits)/1e6:.3f} ms. "
        "Profiling can affect graph timing. Idle intervals alone do not identify their cause. "
        f"In separate prefill diagnostics, limiting submission to two checkpoints changed witness p95 from "
        f"{ctl[0]['protocol']['reply_ms']['p95']:.3f} to {ctl[1]['protocol']['reply_ms']['p95']:.3f} ms "
        f"and serving time from {ctl[0]['work']['seconds']:.3f} to {ctl[1]['work']['seconds']:.3f} s.",
        ["Role","Replies","Peak ms",">10 ms","System CPU","Commit","Launch","Early release"],cells)


def detail(add,old,coop,fast,acts,fa,ph,nh,dh,long,brief):
    items = [(f"{label} · {NAMES[k]}",m) for label,data in
             (("Original cooperative",old),("Cooperative loop",coop),("Direct mapping",fast)) for k,m in data.items()]
    items += [(f"FA3 · {k:,} keys",m) for k,m in fa.items()]
    items += [(f"Activation · {k:,} rows",m) for k,m in acts.items()]
    items += [("Prefill imported",ph),("Prefill new",nh),("Decode imported",dh),
              ("Vocabulary · short",brief),("Vocabulary · sustained",long)]
    add("Evidence","Microbenchmark coverage",
        "Time changes are medians [quartiles] over paired rounds. Record costs use the median change at each held-out placement "
        "and give each placement equal weight. Its count is placements × rounds. Native parks include terminal gates. "
        "The denominator counts issued requests, or scheduled attempts for the original cooperative and activation tests. "
        "A late request may miss the last gate and require the caller’s next gate. No measured maximum is a bound.",
        ["Experiment","Rounds","Reference µs","Candidate µs","Paired Δ %","Parks","Median / p99 / max µs"],
        [[name,m["rounds"],f'{m["base"]:.2f}',f'{m["test"]:.2f}',change(m),
          f'{len(m["waits"]):,} / {m["issued"]:,}',quant(m["waits"],digits=2)] for name,m in items])
    add("Evidence","Input jobs",
        "Paths relative to accounting_protocol/results, with the .json extension omitted. Endpoint and detail files share the "
        "corresponding job ID. Hardware and library versions appear in the recorded metadata.",
        ["Row","Job","Board"],[[path,*meta] for path,meta in sorted(JOBS.items())])




def overview(add,role,t,group,delta,models,old,fa,brief):
    pre = role=="prefill"
    phase = role.title()
    rates,holds = resets(role)
    rate = np.median(rates["pcie"])/np.median(rates["bf512"])
    resume = read("commit_time/pt1")["activity"]["variants"]
    choices = []
    for k in ORDER:
        v = t["stages"][k]
        old_peak = f'{v["max_ns"]/1e3:.1f} run'
        result,ratio,impact = "Same path","—","—"
        if k in models:
            x = models[k][0]
            result = waits(x)
            ratio = pp(100*(np.median(x["ratio"])-1))
            impact = pp(group[k][1])
            if pre and k in SITES:
                peak = max(v["max_ns"] for v in resume if v["label"]=="resume_"+k+"_after_pause")
                old_peak = f'{max(old[k]["waits"]):.1f} park / {peak/1e3:.1f} resume'
            if k=="head":
                result += f' · {max(brief["waits"]):.1f} prior max'
        if k=="reset":
            old_peak = f'{np.median(holds["pcie"]):.1f} host excess'
            result = f'{np.median(holds["bf512"]):.1f} GPU excess'
            ratio = pp(100*(rate-1))+" vs host"
        if k=="ingress":
            old_peak = f'{t["spans"][k]["total"]["max_ns"]/1e3:.1f} group'
            result = "Same groups"
        if k=="attention" and pre:
            probe = fa[32768]
            old_peak = f'{probe["base"]:,.0f} stock median'
            result = waits(probe)
            ratio = pp(100*(np.median(probe["ratio"])-1))+" at 32k"
        if not pre and k in (*SITES,"attention"):
            result = "Gates between calls"
            ratio = "Layer test"
        measured = share(t,duration(t,k))
        post = 100*(measured+group.get(k,(0,0))[1])/(100+delta)
        choices.append([NAMES[k],old_peak,result,ratio,f"{measured:.3f}",f"{post:.3f}",impact])
    for key,label in (("forward","Gaps inside forward"),("commit","Gaps in commit"),("other","All other gaps")):
        v = t["gaps"][key]
        s = share(t,v["sum_ns"])
        choices.append([label,f'{v["max_ns"]/1e3:.1f} gap',"Held fixed","—",f"{s:.3f}",f"{100*s/(100+delta):.3f}","—"])
    s = share(t,t["edge_ns"])
    choices.append(["Outside trace edges","—","Held fixed","—",f"{s:.3f}",f"{100*s/(100+delta):.3f}","—"])
    choices.append(["Total","—","—","—","100.000","100.000",pp(delta)])
    add(phase,"Delay and cost by operation",
        "All delays in µs. Run is the longest single quiet-trace launch. Group is the longest interval from first copy to gate. "
        "Reset excess is the median added wait behind 64 slots. "
        "Park is a measured request to acknowledgment. These clocks differ. Micro Δ uses installed inference kernels or the old "
        "protocol implementation where appropriate. Live and projected shares include attached gates. Change is the estimated "
        "difference versus live in percentage points of the original role time. A dash means no comparable test or no new swap. "
        + ("GEMM baselines show old first-park maximum / longest live resume. The new QKV and gate-up prioritize throughput. "
           "FA3 uses a separate 32,768-key example. Full-step swaps leave the partial step unchanged."
           if pre else "The projection uses sustained vocabulary timing. The earlier outlier remains visible. "
           "The live attention and four projection gates were compared jointly at layer scope."),
        ["Operation","Baseline µs","Latest p99 / max µs","Micro Δ %","Live %","Projected %","Change pp"],choices)



def main():
    from render import compact, html, markdown
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="refresh derived views alongside quiet.json")
    args = parser.parse_args()
    sections = build()
    if args.write:
        dest = RESULTS/"interrupt_lab/budget"
        for filename,formatter in (("tables.md",markdown),("summary.csv",compact),("report.html",html)):
            (dest/filename).write_text(formatter(sections))
    else:
        print(markdown(sections),end="")


if __name__=="__main__":
    main()
