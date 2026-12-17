"""Reproduce the CPU simulations, microbenchmark comparisons and tails, including failed attempts."""
from collections import Counter
import json

import numpy as np

from rows import ARMS, COPY, OUT, PUB, ROLES, HEX, incoming, load, publish, quiet, ref


def pct(values, cuts=(25, 50, 75), decimals=2):
    return "/".join(f"{z:.{decimals}f}" for z in np.percentile(values, cuts))


def tail(ns):
    return pct(np.asarray(ns)/1000, (50, 99, 100), 1)


def comparison(a, b):
    """Sums over placements paired by round index. Times in ms, relative change in percent."""
    return f"{pct(a/1e6)} | {pct(b/1e6)} | {pct(100*(b/a-1))}"


def offline():
    inspection = load("inspection")
    for label, item in inspection["sanitizer"].items():
        print("memcheck", label, item["job_id"], item["status"], "errors", item["errors"])
    print("Explicit allocation estimates in bytes", inspection["allocation_estimate_bytes"])
    print("Configuration", inspection["gate_config"])
    print("Schedules", inspection["schedules"])
    reuse = load("reuse")["rows"]
    boundary = load("boundaries")["rows"]
    total = Counter()
    print("CPU replay | unit | source | steps | imports | repeated | % | moved | same header / record | controls")
    for a, b in zip(reuse, boundary, strict=True):
        role = a["unit"]
        source = ref(role)
        assert b["unit"] == role and source["meta"]["job_id"] == a["source_job"] == b["source_job"]
        s, c = source["steps"], b["counts"]
        assert a["commits"] == c["steps"] == len(s["step"])
        assert a["imports"] == c["incoming_rows"] == sum(s["incoming"]) == a["repeat"]+a["cold"]
        assert a["forward"] == c["forward_rows"] == sum(s["forward"])
        assert a["steps_with_imports"] == c["with_imports"] == sum(n > 0 for n in s["incoming"])
        assert c["reset_slots"] == sum(s["reset_slots"])
        assert c["reset_gates"] == sum((n+63)//64 for n in s["reset_slots"])
        assert c["incoming_gates"] == sum((n+31)//32 for n in s["incoming"])
        assert c["extended_ids"] == sum(max(0, (n+31)//32-803) for n in s["incoming"])
        assert c["distinct_model_ids"] == 64*804+1
        assert c["short_query_batches"]+c["decode_batches"]+c["large_query_batches"] == c["steps"]
        assert a["identical_header"] == a["identical_record"] == 0
        assert len(b["pending_windows"]) == 3 and b["final_window_steps"] > 0
        total.update(c)
        print(role, a["source_job"], a["commits"], a["imports"], a["repeat"],
              f'{100*a["repeat"]/a["imports"]:.2f}', a["moved"], a["identical_header"], a["identical_record"],
              a["controls"], sep=" | ")
        print(role, "boundary simulation", dict(c), "forced windows", b["pending_windows"])
    print("Total", {k: total[k] for k in ("steps", "incoming_rows", "reset_gates", "incoming_gates", "extended_ids")})
    data = load("sites")
    assert data["sites"]["segments"] == 65 and data["sites"]["matched"] == 319
    binding = load("bindings")
    assert binding["archive"] == data["sites"]
    assert binding["lengths"] == [257, 4831, 8192] and binding["source_modes"] == ["jit", "file"]
    counts = binding["matched"]
    assert counts == {op: 6*n for op, n in data["sites"]["operations"].items() if op != "gemm"}
    assert len(binding["stock"]) == 2 and set(binding["stock"].values()) == {3}
    # At 257 rows the four-way activation split has only two waves.
    calls = sum(counts.values())
    launches = 2*calls+4*counts["activation"]//3
    assert binding["totals"] == dict(calls=calls, launches=launches, gates=launches)
    print("Binding simulation", binding["lengths"], binding["source_modes"], binding["totals"], binding["stock"])
    assert len(data["cubins"]) == 5 and all(HEX.fullmatch(v) for v in data["cubins"].values())
    for more in (False, True):
        assert sorted(n for b in data["vocabulary"] if b["more"] == more for n in b["rows"]) == list(range(1, 33))
    print("Static worker", data["sites"], "row binaries", len(data["cubins"]),
          "vocabulary specializations", len(data["vocabulary"]))
    previous = json.loads((OUT.parent/"interrupt_lab/vocab/vlong01.json").read_bytes())
    batches = {c["rows"] for c in previous["cases"]}
    assert batches == set(ref("decode")["steps"]["forward"])
    binaries = set()
    for c in previous["cases"]:
        k = c["schedules"]["k"]
        assert k["config"] == [128, 128, 4, 5, 16] and k["forced_exact"]
        hashes = [b["cubin_sha256"] for b in data["vocabulary"] if c["rows"] in b["rows"]]
        assert hashes == k["cubin_sha256"]
        binaries.update(hashes)
    print("Earlier vocabulary test", previous["meta"]["job_id"], "matched batches", len(batches),
          "from", min(batches), "to", max(batches), "matched binaries", len(binaries))
    print("Model", ref("prefill")["profile"]["model"], "forward maximum", max(ref("prefill")["steps"]["forward"]))


def imports():
    checks = {name: incoming(name) for name in COPY}
    cases, first = checks["full01"], checks["arrival01"]
    print("Connector memcheck", checks["check01"]["connector"], "hold µs", first["hold_us"])
    print("Imports | role | source | steps | rows | sweeps | comparator | ms Q1/median/Q3 | pull ms | change % | projected pp")
    for role in ROLES:
        r = ref(role, True)
        c = cases["roles"][role]["cases"]
        ready = first["roles"][role]["cases"]
        assert [(a["step"], a["rows"]) for a in c] == [(a["step"], a["rows"]) for a in ready]
        timing = {w: np.array([a["timings_ns"][w] for a in c]).sum(axis=0) for w in ("0", "32", "256")}
        for w in ("256", "0"):
            a, b = timing[w], timing["32"]
            print(role, r["meta"]["job_id"], len(c), sum(x["rows"] for x in c), cases["rounds"], w,
                  comparison(a, b), pct(100*(b-a)/(1e9*r["seconds"])), sep=" | ")
        for w in ("256", "32"):
            intervals = [v for a in c for v in a["intervals_ns"][w]]
            waits = [t["wait_ns"] for a in c for t in a["trials"][w]]
            print(role, w, "event intervals", len(intervals), tail(intervals), "park waits", len(waits), tail(waits))
        early = [t for a in ready for t in a["trials"]]
        print(role, "early trials", len(early), "rounds", first["rounds"], "prepare", tail([t["prepare_ns"] for t in early]),
              "wait", tail([t["wait_ns"] for t in early]), "delays ns", sorted({t["delay_ns"] for t in early}))
    return checks


def times(c, arm):
    # Include the private CPU work even though the previous state remains
    # challengeable until the announcement. Average the two calls per arm.
    return np.array([sum(j["total_ns"]+j.get("prepare_ns", 0) for j in q)/2 for q in quiet(c, arm)])


def replies(cases, arm, phase="all"):
    for c in cases:
        for i, t in enumerate(c["trials"]):
            kind = "late" if i == len(c["trials"])-1 else "edge" if i == len(c["trials"])-2 else "sample"
            if phase in ("all", kind):
                yield t[arm]["reply"]


def commit_times(name, role, cases):
    groups = {"imports": [c for c in cases if c["imports"]],
              "resets only": [c for c in cases if not c["imports"] and c["resets"]],
              "plain": [c for c in cases if not c["imports"] and not c["resets"]], "all sampled": cases}
    for group, cs in groups.items():
        if cs:
            a, b = [np.sum([times(c, arm) for c in cs], axis=0) for arm in ARMS]
            print(name, role, group, len(cs), comparison(a, b), pct((b-a)/1000/len(cs)), sep=" | ")
    source = ref(role)
    steps = source["steps"]
    if role == "decode":
        # All imports and reset cases are direct. Estimate the clean part
        # using the observed frequency of each decode batch size.
        freq = Counter(n for n, ni, nr in zip(steps["forward"], steps["incoming"], steps["reset_slots"], strict=True)
                       if not (ni or nr))
        assert sorted(freq) == sorted(c["new"] for c in groups["plain"])
        sample = [(c, 1 if c["imports"] or c["resets"] else freq[c["new"]]) for c in cases]
        assert sum(n for _, n in sample) == len(steps["step"])
    else:
        # Give no credit for unmeasured prefill steps.
        sample = [(c, 1) for c in cases]
    a, b = [sum(n*times(c, arm) for c, n in sample) for arm in ARMS]
    print(name, role, "projection over", sum(n for _, n in sample), "steps of", len(steps["step"]),
          "elapsed s", source["seconds"], "delta pp", pct(100*(b-a)/(1e9*source["seconds"]), decimals=4))


def publications():
    checks = {name: publish(name) for name in PUB}
    assert len({x["meta"]["responder_sha256"] for x in checks.values()}) == 1
    print("Publication memcheck", checks["check03"]["cases"], "digest sizes", len(checks["check03"]["sizes"]))
    print("All paired arrivals | unit | path | n | pre | ready µs p50/p99/max | reply µs p50/p99/max | ready >= 1ms | worst step")
    for name in PUB:
        x = checks[name]
        if x["check"] or x["pilot"]:
            continue
        print(name, "chunk", x["chunk"], "placements", len(x["cases"]), "digest sizes", len(x["sizes"]),
              "quiet rounds", x["rounds"], "samples", x["trials"], "checked replies", x["stats"]["replies"],
              "extra device/host bytes", x["extra_device_bytes"], x["extra_host_bytes"])
        if x.get("trace_gc"):
            gc = x["stats"]["collections"]
            records = [a for c in x["cases"] for a in c["forced_pair"]]
            records += [a for arm in ARMS for a in replies(x["cases"], arm)]
            hits = [a for a in records if a["gc_overlap_ns"]]
            overlap = max((a["gc_overlap_ns"] for a in hits), default=0)
            print(name, "collections", len(gc), "max µs", max(ns for _, ns in gc)/1000,
                  "overlaps", len(hits), "max overlap µs", f"{overlap/1000:.1f}")
        case = next(c for c in x["cases"] if c["role"] == "decode" and c["source_step"] == 1781)
        a = max(replies([case], "staged"), key=lambda t: t["ready_ns"])
        print(name, "decode step", case["source_step"], "imports/new/reset", case["imports"], case["new"],
              case["resets"], "worst", a["branch"], "cid", a["cid"],
              "start/park/ready/commit wait/reply µs",
              *(round(a[k+"_ns"]/1000, 1) if a[k+"_ns"] >= 0 else "n/a"
                for k in ("start", "park", "ready", "commit_wait", "reply")),
              "quiet time to last gate", tail([j["pass_ns"] for q in quiet(case, "staged") for j in q]))
        for role in ROLES:
            cs = [c for c in x["cases"] if c["role"] == role]
            for arm in ARMS:
                a = list(replies(cs, arm))
                worst = max(cs, key=lambda c: max(t[arm]["reply"]["ready_ns"] for t in c["trials"]))
                print(name, role, arm, len(a), sum(t["branch"] == "pre" for t in a),
                      tail([t["ready_ns"] for t in a]), tail([t["reply_ns"] for t in a]),
                      sum(t["ready_ns"] >= 1000000 for t in a), worst["source_step"], sep=" | ")
            doubles = [a for c in cs for a in c["forced_pair"]]
            print(name, role, "forced double", len(doubles), "ready", tail([a["ready_ns"] for a in doubles]),
                  "reply", tail([a["reply_ns"] for a in doubles]))
            if name in ("ready528", "trace528", "trace528b"):
                commit_times(name, role, cs)
            if name == "trace528b":
                for phase in ("sample", "edge", "late"):
                    for arm in ARMS:
                        a = list(replies(cs, arm, phase))
                        print(role, phase, arm, len(a), "ready", tail([t["ready_ns"] for t in a]),
                              "reply", tail([t["reply_ns"] for t in a]))
    return checks


def main():
    offline()
    for folder, data in (("import", imports()), ("publish", publications())):
        for name, row in data.items():
            m = row["meta"]
            print(folder, name, m["job_id"], m["board"], m["gpu"], m["power_cap_w"], "W", m["command"])
    f = json.loads((OUT/"fa/aborted.json").read_bytes())
    assert HEX.fullmatch(f["log_sha256"]) and all(HEX.fullmatch(x) for x in f["post_failure_sha256"].values())
    assert f["errors"] == [["cudaErrorMisalignedAddress", "716", op] for op in ("cudaStreamSynchronize", "cudaGetLastError")]
    assert all(data["trace528b"]["meta"][key] == value for key, value in f["environment_reference"].items())
    print("aborted", f["job_id"], f["status"], f["errors"])


if __name__ == "__main__":
    main()
