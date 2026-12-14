"""Cross-check source pins, immutable timing trials, public receipts, proofs and report inputs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from analyze_map import analyze as map_report
from analyze_timing import summarize
from hbm32.budget import build, temporal
from hbm32.second_draw import challenge
from hbm32.service import analyze, check_log, read
from hbm32.spot import Fresh, History, Live, Spot, select
from hbm32.window import Pinned, capsule
from thresholds import table
from transfer import evaluate
from verify_public import CASES, prepare

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results"
FROZEN = "cfa7f8460746e1cae1dd78b500e2638ee6d0d790bb605beaf6ad4b492b575c46"
SETUP = "83d9f38389e91f63eab98bc8d4ab46a3347fe011576ac480434d6b05e9193f86"
HIGH = "a38f776f99ac9bfd28737c24e9c56116b6098a08190748d0c1cf321230cd1c64"
ROUTED = "120d99497aa306857786808255750ec79449a7d68d72627c527b0fe198cd6f43"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def proof_cases():
    public = read(OUT / "public_checks.json")
    weights = read(OUT / "decode_weights.json")
    allowed = set()
    require(set(public) == set(CASES), "proof count")
    for case, (key, tag) in CASES.items():
        pin = BASE / "docs" / (tag + ".json")
        p = read(pin)
        f = OUT / key
        report = public[case]
        require(report["pins_sha256"] == sha(pin), case + " root pins")
        with tempfile.TemporaryDirectory(dir=BASE.parent / "scratch/q32") as folder:
            info = prepare(f, Path(folder), p)
            for k, v in info.items():
                require(report[k] == v, case + " " + k)
        checked = report["verification"]
        require(
            checked["inference_operations"] == 10
            and not checked["torch_imported"]
            and len(checked["inference_rejected"]) == 9,
            case + " CPU proof test",
        )
        require(all(p[k] == weights[k] for k in ("W", "Wkey")), "model key")
        kind = {
            "spot": Spot,
            "live": Live,
            "history": History,
            "fresh": Fresh,
            "fresh_reverse": Fresh,
        }.get(case, Pinned)
        packet = kind(f / "packet.json", p["packet"])
        original = (
            capsule(f, 1088)
            if kind is Pinned
            else select(
                f.parent if kind is Spot else f,
                live=kind is Live,
                history=kind is History,
                fresh=kind is Fresh,
            )
        )
        require(packet.obj == original, case + " witness reconstruction")
        _, roots, specs = challenge(packet, f / "roots.json", f / "second.json", p["second"])
        stat = read(f / "inference.json")
        require(
            stat["failed"] == []
            and stat["proven"] == 10
            and [s[-1] for s in specs[2:]] == stat["coordinates"]
            and all(roots[k] == weights[k] for k in ("W", "Wkey"))
            and stat["second_receipt"] == p["second"]
            and checked["binary_sha256"] == stat["binary_sha256"]
            and stat["patch_sha256"] == sha(BASE / "patches/vllm_rmsnorm.patch"),
            case + " inference",
        )
        for c in info["circuits"]:
            d = read(f / c / "summary.json")
            require(
                d["vk_sha256"] == p[c]
                and checked[c]["verified"]
                and d["public_bytes"] == checked[c]["rejected_public_changes"]
                and d["rejected_private_changes"] > 0
                and d["proof_bytes"] == (f / c / "proof.bin").stat().st_size,
                case + " circuit",
            )
            if c == "fresh":
                k = read(OUT / "fresh_setup.json")
                require(
                    sha(OUT / "fresh_setup.json") == d["setup_hash"] == SETUP
                    and k["files"]["verifying.key"]["sha256"] == p[c]
                    and k["constraints"] == d["constraints"],
                    "setup reuse",
                )
        for rel in info["files"]:
            if Path(rel).suffix in (".key", ".bin"):
                allowed.add(f / rel)
    present = {f for f in OUT.rglob("*") if f.is_file() and f.suffix not in (".json", ".jsonl")}
    require(present == allowed, "unexpected binary outside public bundle")
    require(read(OUT / "cached/stale_control.json")["earlier_version_rejected"], "stale control")
    print(
        "verified public records", len(CASES), "proof configurations", len(present), "binary files"
    )


def controls():
    m = read(OUT / "model.json")
    require(
        len(m["shards"]) == 17
        and len(m["weights"]) == 515
        and m["bytes"] == m["big_bytes"] + m["small_bytes"] == 65524246528,
        "model",
    )
    pos = 0
    for _, i, n, _ in m["weights"]:
        require(i == pos and n > 0, "weight overlap or hole")
        pos += n
    require(pos == m["bytes"], "incomplete model")
    issuer = read(OUT / "issuer.json")
    require(
        issuer["bytes"] == 1 << 35
        and read(BASE / "docs/pad_pins.json")["issuer"] == issuer["blake3"],
        "pad authorization",
    )
    for f in OUT.rglob("metadata.json"):
        obj = read(f)
        im = obj["image"]
        expected_issuer = issuer
        if f == OUT / "standalone_fresh/metadata.json":
            expected_issuer = read(f.parent / "issuer.json")
            require(
                expected_issuer["bytes"] == im["issuer_size"] == issuer["bytes"]
                and expected_issuer["blake3"] != issuer["blake3"],
                "expected independent issuer corpus",
            )
        require(
            (im["weights"], im["packing"], im["revision"], im["issuer"])
            == (m["blake3"], m["layout"], m["revision"], expected_issuer["blake3"]),
            str(f),
        )
        require(
            im["slots"] == 16 * obj["profile"]["blocks"]
            and im["kv"] == im["slots"] * 262144
            and im["big"] + im["small"] + im["kv"] + im["pad"] == im["total"],
            str(f) + " partition",
        )
    for k in ["cached", "proof"]:
        f = OUT / k
        restart = read(f / "restart.json")
        require(
            restart["receipt"] == sha(f / "packet.json")
            and restart["checked_rows"] == 64
            and restart["checked_replies"] == 3,
            "local restart",
        )
        require(
            read(f / "record.json")["evidence"] == read(f / "replay.json")["evidence"], "replay"
        )
    checks = read(OUT / "thresholds.json")
    for k in ["rates", "dispersed", "tail", "real_host", "real_peer"]:
        with (OUT / (k + ".jsonl")).open() as f:
            p = json.loads(f.readline())
        file = "real_displace.py" if k.startswith("real_") else "displace.py"
        require(p["source_sha256"] == sha(BASE / "scripts" / file), file)
        require(summarize(OUT, k) == read(OUT / (k + "_analysis.json")), "measurement " + k)
        if k in checks:
            require(table(OUT, k) == checks[k], "threshold " + k)
    print("source mapping, independent restart and measured bandwidth verified")


def long_traces():
    require(evaluate(OUT, FROZEN) == read(OUT / "transfer.json"), "frozen service transfer")
    summaries = analyze(OUT)
    require(summaries == read(OUT / "service_analysis.json"), "paired services")
    accounting = map_report(OUT, ["history", "extended"])
    require(accounting == read(OUT / "map_analysis.json"), "disjoint byte counts")
    for name, prefix, limits in [
        ("expanded", "", "serving_limits"),
        ("extended", "extended_", "extended_limits"),
    ]:
        d = build(accounting, read(OUT / (limits + ".json")), summaries, name=name)
        d["empirical_opportunity"] = temporal(OUT / name / "witness.jsonl")
        require(d == read(OUT / (prefix + "budget.json")), name + " uncertainties")
    for name in ("expanded", "steady", "eager_steady", "extended"):
        f = OUT / name
        d = read(f / "coverage.json")["windows"]["evaluation"]
        a = read(f / "age.json")
        require(
            d["duration_s"] == a["seconds"] == 1800
            and d["nonweight"] == 34427459584
            and abs(a["active_mean"] - d["fraction_of_nonweight"]["active"]) < 1e-10,
            name + " byte time",
        )
        if name == "extended":
            require(a["active_mean"] >= 0.7, "70% active demand")
    print("full traces, reference replay, paired timing and uncertainty verified")


def placement_pilot():
    f = OUT / "kv_trial"
    a = read(f / "record.json")["evidence"]
    q, timings = check_log(f, a, read(f / "metadata.json")["profile"])
    require(
        q.forced == {66: "chunk_c2", 68: "bulk", 70: "scatter", 193: "bulk"}
        and a == read(f / "replay.json")["evidence"]
        and a["answers"] == 28 == timings["random"] + 4
        and a["writes"] == 85512,
        "unmatched pilot",
    )
    x, y = read(f / "observed.json")
    require(
        x["after_cut"] == 64
        and y["after_cut"] == 192
        and x["backing"]["host"] == 500 << 20
        and x["free_before_buffer"] - x["free"] >= 500 << 20
        and y["backing"] == dict(local=33420214272)
        and x["backing"]["local"] + x["backing"]["host"] == y["backing"]["local"],
        "pilot placement",
    )
    print("live placement pilot and all-local replay verified")


def long_demand(name):
    a = read(OUT / name / "age.json")
    s = read(OUT / name / "outputs.json")
    d = read(OUT / name / "coverage.json")
    w = d["windows"]["evaluation"]
    m = w["mean_bytes"]
    require(
        abs(a["active_mean"] - s["measured_active"]) < 1e-12
        and a["active_mean"] == a["demand"]["fraction"]
        and s["source"] == d["evidence"]["receipt"]
        and a["seconds"] == s["seconds"] == w["duration_s"] == 1800
        and s["nonweight_B"] == w["nonweight"] == 34427459584
        and abs(sum(m[k] for k in ("active", "stale", "initial", "pad", "other")) - w["nonweight"])
        < 0.01
        and abs(s["prompt_only"] + s["generated_input_only"] - s["after_first_until_last"]) < 1e-10
        and 0 <= s["rounded_inward"] <= s["after_first_until_last"] <= s["measured_active"] + 1e-12
        and a["demand"]["excluding_next_releases"]["fraction"] <= a["active_mean"],
        "long demand " + name,
    )


def sparse_directory_timing():
    """Keep the supplementary 32-step service timing separate from standard pairs."""
    folder = OUT / "fresh"
    d = read(folder / "pair.json")
    r = read(folder / "record.json")
    m = read(folder / "metadata.json")
    e = d["online"]["evidence"]
    a = r["evaluation"]
    w, t = check_log(folder, e, m["profile"], expect_image=m["image"])
    require(
        m["window"] == 32
        and w.mode == "destinations"
        and not w.forced
        and t["random"] == w.count
        and a["seconds"] == 1800
        and a["nonweight_B"] == 34427459584
        and a["fraction_active"] == a["active_B"] / a["nonweight_B"]
        and d["profile"] == m["profile"]
        and d["order"] == ["online", "base"]
        and d["online"] == read(folder / "online_time.json")
        and d["base"] == read(folder / "base_time.json")
        and r["evidence"] == e
        and d["online"]["outputs"] == d["base"]["outputs"] == r["run"]["outputs"] == 797574
        and d["outputs_match"]
        and abs(d["loss_pct"] - 100 * (1 - d["base"]["seconds"] / d["online"]["seconds"])) < 1e-10,
        "supplementary service timing",
    )


def restart_sizes(name):
    from hbm32.rolling import sizes

    f = OUT / name
    d = read(f / "retention.json")
    e = read(f / "record.json")["evidence"]
    b = d["windows"]
    layer = name == "layers"
    logged = read(f / ("record.json" if layer else "coverage.json"))
    require(
        d["name"] == name
        and d["receipt"] == e["receipt"]
        and d["steps"] == e["steps"]
        and d["n_windows"] == len(b) == d["restarts_after_setup"] + 1
        and d["directory_B"] == read(f / "metadata.json")["image"]["slots"] * 64
        and d["period"] == 128
        and b[-1]["end"] == e["steps"]
        and all(
            r["start"] == i * 128
            and r["end"] == min(e["steps"], (i + 1) * 128)
            and r["anchor"] == d["directory_B"] + r["context_and_frame"]
            and 0 < r["journal"]
            and 0 < r["context_and_frame"]
            for i, r in enumerate(b)
        )
        and d["full_updates_B"]
        == sum(r["journal"] for r in b)
        == logged["private_transition_log_bytes"]
        and sum(r["rows"] for r in b) == e["writes"]
        and d["announcements"]
        == sum(r["announcements"] for r in b)
        == (e["steps"] - 1 if layer else 0)
        and d["max_context_and_frame_B"] == max(r["context_and_frame"] for r in b)
        and d["max_journal_B"] == max(r["journal"] for r in b)
        and d["windows_with_older_rows"] == sum(r["at_least_128_old_on_entry"] > 0 for r in b)
        and d["retention"] == sizes(b),
        "accounting checkpoints " + name,
    )
    saved = d["snapshot_bytes_by_additional_forwards"]
    require(
        set(saved) == {"0", "1", "2", "4", "8"}
        and all(
            r["n"] == e["answers"]
            and 0 <= r["low"] <= r["mean"] <= r["high"] <= (int(k) + layer) * (32 << 20)
            for k, r in saved.items()
        ),
        "delayed draw capacity " + name,
    )


def interval_receipt(name, evidence):
    """Re-export the witness portion. A public check cannot repeat the private CPU run."""
    from hbm32.layer_packet import export, open_packet

    folder = OUT / name
    files = list(folder.glob("window-*-cpu.json"))
    require(len(files) == 1, "one private CPU interval result for " + name)
    result = read(files[0])
    start = result["start"]
    data, pin = export(folder, start, receipt=evidence["receipt"])
    packet = open_packet(data, pin)
    keys = ("id", "i", "k", "label")
    answers = [{k: q[k] for k in keys} for r in packet["rows"] for q in r["replies"]]
    require(
        (folder / f"window-{start}.json").read_bytes() == data
        and result["pin"] == pin
        and result["receipt"] == packet["receipt"]
        and result["packet_bytes"] == len(data)
        and result["steps"] == result["end"] - start == 128
        and result["answers"] == answers
        and len(answers) > 0
        and result["terminal"] == packet["rows"][-1]["cut"]["end"]
        and result["image_bytes"] == packet["meta"]["image"]["total"]
        and result["private_window_bytes"] > packet["meta"]["image"]["kv"]
        and 0 < sum(result["cpu_reply_s"].values()) < result["total_s"],
        "witness interval summary " + name,
    )


def paused_measurements():
    from analyze_layer_hits import audit as trace_reads
    from analyze_layers import assess
    from hbm32.layer_clock import LayerLog

    case = OUT / "standalone"
    standalone = read(case / "record.json")["evidence"]
    require(
        standalone == read(case / "replay.json")["evidence"]
        and {q["label"] for q in read(case / "window-512-cpu.json")["answers"]}
        == {"bulk", "scatter", "chunk_c2"},
        "extracted standalone pilot",
    )
    interval_receipt("standalone", standalone)
    clean = OUT / "standalone_fresh"
    clean_log = LayerLog(clean / "witness.jsonl")
    clean_record = read(clean / "record.json")["evidence"]
    require(
        clean_record == read(clean / "replay.json")["evidence"]
        and clean_log.count == clean_record["answers"]
        and clean_log.digest == clean_record["receipt"]
        and clean_log.cuts[-1]["end"] == clean_record["terminal"]
        and clean_record["writes"] == standalone["writes"]
        and read(clean / "metadata.json")["image"]["issuer"]
        == read(clean / "issuer.json")["blake3"]
        != read(case / "metadata.json")["image"]["issuer"],
        "fresh independently prepared inputs",
    )
    for name in ("layers_pilot", "layers"):
        observed = trace_reads(name, OUT)
        require(
            observed == read(OUT / name / "reach_summary.json"), "per-layer read accounting " + name
        )
        expected = read(OUT / name / "analysis.json")
        public = assess(name == "layers_pilot", OUT, None)
        interval_receipt(name, public["evidence"])
        require(
            observed["all"]["pieces"] == public["pieces"]["pieces"]
            and observed["all"]["suffix_bytes"] == public["pieces"]["old"] * 4096
            and observed["all"]["replies"] + observed["terminal"] == public["evidence"]["answers"],
            "read accounting partitions " + name,
        )
        require(
            public
            == {
                k: v
                for k, v in expected.items()
                if k not in ("matching_inputs", "from_outputs", "block_mapping")
            },
            "pause transcript " + name,
        )
        require(
            0 < public["two_sided"] <= public["interior"] <= public["evidence"]["answers"],
            "mixed layers " + name,
        )
    stats = read(OUT / "layers/record.json")["run"]
    e = public["evidence"]
    require(
        expected["matching_inputs"]
        == dict(steps=e["steps"], outputs=stats["outputs"], writes=e["writes"])
        and expected["block_mapping"]["blocks"] == 7967
        and 0 <= expected["block_mapping"]["same_id_blocks"] <= 7967
        and 0 <= expected["block_mapping"]["identical_slot_writes"] <= e["writes"]
        and 0.7
        <= expected["from_outputs"]["after_first_until_last"]
        <= public["active_fraction"]
        <= 1,
        "matched high-demand layer service",
    )
    for name in ("extended", "layers"):
        restart_sizes(name)


def serving_results():
    from analyze_footprint import analyze as footprint
    from analyze_kv import evaluate as placement
    from analyze_live_scope import analyze as routed
    from analyze_long import analyze as pairs
    from analyze_scope import analyze as targeting
    from analyze_sizes import evaluate as sizes
    from audit_clocks import evaluate as clocks
    from audit_overlap import evaluate as overlap
    from audit_tables import report
    from idle import validate as idle
    from render import render
    from score_windows import evaluate as flag_windows

    require(sha(OUT / "extended_limits.json") == HIGH, "timing pin")
    require(sha(OUT / "routed_limits.json") == ROUTED, "two-scope timing pin")
    sparse_directory_timing()
    require(idle(OUT, read(OUT / "idle.json")), "unbound KV accounting")
    names = ["long_0", "long_2"]
    for k in ["extended", "kv_service", "long_0_first/0", *[n + "/0" for n in names]]:
        long_demand(k)
    require(pairs(OUT, names, HIGH) == read(OUT / "long_comparison.json"), "ordinary pairs")
    observed = read(OUT / "kv_study.json")
    public = placement(OUT / "kv_service", None, HIGH)
    for key, v in public.items():
        if key == "same_steps" and not observed["workloads_match"]:
            continue
        require(observed[key] == v, "placement " + key)
    require(targeting(OUT) == read(OUT / "scope_analysis.json"), "targeting")
    require(footprint(OUT) == read(OUT / "footprint_analysis.json"), "sparse reach")
    require(flag_windows(OUT) == read(OUT / "rank_windows.json"), "timing rank flags")
    require(clocks(OUT) == read(OUT / "clock_analysis.json"), "clock decomposition")
    for k in ("routed_reference", "routed_placement", "sizes"):
        long_demand(k)
    mixed = read(OUT / "live_scope.json")
    checked = routed(OUT, ROUTED)
    require({k: v for k, v in mixed.items() if k != "arms"} == checked, "live scope timing")
    require(overlap(OUT) == read(OUT / "deadline_overlap.json"), "deadline overlap")
    larger = read(OUT / "live_sizes.json")
    verified = sizes(OUT, ROUTED)
    require(
        {k: v for k, v in larger.items() if k not in ("occupancy", "workloads_match")} == verified
        and larger["workloads_match"],
        "all live sizes",
    )
    totals = read(OUT / "sizes/coverage.json")["windows"]["full"]
    for n, usage in larger["occupancy"].items():
        target = int(n) * 2**20
        require(
            usage["steps"] == 7680
            and 0 <= usage["displaced_active_B"] <= target
            and 0 < usage["held_s"] < usage["duration_s"]
            and 0 < usage["confirmed_local_active"] <= usage["active"] < 1
            and (
                usage["active"]
                - usage["confirmed_local_active"]
                - usage["displaced_active_B"]
                * usage["held_s"]
                / usage["duration_s"]
                / totals["nonweight"]
            )
            >= -1e-10,
            "confirmed occupancy at " + n,
        )
    require(larger["occupancy"].keys() == verified["samples"].keys(), "complete live sizes")
    paused_measurements()
    require(render() == (BASE / "explorer.html").read_text(), "explorer stale")
    print(report(), "table values agree with aggregate data")
    print(
        "high-demand comparison, calibration, placement, targeting and interactive report verified"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--serving",
        action="store_true",
        help="check all operational studies and the interactive report",
    )
    p.add_argument(
        "--legacy-public", action="store_true", help="also check the earlier public sample files"
    )
    args = p.parse_args()
    controls()
    placement_pilot()
    if args.legacy_public:
        proof_cases()
    if not args.partial:
        long_traces()
        if args.serving:
            serving_results()
