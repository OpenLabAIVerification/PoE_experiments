"""Checks on archived microbenchmark and CPU simulation rows. No CUDA imports."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/"results/coverage_lab"
PUB = "check02 pilot01 full01 check03 full02 ready528 trace528 trace528b".split()
COPY = "check01 pilot01 full01 arrival01".split()
PREPARED = set(PUB[5:])
ARMS = ("stock", "staged")
REFS = {k: json.loads((BASE/f"results/commit_time/{k}.json").read_bytes()) for k in ("p1", "d1", "pq2", "dq2")}
ROLES = ("prefill", "decode")
HEX = re.compile("[0-9a-f]{64}")
if not __debug__:
    raise RuntimeError("row checks require assertions")


def source_pins(folder, name):
    """Only these named jobs predate the final worker. See Differences from the measured code."""
    if folder == "import" and name in COPY:
        pins = {"live/dispatch.py": "8471c04323baea7f75789e41827e274c3a2433b2264acdd08893248a0c1068b5",
                "live/transfer.py": "0345faf6fcd4e0d8965f497ad27ba5dcf14a71568c1b0d1db692cb9930aab1db"}
    elif folder == "publish" and name in PUB:
        if name in PUB[:3]:
            pins = {"coverage_lab/commit.py": "7557733e6acf6265bbd57de29933cf1aed5cc351b4642f75b46d0aaf2342f233",
                    "live/publication.py": "d97205b460f8aa70d42402b8fcea1a91c649147916172b0d30ebde4ab58060fc",
                    "live/publication.cu": "40d1d19cc220751ea402cfca5291cdcd6e79be30f0467666e98ddffdf9fab6e3"}
        else:
            pins = {"live/publication.py": "e4e0988d3001deeef40aae4a92cd32dd7387c8e63c0442744d91781241738ccd"}
        if name == "ready528":
            pins["coverage_lab/prepared.py"] = "9b1b12530dd6f84d62f8481c270307191e9b8afb312ee44f10bca86a03c46378"
    else:
        return {}
    pins["live/combined.py"] = "e40e9a61dbdf87fc0308eeaf3e9bd8dcf847ca44ac3a08d29457834636694ffd"
    return pins


def load(name, folder=""):
    data = json.loads((OUT/folder/(name+".json")).read_bytes())
    m = data["meta"]
    assert m["date_utc"] <= m["date_end_utc"] and not m["files_changed_during_run"]
    assert "coverage_lab/" in m["command"] and "<OUT>" in m["command"]
    if folder:
        assert m["gpu"] == "NVIDIA H100 NVL" and m["board"] == "board c" and m["power_cap_w"] == 400
        assert all(m[key] for key in ("driver", "torch", "cuda_runtime", "nvcc", "vllm"))
        assert re.fullmatch(r"local-\d{8}-\d{6}-\d+", m["job_id"])
        assert ("compute-sanitizer --tool memcheck" in m["command"]) == name.startswith("check")
    else:
        assert m["gpu"] is None
    pins = source_pins(folder, name)
    scripts = m["script_sha256"]
    assert pins.keys() <= scripts.keys()
    assert any(k.startswith("coverage_lab/") and k in m["command"] for k in scripts)
    for k, s in scripts.items():
        assert not Path(k).is_absolute() and ".." not in Path(k).parts
        assert s == (pins[k] if k in pins else hashlib.sha256((BASE/k).read_bytes()).hexdigest()), (name, k)
    return data


def ref(role, imports=False):
    return REFS[role[0]+("q2" if imports else "1")]


def incoming(name):
    x = load(name, "import")
    first = name == "arrival01"
    assert x["width"] == 32 and x["hold_us"] == 2000
    if not first:
        assert x["stock"] == 256
        assert x["connector"] == dict(sources=5, rows=144, prefixes=5, full_pool_match=True)
    if name == "check01":
        assert x["check"] and not x["roles"]
        return x
    assert set(x["roles"]) == set(ROLES)
    for role, d in x["roles"].items():
        r = ref(role, True)
        assert r["receipt"] == d["receipt"] and d["window"] == (2 if role == "prefill" else 0)
        expected = [i for i, n in enumerate(r["steps"]["incoming"], 1) if n]
        if x.get("pilot"):
            expected = [2, 4] if role == "prefill" else [1, 27]
        assert [c["step"] for c in d["cases"]] == expected
        for c in d["cases"]:
            n = c["rows"]
            assert n == (1520 if x.get("pilot") else r["steps"]["incoming"][c["step"]-1])
            assert c["checks"]["guard_slots"] > 0
            if first:
                assert len(c["trials"]) == 2*x["rounds"]
                for i, t in enumerate(c["trials"]):
                    assert t["gate"] == 1 and t["prepare_ns"] > 0 and t["delay_ns"] == (0, 25000, 25000, 0)[i%4]
            else:
                assert sum(c["lengths"]) == n and all(v > 0 and v%16 == 0 for v in c["lengths"])
                assert HEX.fullmatch(c["slots_sha256"]) and 0 < c["runs"] <= n//16
                assert len(c["order"]) == x["rounds"]
                for i, order in enumerate(c["order"]):
                    assert sorted(order) == [0, 32, 256]
                    if i%2:
                        assert order == c["order"][i-1][::-1]
                for w in ("0", "32", "256"):
                    assert len(c["timings_ns"][w]) == x["rounds"] and min(c["timings_ns"][w]) > 0
            for w in ([32] if first else [32, 256]):
                width = str(w)
                count = (n+w-1)//w
                cut = c["checks"]["prefix_rows"][width]
                assert cut%w == 0 and 0 < cut < n
                if not first:
                    v = c["intervals_ns"][width]
                    assert len(v) == count and min(v) > 0 and len(c["trials"][width]) == x["trials"]
                for t in (c["trials"] if first else c["trials"][width]):
                    assert t["request_ns"] and t["wait_ns"] >= 0 and t["hold_ns"] >= x["hold_us"]*1000
                    k = t["gate"] if t["gate"] <= 803 else t["gate"]-131072
                    assert 1 <= k <= count and t["gate"] == (k if k <= 803 else k+131072)
    return x


def placement_ids(pilot):
    out = set()
    for role in ROLES:
        s = ref(role)["steps"]
        seen = set()
        for i, (n, ni, nr) in enumerate(zip(s["forward"], s["incoming"], s["reset_slots"], strict=True), 1):
            if not ni:
                if role == "prefill" and i not in (1, 12, 45, 59, 60):
                    continue
                if role == "decode" and not nr:
                    if n in seen:
                        continue
                    seen.add(n)
            if not pilot or i in ((4, 6, 60) if role == "prefill" else (5, 28, 2721)):
                out.add((role, i))
    return out


def quiet(c, arm):
    for q in c["quiet"]:
        yield [a for k, a in enumerate(q["calls"]) if (k in (0, 3)) == (q["first"] == arm)]


def publish(name):
    x = load(name, "publish")
    assert HEX.fullmatch(x["meta"]["responder_sha256"])
    assert x["pages"] == 16 and x["extra_device_bytes"] == 32
    assert x["extra_host_bytes"] == 32+(0 if name in PUB[:3] else 4*x["slots"])
    sizes = [*range(33, 65), 65, 95, 96, 97, 257, 8191, 8192, 8193, 32767, 32768, 32769, 65537]
    if x["check"]:
        assert x["sizes"] == sizes and x["slots"] == 1024 and x["chunk"] == 41
        assert len(x["cases"]) == 2 and all(c["precommit_match"] and c["postcommit_match"] for c in x["cases"])
        return x
    assert x["sizes"] == sizes+[65536, 393215, 393216] and x["slots"] == 393216
    assert x["chunk"] == (528 if name in PREPARED else 1056)
    assert x["lanes"] == 4224 and x["rounds_per_lane"] == 600
    assert x["matched_outputs_and_chain"] and x["all_response_roots_distinguished"]
    ids = [(c["role"], c["source_step"]) for c in x["cases"]]
    assert len(set(ids)) == len(ids) and set(ids) == placement_ids(x["pilot"])
    replies = []
    for i, c in enumerate(x["cases"]):
        steps = ref(c["role"])["steps"]
        for key, label in (("imports", "incoming"), ("new", "forward"), ("resets", "reset_slots")):
            assert c[key] == steps[label][c["source_step"]-1]
        n, ni = c["new"]+c["imports"], c["imports"]
        assert c["device_digest"] == (n > 32)
        assert c["cpu_checks"] == len({0, n-1, ni, max(0, ni-1)})
        assert len(c["forced_pair"]) == 2 and all(a["branch"] == "pre" for a in c["forced_pair"])
        replies.extend(c["forced_pair"])
        assert len(c["quiet"]) == x["rounds"]
        for j, q in enumerate(c["quiet"]):
            assert q["first"] == ARMS[(i+j)%2] and len(q["calls"]) == 4
            for k, call in enumerate(q["calls"]):
                assert call["total_ns"] > call["pass_ns"] > 0
                staged = (k in (0, 3)) == (q["first"] == "staged")
                assert (call.get("prepare_ns", 0) > 0) == (staged and name in PREPARED)
        assert len(c["trials"]) == x["trials"]+2
        pre = np.median([a["pass_ns"] for q in quiet(c, "staged") for a in q])
        for j, trial in enumerate(c["trials"]):
            assert tuple(trial) == ARMS[::1 if (i+j)%2 == 0 else -1]
            target = trial["staged"]["target_ns"]
            if j < x["trials"]:
                assert round(.05*pre) <= target <= round(.90*pre)
            elif j == x["trials"]:
                assert round(.98*pre) <= target <= round(1.02*pre)
            else:
                assert target == -1
            for a in trial.values():
                assert a["target_ns"] == target <= a["trigger_ns"]
                if target == -1:
                    assert a["trigger_ns"] == a["pass_ns"] and a["reply"]["branch"] == "post"
                replies.append(a["reply"])
    stats = x["stats"]
    assert [a["cid"] for a in replies] == list(range(stats["replies"]))
    assert sum(a["commit_wait_ns"] > 0 for a in replies) == stats["replies_after_commit"]
    for a in replies:
        assert 0 <= a["commit_wait_ns"] <= a["ready_ns"] < a["reply_ns"] and a["gpu_ns"] > 0
        if a["branch"] == "pre":
            assert a["pending"] and a["commit_wait_ns"] == 0 and a["park_ns"] >= 0
        else:
            assert a["branch"] == "post" and a["park_ns"] == -1
        if x.get("trace_gc"):
            assert 0 <= a["gc_overlap_ns"] <= a["ready_ns"]
    return x
