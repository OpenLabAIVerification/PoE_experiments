"""CPU definitions shared by the tables, checks and curves. All raw times in ns."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results" / "fast_start"
SHAPES = ("32k", "40k", "last", "d28")
CUTS = ("uncut", "kernel", "stock")
NS_MS = 1_000_000
NS_US = 1_000


def load_json(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quantile(values, q):
    """Linear sample percentile. Missing SMs have start time +infinity."""
    a = np.sort(np.asarray(values, float))
    if not len(a):
        return np.nan
    i = (len(a) - 1) * q / 100
    l, h = int(np.floor(i)), int(np.ceil(i))
    if l == h or np.isinf(a[h]):
        return a[h]
    return a[l] + (i - l) * (a[h] - a[l])


def sm_starts(times, smids, count):
    """First observed claim on each SM, ordered by time. IDs can be sparse.
    +inf means a board SM did not service any lane in this launch.
    """
    matrix = np.full((len(times), 256), np.inf)
    np.minimum.at(matrix, (np.arange(len(times))[:, None], smids), times)
    result = np.sort(matrix, axis=1)
    require(not np.isfinite(result[:, count:]).any(), "more SMs observed than available")
    return result[:, :count]


def reach(ordered, pct):
    """Time at which at least pct percent are observed, separately in each trial."""
    return ordered[:, (ordered.shape[1] * pct + 99) // 100 - 1]


def share(ordered, at_ns):
    return 100 * (ordered <= at_ns).mean(axis=1)


@dataclass
class Trace:
    records: list
    start: np.ndarray
    last: np.ndarray
    sm: np.ndarray
    count: int

    def __post_init__(self):
        self.by_sm = sm_starts(self.start, self.sm, self.count)
        self.by_lane = np.sort(self.start, axis=1)

    def field(self, key):
        return np.array([r[key] for r in self.records], dtype=np.float64)

    def prefix(self, k):
        # The maximum, not the kth order statistic. Column index = lane ID.
        require(0 < k <= self.last.shape[1], "invalid prefix")
        return self.last[:, :k].max(axis=1)

    def missing(self):
        return np.isinf(self.by_sm).sum(axis=1)

    def before_park(self):
        return 100 * (self.start < self.field("park_ns")[:, None]).mean(axis=1)


def paired(rounds, k):
    """Match unlogged trials at the same requested offset. Keep misses in
    the raw record. Exclude both sides of a pair if either missed its gate.
    """
    pairs = []
    hits = [0, 0]
    for trial in rounds:
        runs = [r for r in trial["cases"] if r["k"] == k and "trace" not in r]
        one = {r["mode"]: r for r in runs}
        require(len(runs) == 2 and set(one) == {"early", "wait"}, "invalid response pair")
        a, b = one["early"], one["wait"]
        hits[0] += a["park_ns"] is not None
        hits[1] += b["park_ns"] is not None
        if a["park_ns"] is not None and b["park_ns"] is not None:
            pairs.append((a, b))
    return Pairs(hits, pairs)


@dataclass
class Pairs:
    hits: list
    rows: list

    def __post_init__(self):
        def field(column, key):
            return np.array([r[column][key] for r in self.rows], dtype=np.float64)
        self.early = field(0, "root_ns")
        self.wait = field(1, "root_ns")
        self.park = field(0, "park_ns")
        self.wait_park = field(1, "park_ns")
        self.both = np.maximum(self.early, self.park)
        self.saved = self.wait - self.early
        self.joint_saved = self.wait - self.both
        self.same = field(0, "gate") == field(1, "gate")
        self.go = field(0, "go_ns")

    def __len__(self):
        return len(self.rows)


class Row:
    def __init__(self, path):
        path = Path(path)
        self.name = path.stem
        self.data = d = load_json(path)
        self.meta = d["meta"]
        self.sms = d["resources"]["sms"]
        self.n = d["challenge"]["lanes"]
        self.prefix = {int(p): k for p, k in d["challenge"]["prefix"].items()}
        self.spans = d.get("spans", {})
        log = d["traces"]
        file = path.parent / log["file"]
        require(file.name == self.name + ".npz" and hashlib.sha256(file.read_bytes()).hexdigest() == log["sha256"],
                "trace archive mismatch")
        with np.load(file, allow_pickle=False) as z:
            self.t0, self.t1, self.sm = (z[k] for k in ("start_ns", "last_ns", "sm"))
        require(self.t0.shape == self.t1.shape == self.sm.shape == (log["count"], self.n), "wrong trace shape")
        require(self.t0.dtype == self.t1.dtype == np.int32 and self.sm.dtype == np.uint8, "wrong trace dtype")

    def traces(self, name=None, available=None):
        if name is None:
            records = [r for r in self.data["cases"] if r["available"] == available and "trace" in r]
        else:
            records = [r for t in self.spans[name]["rounds"] for r in t["cases"]
                       if "trace" in r and r["park_ns"] is not None]
        ix = np.array([r["trace"] for r in records], dtype=int)
        return Trace(records, self.t0[ix], self.t1[ix], self.sm[ix], available or self.sms)

    def pairs(self, name, pct=100):
        return paired(self.spans[name]["rounds"], self.prefix[pct])

    def capacity(self, available=None, pct=100, logged=False):
        records = [r for r in self.data["cases"] if r["k"] == self.prefix[pct]
                   and r["available"] == (available or self.sms) and ("trace" in r) == logged]
        require([r["pair"] for r in records] == list(range(self.data["plan"]["rounds"])), "unpaired idle cases")
        return np.array([r["root_ns"] for r in records], dtype=float)

    def check(self):
        d = self.data
        require(not self.meta["files_changed_during_run"], "sources changed")
        require(self.prefix == {p: (p * self.n + 99) // 100 for p in (50, 80, 90, 100)}, "prefix rounding")
        require(set(self.prefix.values()) == set(map(int, d["checked_roots"])), "missing reference root")
        seen = []
        if not self.spans:
            runs = d["cases"]
        else:
            runs = []
            for name, g in self.spans.items():
                if name == "fa_short":
                    require(not any(t["cases"] for t in g["rounds"]), "unexpected short control")
                    continue
                require(all(s["gate"] and all(s["exact"]) for s in g.get("bit_checks", [])), "forward check")
                require(g.get("exact", True), "GEMM resume")
                for pct in self.prefix:
                    self.pairs(name, pct)
                for t in g["rounds"]:
                    require(t["delay_ns"] == round(t["shadow_ns"] * t["phase"]), "invalid offset")
                    require(len(t["cases"]) == 2 * len(self.prefix) + 1, "missing response")
                    require(sum("trace" in r for r in t["cases"]) == 1, "expected one trace")
                    for r in t["cases"]:
                        runs.append(r)
                        require(r["request_ns"] >= t["delay_ns"], "before offset")
                        if "trace" in r:
                            require(r["mode"] == "early", "unexpected trace policy")
                        if r["park_ns"] is not None:
                            require(r["gate"] and 0 <= r["park_ns"] <= r["closed_ns"], "invalid park")
                            require(r["closed_ns"] >= r["root_ns"], "early gate release")
                            require(r["mode"] != "wait" or r["go_ns"] >= r["park_ns"], "premature start")
                        else:
                            require(r["gate"] == 0, "ambiguous miss")
                        if g["kind"] == "layer":
                            a, b = r["kv_from_ns"], r["kv_until_ns"]
                            require(a < b and (r["root_ns"] <= a or b <= r["go_ns"]), "KV write overlap")
            require(len(d["idle"]) == d["plan"]["layer_rounds"], "idle samples")
        for r in runs:
            require(0 <= r["go_ns"] < r["root_ns"], "invalid response interval")
            blocked = r.get("blocked", [])
            require(len(set(blocked)) == len(blocked) == self.sms - r.get("available", self.sms), "bad blocker grid")
            if "trace" not in r:
                continue
            i = r["trace"]
            seen.append(i)
            require(r["k"] == self.n, "trace not a full challenge")
            require(self.t0[i].min() >= r["go_ns"] and self.t1[i].max() <= r["root_ns"], "bad trace interval")
            require((self.t0[i] < self.t1[i]).all(), "stale or reordered lane")
            used = set(self.sm[i])
            require(not used.intersection(blocked), "used blocked SM")
            require(len(used) <= r.get("available", self.sms), "SM count")
            if not d["plan"]["small"] and "available" in r:
                require(len(used) == r["available"], "missing available SM")
        require(sorted(seen) == list(range(len(self.t0))), "trace indexes")
        return len(runs)
