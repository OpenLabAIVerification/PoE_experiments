"""Evaluate per-recipe delays by resampling paired placement blocks."""

import numpy as np

from .analysis import auc, bounds, desc, resample


def multiplicities(first, seed=7281):
    """Preserve both order strata and return one block count vector per draw."""
    f = np.asarray(first)
    x = [np.flatnonzero(f == s) for s in ("local", "host")]
    if len(x[0]) != len(x[1]) or not len(x[0]) or len(f) != len(x[0]) + len(x[1]):
        raise ValueError("unbalanced assignment")
    draws = np.concatenate([g[resample(len(g), seed=seed + j)] for j, g in enumerate(x)], axis=1)
    weights = np.zeros(draws.shape, dtype=np.int64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights


def describe(value, draws):
    valid = np.isfinite(draws)
    return dict(
        estimate=float(value),
        resamples=int(valid.sum()),
        paired_block95=bounds(draws[valid]) if valid.any() else None,
    )


def divide(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan, dtype=float), where=b > 0)


def timing(local, host, threshold, counts):
    """P(host > local), with half credit on ties. Use all pairs, including across blocks."""
    if len(local) != len(host) or len(local) != counts.shape[1] or threshold <= 0:
        raise ValueError("unmatched blocks")
    cells = {}
    totals = {}
    flags = {}
    observations = {}
    for tag, group in (("local", local), ("host", host)):
        samples = [np.sort(np.asarray(a, dtype=np.int64)) for a in group]
        observations[tag] = samples
        times = np.concatenate(samples)
        n = len(times)
        if not n:
            return None, None
        late = np.array([(a > threshold).sum() for a in samples])
        totals[tag] = counts @ np.array([len(a) for a in samples])
        flags[tag] = divide(counts @ late, totals[tag])
        cells[tag] = dict(
            n=n,
            late=int(late.sum()),
            fraction=float(late.sum() / n),
            ms=desc(times, 1e6),
            blocks=sum(bool(len(a)) for a in samples),
        )
    pairs = np.zeros((len(local), len(local)), dtype=np.int64)
    for i, a in enumerate(observations["host"]):
        for j, b in enumerate(observations["local"]):
            pairs[i, j] = np.searchsorted(b, a, "right").sum() + np.searchsorted(b, a, "left").sum()
    pair_count = np.einsum("ni,ij,nj->n", counts, pairs, counts)
    ranks = divide(pair_count, 2 * totals["local"] * totals["host"])
    rank = pairs.sum() / (2 * cells["local"]["n"] * cells["host"]["n"])
    if abs(rank - auc(np.concatenate(host), np.concatenate(local))) > 1e-12:
        raise ValueError("inconsistent rank")
    diff = cells["host"]["fraction"] - cells["local"]["fraction"]
    change = flags["host"] - flags["local"]
    summary = dict(
        **cells,
        deadline_ms=threshold / 1e6,
        auc=describe(rank, ranks),
        delta=describe(diff, change),
    )
    return summary, {"auc": ranks, "delta": change}


def compare(cells, limits, orders, law):
    counts = multiplicities(orders)
    out = {}
    samples = {}
    for tag in ("joint", "dynamic"):
        full = []
        for label in law:
            k = tag + "/" + label
            arms = cells[k]
            out[k], samples[k] = timing(
                arms["local"], arms["host"], limits[k]["deadline_ns"], counts
            )
            full.append(k)
        if not all(out[k] for k in full):
            out[tag + "/mix"] = None
            continue

        def pooled(which, tag=tag):
            return sum(w * out[tag + "/" + label][which]["fraction"] for label, w in law.items())

        local = pooled("local")
        host = pooled("host")
        mix = sum(w * samples[tag + "/" + label]["delta"] for label, w in law.items())
        out[tag + "/mix"] = dict(local=local, host=host, delta=describe(host - local, mix))
        samples[tag + "/mix"] = {"delta": mix}
    differences = {}
    for label in (*law, "mix"):
        k = "joint/" + label
        m = "dynamic/" + label
        if not out[k] or not out[m]:
            differences[label] = None
            continue
        differences[label] = {
            field: describe(
                out[m][field]["estimate"] - out[k][field]["estimate"],
                samples[m][field] - samples[k][field],
            )
            for field in samples[k]
        }
    return dict(cells=out, dynamic_minus_joint=differences, resamples=len(counts))
