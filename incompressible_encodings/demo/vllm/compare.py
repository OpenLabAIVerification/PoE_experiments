"""Compare two correctness runs (bench.py --task correct): greedy tokens and every pass's logits (CPU only).

  python compare.py A.pt B.pt [--out results/compare_A_B.json]

Per request: first position where the greedy tokens differ. Logits are compared row by row (request, position) only
while both runs have produced the same tokens for that request so far (same context): bit-identical rows, and the
largest absolute difference.
"""
import argparse
import json

import torch

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--out")
a = ap.parse_args()
A, B = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
ta = {k.split("-")[0]: v for k, v in A["tokens"].items()}
tb = {k.split("-")[0]: v for k, v in B["tokens"].items()}
assert sorted(ta) == sorted(tb)
first_diff = {}
for r in sorted(ta):
    x, y = ta[r], tb[r]
    d = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
    first_diff[r] = d


def rows(run):
    """(request, position) -> logits row; position = index of the token sampled from it."""
    out, pos = {}, {}
    for lg, order in zip(run["logits"], run["orders"]):
        for i, r in enumerate(order):
            r = r.split("-")[0]              # vLLM appends a random suffix to internal request ids
            p = pos.get(r, 0)
            out[(r, p)] = lg[i]
            pos[r] = p + 1
    return out


ra, rb = rows(A), rows(B)
groups = {}
assert ra.keys() == rb.keys(), "different passes"
n = n_eq = 0
maxdiff = 0.0
argmax_same = 0
for (r, p), la in ra.items():
    d = first_diff[r]
    if d is not None and p > d:
        continue                     # contexts differ after the first divergent token
    lb = rb[(r, p)]
    n += 1
    eq = torch.equal(la, lb)
    n_eq += eq
    g = groups.setdefault(r[0], dict(rows=0, bit_identical=0, max_abs_diff=0.0))
    g["rows"] += 1
    g["bit_identical"] += int(eq)
    if not eq:
        d_ = (la.float() - lb.float()).abs().max().item()
        maxdiff = max(maxdiff, d_)
        g["max_abs_diff"] = max(g["max_abs_diff"], d_)
    argmax_same += int(la.float().argmax() == lb.float().argmax())
tot = sum(len(v) for v in ta.values())
agree = sum(sum(1 for i in range(len(ta[r])) if i < len(tb[r]) and ta[r][i] == tb[r][i]) for r in ta)
res = dict(a=a.a, b=a.b, requests=len(ta), tokens_per_request={k: len(v) for k, v in ta.items()},
           requests_identical=sum(1 for d in first_diff.values() if d is None),
           tokens_identical_positionwise=agree, tokens_total=tot,
           first_divergence={r: d for r, d in first_diff.items() if d is not None},
           logits_rows_compared=n, logits_rows_bit_identical=n_eq, logits_max_abs_diff=maxdiff,
           logits_argmax_same=argmax_same, by_group=groups, logits_dtype=str(next(iter(ra.values())).dtype))
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
