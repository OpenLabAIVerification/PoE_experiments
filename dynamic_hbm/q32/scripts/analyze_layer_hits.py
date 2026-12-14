"""Cross-check layer read counts against the sealed schedule and private replay summary."""

import argparse
import hashlib
import json

from hbm32.analysis import desc
from hbm32.engine import HERE
from hbm32.image import RESULTS, read
from hbm32.layer_clock import LABELS, LayerLog
from hbm32.layer_hits import KERNEL_SHA, PIECE, SECTOR, SPACING


def check_row(q, split, r):
    n, k = r["rows"], q["k"]
    suffix = n * (64 - k)
    if (
        r["id"] != q["id"]
        or split["id"] != q["id"]
        or r["k"] != k
        or r["label"] != q["label"]
        or not 1 <= n <= 128
        or n * 64 != split["pieces"]
        or r["suffix_capacity"] != suffix * PIECE
        or suffix != split["old"]
        or not 0 <= r["read_rows"] <= min(n, r["read_pieces"])
        or not 0 <= r["read_pieces"] <= min(n * 64, r["read_sectors"], 64 * r["read_rows"])
        or not 0 <= r["read_sectors"] <= r["read_pieces"] * 32
        or r["distinct_pieces"] != split["pieces"] - split["same"]
        or not 0 <= r["read_differences"] <= min(r["distinct_pieces"], r["read_pieces"])
        or not 0 <= r["suffix_pieces"] <= min(suffix, r["read_pieces"])
        or not r["suffix_pieces"] <= r["suffix_chunks"] <= 4 * r["suffix_pieces"]
        or not r["suffix_chunks"]
        <= r["suffix_sectors"]
        <= min(8 * r["suffix_chunks"], r["read_sectors"])
        or not 0 <= r["read_pieces"] - r["suffix_pieces"] <= n * k
        or not 0
        <= r["read_sectors"] - r["suffix_sectors"]
        <= 32 * (r["read_pieces"] - r["suffix_pieces"])
        or (
            q["label"] == "bulk"
            and (r["read_sectors"] != n * 64 * 32 or r["suffix_sectors"] != suffix * 32)
        )
        or (
            q["label"] == "chunk_c2"
            and (r["suffix_sectors"] != 8 * r["suffix_chunks"] or r["read_sectors"] % 8)
        )
    ):
        raise ValueError(f"unmatched reach for answer {q['id']}")
    required = {"changed_answer", "affected_sectors", "affected_rows", "modified_sectors"}
    if not k:
        if required.intersection(r):
            raise ValueError("unavailable substitution")
    elif (
        not required.issubset(r)
        or type(r["changed_answer"]) is not bool
        or not 0 <= r["affected_sectors"] <= r["modified_sectors"] <= SPACING * 32
        or not 0 <= r["affected_rows"] <= n
        or (r["changed_answer"] and not r["affected_sectors"])
        or (r["affected_sectors"] and not r["affected_rows"])
        or (q["label"] == "bulk" and r["affected_sectors"] != r["modified_sectors"])
    ):
        raise ValueError("unmatched alternative")


def summarize(group):
    if not group:
        return None
    tests = [r for r in group if r["k"]]
    exposed = [r for r in tests if r["modified_sectors"]]
    seen = [r for r in exposed if r["affected_sectors"]]
    changed = [r for r in seen if r["changed_answer"]]
    rows = sum(r["rows"] for r in group)
    sectors = sum(r["read_sectors"] for r in group)
    area = sum(r["suffix_capacity"] for r in group)
    sample = dict(
        replies=len(group),
        scheduled_rows=rows,
        rows_touched=sum(r["read_rows"] for r in group),
        pieces=64 * rows,
        pieces_touched=sum(r["read_pieces"] for r in group),
        sectors=32 * 64 * rows,
        sectors_touched=sectors,
        substitutions=len(tests),
        modified=len(exposed),
        touched=len(seen),
        changed=len(changed),
        hit_without_change=len(seen) - len(changed),
        modified_fraction=len(changed) / len(exposed) if exposed else None,
        rows_with_group=sum(r["rows"] for r in tests),
        rows_with_group_hit=sum(r["affected_rows"] for r in tests),
        suffix_bytes=area,
        suffix_read_bytes=SECTOR * sum(r["suffix_sectors"] for r in group),
        suffix_chunk_bytes=1024 * sum(r["suffix_chunks"] for r in group),
        suffix_piece_bytes=PIECE * sum(r["suffix_pieces"] for r in group),
        per_answer=dict(
            suffix_capacity_B=desc([r["suffix_capacity"] for r in group]),
            suffix_read_B=desc([SECTOR * r["suffix_sectors"] for r in group]),
            suffix_chunks_B=desc([1024 * r["suffix_chunks"] for r in group]),
        ),
    )
    return sample


def audit(name="layers", root=RESULTS):
    f = root / name
    rx = LayerLog(f / "witness.jsonl")
    data = read(f / "reach.json")
    splits = read(f / "diagnostic.json")["splits"]
    e = read(f / "record.json")["evidence"]
    if (
        data["version"] != 1
        or data["kernel_sha"] != KERNEL_SHA
        or hashlib.sha256((HERE / "kernels.cu").read_bytes()).hexdigest() != KERNEL_SHA
        or data["evidence"] != e
        or read(f / "replay.json")["evidence"] != e
        or e["receipt"] != rx.digest
        or rx.count != e["answers"]
    ):
        raise ValueError("unmatched replay")
    questions = [q for q in rx.queries if q["i"] != e["steps"]]
    for q, split, r in zip(questions, splits, data["rows"], strict=True):
        check_row(q, split, r)
    groups = {k: summarize([r for r in data["rows"] if r["label"] == k]) for k in LABELS}
    return dict(
        name=name,
        receipt=rx.digest,
        board=data["board"],
        terminal=rx.count - len(questions),
        recipes=groups,
        all=summarize(data["rows"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    name = "layers_pilot" if args.pilot else "layers"
    res = audit(name)
    (RESULTS / name / "reach_summary.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )
    for k, g in res["recipes"].items():
        if g:
            print(
                k,
                "replies",
                g["replies"],
                "modified",
                g["modified"],
                "hit",
                g["touched"],
                "changed",
                g["changed"],
                "pieces",
                g["pieces_touched"],
                "/",
                g["pieces"],
            )
