"""Trace selected sparse replies, preserving only per-query aggregate byte counts."""

import hashlib
import json

import numpy as np
from hbm32.engine import RECIPES
from hbm32.footprint import Footprint
from hbm32.image import RESULTS, read
from hbm32.kv_study import BYTES, KV_BYTES
from hbm32.placement import PAGE, MappedImage, granules
from hbm32.targeting import SHORTFALLS, authorize, bind_snapshot, diagnostic_trials


def run(root):
    outfile = root / "footprints.json"
    if outfile.exists():
        raise FileExistsError(outfile)
    raw = (root / "scope.jsonl").read_bytes()
    audited = read(root / "scope_replay.json")
    if hashlib.sha256(raw).hexdigest() != audited["sha256"]:
        raise ValueError("unapproved timing source")
    rows = [json.loads(v) for v in raw.splitlines()]
    status = rows[0]["source"]
    ref = authorize(status["name"])
    if json.loads(json.dumps(ref.status)) != status:
        raise ValueError("unmatched image")
    chosen = diagnostic_trials(rows)
    trials = [r for r in rows if r["type"] == "trial"]
    marked = np.zeros(KV_BYTES // PAGE, dtype=bool)
    for offset, size, rank in granules(KV_BYTES, SHORTFALLS, "dispersed"):
        if 0 < rank <= BYTES:
            marked[offset // PAGE : (offset + size) // PAGE] = True
    if marked.sum() * PAGE != BYTES:
        raise ValueError("wrong displacement")
    static_bytes = (ref.w.nbytes + ref.pad.nbytes + PAGE - 1) // PAGE * PAGE
    sealed = hashlib.sha256()
    summaries = []
    cells = {}
    with (
        MappedImage(static_bytes, [], "dispersed") as static,
        MappedImage(KV_BYTES, [], "dispersed") as kv,
    ):
        engines = bind_snapshot(ref, static, kv)
        if kv.inventory() != {"local": KV_BYTES} or static.inventory() != {"local": static_bytes}:
            raise ValueError("not fully local")
        for i in chosen:
            r = trials[i]
            name = r["scope"]
            key = name, r["label"]
            recipe = RECIPES[r["label"]]
            engine = engines[name]
            if key not in cells:
                cells[key] = Footprint(
                    engine.nbytes,
                    ref.image["big"] if name == "joint" else 0,
                    ref.live,
                    ref.untouched,
                    marked,
                    recipe,
                )
            response = engine.run(
                recipe, ref.root, bytes.fromhex(r["nonce"]), schedule=False, trace=True
            )
            sealed.update(bytes.fromhex(response["answer"]))
            measurements = cells[key].add(response["indices"])
            del response
            summaries.append(
                dict(trial=i, block=r["block"], scope=name, recipe=r["label"], **measurements)
            )
            if len(summaries) % 4 == 0:
                print("traced sparse replies", len(summaries))
        engines.clear()
    if (
        sealed.hexdigest() != audited["selected_sha256"]
        or len(summaries) != audited["selected_count"]
    ):
        raise ValueError("traced answers differ from timed replies")
    data = dict(
        source=audited["sha256"],
        matched=sealed.hexdigest(),
        selected_B=BYTES,
        trials=summaries,
    )
    with outfile.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    run(RESULTS)
