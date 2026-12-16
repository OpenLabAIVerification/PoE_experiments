"""Audit the extra bytes held between prefills on the larger vLLM profile."""

import argparse
import hashlib
import json
import os
from statistics import median

import torch
from hbm32.elastic import ElasticService
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage
from hbm32.memory import Meter
from hbm32.online import initialize, prewarm
from hbm32.runner import MiB, Profile, demand

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--pad", type=int, default=2800)
    parser.add_argument("--extra", type=int, default=240)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--eager", action="store_true")
    a = parser.parse_args()
    public = RESULTS / a.name
    private = PRIVATE / a.name
    if public.parent != RESULTS or a.pairs < 1 or a.extra <= 0:
        raise ValueError("use a new name and positive counts")
    file = public / ("replay.json" if a.replay else "pairs.json")
    if not a.replay:
        public.mkdir()
        private.mkdir(mode=0o700)
    elif file.exists():
        raise FileExistsError(file)
    profile = Profile(graph=not a.eager)
    meter = Meter()
    meter.sample("context")
    llm = profile.open()
    pairs = []
    try:
        torch.cuda.empty_cache()
        img = ServingImage(llm, os.urandom(32), a.pad, max_records=AUDIT.records)
        prewarm(img)
        real = meter.sample("setup", detail=True)
        gap = real["capacity"] - img.profile["total"]
        for i in range(a.pairs):
            order = ["static", "elastic"] if i % 2 == 0 else ["elastic", "static"]
            pair = dict(pair=i, order=order)
            match = None
            requests = demand("map", 8084 + i)
            for tag in order:
                loc = f"{i}_{tag}"
                out = public / loc
                pid = private / loc
                if not llm.reset_prefix_cache():
                    raise RuntimeError("reset failed")
                if not a.replay:
                    out.mkdir()
                    pid.mkdir(mode=0o700)
                    blind = os.urandom(32)
                else:
                    blind = (pid / "blind.bin").read_bytes()
                img.profile.update(
                    elastic_bytes=(a.extra * MiB if tag == "elastic" else 0), policy="after-two-v1"
                )
                img.engine.blind = blind
                img.initialize()
                torch.cuda.empty_cache()
                writer, state = initialize(img, requests, profile, 32, blind)
                # The first pair has three explicit extension checks. Keep
                # them separate from the rest of the random schedule.
                fixed = {3: "bulk", 4: "scatter", 5: "chunk_c2"} if i == 0 else {}
                svc = ElasticService(
                    img,
                    writer,
                    state,
                    public=out,
                    private=pid,
                    mode="random",
                    forced=fixed,
                    replay=a.replay,
                )
                try:
                    torch.cuda.reset_peak_memory_stats()
                    with svc.installed():
                        stats, answers = run_stream(llm, requests, svc)
                    row = meter.sample(loc, detail=True)
                    evidence = svc.verify_final()
                    report = svc.report()
                    h = hashlib.sha256(encode(answers)).digest()
                    if match is not None and h != match:
                        raise ValueError("token change")
                    match = h
                    if a.replay:
                        old = json.loads((public / "pairs.json").read_bytes())["pairs"][i][tag]
                        if old["evidence"] != evidence or [
                            (r["first"], r["last"]) for r in old["intervals"]
                        ] != [(r["first"], r["last"]) for r in report["intervals"]]:
                            raise ValueError("replay disagreement")
                    else:
                        (out / "service_times.json").write_bytes(encode(svc.times) + b"\n")
                    pair[tag] = dict(
                        **report,
                        service_s=stats["seconds"],
                        outputs=stats["outputs"],
                        evidence=evidence,
                        peak_reserved=row["peak_reserved"],
                        mean_gap=gap - report["extra_mean_B"],
                    )
                    print(
                        loc,
                        stats["seconds"],
                        "held",
                        report["held_fraction"],
                        "answers while holding",
                        report["extended_answers"],
                    )
                finally:
                    svc.abort()
            pair["outputs_match"] = True
            pair["loss_pct"] = 100 * (
                1 - pair["static"]["service_s"] / pair["elastic"]["service_s"]
            )
            pairs.append(pair)
            result = dict(
                profile=profile.json(),
                gap=gap,
                info=meter.info,
                pairs=pairs,
                median_loss_pct=median(d["loss_pct"] for d in pairs),
                timed_replay=a.replay,
            )
            file.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        close_llm(llm)


if __name__ == "__main__":
    main()
