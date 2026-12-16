"""Exercise an asynchronous witness and four-layer pauses on the real worker."""

import argparse
import gc
import json
import os
from time import perf_counter
from unittest.mock import patch

import torch
from hbm32.door import Gate
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage, read
from hbm32.kv_study import BLOCKS
from hbm32.layer_clock import LAW
from hbm32.layer_service import LayerRecorder, LayerService
from hbm32.memory import Meter
from hbm32.online import Window, initialize, prewarm, request_stream
from hbm32.runner import Profile, demand

from kvproof import record
from kvproof.serve import close_llm, run_stream


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare(llm, blind):
    image = ServingImage(llm, blind, 48, max_records=AUDIT.records, verify_weights=True)
    prewarm(image)
    gate = Gate(image.engine)
    try:
        gate.layer(1, 0)
    finally:
        gate.close()
    return image.profile


def run_test(
    llm, req, profile, blind, meter, public, private, replay, reach=False, window_start=None
):
    torch.cuda.empty_cache()
    layout = prepare(llm, blind)
    gc.collect()
    torch.cuda.empty_cache()
    run_stream(llm, demand("tight"), lean_baseline=True)
    if not llm.reset_prefix_cache():
        raise ValueError("unclosed warmup")
    gc.collect()
    torch.cuda.empty_cache()
    start = perf_counter()
    img = ServingImage(llm, blind, 48, max_records=AUDIT.records)
    if img.profile != layout:
        raise ValueError("changed layout across warmup")
    img.profile["layer_law"] = LAW
    prewarm(img)
    writer, state = initialize(img, req, profile, 128, blind)
    meter.sample("prepared", detail=True)
    torch.cuda.reset_peak_memory_stats()
    sink = LayerService(img, writer, state, public=public, private=private, replay=replay)
    setup = perf_counter() - start
    try:
        if window_start is not None:
            if not replay or window_start < 0 or window_start + 128 >= len(sink.rx.cuts) - 1:
                raise ValueError("need a complete replay interval before the final release")
            sink.capture = Window(private / f"window-{window_start}", window_start, 128)
            save(sink.capture.path / "plan.json", read(private / "plan.json"))
            if window_start == 0:
                sink.capture.anchor(state, img)
        if reach:
            if not replay:
                raise ValueError("read diagnostic requires private replay")
            from hbm32.layer_hits import Diagnostics

            sink.diagnostics = Diagnostics(img)
        with patch.object(record, "Recorder", LayerRecorder):
            stats, answers = run_stream(llm, req, sink)
        row = meter.sample("served", detail=True)
        start = perf_counter()
        evidence = sink.verify_final()
        final_time = perf_counter() - start
        if stats["preemptions"] or stats["resumes"] or stats["events"] != evidence["steps"]:
            raise ValueError("unexpected workload")
        if replay:
            if read(public / "record.json")["evidence"] != evidence:
                raise ValueError("mismatch on replay")
            if (public / "replay.json").exists():
                if (
                    read(public / "diagnostic.json") != sink.diagnostic()
                    or read(public / "replay.json")["evidence"] != evidence
                ):
                    raise ValueError("different result on repeat replay")
            else:
                save(public / "diagnostic.json", sink.diagnostic())
        data = dict(
            info=meter.info,
            evidence=evidence,
            run=stats,
            setup_s=img.costs,
            private_transition_log_bytes=(private / "updates.bin").stat().st_size,
            initialize_s=setup,
            final_check_s=final_time,
            series=meter.series,
            cuda_gap=row["capacity"] - img.profile["total"],
            nvml_gap=row["nvml_total"] - img.profile["total"],
        )
        if replay and reach:
            save(
                public / "reach.json", sink.diagnostics.result(evidence, meter.info["device_index"])
            )
        if not replay or not (public / "replay.json").exists():
            save(public / ("replay.json" if replay else "record.json"), data)
        print(evidence, stats)
        return stats, answers
    finally:
        sink.abort()


def execute(pilot, replay, reach=False, window_start=None):
    name = "layers_pilot" if pilot else "layers"
    public, private = RESULTS / name, PRIVATE / name
    plan = (
        dict(name="compact", seed=9352, reps=1)
        if pilot
        else dict(name="extended", seed=8350, reps=32)
    )
    profile = Profile(BLOCKS, 16, 128, 8192, False, True)
    if window_start is not None and (not replay or window_start < 0 or window_start % 128):
        raise ValueError("choose a 128-step boundary during private replay")
    if reach and (not replay or (public / "reach.json").exists()):
        raise ValueError("read diagnostic requires a recorded run and fresh output")
    if replay:
        if (
            ((public / "replay.json").exists() and not reach and window_start is None)
            or read(private / "plan.json") != plan
            or not (public / "record.json").exists()
        ):
            raise ValueError("missing origin or duplicate replay")
        blind = (private / "blind.bin").read_bytes()
    else:
        if not pilot:
            path = RESULTS / "layers_pilot"
            if read(path / "record.json")["evidence"] != read(path / "replay.json")[
                "evidence"
            ] or not any(
                r["distinct_new"] and r["distinct_old"]
                for r in read(path / "diagnostic.json")["splits"]
            ):
                raise ValueError("pilot did not resolve an interior pause")
        public.mkdir()
        private.mkdir(mode=0o700)
        save(private / "plan.json", plan)
        blind = os.urandom(32)
    req = request_stream(**plan)
    meter = Meter()
    meter.sample("context")
    llm = profile.open()
    try:
        meter.sample("new_llm", detail=True)
        stats, answers = run_test(
            llm, req, profile, blind, meter, public, private, replay, reach, window_start
        )
        if not replay and not pilot:
            if not llm.reset_prefix_cache():
                raise ValueError("prefix state")
            gc.collect()
            torch.cuda.empty_cache()
            meter.sample("released", detail=True)
            print("begin bare baseline")
            bare, reference = run_stream(llm, req, lean_baseline=True)
            if answers != reference or stats["outputs"] != bare["outputs"]:
                raise ValueError("online outputs differ from bare")
            comparison = dict(
                order=["online", "bare"],
                outputs_match=True,
                online=stats,
                bare=bare,
                device=meter.info["device_index"],
                loss_pct=100 * (1 - bare["seconds"] / stats["seconds"]),
                released=meter.series[-1],
            )
            save(public / "comparison.json", comparison)
            print("bare", bare, "loss", comparison["loss_pct"])
    finally:
        close_llm(llm)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--window-start", type=int, help="retain one private replay window at this boundary"
    )
    p.add_argument(
        "--reach", action="store_true", help="measure scheduled KV reads during private replay"
    )
    args = p.parse_args()
    execute(args.pilot, args.replay, args.reach, args.window_start)
