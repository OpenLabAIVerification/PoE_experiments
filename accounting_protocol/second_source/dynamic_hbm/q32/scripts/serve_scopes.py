"""Interleave witness-selected scopes in a real, high-demand serving stream."""

import argparse
import hashlib
import os
from unittest.mock import patch

import torch
from hbm32.engine import AUDIT, RECIPES
from hbm32.image import PRIVATE, RESULTS, ServingImage, read
from hbm32.kv_study import BLOCKS, KV_BYTES
from hbm32.memory import Meter
from hbm32.online import Service, initialize, request_stream
from hbm32.routing import LABELS, attach, schedule
from hbm32.runner import Profile
from serve_kv import KVBacking, MixedService, save

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


def execute(mode, replay, calibration):
    ref = mode == "reference"
    name = "routed_" + mode
    public, private = RESULTS / name, PRIVATE / name
    plan = dict(name="extended", seed=8350, reps=32)
    profile = Profile(BLOCKS, 16, 128, 8192, False, True)
    if replay:
        if (public / "replay.json").exists() or read(private / "plan.json") != plan:
            raise ValueError("unexpected workload or duplicate replay")
        original = read(public / "record.json")
        blind = (private / "blind.bin").read_bytes()
    else:
        if not ref:
            pin = (RESULTS / "routed_limits.json").read_bytes()
            if hashlib.sha256(pin).hexdigest() != calibration:
                raise ValueError("unknown calibration")
        elif calibration is not None:
            raise ValueError("reference cannot use calibration")
        public.mkdir()
        private.mkdir(mode=0o700)
        (private / "plan.json").write_bytes(encode(plan))
        blind = os.urandom(32)
    req = request_stream(**plan)
    meter = Meter()
    meter.sample("context")
    backing = KVBacking()
    llm = sink = None
    try:
        if replay:
            llm = profile.open()
        else:
            from vllm.v1.worker import gpu_model_runner as worker

            with patch.object(worker, "allocate_kv_cache", backing.allocate):
                llm = profile.open()
        meter.sample("new_llm", detail=True)
        torch.cuda.empty_cache()
        img = ServingImage(llm, blind, 48, max_records=AUDIT.records, verify_weights=True)
        attach(img, rebuild=replay)
        if not replay:
            permutation = backing.verify(img)
            if backing.image.inventory() != {"local": KV_BYTES}:
                raise ValueError("non-local start")
            save(
                public / "placements.json",
                dict(
                    reference=ref,
                    calibration=calibration,
                    phases=schedule(ref),
                    physical_layer_order=permutation,
                ),
            )
        # Both routes, every recipe. No forced queries in the experiment.
        for key in LABELS:
            for t, tag in enumerate(("joint", "dynamic")):
                out = img.engine.run(RECIPES[key], bytes(32), bytes([t]) + os.urandom(31))
                if out["scope"] != tag:
                    raise ValueError("routing mismatch")
        writer, state = initialize(img, req, profile, 128, blind)
        meter.sample("prepared", detail=True)
        torch.cuda.reset_peak_memory_stats()
        cls = Service if replay else MixedService
        sink = cls(
            img,
            writer,
            state,
            public=public,
            private=private,
            mode="random",
            replay=replay,
            verbose=True,
        )
        if not replay:
            sink.begin(backing, False)
            sink.change = dict(schedule(ref))
        stats, _ = run_stream(llm, req, sink)
        row = meter.sample("served", detail=True)
        evidence = sink.verify_final()
        if stats["preemptions"] or stats["resumes"]:
            raise ValueError("preempted workload")
        if replay:
            if original["evidence"] != evidence or not img.engine.rebuilt:
                raise ValueError("replay did not reproduce the experiment")
        else:
            if (
                sink.change
                or sink.where != "local"
                or backing.verify(img) != permutation
                or backing.image.inventory() != {"local": KV_BYTES}
            ):
                raise ValueError("incomplete schedule or wrong terminal state")
            save(public / "observed.json", sink.observed)
            (public / "service_times.json").write_bytes(encode(sink.times) + b"\n")
        result = dict(
            info=meter.info,
            evidence=evidence,
            run=stats,
            setup_s=img.costs,
            series=meter.series,
            cuda_gap=row["capacity"] - img.profile["total"],
            nvml_gap=row["nvml_total"] - img.profile["total"],
            rebuilt_dynamic_table=replay,
        )
        save(public / ("replay.json" if replay else "record.json"), result)
        print(evidence, stats)
    finally:
        if sink:
            sink.abort()
            if hasattr(sink, "footprint"):
                sink.footprint.close()
        if llm:
            close_llm(llm)
        backing.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=("reference", "placement"))
    p.add_argument("--replay", action="store_true")
    p.add_argument("--calibration")
    args = p.parse_args()
    execute(args.study, args.replay, args.calibration)
