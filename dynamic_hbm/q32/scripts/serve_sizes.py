"""One high-demand replica with randomized placement of nested subsets of real KV."""

import argparse
import hashlib
import os
from contextlib import ExitStack
from time import perf_counter_ns, sleep
from unittest.mock import patch

import torch
from hbm32.engine import AUDIT, RECIPES
from hbm32.image import PRIVATE, RESULTS, ServingImage, read
from hbm32.kv_study import BLOCKS, KV_BYTES
from hbm32.materialize import reclaim
from hbm32.memory import Meter
from hbm32.online import Service, initialize, request_stream
from hbm32.routing import LABELS, SCOPES, attach
from hbm32.runner import Profile
from hbm32.scale import LEVELS, MIB, schedule
from serve_kv import KVBacking, save

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


class NestedKV(KVBacking):
    levels = LEVELS


class SizeService(Service):
    def begin(self, backing, pilot):
        self.mapping = backing.image
        if self.mapping.levels != {0, *LEVELS}:
            raise ValueError("unapproved set of page sizes")
        self.change = dict(schedule(pilot))
        self.buffer = ExitStack()
        self.current = 0
        self.observed = []

    def settle(self, event, accepted):
        super().settle(event, accepted)
        i = event["step"]
        if i not in self.change:
            return
        target = self.change.pop(i)
        size = target * MIB
        start = perf_counter_ns()
        changed = target != self.current
        if changed:
            self.buffer.close()
            locations = self.mapping.relocate("host" if target else "local", size)
        else:
            locations = self.mapping.inventory()
        mid = torch.cuda.mem_get_info()[0]
        if changed and target:
            self.buffer.enter_context(reclaim(size))
        free = torch.cuda.mem_get_info()[0]
        if changed and target and mid - free < size:
            raise ValueError("reclaimed buffer could not be verified")
        expected = {"local": KV_BYTES - size}
        if target:
            expected["host"] = size
        if locations != expected:
            raise ValueError("wrong physical allocation")
        self.current = target
        change = dict(
            after_cut=i,
            mib=target,
            relocated=changed,
            backing=locations,
            free_before_buffer=mid,
            free=free,
            elapsed_ns=perf_counter_ns() - start,
        )
        self.observed.append(change)
        print("phase", change)


def execute(pilot, replay, calibration, follow):
    name = "sizes_pilot" if pilot else "sizes"
    public, private = RESULTS / name, PRIVATE / name
    plan = (
        dict(name="compact", seed=9352, reps=1)
        if pilot
        else dict(name="extended", seed=8350, reps=32)
    )
    meter = Meter()
    profile = Profile(BLOCKS, 16, 128, 8192, False, True)
    if replay:
        if (public / "replay.json").exists() or read(private / "plan.json") != plan:
            raise ValueError("wrong requests or duplicate replay")
        if not follow and not (public / "record.json").exists():
            raise ValueError("original run missing")
        blind = (private / "blind.bin").read_bytes()
    else:
        if not pilot:
            path = RESULTS / "routed_limits.json"
            if (
                hashlib.sha256(path.read_bytes()).hexdigest() != calibration
                or read(path)["board"] != meter.info["device_index"]
            ):
                raise ValueError("unknown calibration or board")
            if (
                read(RESULTS / "sizes_pilot/record.json")["evidence"]
                != read(RESULTS / "sizes_pilot/replay.json")["evidence"]
            ):
                raise ValueError("unconfirmed pilot")
        public.mkdir()
        private.mkdir(mode=0o700)
        (private / "plan.json").write_bytes(encode(plan))
        blind = os.urandom(32)
    req = request_stream(**plan)
    meter.sample("context")
    backing = NestedKV()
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
                    pilot=pilot,
                    calibration=calibration,
                    phases=schedule(pilot),
                    physical_layer_order=permutation,
                ),
            )
        for key in LABELS:
            for t, tag in enumerate(SCOPES):
                out = img.engine.run(RECIPES[key], bytes(32), bytes([t]) + os.urandom(31))
                if out["scope"] != tag:
                    raise ValueError("routing mismatch")
        writer, state = initialize(img, req, profile, 128, blind)
        meter.sample("prepared", detail=True)
        torch.cuda.reset_peak_memory_stats()
        forced = {}
        if pilot:
            # Exercise each recipe after every pilot transition, including the final return.
            forced = {i + j + 1: key for i, _ in schedule(True) for j, key in enumerate(LABELS)}
        cls = Service if replay else SizeService
        sink = cls(
            img,
            writer,
            state,
            public=public,
            private=private,
            mode="random",
            replay=replay,
            forced=forced,
            follow=follow,
            verbose=True,
        )
        if not replay:
            sink.begin(backing, pilot)
        stats, _ = run_stream(llm, req, sink)
        row = meter.sample("served", detail=True)
        evidence = sink.verify_final()
        if stats["preemptions"] or stats["resumes"]:
            raise ValueError("preempted workload")
        if replay:
            if follow:
                for _ in range(1200):
                    if (public / "record.json").exists():
                        break
                    sleep(0.1)
            if read(public / "record.json")["evidence"] != evidence or not img.engine.rebuilt:
                raise ValueError("independent local service did not reproduce the experiment")
        else:
            if (
                sink.change
                or sink.current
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
            followed=follow,
            rebuilt_dynamic_table=replay,
        )
        path = public / ("replay.json" if replay else "record.json")
        # A concurrent replay must read a complete terminal record.
        temp = path.with_suffix(".pending")
        save(temp, result)
        temp.replace(path)
        print(evidence, stats)
    finally:
        if sink:
            sink.abort()
            if hasattr(sink, "buffer"):
                sink.buffer.close()
        if llm:
            close_llm(llm)
        backing.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--follow", action="store_true", help="replay an in-progress recording")
    p.add_argument("--calibration")
    args = p.parse_args()
    if args.follow and not args.replay:
        p.error("--follow requires --replay")
    if (args.pilot or args.replay) and args.calibration is not None:
        p.error("only the main placement study takes a calibration")
    execute(args.pilot, args.replay, args.calibration, args.follow)
