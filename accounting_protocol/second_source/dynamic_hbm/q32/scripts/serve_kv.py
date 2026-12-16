"""Evaluate device-only and mixed KV placement on real inference and random probes."""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch

import torch
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage
from hbm32.kv_study import BLOCKS, BYTES, KV_BYTES, phases
from hbm32.materialize import reclaim
from hbm32.memory import Meter
from hbm32.online import Service, initialize, prewarm, request_stream
from hbm32.placement import MappedImage
from hbm32.runner import Profile

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


class KVBacking:
    """Supply only this process's fresh KV allocation to vLLM's normal view builder."""

    image = None
    levels = (BYTES,)

    def allocate(self, config, device, layout, kernel_block_sizes=None):
        from vllm.v1.worker import utils

        if not config.kv_cache_tensors:
            return {}
        if config.num_blocks != BLOCKS:
            # vLLM may use a short-lived warm-up allocation while sizing the model.
            return utils.allocate_kv_cache(config, device, layout, kernel_block_sizes)
        if (
            self.image is not None
            or len(config.kv_cache_groups) != 1
            or {int(t.size) for t in config.kv_cache_tensors} != {KV_BYTES}
            or len(config.kv_cache_groups[0].layer_names) != 64
        ):
            raise ValueError("unrecognized large allocation profile")
        # No copying into a PyTorch storage. The mapping is kept alive through
        # model shutdown. The first page always has local physical backing.
        self.image = MappedImage(KV_BYTES, self.levels, "dispersed")
        self.__cuda_array_interface__ = dict(
            shape=(KV_BYTES,),
            typestr="|i1",
            data=(self.image.base, False),
            version=3,
            strides=None,
            stream=None,
        )
        buf = torch.as_tensor(self, device=device)
        if (
            buf.data_ptr() != self.image.base
            or buf.nbytes != KV_BYTES
            or buf.dtype != torch.int8
            or not buf.is_cuda
            or buf.untyped_storage().nbytes() != KV_BYTES
        ):
            raise ValueError("CUDA mapping was copied or reinterpreted")
        buf.zero_()
        torch.cuda.synchronize()
        caches = {}
        group = config.kv_cache_groups[0]
        size = kernel_block_sizes[0] if kernel_block_sizes else None
        for t in config.kv_cache_tensors:
            spec = group.kv_cache_spec
            if isinstance(spec, utils.UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[t.layers[0]]
            views = utils.create_kv_cache_views(
                buf, spec, BLOCKS, layout, t, kernel_block_size=size
            )
            caches.update(zip(t.layers, views, strict=True))
        if set(caches) != set(group.layer_names):
            raise ValueError("missing layer")
        print("allocated real KV", self.image.inventory(), len(caches))
        return caches

    def verify(self, serving):
        image = self.image
        layers = serving.native
        if (
            image is None
            or len(layers) != 64
            or serving.profile["kv"] != KV_BYTES
            or any(
                t.untyped_storage().data_ptr() != image.base
                or not t.is_contiguous()
                or t.nbytes != KV_BYTES // 64
                for t in layers
            )
        ):
            raise ValueError("wrong vLLM backing")
        offsets = [t.data_ptr() - image.base for t in layers]
        if sorted(offsets) != list(range(0, KV_BYTES, KV_BYTES // 64)):
            raise ValueError("not a partition")
        return [v // (KV_BYTES // 64) for v in offsets]

    def close(self):
        if self.image:
            self.image.close()


class MixedService(Service):
    def begin(self, backing, pilot):
        self.mapping = backing.image
        self.change = dict(phases(pilot))
        self.footprint = ExitStack()
        self.where = "local"
        self.observed = []

    def settle(self, event, accepted):
        super().settle(event, accepted)
        i = event["step"]
        if i not in self.change:
            return
        target = self.change.pop(i)
        start = perf_counter_ns()
        changed = target != self.where
        if changed:
            if self.where == "host":
                self.footprint.close()
            locations = self.mapping.relocate(target, BYTES if target == "host" else 0)
        else:
            locations = self.mapping.inventory()
        mid = torch.cuda.mem_get_info()[0]
        if changed and target == "host":
            self.footprint.enter_context(reclaim(BYTES))
        end_free = torch.cuda.mem_get_info()[0]
        if changed and target == "host" and mid - end_free < BYTES:
            raise ValueError("unavailable capacity")
        if locations != (
            {"local": KV_BYTES - BYTES, "host": BYTES} if target == "host" else {"local": KV_BYTES}
        ):
            raise ValueError("backing verification")
        self.where = target
        change = dict(
            after_cut=i,
            condition=target,
            relocated=changed,
            backing=locations,
            free_before_buffer=mid,
            free=end_free,
            elapsed_ns=perf_counter_ns() - start,
        )
        self.observed.append(change)
        print("phase", change)


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--calibration", help="SHA-256 of extended_limits.json")
    parser.add_argument("--name", help="unused run directory")
    args = parser.parse_args()
    if not args.pilot:
        study = (RESULTS / "extended_limits.json").read_bytes()
        if hashlib.sha256(study).hexdigest() != args.calibration:
            raise ValueError("calibration")
    name = args.name or ("kv_trial" if args.pilot else "kv_service")
    if not name.isidentifier():
        raise ValueError("invalid name")
    public, private = RESULTS / name, PRIVATE / name
    public.mkdir()
    private.mkdir(mode=0o700)
    plan = (
        dict(name="compact", seed=9352, reps=1)
        if args.pilot
        else dict(name="extended", seed=8350, reps=32)
    )
    (private / "plan.json").write_bytes(encode(plan))
    req = request_stream(**plan)
    profile = Profile(BLOCKS, 16, 128, 8192, False, True)
    m = Meter()
    m.sample("context")
    backing = KVBacking()
    llm = sink = None
    try:
        # Only the single-device eager model runner in this process uses this allocation.
        from vllm.v1.worker import gpu_model_runner as worker

        with patch.object(worker, "allocate_kv_cache", backing.allocate):
            llm = profile.open()
        m.sample("new_llm", detail=True)
        torch.cuda.empty_cache()
        blind = os.urandom(32)
        img = ServingImage(llm, blind, 48, max_records=AUDIT.records, verify_weights=True)
        permutation = backing.verify(img)
        if backing.image.inventory() != {"local": KV_BYTES}:
            raise ValueError("initial placement")
        prewarm(img)
        writer, state = initialize(img, req, profile, 128, blind)
        m.sample("prepared", detail=True)
        torch.cuda.reset_peak_memory_stats()
        forced = {66: "chunk_c2", 68: "bulk", 70: "scatter", 193: "bulk"} if args.pilot else {}
        save(
            public / "placements.json",
            dict(
                pilot=args.pilot,
                calibration=args.calibration,
                phases=phases(args.pilot),
                physical_layer_order=permutation,
            ),
        )
        sink = MixedService(
            img,
            writer,
            state,
            public=public,
            private=private,
            mode="random",
            forced=forced,
            verbose=True,
        )
        sink.begin(backing, args.pilot)
        stats, _ = run_stream(llm, req, sink)
        row = m.sample("served", detail=True)
        evidence = sink.verify_final()
        if (
            stats["resumes"]
            or stats["preemptions"]
            or sink.where != "local"
            or sink.change
            or backing.verify(img) != permutation
            or backing.image.inventory() != {"local": KV_BYTES}
        ):
            raise ValueError("wrong terminal state")
        save(public / "observed.json", sink.observed)
        (public / "service_times.json").write_bytes(encode(sink.times) + b"\n")
        out = dict(
            info=m.info,
            evidence=evidence,
            run=stats,
            setup_s=img.costs,
            series=m.series,
            cuda_gap=row["capacity"] - img.profile["total"],
            nvml_gap=row["nvml_total"] - img.profile["total"],
        )
        save(public / "record.json", out)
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
    main()
