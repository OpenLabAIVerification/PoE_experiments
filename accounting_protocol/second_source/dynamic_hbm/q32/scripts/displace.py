"""Honest calibration and held-out controlled displacement. See docs/timing.md."""

import argparse
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import pynvml as nv
import torch
from blake3 import blake3
from hbm32.engine import AUDIT, BULK, CHUNK, SCATTER, Engine, fixture
from hbm32.memory import Meter
from hbm32.placement import MappedImage

from kvproof.ledger import derive

MIB = 1 << 20
LEVELS = (100, 250, 500, 1024, 2048)
RATES = [BULK, SCATTER, CHUNK, AUDIT]
CHALLENGES = [BULK, SCATTER, AUDIT]


def now():
    return datetime.now(timezone.utc).isoformat()


def thermal(h):
    return [
        nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
        nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
        nv.nvmlDeviceGetPowerUsage(h),
        nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
    ]


def emit(f, row):
    print(json.dumps(row, separators=(",", ":"), sort_keys=True), file=f, flush=True)


def quantile(times, q):
    return int(sorted(times)[math.ceil(len(times) * q) - 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--layout", choices=("tail", "dispersed", "rates"), required=True)
    parser.add_argument("--mib", type=int, default=92 * 1024)
    parser.add_argument("--calibration", type=int, default=400)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20877)
    parser.add_argument("--gap-ms", type=float, default=30.0)
    args = parser.parse_args()
    rates = args.layout == "rates"
    levels = [] if rates else [n * MIB for n in LEVELS]
    if min(args.calibration, args.blocks, args.reps) <= 0 or args.gap_ms < 0:
        raise ValueError("invalid trial plan")
    rng = random.Random(args.seed)
    m = Meter()
    n = args.mib * MIB
    blind = blake3(b"q32 public timing fixture").digest()
    root = derive("q32/test-only", n.to_bytes(8, "little"))
    recipes = RATES if rates else CHALLENGES
    peer = None
    if not rates:
        uid = str(torch.cuda.get_device_properties(1).uuid)
        peer = nv.nvmlDeviceGetHandleByUUID("GPU-" + uid)
        if nv.nvmlDeviceGetMemoryInfo(peer, version=nv.nvmlMemory_v2).used > 256 * MIB:
            raise RuntimeError("expected an idle peer")
    if torch.cuda.mem_get_info()[0] < n + 220 * MIB:
        raise RuntimeError("insufficient free capacity")
    for h in [m.handle] + ([peer] if peer else []):
        if any(p.pid != os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(h)):
            raise RuntimeError("other compute process present")
    with (
        args.out.open("x") as f,
        MappedImage(n, levels, args.layout, allow_peer=not rates) as image,
    ):
        fixture(image.base, n)
        eng = Engine(n, blind, direct=image, max_records=AUDIT.records)
        flush = torch.empty(128 * MIB, device="cuda", dtype=torch.uint8)
        flush.zero_()
        torch.cuda.synchronize()
        kw = dict(
            type="plan",
            time=now(),
            info=m.info,
            args=vars(args) | dict(out=args.out.name),
            nbytes=n,
            segments=len(image.parts),
            root=root.hex(),
            blind=blind.hex(),
            levels=levels,
            header={r.label: r.header(n).hex() for r in recipes},
            peer_index=nv.nvmlDeviceGetIndex(peer) if peer else None,
            telemetry=["sm_MHz", "mem_MHz", "power_mW", "temp_C"],
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        emit(f, kw)
        print(now(), kw)
        start = time.perf_counter_ns()

        def trial(r, read, gap, **meta):
            if gap:
                flush.fill_(rng.randrange(256))
                torch.cuda.synchronize()
                time.sleep(gap / 1000)
            nonce = os.urandom(32)
            before = thermal(m.handle)
            now_ns = time.perf_counter_ns() - start
            result = eng.run(r, root, nonce, read=read)
            after = thermal(m.handle)
            row = dict(
                type="trial",
                label=r.label,
                nonce=nonce.hex(),
                read=read,
                t_ns=now_ns,
                gap_ms=gap,
                pre=before,
                post=after,
                **result,
                **meta,
            )
            emit(f, row)
            return result["elapsed_ns"]

        # Nonce-independent initialization and warm-up. Never reused as scored trials.
        for r in recipes:
            for read in [True, False] if rates else [False]:
                nonce = os.urandom(32)
                a = eng.run(r, root, nonce, read=read)
                b = eng.run(r, root, nonce, read=read, schedule=False)
                if a["answer"] != b["answer"]:
                    raise ValueError("scheduling changed the digest")
                if not read:
                    key = derive("q32/v1/reply", r.seed(n, root, nonce), blind)
                    if (
                        blake3(
                            eng.records[: r.records * 16].cpu().numpy(), key=key, max_threads=4
                        ).hexdigest()
                        != a["answer"]
                    ):
                        raise ValueError("hash mismatch")
        if rates:
            for gap in (10, 0):
                pairs = [(r, read) for r in recipes for read in (True, False)]
                for i in range(args.reps):
                    rng.shuffle(pairs)
                    for r, read in pairs:
                        trial(r, read, gap, phase="rates", block=i, target="local", mib=0)
                print(now(), "rates", gap, "complete")
        else:

            def group(loc, mib, block, reps, phase):
                where = image.relocate(loc, mib * MIB)
                torch.cuda.synchronize()
                if any(
                    p.pid != os.getpid()
                    for h in (m.handle, peer)
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
                ):
                    raise RuntimeError("another compute job appeared")
                free = torch.cuda.mem_get_info()[0]
                emit(
                    f,
                    dict(
                        type="placement",
                        location=where,
                        block=block,
                        target=loc,
                        mib=mib,
                        free=free,
                        peer_used=nv.nvmlDeviceGetMemoryInfo(peer, version=nv.nvmlMemory_v2).used,
                    ),
                )
                # Flush and wait, then discard a warmup of each recipe.
                for r in recipes:
                    trial(r, False, args.gap_ms, phase="warmup", block=block, target=loc, mib=mib)
                times = {r.label: [] for r in recipes}
                order = list(recipes)
                for i in range(reps):
                    rng.shuffle(order)
                    for r in order:
                        t = trial(
                            r, False, args.gap_ms, phase=phase, block=block, target=loc, mib=mib
                        )
                        times[r.label].append(t)
                return times

            calibration = group("local", 0, -1, args.calibration, "calibration")
            deadlines = {k: quantile(v, 0.99) for k, v in calibration.items()}
            emit(f, dict(type="deadlines", time=now(), deadlines=deadlines))
            print(now(), "frozen", deadlines)
            cells = [(name, s) for s in LEVELS for name in ("peer", "host")] + [("local", 0)] * 2
            for block in range(args.blocks):
                rng.shuffle(cells)
                t0 = time.monotonic()
                for loc, mib in cells:
                    group(loc, mib, block, args.reps, "heldout")
                print(now(), "block", block, "seconds", round(time.monotonic() - t0, 2))
            if image.relocate("local", 0) != {"local": n}:
                raise RuntimeError("failed to restore")
        emit(f, dict(type="complete", time=now(), seconds=(time.perf_counter_ns() - start) / 1e9))


if __name__ == "__main__":
    main()
