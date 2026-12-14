"""On the identical high-demand image compare all bytes with only KV and pad."""

import argparse
import hashlib
import json
import os
import random
import time

import pynvml as nv
import torch
from displace import emit, now, thermal
from hbm32.analysis import rank
from hbm32.engine import RECIPES
from hbm32.image import RESULTS
from hbm32.materialize import reclaim
from hbm32.memory import Meter
from hbm32.placement import PAGE, MappedImage
from hbm32.targeting import (
    BLOCKS,
    CALIBRATION,
    GAP_MS,
    LABELS,
    LEVELS,
    MIB,
    RATE_N,
    REPEATS,
    SCOPES,
    SEED,
    SHORTFALLS,
    authorize,
    bind_snapshot,
    diagnostic_trials,
    sources,
)


def run(name, out, original):
    report = out.with_name(out.stem + "_replay.json")
    if out.exists() or report.exists():
        raise FileExistsError(out)
    ref = authorize(name)
    if ref.status["receipt"] != original:
        raise ValueError("unapproved source")
    print("verified image", ref.status)
    m = Meter()

    def exclusive():
        if any(p.pid != os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(m.handle)):
            raise ValueError("separate timing device unavailable")

    exclusive()
    static_bytes = (ref.w.nbytes + ref.pad.nbytes + PAGE - 1) // PAGE * PAGE
    rng = random.Random(SEED)
    parts = [(a, b) for a in SCOPES for b in LABELS]
    with (
        MappedImage(static_bytes, [], "dispersed") as static,
        MappedImage(ref.kv.size, SHORTFALLS, "dispersed") as kv,
    ):
        engines = bind_snapshot(ref, static, kv)
        if static.inventory() != {"local": static_bytes} or kv.inventory() != {
            "local": ref.kv.size
        }:
            raise ValueError("unexpected memory tier")
        cache = torch.empty(128 * MIB, device="cuda", dtype=torch.uint8)
        cache.zero_()
        torch.cuda.synchronize()
        replay = []
        with out.open("x") as f:
            start = time.perf_counter_ns()
            emit(
                f,
                dict(
                    type="plan",
                    time=now(),
                    source=ref.status,
                    info=m.info,
                    files=sources(),
                    sizes={a: b.nbytes for a, b in engines.items()},
                    volumes={
                        a: {b: RECIPES[b].volume(e.nbytes) for b in LABELS}
                        for a, e in engines.items()
                    },
                    static_B=static_bytes,
                    kv_B=kv.nbytes,
                    segments=len(kv.parts),
                    gap_ms=GAP_MS,
                    rate_n=RATE_N,
                    calibration=CALIBRATION,
                    reps=REPEATS,
                    blocks=BLOCKS,
                    seed=SEED,
                    telemetry=["sm_MHz", "mem_MHz", "power_mW", "temp_C"],
                ),
            )

            def timed(scope, label, read, phase, block, size):
                cache.fill_(rng.randrange(256))
                torch.cuda.synchronize()
                time.sleep(GAP_MS / 1000)
                before = thermal(m.handle)
                nonce = os.urandom(32)
                t = time.perf_counter_ns() - start
                r = engines[scope].run(RECIPES[label], ref.root, nonce, read=read)
                after = thermal(m.handle)
                replay.append((scope, label, read, nonce, r.pop("answer")))
                # An unsealed control sink never goes into the public timing log.
                emit(
                    f,
                    dict(
                        type="trial",
                        label=label,
                        scope=scope,
                        phase=phase,
                        read=read,
                        block=block,
                        mib=size,
                        pre=before,
                        post=after,
                        t_ns=t,
                        nonce=nonce.hex(),
                        **r,
                    ),
                )
                return r["elapsed_ns"]

            rates = [(a, b, read) for a, b in parts for read in (False, True)]
            for rep in range(-1, RATE_N):
                rng.shuffle(rates)
                for a, b, read in rates:
                    timed(a, b, read, "pilot" if rep < 0 else "rates", rep, 0)
            print(now(), "rates complete")

            def group(size, block, reps, phase):
                exclusive()
                where = kv.relocate("host" if size else "local", size * MIB)
                before = torch.cuda.mem_get_info()[0]
                times = {a + "/" + b: [] for a, b in parts}
                with reclaim(size * MIB):
                    after = torch.cuda.mem_get_info()[0]
                    if before - after < size * MIB:
                        raise ValueError("no reclaim")
                    emit(
                        f,
                        dict(
                            type="placement",
                            location=where,
                            block=block,
                            mib=size,
                            free=before,
                            free_reclaimed=after,
                        ),
                    )
                    for a, b in parts:
                        timed(a, b, False, "warmup", block, size)
                    order = list(parts)
                    for _ in range(reps):
                        rng.shuffle(order)
                        for a, b in order:
                            times[a + "/" + b].append(timed(a, b, False, phase, block, size))
                exclusive()
                return times

            calibration = group(0, -1, CALIBRATION, "calibration")
            limits = {k: rank(v) for k, v in calibration.items()}
            emit(f, dict(type="deadlines", time=now(), limits=limits))
            print(now(), "locked", limits)
            order = [0, *LEVELS]
            for i in range(BLOCKS):
                rng.shuffle(order)
                for size in order:
                    group(size, i, REPEATS, "heldout")
                print(now(), "completed block", i + 1)
            if kv.relocate("local", 0) != {"local": kv.nbytes}:
                raise ValueError("incomplete restoration")
            emit(
                f, dict(type="complete", time=now(), seconds=(time.perf_counter_ns() - start) / 1e9)
            )
        # Change scheduling and restore every byte to the local device.
        t0 = time.monotonic()
        for i, (a, b, read, nonce, digest) in enumerate(replay):
            r = engines[a].run(RECIPES[b], ref.root, nonce, read=read, schedule=False)
            if r["answer"] != digest:
                raise ValueError("all-local replay mismatch at " + str(i))
        verification_s = time.monotonic() - t0
        with out.open("rb") as f:
            selected = diagnostic_trials(json.loads(row) for row in f)
        sealed = hashlib.sha256()
        for i in selected:
            if replay[i][2]:
                raise ValueError("read control in sparse selection")
            sealed.update(bytes.fromhex(replay[i][4]))
        validation = dict(
            sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            matches=len(replay),
            seconds=verification_s,
            selected_count=len(selected),
            selected_sha256=sealed.hexdigest(),
            read_controls=sum(t[2] for t in replay),
            verification="all-local, same indexed access, static lanes",
        )
        with report.open("x") as f:
            json.dump(validation, f, indent=2, allow_nan=False)
            f.write("\n")
        print(validation)
        engines.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="kv_service")
    p.add_argument("--receipt", required=True)
    opt = p.parse_args()
    run(opt.source, RESULTS / "scope.jsonl", opt.receipt)
