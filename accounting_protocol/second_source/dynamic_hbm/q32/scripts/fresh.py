"""High-demand paired service with a bounded latest-write opening, no saved replay."""

import argparse
import gc
import hashlib
import json
import os
from array import array
from time import perf_counter

import torch
from hbm32.destinations import Destinations
from hbm32.engine import AUDIT
from hbm32.image import PRIVATE, RESULTS, ServingImage
from hbm32.memory import Meter
from hbm32.online import Service, initialize, prewarm, request_stream
from hbm32.runner import ROW, WEIGHT_BYTES, Profile, demand
from hbm32.service import NS
from hbm32.spot import Fresh, pin
from hbm32.witness import INDEX_MODE, Record
from live import Retain

from kvproof.ledger import encode
from kvproof.serve import close_llm, run_stream


def average(rows, record, capacity):
    """Finite evaluation statistic. Count active tokens at the preceding cut."""
    cuts = record.cuts
    if len(rows) != len(cuts) or rows[-1] or max(rows) > 127488:
        raise ValueError("unmatched live counts")
    seconds = 1800
    start = cuts[0]["received_ns"]
    end = start + seconds * NS
    if cuts[-1]["received_ns"] < end:
        raise ValueError("too short")
    count = 0
    above = 0
    denom = capacity - WEIGHT_BYTES
    for i, c in enumerate(cuts[1:]):
        lo = cuts[i]["received_ns"]
        if lo >= end:
            break
        volume = rows[i] * ROW
        dt = min(end, c["received_ns"]) - lo
        count += volume * dt
        if volume * 10 >= denom * 7:
            above += dt
    return dict(
        seconds=seconds,
        active_B=count / (end - start),
        nonweight_B=denom,
        fraction_active=count / ((end - start) * denom),
        fraction_time_above_70=above / (end - start),
    )


class FreshRetain(Retain):
    warmup = Fresh.warmup

    def __init__(self, img, state, dest):
        super().__init__(img, state, dest, history=True)
        self.index = Destinations()
        self.headcounts = array("I", [0])
        self.state.on_commit = self.append

    def append(self, step, prior, root, batch, aux):
        self.recent.append(step, prior, root, batch, aux)
        self.index.append(step, batch)
        # One scalar for evaluation only. Never record request or slot histories.
        self.headcounts.append(sum(a.computed for a in self.state.active.values()))

    def step_digest(self, i):
        return self.index.get(i)

    def __call__(self, i, root, label, nonce, digest, scheduled, draw):
        try:
            super().__call__(i, root, label, nonce, digest, scheduled, draw)
        except ValueError as exc:
            # Keep the first sample, including failures. No later draw may replace it.
            if str(exc) not in {
                "the issued query had no first-layer candidates",
                "first read does not target a written layer-zero row",
                "no retained source for this sample",
            }:
                raise
            self.stats = dict(step=i, receipt_id=self.queries - 1, failed=str(exc))
            print("retention failure", self.stats)

    def additional(self, i):
        self.last, w = self.index.witness(i)
        return [("destinations", w)]

    def expected_files(self, packet):
        if self.last != packet.last:
            raise ValueError("witness and prover disagree on ordered index")
        return ["destinations.bin"]


def dump(path, d):
    with path.open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


def leg(llm, req, profile, meter, public, private, tag):
    if not llm.reset_prefix_cache():
        raise ValueError("prefix reset")
    gc.collect()
    torch.cuda.empty_cache()
    start = perf_counter()
    sink = keep = None
    try:
        if tag == "online":
            blind = os.urandom(32)
            img = ServingImage(
                llm, blind, 48, max_records=AUDIT.records, challenge_order=Fresh.order
            )
            img.profile["destination_index"] = Fresh.destinations
            prewarm(img)
            writer, state = initialize(img, req, profile, Fresh.window, blind)
            keep = FreshRetain(img, state, private)
            sink = Service(
                img,
                writer,
                state,
                public=public,
                private=private,
                mode=INDEX_MODE,
                save_journal=False,
                observe=keep,
                verbose=True,
            )
        init = perf_counter() - start
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        print("enter", tag, "initialization", init, "allocated", allocated)
        stats, generated = run_stream(llm, req, sink, lean_baseline=sink is None)
        print("finish", tag, stats["seconds"], stats["outputs"])
        row = meter.sample(tag, detail=True)
        out = dict(
            seconds=stats["seconds"],
            outputs=stats["outputs"],
            initialize_s=init,
            preallocated_B=allocated,
            rate=stats["outputs"] / stats["seconds"],
            free=row["free"],
        )
        if sink:
            t = perf_counter()
            evidence = sink.verify_final()
            out["final_check_s"] = perf_counter() - t
            if keep.queries != evidence["answers"] or stats["preemptions"] or stats["resumes"]:
                raise ValueError("incomplete or unsupported run")
            out["evidence"] = evidence
            (public / "service_times.json").write_bytes(encode(sink.times) + b"\n")
            sha = None
            if keep.stats is None:
                keep.stats = dict(failed="no qualifying receipt")
            else:
                sha = pin(public, public / "packet.json", fresh=True)
                packet = Fresh(public / "packet.json", sha)
                if "failed" not in keep.stats:
                    keep.verify(packet)
                elif keep.stats["receipt_id"] != packet.query()["id"]:
                    raise ValueError("incorrectly selected failed sample")
            util = average(keep.headcounts, Record(public / "witness.jsonl"), row["capacity"])
            report = dict(
                info=meter.info,
                evidence=evidence,
                run=stats,
                setup_s=img.costs,
                series=meter.series,
                cuda_gap=row["capacity"] - img.profile["total"],
                nvml_gap=row["nvml_total"] - img.profile["total"],
                retention=keep.stats,
                destinations=keep.index.summary(),
                evaluation=util,
                diagnostic_counts_B=len(keep.headcounts) * keep.headcounts.itemsize,
            )
            dump(public / "record.json", report)
            print("first receipt", sha, util)
        dump(public / (tag + "_time.json"), out)
        return out, hashlib.sha256(encode(generated)).digest()
    finally:
        if sink:
            sink.abort()
        if keep:
            keep.index.close()
            keep.state.on_commit = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("order", choices=("base", "online"))
    parser.add_argument(
        "--resume-second",
        action="store_true",
        help="only after losing a second leg, on the same board",
    )
    a = parser.parse_args()
    tag = "fresh" if a.order == "online" else "fresh_reverse"
    public, private = RESULTS / tag, PRIVATE / tag
    if not a.resume_second:
        public.mkdir()
        private.mkdir(mode=0o700)
    elif (public / "pair.json").exists() or not (public / (a.order + "_time.json")).exists():
        raise ValueError("no complete first leg to resume")
    m = Meter()
    m.sample("context")
    profile = Profile(7968, 16, 128, 8192, False, True)
    req = request_stream("extended", seed=8350, reps=32)
    order = ["base", "online"] if a.order == "base" else ["online", "base"]
    result = dict(info=m.info, profile=profile.json(), order=order, seed=8350, reps=32)
    llm = profile.open()
    try:
        # Provisioning and warm up are common to both legs.
        torch.cuda.empty_cache()
        img = ServingImage(
            llm,
            os.urandom(32),
            48,
            max_records=AUDIT.records,
            verify_weights=True,
            challenge_order=Fresh.order,
        )
        result["weight_check_s"] = img.costs["complete_weight_comparison_s"]
        prewarm(img)
        del img
        gc.collect()
        torch.cuda.empty_cache()
        run_stream(llm, demand("tight"), lean_baseline=True)
        hashes = []
        fingerprint = private.parent / (private.name + "_first.json")
        for j, tag in enumerate(order):
            if j == 0 and a.resume_second:
                previous = json.loads(fingerprint.read_bytes())
                result[tag] = json.loads((public / (tag + "_time.json")).read_bytes())
                if (
                    previous["info"] != m.info
                    or previous["tag"] != tag
                    or previous["data"] != result[tag]
                ):
                    raise ValueError("changed first leg or board")
                h = bytes.fromhex(previous["outputs"])
                result["separate_processes"] = True
            else:
                result[tag], h = leg(llm, req, profile, m, public, private, tag)
                if j == 0:
                    dump(fingerprint, dict(info=m.info, tag=tag, data=result[tag], outputs=h.hex()))
            hashes.append(h)
        if hashes[0] != hashes[1]:
            raise ValueError("outputs differ")
        result["outputs_match"] = True
        result["loss_pct"] = 100 * (1 - result["online"]["rate"] / result["base"]["rate"])
        dump(public / "pair.json", result)
        print("pair", result["loss_pct"], "percent loss")
    finally:
        close_llm(llm)


if __name__ == "__main__":
    main()
