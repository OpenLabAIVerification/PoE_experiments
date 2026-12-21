"""Accounting Protocol v3 — Live Qwen3-32B FP8 serving & benchmark entry point (zero V2 imports)."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from accounting_v3.kernels import cut_v3 as cut
from accounting_v3.kernels import gates_v3
from accounting_v3.kernels import schedule_v3 as s3
from accounting_v3.live import engine_v3 as e
from accounting_v3.live import remainder_v3 as rem
from accounting_v3.live import transfer_v3 as transfer
from accounting_v3.live import workload_v3 as workload
from accounting_v3.live.image_v3 import ImageV3
from accounting_v3.live.online_v3 import OnlineV3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path, help="Read-only prepared KV bank directory (manifest.json + *.kv)")
    p.add_argument("out", type=Path, help="Fresh output directory under $POE_SCRATCH")
    p.add_argument("--mode", choices=("bare", "live"), required=True)
    p.add_argument("--unit", choices=("prefill", "decode"), required=True)
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--rate", type=float, default=2.0, help="Witness challenge Poisson rate (Hz)")
    p.add_argument("--quick", action="store_true", help="Shorter decode outputs for fast validation")
    p.add_argument("--burst", action="store_true", help="Admit initial decode queue in one step")
    p.add_argument("--check", action="store_true", help="Assert CPU headers equal GPU inputs every step")
    p.add_argument("--coverage", action="store_true", help="Full V3 interruptible coverage schedule (FA3 + repeat GEMM + fused + vocab + pull + staged)")
    p.add_argument("--account", choices=("fixed", "profile"), default="fixed")
    p.add_argument("--submission-window", type=int, default=0)
    p.add_argument("--eager-modules", action="store_true")
    return p.parse_args()


@torch.inference_mode()
def main() -> None:
    a = parse_args()
    if a.eager_modules:
        os.environ["CUDA_MODULE_LOADING"] = "EAGER"
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)

    # Hard runtime isolation guard: guarantee zero V2 modules are ever imported
    def check_no_v2() -> None:
        bad = [m for m in sys.modules if "accounting_protocol" in m or m in ("b3k", "chal", "verify", "seedfill")]
        if bad:
            raise RuntimeError(f"V2 leakage detected in V3 live worker: {bad}")

    t_begin = time.perf_counter()
    live = a.mode == "live"
    plan = dict(s3.COVERAGE[a.unit]) if (live and a.coverage) else (dict(s3.PLAN) if live else None)
    ingress_chunk = s3.PULL_ROWS if (live and a.coverage) else s3.INGRESS_CHUNK

    gates = None
    if live:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        gates = gates_v3.GateBank(s3.LAYERS, 1, cut.Cut(plan)).install()

    print(f"[V3] Opening engine mode={a.mode} unit={a.unit} coverage={a.coverage}", flush=True)
    t_open = time.perf_counter()
    llm = e.open_engine(baseline=(a.mode == "bare"))
    open_s = time.perf_counter() - t_open
    print(f"[V3] Engine open in {open_s:.2f}s", flush=True)

    corpus_arr = e.corpus(llm)
    entries = transfer.read_manifest(a.bank)
    sessions = workload.workload(a.unit, a.requests, entries, corpus_arr, a.quick)
    warm = workload.workload(a.unit, min(6, a.requests), entries, corpus_arr, True)
    transfer.load_bank(a.bank, {s.source for s in sessions + warm if s.source is not None}, corpus_arr)
    stagger = a.unit == "decode" and not a.burst

    print(f"[V3] Warming {len(warm)} requests", flush=True)
    workload.run(llm, warm, stagger=stagger)

    row: dict = dict(
        protocol_version="v3",
        unit=a.unit,
        mode=a.mode,
        coverage=a.coverage,
        quick=a.quick,
        requests=a.requests,
        rate_hz=a.rate,
        engine_open_seconds=open_s,
    )

    observer = None
    image = None
    if live:
        assert gates is not None
        gates.validate()
        if a.submission_window:
            gates.limit_submissions(a.submission_window)
        filler_seed = secrets.token_bytes(32)
        t_setup = time.perf_counter()
        image = ImageV3(llm, a.unit, filler_seed, account=a.account, ingress_chunk=ingress_chunk)
        row["setup_seconds"] = time.perf_counter() - t_setup
        row["setup_timing"] = image.timing
        observer = OnlineV3(llm, image, gates, sessions, a.out, plan=plan, rate=a.rate, check=a.check)
        print(
            f"[V3] Setup done in {row['setup_seconds']:.2f}s "
            f"(challenged={image.layout.challenged_bytes / (1<<30):.2f} GiB, "
            f"rem={image.account['remainder'] / (1<<20):.1f} MiB, ok={image.account['ok']})",
            flush=True,
        )

    check_no_v2()
    row["ready_seconds"] = time.perf_counter() - t_begin
    print(f"[V3] Running workload ({a.requests} reqs, stagger={stagger})", flush=True)
    if live:
        assert observer is not None and image is not None
        with observer.installed():
            work_res = workload.run(llm, sessions, observer, stagger=stagger)
        row["protocol"] = observer.verify_and_report()
        row["dispatch"] = gates.cut.report()
        row["end_detail"] = image.detail()
    else:
        work_res = workload.run(llm, sessions, stagger=stagger)

    check_no_v2()
    row["work"] = work_res
    (a.out / "summary_v3.json").write_text(json.dumps(row, indent=2) + "\n")
    print(
        f"[V3] Completed mode={a.mode} unit={a.unit}: "
        f"{work_res['seconds']:.2f}s, {work_res['tokens_per_second']:.1f} tok/s",
        flush=True,
    )
    if live:
        p = row["protocol"]
        print(
            f"[V3] Protocol: public_log_ok={p['public_log_ok']}, commits={p['commitments']}, "
            f"challenges={p['challenges']}, reply_ms={p['reply_ms']}, max_reply_ms={p['max_reply_ms']}, "
            f"gpu_chal_ms={p['gpu_challenge_ms']}",
            flush=True,
        )
    e.close_llm(llm)


if __name__ == "__main__":
    main()
