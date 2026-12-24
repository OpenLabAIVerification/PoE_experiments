"""Accounting Protocol v3 — Live Qwen3-32B FP8 serving, handoff export, & benchmark entry point (zero V2 imports)."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _current_numa_policy() -> str:
    maps = Path("/proc/self/numa_maps")
    if not maps.exists():
        return "unknown"
    try:
        with maps.open() as f:
            first = f.readline().split()
        if len(first) >= 2:
            return first[1]
    except OSError:
        pass
    return "unknown"


def _probe_gpu_info() -> tuple[int | None, str]:
    """Resolve GPU-local NUMA node and device string in a single nvidia-smi call (cached across re-exec)."""
    cached_node = os.environ.get("_POE_V3_GPU_NUMA_NODE")
    cached_dev = os.environ.get("_POE_V3_DEVICE_INFO")
    if cached_dev is not None:
        node = int(cached_node) if cached_node and cached_node.isdigit() else None
        return node, cached_dev
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    node: int | None = None
    dev_info = "unknown"
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={dev}",
                "--query-gpu=pci.bus_id,name,power.limit,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5.0,
        ).strip()
        parts = [x.strip() for x in line.split(",", 3)]
        if len(parts) == 4:
            bus = parts[0].lower()
            dev_info = ", ".join(parts[1:])
            for cand in (bus[4:] if bus.startswith("00000000:") else bus, bus):
                p = Path("/sys/bus/pci/devices") / cand / "numa_node"
                if p.exists():
                    try:
                        v = int(p.read_text().strip())
                        node = v if v >= 0 else None
                    except ValueError:
                        node = None
                    break
    except Exception:
        pass
    os.environ["_POE_V3_GPU_NUMA_NODE"] = "" if node is None else str(node)
    os.environ["_POE_V3_DEVICE_INFO"] = dev_info
    return node, dev_info


def _numa_node_free_gib(node: int) -> float | None:
    p = Path(f"/sys/devices/system/node/node{node}/meminfo")
    if not p.exists():
        return None
    try:
        for line in p.read_text().splitlines():
            if "MemFree:" in line:
                parts = line.split()
                return int(parts[-2]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _maybe_bind_local_numa(mode: str, min_bind_free_gib: float = 72.0) -> tuple[str, int | None, str]:
    """Apply whole-worker NUMA policy before importing torch/vLLM; respect any existing explicit policy."""
    policy = _current_numa_policy()
    gpu_node, dev_info = _probe_gpu_info()
    if mode == "off":
        return policy, gpu_node, dev_info
    # Respect any explicit policy already set by the caller (prefer:*, local, bind:*, interleave:*)
    if policy not in ("default", "unknown"):
        return policy, gpu_node, dev_info
    if os.environ.get("_POE_V3_NUMA_REEXEC") == "1":
        return policy, gpu_node, dev_info
    if not Path("/sys/devices/system/node/node1").exists():
        return policy, gpu_node, dev_info
    if shutil.which("numactl") is None:
        return policy, gpu_node, dev_info
    if mode == "local":
        flag = "--localalloc"
    else:
        if gpu_node is None:
            return policy, gpu_node, dev_info
        if mode == "bind":
            free_gib = _numa_node_free_gib(gpu_node)
            if free_gib is not None and free_gib < min_bind_free_gib:
                print(
                    f"[V3] Falling back from --membind={gpu_node} to --preferred={gpu_node}: "
                    f"only {free_gib:.1f} GiB free (< {min_bind_free_gib:.1f} GiB)",
                    flush=True,
                )
                flag = f"--preferred={gpu_node}"
            else:
                flag = f"--membind={gpu_node}"
        else:
            flag = f"--preferred={gpu_node}"
    os.environ["_POE_V3_NUMA_REEXEC"] = "1"
    os.execvp("numactl", ["numactl", flag, sys.executable, *sys.argv])
    return policy, gpu_node, dev_info


def source_sha256() -> str:
    pkg = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for folder in ("core", "verifier", "witness", "kernels", "live"):
        for p in sorted((pkg / folder).rglob("*")):
            if p.suffix in (".py", ".cu", ".cuh", ".c"):
                h.update(str(p.relative_to(pkg)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def device_info(cached: str = "unknown") -> str:
    if cached and cached != "unknown":
        return cached
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    except Exception:
        return "unknown"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Fresh output directory under $POE_SCRATCH")
    p.add_argument("--bank", type=Path, default=None, help="Read-only prepared KV bank directory (legacy V2 or V3)")
    p.add_argument("--producer", type=Path, default=None, help="Live V3 producer output directory for real handoff")
    p.add_argument("--mode", choices=("bare", "sync", "schedule", "live"), required=True)
    p.add_argument("--unit", choices=("prefill", "decode"), required=True)
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--rate", type=float, default=2.0, help="Witness challenge Poisson rate (Hz)")
    p.add_argument("--stride", type=int, default=1, help="Check 1 checkpoint stride C dividing S=150 (1 or 150)")
    p.add_argument("--age", type=int, default=None, help="Local inactive KV reset grace period (steps)")
    p.add_argument("--filler-seed", type=str, default=None, help="Optional authority-supplied 32-byte filler seed (hex)")
    p.add_argument("--quick", action="store_true", help="Shorter decode outputs for fast bank validation")
    p.add_argument("--split-handoff", action="store_true", help="Round 08 fresh-process split-prompt handoff workload")
    p.add_argument("--no-continuation", action="store_true", help="All producer handoffs use generated-token decode")
    p.add_argument("--export", action="store_true", help="Export intact resident prefill prompts after serving")
    p.add_argument("--burst", action="store_true", help="Admit initial decode queue in one step")
    p.add_argument("--check", action="store_true", help="Assert CPU headers equal GPU inputs every step (pinned)")
    p.add_argument("--coverage", action="store_true", help="Full V3 interruptible coverage schedule")
    p.add_argument("--account", choices=("fixed", "profile"), default="fixed")
    p.add_argument("--submission-window", type=int, default=0)
    p.add_argument(
        "--warm-requests",
        type=int,
        default=None,
        help="Warmup request count (default: min(25, requests) for decode, min(6, requests) for prefill)",
    )
    p.add_argument(
        "--numa-bind",
        choices=("preferred", "local", "bind", "off"),
        default="preferred",
        help="Whole-worker NUMA policy via numactl before engine open (default: preferred on GPU-local node)",
    )
    p.add_argument("--save-tokens", action="store_true", help="Save private raw output tokens for diff debugging")
    p.add_argument("--no-persist-steps", action="store_true", help="Skip saving steps/{t}.npz (benchmarking only)")
    p.add_argument(
        "--no-step-memory-poll", action="store_true",
        help="Skip the diagnostic free-memory query after each live commitment. Reports min_free_mib as null.",
    )
    return p.parse_args()


def main() -> None:
    a = parse_args()
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    memory_policy, gpu_numa_node, cached_dev = _maybe_bind_local_numa(a.numa_bind)
    import numpy as np
    import torch
    from accounting_protocol.kernels import cut_v3 as cut
    from accounting_protocol.kernels import gates_v3
    from accounting_protocol.kernels import schedule_v3 as s3
    from accounting_protocol.live import engine_v3 as e
    from accounting_protocol.live import placement_v3 as p3
    from accounting_protocol.live import transfer_v3 as transfer
    from accounting_protocol.live import workload_v3 as workload
    from accounting_protocol.live.image_v3 import ImageV3
    from accounting_protocol.live.online_v3 import OnlineV3

    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)

    def check_no_v2() -> None:
        bad = [m for m in sys.modules if m in ("b3k", "chal", "verify", "seedfill", "vllm_obs") or "coverage_lab" in m]
        if bad:
            raise RuntimeError(f"Legacy module leakage detected in V3 live worker: {bad}")

    with torch.inference_mode():
        _run_main(
            a, memory_policy, gpu_numa_node, cached_dev, check_no_v2,
            np, torch, cut, gates_v3, s3, e, p3, transfer, workload, ImageV3, OnlineV3,
        )


def _run_main(
    a, memory_policy, gpu_numa_node, cached_dev, check_no_v2,
    np, torch, cut, gates_v3, s3, e, p3, transfer, workload, ImageV3, OnlineV3,
) -> None:

    src_hash = source_sha256()
    t_begin = time.perf_counter()
    live = a.mode == "live"
    use_schedule = live or (a.mode == "schedule")
    baseline = a.mode == "bare"
    age = p3.AGES[a.unit] if a.age is None else int(a.age)
    plan = dict(s3.COVERAGE[a.unit]) if (use_schedule and a.coverage) else (dict(s3.PLAN) if use_schedule else None)
    ingress_chunk = s3.PULL_ROWS if (live and a.coverage) else s3.INGRESS_CHUNK

    gates = None
    if use_schedule:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        gates = gates_v3.GateBank(
            s3.LAYERS, 1, cut.Cut(plan), decode_guard=a.unit == "decode" and a.coverage,
        ).install()

    print(
        f"[V3] Opening engine mode={a.mode} unit={a.unit} coverage={a.coverage} "
        f"stride={a.stride} memory_policy={memory_policy}",
        flush=True,
    )
    t_open = time.perf_counter()
    llm = e.open_engine(a.unit, baseline=baseline)
    open_s = time.perf_counter() - t_open
    print(f"[V3] Engine open in {open_s:.2f}s", flush=True)

    try:
        if a.split_handoff:
            if a.unit == "prefill":
                sessions = workload.split_handoff_prefill_sessions(llm.get_tokenizer())
                warm = [dataclasses.replace(s, output=1) for s in sessions[:2]]
            else:
                if a.producer is None:
                    raise ValueError("--split-handoff decode requires --producer <dir>")
                sessions = workload.producer_handoff_sessions(
                    a.producer,
                    max_requests=a.requests,
                    decode_tokens=a.decode_tokens,
                    include_continuation=(not a.no_continuation),
                    tokenizer=llm.get_tokenizer(),
                )
                warm = [dataclasses.replace(s, output=min(4, s.output)) for s in sessions[:min(3, len(sessions))]]
        elif a.producer is not None and a.unit == "decode":
            sessions = workload.producer_handoff_sessions(
                a.producer,
                max_requests=a.requests,
                decode_tokens=a.decode_tokens,
                include_continuation=(not a.no_continuation),
                tokenizer=llm.get_tokenizer(),
            )
            warm_n = min(len(sessions), 25 if a.warm_requests is None else max(1, a.warm_requests))
            warm_out = max(32, warm_n + 4) if warm_n > 6 else 6
            warm = [dataclasses.replace(s, output=min(warm_out, s.output)) for s in sessions[:warm_n]]
        else:
            if a.bank is None:
                raise ValueError("supply --bank <dir> (or --split-handoff / --producer)")
            corpus_arr = e.corpus(llm)
            entries = transfer.read_manifest(a.bank)
            sessions = workload.workload(a.unit, a.requests, entries, corpus_arr, a.quick)
            default_warm = min(25, a.requests) if a.unit == "decode" else min(6, a.requests)
            warm_n = min(a.requests, default_warm if a.warm_requests is None else max(1, a.warm_requests))
            warm = workload.workload(a.unit, warm_n, entries, corpus_arr, True)
            if a.unit == "decode":
                warm_out = max(32, warm_n + 4)
                warm = [dataclasses.replace(s, output=min(s.output, warm_out)) for s in warm]
            transfer.load_bank(a.bank, {s.source for s in sessions + warm if s.source is not None}, corpus_arr)

        stagger = a.unit == "decode" and not a.burst
        print(f"[V3] Warming {len(warm)} requests", flush=True)
        warm_res = workload.run(llm, warm, stagger=stagger)
        print(
            f"[V3] Warmup done in {warm_res['seconds']:.2f}s "
            f"(peak_concurrent={warm_res['max_concurrent']}, steps={warm_res['steps']})",
            flush=True,
        )

        job_id = f"local-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.getpid()}"
        row: dict = dict(
            protocol_version="v3",
            job_id=job_id,
            device=device_info(cached_dev),
            source_sha256=src_hash,
            unit=a.unit,
            mode=a.mode,
            coverage=a.coverage,
            stride=a.stride,
            age=age,
            quick=a.quick,
            check=a.check,
            filler_seed_supplied=(a.filler_seed is not None),
            memory_policy=memory_policy,
            gpu_numa_node=gpu_numa_node,
            numa_bind=a.numa_bind,
            warm_requests=len(warm),
            warm_peak_concurrent=warm_res["max_concurrent"],
            warm_seconds=warm_res["seconds"],
            split_handoff=a.split_handoff,
            requests=len(sessions),
            rate_hz=a.rate,
            async_scheduling=llm.llm_engine.vllm_config.scheduler_config.async_scheduling,
            vllm=e.VLLM,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            engine_open_seconds=open_s,
            start_utc_ns=time.time_ns(),
        )

        observer = None
        image = None
        if live:
            assert gates is not None
            gates.validate()
            if a.submission_window:
                gates.limit_submissions(a.submission_window)
            filler_seed = bytes.fromhex(a.filler_seed) if a.filler_seed else secrets.token_bytes(32)
            t_setup = time.perf_counter()
            image = ImageV3(
                llm,
                a.unit,
                filler_seed,
                producer_dir=a.producer,
                age=age,
                plan=plan,
                account=a.account,
                ingress_chunk=ingress_chunk,
                C=a.stride,
                engine_profile=e.unit_profile(a.unit),
            )
            row["setup_seconds"] = time.perf_counter() - t_setup
            row["setup_timing"] = image.timing
            observer = OnlineV3(
                llm,
                image,
                gates,
                sessions,
                a.out,
                plan=plan,
                rate=a.rate,
                check=a.check,
                producer_dir=a.producer,
                persist_steps=(not a.no_persist_steps),
                poll_step_memory=not a.no_step_memory_poll,
            )
            print(
                f"[V3] Setup done in {row['setup_seconds']:.2f}s "
                f"(challenged={image.layout.challenged_bytes / (1<<30):.2f} GiB, "
                f"rem={image.account['remainder'] / (1<<20):.1f} MiB, C={a.stride}, ok={image.account['ok']})",
                flush=True,
            )
        elif use_schedule:
            assert gates is not None
            gates.validate()

        check_no_v2()
        row["ready_seconds"] = time.perf_counter() - t_begin
        print(f"[V3] Running workload ({len(sessions)} reqs, stagger={stagger})", flush=True)
        if live:
            assert observer is not None and image is not None
            with observer.installed():
                work_res = workload.run(llm, sessions, observer, stagger=stagger, return_tokens=a.save_tokens)
            row["protocol"] = observer.verify_and_report(work_res)
            row["dispatch"] = gates.cut.report()
            if a.export and a.unit == "prefill":
                entries_out = observer.export_bank()
                row["exported_prompts"] = len(entries_out)
            row["end_detail"] = image.detail()
        else:
            work_res = workload.run(llm, sessions, stagger=stagger, return_tokens=a.save_tokens)
            if use_schedule and gates is not None:
                row["dispatch"] = gates.cut.report()

        if a.save_tokens and "outputs" in work_res:
            (a.out / "outputs_tokens.json").write_text(json.dumps(work_res.pop("outputs")))

        check_no_v2()
        row["work"] = work_res
        row["end_utc_ns"] = time.time_ns()
        row["source_end_sha256"] = source_sha256()
        if row["source_end_sha256"] != src_hash:
            raise RuntimeError("source changed during serving")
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
                f"gpu_chal_ms={p['gpu_challenge_ms']}, window_gap_ms={p['serving_ms'] - p['window_ms']:.2f}",
                flush=True,
            )
    finally:
        e.close_llm(llm)
        if gates is not None:
            gates.uninstall()


if __name__ == "__main__":
    main()
