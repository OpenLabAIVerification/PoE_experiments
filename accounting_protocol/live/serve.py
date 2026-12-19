"""One private benchmark run on one idle GPU. Use live/job.sh."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import time

import torch

import combined
import engine as e
import rowmeta
from vllm_obs.serve import runner_of, close_llm
import workload


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=("bare", "control", "live"), required=True)
    p.add_argument("--unit", choices=("prefill", "decode"), required=True)
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--check", action="store_true", help="compare every CPU header to actual GPU inputs")
    p.add_argument("--quick", action="store_true", help="short decoder outputs for debugging only")
    p.add_argument("--burst", action="store_true", help="admit the initial decode queue in one step")
    p.add_argument("--peers", type=int, default=1, help="paired.sh cohort size, includes this worker")
    p.add_argument("--combined", action="store_true", help="integrated FlashAttention, GEMM, p2 and bf512 schedule")
    p.add_argument("--coverage", action="store_true", help="use the experimental role-specific combined v3 schedule")
    p.add_argument("--repeat-gemm", action="store_true", help="allow further pauses during combined prefill GEMM resumes")
    p.add_argument("--decode-entry", action="store_true", help="answer during combined decode preparation on stable steps")
    p.add_argument("--submission-window", type=int, default=0,
                   help="eager prefill checkpoints before waiting for a CUDA event, 0 to disable")
    p.add_argument("--calibration", type=Path, help="trusted fixed-budget summary for the combined memory profile")
    p.add_argument("--cut", help="decode attention in groups with gates between them (live/cut.py): tokens:G or "
                                 "requests:k; recorded with the dispatch settings")
    p.add_argument("--filler", choices=("host", "bf512"),
                   help="the verifier's filler: bytes kept in a pinned host copy, or generated on the GPU from a seed")
    p.add_argument("--account", choices=("fixed", "profile"), default="fixed",
                   help="pad and account check: a fixed remainder, or the unit's measured profile (bf512 only)")
    p.add_argument("--ingress-chunk", type=int,
                   help="incoming KV rows per chunk, a pause gate after each; 0: one copy, no gates (live/README.md)")
    p.add_argument("--eager-modules", action="store_true",
                   help="CUDA_MODULE_LOADING=EAGER: load every kernel when CUDA starts (live/README.md)")
    a = p.parse_args()
    if a.coverage and (not a.combined or a.repeat_gemm or a.decode_entry):
        p.error("--coverage requires --combined and already includes the role-specific v2 changes")
    width = combined.PULL_ROWS if a.coverage else e.INGRESS_CHUNK
    if a.ingress_chunk is None:
        a.ingress_chunk = width
    if (not 1 <= a.peers <= 8 or a.requests <= 0 or a.rate <= 0 or (a.check and a.mode != "live")
            or a.ingress_chunk < 0 or a.ingress_chunk % e.BS):
        p.error("invalid run configuration")
    if a.cut is not None and (a.mode != "live" or a.unit != "decode"):
        p.error("the attention cut is for the live decode unit")
    if a.combined and (a.mode != "live" or a.cut is not None or a.filler == "host" or a.ingress_chunk != width):
        p.error("--combined requires live mode, bf512 and the combined ingress and attention schedule")
    if a.repeat_gemm and not (a.combined and a.unit == "prefill"):
        p.error("--repeat-gemm requires combined prefill")
    if a.decode_entry and not (a.combined and a.unit == "decode"):
        p.error("--decode-entry requires combined decode")
    if a.submission_window < 0 or a.submission_window and not (a.combined and a.unit == "prefill"):
        p.error("--submission-window requires combined prefill")
    if bool(a.calibration) != (a.combined and a.account == "profile"):
        p.error("use --calibration exactly for --combined --account profile")
    a.filler = a.filler or ("bf512" if a.combined else "host")
    a.plan = dict(combined.PLAN) if a.combined else None
    if a.coverage:
        a.plan = dict(combined.COVERAGE[a.unit])
    if a.repeat_gemm:
        a.plan = dict(combined.REPEAT_PLAN)
    if a.decode_entry:
        a.plan = dict(combined.ENTRY_PLAN)
    if a.cut is not None:
        import cut
        a.plan = cut.parse(a.cut)
    return a


def module_loading():
    """The loading mode CUDA actually uses (the driver's answer, not the environment)."""
    import ctypes
    mode = ctypes.c_int(0)
    if ctypes.CDLL("libcuda.so.1").cuModuleGetLoadingMode(ctypes.byref(mode)):
        raise RuntimeError("cuModuleGetLoadingMode failed")
    return {1: "eager", 2: "lazy"}[mode.value]


def rendezvous(a, phase, seconds):
    """Keep process startup and CUDA teardown out of every paired measurement."""
    if a.peers == 1:
        return
    root = a.out.parent
    (root / f"{a.out.name}.{phase}").touch(exist_ok=False)
    deadline = time.monotonic() + seconds
    while len(list(root.glob("*."+phase))) < a.peers:
        if any(root.glob("*.failed")) or time.monotonic() > deadline:
            raise RuntimeError(f"incomplete cohort at {phase}")
        time.sleep(0.25)


@torch.inference_mode()
def run(a):
    begin = time.perf_counter()
    live = a.mode == "live"
    if live:
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        from gates import GateBank
        from image import Image, STRIDE
        from online import Online
        import cut
        gates = GateBank(e.LAYERS, STRIDE, None if a.plan is None else cut.Cut(a.plan)).install()

    print("Opening engine", a.mode, a.unit, a.plan, flush=True)
    opened = time.perf_counter()
    llm = e.open_engine(baseline=a.mode == "bare")
    opened = time.perf_counter() - opened
    import transfer
    here = Path(__file__).parent
    files = rowmeta.src_files() + [here / "job.sh", here / "seedfill.cu", here.parent / "reset_lab" / "fill.cu"]
    if a.combined:
        files += combined.sources(a.plan)
    paths = {str(a.bank): "<BANK>", str(a.out): "<OUT>"}
    if a.calibration:
        paths[str(a.calibration)] = "<CALIBRATION>"
    argv = [paths.get(x, x) for x in sys.argv[1:]]
    meta = rowmeta.meta(__file__, argv=argv, extra_files=files)
    meta["job_id"] = os.environ["POE_JOB_ID"]
    meta["board"] = os.environ.get("POE_BOARD_LABEL")
    print("Engine open", round(opened, 2), "s", flush=True)
    corpus = e.corpus(llm)
    entries = transfer.read_manifest(a.bank)
    sessions = workload.workload(a.unit, a.requests, entries, corpus, a.quick)
    warm = workload.workload(a.unit, min(6, a.requests), entries, corpus, True)
    # Device memory around pinning the bank: the context grows with pinned host memory (part of the remainder).
    import devmem
    bank_stages = [devmem.state("before the bank")]
    transfer.load_bank(a.bank, {s.source for s in sessions + warm if s.source is not None}, corpus)
    bank_stages.append(devmem.state("bank pinned"))
    stagger = a.unit == "decode" and not a.burst
    print("Warming", len(warm), "requests", flush=True)
    workload.run(llm, warm, stagger=stagger)
    row = dict(profile=e.PROFILE, unit=a.unit, mode=a.mode, quick=a.quick, check=a.check, bank_stages=bank_stages,
               decode_attention_cut=a.plan,
               warmup_requests=len(warm), bank=rowmeta.sha256(a.bank / "manifest.json"),
               runner=type(runner_of(llm)).__module__,
               async_scheduling=llm.llm_engine.vllm_config.scheduler_config.async_scheduling,
               module_loading=module_loading(), engine_open_seconds=opened)
    if live:
        import verify as spec
        gates.validate()
        if a.combined:
            import responder
            meta["responder_sha256"] = responder.digest(p2=True)
            row["warm_dispatch"] = gates.cut.report()
            row["submission_window"] = a.submission_window
            gates.limit_submissions(a.submission_window)
        if a.calibration:
            ref = json.loads(a.calibration.read_text())
            if (ref["bank"] != row["bank"] or ref["work"]["requests"] != a.requests
                    or ref.get("submission_window", 0) != a.submission_window):
                raise ValueError("different workload in reference profile")
            meta["calibration_sha256"] = rowmeta.sha256(a.calibration)
        secret = secrets.token_bytes(32)
        (a.out / "setup.key").write_bytes(secret)
        t0 = time.perf_counter()
        image = Image(llm, a.unit, secret, authority_file=a.out / "authority.key", cut=a.plan, filler=a.filler,
                      account=a.account, ingress_chunk=a.ingress_chunk, calibration=a.calibration)
        del secret
        (a.out / "layout.json").write_bytes(spec.canonical(image.public))
        row["setup_seconds"] = time.perf_counter() - t0
        row.update(filler=a.filler, account=a.account, setup_timing=image.timing, setup_stages=image.stages)
        observer = Online(llm, image, gates, sessions, a.out, rate=a.rate, check=a.check)
    row["ready_seconds"] = time.perf_counter() - begin
    print("Ready", a.unit, a.mode, flush=True)
    rendezvous(a, "ready", 1200)
    row["start_utc_ns"] = time.time_ns()
    if live:
        with observer.installed():
            result = workload.run(llm, sessions, observer, stagger=stagger)
    else:
        result = workload.run(llm, sessions, stagger=stagger)
    row["end_utc_ns"] = time.time_ns()
    if live:
        stats = observer.report()
        if (stats["commitments"] != result["steps"] or stats["injected"] != result["injected_tokens"]
                or stats["rows"] != result["forward_tokens"] + result["injected_tokens"]):
            raise ValueError("workload and evidence row counts differ")
        row["protocol"] = stats
        if a.combined:
            row["dispatch"] = gates.cut.report()
            if a.coverage:
                from dispatch import observations
                row["dispatch_check"] = observations([v[-1] for v in observer.intervals], stats["responder"],
                                                     row["warm_dispatch"], row["dispatch"])
        row["end_detail"] = image.detail()
    row["work"] = result
    row["meta"] = rowmeta.recheck(meta, __file__, files)
    (a.out / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
    print("Completed", a.unit, a.mode, result["seconds"], result["tokens_per_second"], flush=True)
    rendezvous(a, "finished", 3600)
    close_llm(llm)


if __name__ == "__main__":
    os.umask(0o077)
    config = args()
    if config.eager_modules:
        os.environ["CUDA_MODULE_LOADING"] = "EAGER"  # read when CUDA starts, which is later
    config.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    run(config)
