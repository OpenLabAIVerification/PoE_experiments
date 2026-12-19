"""Diagnostic V1 decode with the demo's model hooks and a permanently clear pause word.

Compare graph capture with and without the separate model gate launches.
No accounting, protocol, witness, or substitutions for the control's host KV
connector. The output comparison follows live/decode_control.py.
"""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from unittest.mock import patch

import combined
from cut import Cut
from decode_control import assess, prefixes
import engine
from gates import GateBank
import rowmeta
from vllm_obs.serve import close_llm, runner_of
import workload


class Launch:
    """Count eager and capture callbacks only. CUDA graph replay bypasses Python."""
    def __init__(self, bank, enabled):
        self.ptr = bank._ptr
        self.original = bank._gate
        self.enabled = enabled
        self.calls = Counter()

    def __call__(self, ptr, gate):
        if ptr != self.ptr:
            raise RuntimeError("wrong control word")
        if gate == combined.VOCAB_GATE:
            kind = "vocabulary"
        elif 801 <= gate % 1000 <= 804:
            kind = "projection"
        else:
            kind = "attention"
        self.calls[kind] += 1
        if self.enabled:
            self.original(ptr, gate)


def run(a):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    original = json.loads((a.live/"summary.json").read_bytes())
    plan = combined.COVERAGE["decode"]
    if (original["unit"] != "decode" or original["mode"] != "live" or original["quick"]
            or original["bank"] != rowmeta.sha256(a.bank/"manifest.json")
            or original["decode_attention_cut"] != plan):
        raise ValueError("use a full coverage decode reference and its incoming bank")
    bank = GateBank(engine.LAYERS, 1, Cut(plan))
    bank._gate = launch = Launch(bank, a.gates)
    bank.install()
    llm = engine.open_engine()
    try:
        import transfer
        files = rowmeta.src_files()+combined.sources(plan)+[Path(engine.__file__).parent/"job.sh"]
        argv = ["<BANK>", "<LIVE>", "<OUT>"]+(["--gates"] if a.gates else [])
        meta = rowmeta.meta(__file__, argv=argv, extra_files=files)
        meta.update(job_id=os.environ["POE_JOB_ID"], board=os.environ["POE_BOARD_LABEL"],
                    command="numactl --membind=<NODE> python -u "+meta["command"])
        work = original["work"]
        corpus = engine.corpus(llm)
        entries = transfer.read_manifest(a.bank)
        sessions = workload.workload("decode", work["requests"], entries, corpus)
        ref = prefixes(a.live, sessions)
        warm = workload.workload("decode", original["warmup_requests"], entries, corpus, True)
        transfer.load_bank(a.bank, {s.source for s in sessions+warm}, corpus)
        workload.run(llm, warm, stagger=True)
        bank.validate()
        before = bank.cut.report()
        capture = launch.calls.copy()
        if not (capture["projection"] and capture["attention"]) or bank._words.any():
            raise ValueError("missing gate sites or pending pause")
        outputs = [[] for _ in sessions]
        step = llm.llm_engine.step

        def observe():
            batch = step()
            for item in batch:
                outputs[int(item.request_id)].extend(item.outputs[0].token_ids)
            return batch

        print("Serving decode control, separate model gates", a.gates, flush=True)
        with patch.object(llm.llm_engine, "step", observe):
            result = workload.run(llm, sessions, stagger=True)
        after = bank.cut.report()
        if (bank._words.any() or any(result[k] != work[k] for k in ("inputs_digest", "forward_tokens", "steps"))
                or {str(k): v for k, v in result["active_clients"].items()} != work["active_clients"]):
            raise ValueError("pause or workload mismatch")
        agreement = assess(outputs, ref, work["output_hashes"], result["output_hashes"])
        row = dict(profile=engine.PROFILE, unit="decode", mode="control", bank=original["bank"],
                   live_receipt=original["protocol"]["receipt"], decode_attention_cut=plan,
                   runner=type(runner_of(llm)).__module__,
                   async_scheduling=llm.llm_engine.vllm_config.scheduler_config.async_scheduling,
                   work=result, agreement=agreement, separate_gates=a.gates, warmup_requests=len(warm),
                   host_calls_through_warmup=capture, host_calls_serving=launch.calls-capture,
                   warm_dispatch=before, dispatch=after, meta=rowmeta.recheck(meta, __file__, files))
        if row["meta"]["files_changed_during_run"]:
            raise RuntimeError("sources changed")
        with a.out.open("x") as f:
            print(json.dumps(row, indent=2, allow_nan=False), file=f)
        print("Matched", agreement["matched"], "of", len(sessions), "output sequences", flush=True)
    finally:
        close_llm(llm)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gates", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or not os.environ.get("POE_JOB_ID"):
        parser.error("use a new path and a scheduled job")
    run(args)
