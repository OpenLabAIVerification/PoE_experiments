"""Accounting Protocol v3 — Standalone prepared KV bank builder (zero V2 imports).

Generates a private, replayable bank of real Qwen3-32B FP8 prompt KV streams (`0.kv`, ...,
`manifest.json`) from `common/corpus/` so benchmarks can be reproduced from scratch without V2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def prepare_bank(out: Path, count: int) -> None:
    import blake3
    import numpy as np
    import torch
    from vllm import SamplingParams
    from accounting_protocol.live import engine_v3 as e
    from accounting_protocol.live.serve_v3 import device_info, source_sha256

    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)

    with torch.inference_mode():
        llm = e.open_engine(connector=False)
        try:
            runner = e.runner_of(llm)
            tokens = e.corpus(llm)
            kv = e.pool(llm)
            step_slots: list[np.ndarray] = []
            orig = runner.execute_model

            def execute(*args, **kw):
                so = args[0] if args else kw["scheduler_output"]
                res = orig(*args, **kw)
                slots = runner.input_batch.block_table[0].slot_mapping.gpu[:so.total_num_scheduled_tokens]
                step_slots.append(slots.cpu().numpy())
                return res

            runner.execute_model = execute
            templates: list[dict] = []
            offset = 0
            lengths = [8192, 12288, 16384, 8192, 24576, 12288, 8192, 16384]
            buf = torch.empty(e.LAYERS, max(lengths), e.SLOT, dtype=torch.uint8, pin_memory=True)

            for i in range(count):
                n = lengths[i % len(lengths)]
                prompt = tokens[offset:offset + n].tolist()
                if len(prompt) != n:
                    raise ValueError("not enough corpus tokens for requested bank count")
                step_slots.clear()
                out_req = llm.generate(
                    [dict(prompt_token_ids=prompt)],
                    SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False),
                    use_tqdm=False,
                )[0]
                first = int(out_req.outputs[0].token_ids[0])
                loc = np.concatenate(step_slots)
                if len(loc) != n or len(np.unique(loc)) != n:
                    raise ValueError("invalid source KV slot mapping")
                host = buf.view(-1)[:e.LAYERS * n * e.SLOT].view(e.LAYERS, n, e.SLOT)
                for logical, slot, size in e.runs(loc):
                    e.copy_slots(host, logical, kv, slot, size)
                torch.cuda.synchronize()
                data = host.numpy()
                with (out / f"{i}.kv").open("xb") as f:
                    data.tofile(f)
                templates.append(
                    dict(
                        n=n,
                        offset=offset,
                        first=first,
                        chunks=[int(len(x)) for x in step_slots],
                        digest=blake3.blake3(data, max_threads=8).hexdigest(),
                        prompt=blake3.blake3(tokens[offset:offset + n].tobytes()).hexdigest(),
                    )
                )
                print(f"[V3 Bank] Prepared {i + 1}/{count} ({n} tokens, first={first})", flush=True)
                offset += n + 4096

            runner.execute_model = orig
            meta = dict(
                protocol_version="v3",
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                device=device_info(),
                source_sha256=source_sha256(),
                count=count,
            )
            (out / "manifest.json").write_text(
                json.dumps(dict(profile=e.PROFILE, entries=templates, meta=meta), indent=2) + "\n"
            )
        finally:
            e.close_llm(llm)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path, help="Fresh output directory for prepared KV bank")
    p.add_argument("--count", type=int, default=32)
    a = p.parse_args()
    prepare_bank(a.bank, a.count)


if __name__ == "__main__":
    main()
