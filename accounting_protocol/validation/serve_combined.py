"""Combined full serving validation, without diagnostic clock probes."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "answer_time"))
import balance
import candidate
import rowmeta


def main():
    os.umask(0o077)
    args = sys.argv[1:]
    if (not {"--coverage", "--combined", "--unit", "--mode"} <= set(args)
            or args[args.index("--mode")+1] != "live"
            or {"--sampled", "--check-graph"} & set(args)):
        raise ValueError("use the full live combined workload")
    unit = args[args.index("--unit")+1]
    entry = {"prefill": candidate, "decode": balance}[unit]
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    import vocabulary

    warm = {}

    class Ready(online.Online):
        @contextmanager
        def installed(self):
            # Prime the small-pool logits allocation once before the witness starts.
            rows = (1 << 20) // (vocabulary.WIDTH * torch.bfloat16.itemsize)
            before = torch.cuda.memory_stats()
            temp = torch.empty((rows, vocabulary.WIDTH), dtype=torch.bfloat16, device="cuda")
            del temp
            after = torch.cuda.memory_stats()
            if warm or before["allocated_bytes.all.current"] != after["allocated_bytes.all.current"]:
                raise RuntimeError("expected one warmup without live tensor growth")
            warm.update(rows=rows, width=vocabulary.WIDTH,
                        allocations=after["num_device_alloc"] - before["num_device_alloc"],
                        reserved_delta=after["reserved_bytes.all.current"] - before["reserved_bytes.all.current"])
            with super().installed() as live:
                yield live

    files, recheck = rowmeta.src_files, rowmeta.recheck

    def done(meta, *args, **kwargs):
        name = f"answer_time/{entry.__name__}.py"
        if name not in meta["command"] or not warm:
            raise RuntimeError("unexpected worker entry or missing warmup")
        meta.update(command=meta["command"].replace(name, "validation/serve_combined.py"),
                    allocator_warmup=warm)
        return recheck(meta, *args, **kwargs)

    with (patch.object(online, "Online", Ready),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__, HERE/"run.sh"]),
          patch.object(rowmeta, "recheck", done)):
        entry.main()


if __name__ == "__main__":
    main()
