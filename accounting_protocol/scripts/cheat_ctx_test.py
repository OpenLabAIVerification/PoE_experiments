"""Small test of src/cheat_ctx.py's module (for compute-sanitizer): a 1 MiB __device__ array, written and summed.
  python cheat_ctx_test.py [MiB]"""
import os
import sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import cheat_ctx, devmem
mib = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
nb = int(mib * 2 ** 20)
torch.zeros(1, device="cuda")
s0 = devmem.state("before")
e = cheat_ctx.devarray(nb)
s1 = devmem.state("after")
out = torch.zeros(1, dtype=torch.int64, device="cuda")
e.checksum(nb, out)
torch.cuda.synchronize()
i = np.arange(nb, dtype=np.uint64)
want = int((((i * np.uint64(2654435761) + np.uint64(7)) >> np.uint64(13)) & np.uint64(255)).sum())
assert int(out.item()) == want, (int(out.item()), want)
print(f"ok: {mib} MiB array, checksum {want}; outside PyTorch {(s1['nontorch'] - s0['nontorch']) / 2**20:+.1f} MiB")
