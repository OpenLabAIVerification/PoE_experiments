"""Weight digests on the CPU from the safetensors shards, in vLLM's fused layout (src/vllm_obs/model_image.py).

  python vllm_weights_cpu.py --out FILE.json

The tracing run's key K_w (src/vllm_obs/model_image.TRACE_SECRETS); every shard checked against its LFS hash first.
Writes per tensor: name, bytes, keyed BLAKE3 digest, the safetensors tensors it concatenates, whole 2 MiB pages and
the tail; the weights root over the digests in name order; the shards' SHA256s. scripts/vllm_trace_v1.py --weights
compares vLLM's live tensors with this file.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
sys.path.insert(0, SRC)
import paths  # noqa: E402
import rowmeta  # noqa: E402
from prover import Keys  # noqa: E402
from vllm_obs import model_image as mi  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    key = Keys(*mi.TRACE_SECRETS).w
    t0 = time.time()
    digs, shards = mi.cpu_digests(paths.model_snapshot(), key, a.threads)
    secs = time.time() - t0
    tensors = [dict(name=k, bytes=n, digest=d.hex(), parts=parts, pages=mi.pages(n)[0], tail=mi.pages(n)[1])
               for k, (n, d, parts) in sorted(digs.items())]
    out = dict(model=mi.REVISION, key="K_w of the tracing run's keys (src/vllm_obs/model_image.TRACE_SECRETS)",
               tensors=tensors, n_tensors=len(tensors), bytes=sum(t["bytes"] for t in tensors),
               root=mi.root(digs, key).hex(), shard_sha256=shards, seconds=round(secs, 1),
               meta=rowmeta.meta(__file__, extra_files=[os.path.join(SRC, f) for f in (
                   "vllm_obs/model_image.py", "vllm_obs/runner.py", "prover.py", "paths.py", "rowmeta.py")]))
    out["meta"]["job_id"] = out["meta"].get("job_id") or "none (no scheduler)"
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(tensors)} tensors, {out['bytes']:,} B, root {out['root'][:16]}..., {secs:.0f} s")


if __name__ == "__main__":
    main()
