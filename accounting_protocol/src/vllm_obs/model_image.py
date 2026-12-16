"""The weight commitment over the tensors vLLM holds (SPEC 4, step 1; REQUIREMENTS R1, weights row).

Per tensor of vLLM's fused layout, a keyed BLAKE3 digest (key K_w) of its bytes, and the weights root over the digests
in name order, as src/prover.py commits its weights. Computed twice, independently:
- `cpu_digests`: from the safetensors shards of the pinned revision, on the CPU. Each shard is first checked against
  its Hugging Face LFS hash (`inspect`); vLLM's fused tensors are the safetensors tensors concatenated in the order of
  `component` (q, k, v into qkv_proj; gate, up into gate_up_proj), which is how vLLM's loader fills them with one GPU.
- `gpu_digests`: from vLLM's live parameters, on the GPU (src/b3k.py `root`, unchanged; tensors under 2 KiB or not a
  whole number of KiB on the CPU, as src/prover.py does).
`pages` gives what the layout of SPEC 3 challenges of a tensor: whole 2 MiB pages; a tensor under 2 MiB has none, and
the tail past the last whole page is not challenged (both are still covered by the tensor's digest and the root).
"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from blake3 import blake3

from .runner import REVISION, WEIGHT_BYTES

PAGE = 2 << 20                      # the layout's page (SPEC 3)
TENSORS = 515                       # 64 layers x 8, the embedding, the final norm, lm_head
TRACE_SECRETS = (b"prover secret (tracing run)", b"verifier secret (tracing run)")   # the tracing run's keys


def inspect(path):
    # The HF snapshot symlink is named by the SHA256 of the LFS object.
    want = Path(os.readlink(path)).name
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != want:
            raise ValueError(f"{path.name} does not match the cached LFS hash")
        f.seek(0)
        n = int.from_bytes(f.read(8), "little")
        specs = json.loads(f.read(n))
    out = {}
    end = 0
    for name, d in specs.items():
        if name == "__metadata__":
            continue
        a, b = d["data_offsets"]
        if d["dtype"] != "BF16" or b - a != 2 * int(np.prod(d["shape"])) or not 0 <= a < b:
            raise ValueError(name)
        out[name] = (n + 8 + a, b - a)
        end = max(end, b)
    if n + 8 + end != path.stat().st_size:
        raise ValueError(path.name)
    return digest, out


def component(name):
    for suffix, target, rank in (
        ("q_proj", "qkv_proj", 0),
        ("k_proj", "qkv_proj", 1),
        ("v_proj", "qkv_proj", 2),
        ("gate_proj", "gate_up_proj", 0),
        ("up_proj", "gate_up_proj", 1),
    ):
        if name.endswith(f".{suffix}.weight"):
            return name.removesuffix(f".{suffix}.weight") + f".{target}.weight", rank
    return name, 0


def groups_of(base, threads=12):
    """vLLM tensor name -> [(shard path, offset, bytes, safetensors name)] in vLLM's order; shard SHA256s."""
    base = Path(base)
    if base.name != REVISION:
        raise ValueError("use the pinned revision")
    index = json.loads((base / "model.safetensors.index.json").read_bytes())
    paths = sorted(base.glob("model-*.safetensors"))
    if len(paths) != 17:
        raise ValueError("expected 17 shards")
    hashes = {}
    groups = {}
    with ThreadPoolExecutor(threads) as executor:
        for path, (digest, contents) in zip(paths, executor.map(inspect, paths), strict=True):
            hashes[path.name] = digest
            for name, (offset, n) in contents.items():
                if index["weight_map"][name] != path.name:
                    raise ValueError("index/shard mismatch")
                dest, rank = component(name)
                group = groups.setdefault(dest, {})
                if rank in group:
                    raise ValueError("duplicate component")
                group[rank] = (path, offset, n, name)
    groups = {k: [g[i] for i in range(len(g))] for k, g in groups.items()}
    if len(groups) != TENSORS or sum(n for g in groups.values() for _, _, n, _ in g) != WEIGHT_BYTES:
        raise ValueError("wrong number of model bytes")
    return groups, hashes


def _digest_group(parts, key):
    h = blake3(key=key)
    for path, pos, n, _ in parts:
        with open(path, "rb") as src:
            src.seek(pos)
            while n:
                chunk = src.read(min(32 << 20, n))
                if not chunk:
                    raise ValueError("short read")
                h.update(chunk)
                n -= len(chunk)
    return h.digest()


def cpu_digests(base, key, threads=32):
    """{name: (bytes, digest, safetensors names)} from the shards; and the shards' SHA256s."""
    groups, hashes = groups_of(base)
    names = sorted(groups)
    with ThreadPoolExecutor(threads) as ex:
        digs = list(ex.map(lambda k: _digest_group(groups[k], key), names))
    return {k: (sum(p[2] for p in groups[k]), d, [p[3] for p in groups[k]]) for k, d in zip(names, digs)}, hashes


def gpu_digests(weights, key):
    """{name: (bytes, digest)} of vLLM's live tensors (weights: name -> tensor, src/vllm_obs/runner.weights_of)."""
    import torch

    import b3k
    kt = b3k.key_tensor(key)
    sizes = {n: t.numel() * t.element_size() for n, t in weights.items()}
    scr = b3k.root_scratch(max(sizes.values()))
    out = torch.empty(8, dtype=torch.int32, device="cuda")
    res = {}
    for name in sorted(weights):
        t, nb = weights[name], sizes[name]
        if not t.is_contiguous():
            raise ValueError(f"{name} is not contiguous")
        if nb >= 2048 and nb % 1024 == 0:
            b3k.ext().root(t.data_ptr(), nb, kt, scr, out)
            res[name] = (nb, out.cpu().numpy().tobytes())
        else:
            res[name] = (nb, blake3(t.contiguous().view(torch.uint8).cpu().numpy().tobytes(), key=key).digest())
    del scr
    return res


def root(digests, key):
    """The weights root: keyed BLAKE3 over the digests in name order (src/prover.py, src/verify.py)."""
    return blake3(b"".join(digests[k][1] for k in sorted(digests)), key=key).digest()


def pages(nbytes):
    """(whole 2 MiB pages, tail bytes not challenged) of a tensor in the layout (SPEC 3)."""
    return nbytes // PAGE, nbytes % PAGE
