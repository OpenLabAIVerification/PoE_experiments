"""Build the authorized private weight image from safetensors without running vLLM."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from blake3 import blake3
from hbm32.engine import BIG
from hbm32.runner import REVISION, WEIGHT_BYTES

from kvproof.ledger import encode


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    base = Path(os.environ["POE_MODEL"])
    if base.name != REVISION or args.manifest.exists():
        raise ValueError("use the pinned revision and an unused output path")
    start = time.monotonic()
    index = json.loads((base / "model.safetensors.index.json").read_bytes())
    paths = sorted(base.glob("model-*.safetensors"))
    if len(paths) != 17:
        raise ValueError("expected 17 shards")
    hashes = {}
    groups = {}
    with ThreadPoolExecutor(12) as executor:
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
    print("verified shard hashes", time.monotonic() - start)
    sizes = {name: sum(v[2] for v in group.values()) for name, group in groups.items()}
    if len(groups) != 515 or sum(sizes.values()) != WEIGHT_BYTES:
        raise ValueError("wrong number of model bytes")
    desc = []
    big = 0
    h = blake3(max_threads=8)
    with args.out.open("xb") as dst:
        for name in sorted(groups, key=lambda k: (sizes[k] < BIG, k)):
            order = groups[name]
            size = sizes[name]
            if size % BIG == 0:
                big += size
            elif size >= BIG or size % 256:
                raise ValueError("weight alignment")
            desc.append([name, dst.tell(), size, [order[i][3] for i in range(len(order))]])
            for i in range(len(order)):
                p, pos, n, _ = order[i]
                with p.open("rb") as src:
                    src.seek(pos)
                    while n:
                        chunk = src.read(min(32 << 20, n))
                        if not chunk:
                            raise ValueError("short read")
                        h.update(chunk)
                        dst.write(chunk)
                        n -= len(chunk)
    metadata = dict(
        revision=REVISION,
        shards=hashes,
        bytes=WEIGHT_BYTES,
        big_bytes=big,
        small_bytes=WEIGHT_BYTES - big,
        blake3=h.hexdigest(),
        weights=desc,
        layout=blake3(encode(desc)).hexdigest(),
    )
    args.manifest.write_text(json.dumps(metadata, indent=1) + "\n")
    print("assembled", metadata["blake3"], "seconds", time.monotonic() - start)


if __name__ == "__main__":
    main()
