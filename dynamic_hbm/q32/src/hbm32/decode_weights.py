"""Independently pin the decode repository's row-wise commitment to public W."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from blake3 import blake3
from poc import b3commit as bc
from poc import blake3 as b3
from poc.slices import Dims, w_param_name
from poc.weights import Checkpoint

REV = "9216db5781bf21249d130ec9da846c4624c16137"
# Published BF16 Qwen, no secrecy claim for this key or the weights.
WKEY = blake3(("q32/v1/public-model/" + REV).encode()).digest()
DIMS = Dims(
    layers=64,
    hidden=5120,
    ffn=25600,
    heads=64,
    kv_heads=8,
    head_dim=128,
    vocab=151936,
    eps=1e-6,
    tied=False,
)
KEEP = ("embed.w", "L0/rms1.w", "L0/v.w")


def checkpoint():
    model = Path(os.environ["POE_MODEL"])
    if model.name != REV:
        raise ValueError("Qwen revision")
    ck = Checkpoint.__new__(Checkpoint)
    ck.dir = str(model)
    ck.map = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    ck._hdr = {}
    return ck


def generate(directory, model_file, manifest):
    start = perf_counter()
    model = json.loads(model_file.read_bytes())
    ck = checkpoint()
    layout = bc.groups_layout("W", DIMS)
    if {w_param_name(g) for g in layout.names} != set(ck.map) or model["revision"] != REV:
        raise ValueError("model layout")
    for shard, match in model["shards"].items():
        with (Path(ck.dir) / shard).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != match:
                raise ValueError("wrong checkpoint")
    hash_s = perf_counter() - start
    directory.mkdir(mode=0o700)
    groups = []
    rows = 0
    for i, name in enumerate(layout.names):
        values = layout.values(name, ck.group)
        if layout.row_mode(name):
            # One keyed BLAKE3 message per row, then one per tensor.
            msg = b"".join(blake3(row, key=WKEY).digest() for row in values)
            rows += len(values)
        else:
            msg = values.tobytes()
        if len(msg) != layout.msg_len(name):
            raise ValueError("group length")
        if name in KEEP:
            (directory / name.replace("/", "_")).write_bytes(msg)
        groups.append(blake3(msg, key=WKEY).digest())
        if i % 100 == 0:
            print("groups", i, "of", len(layout.names), round(perf_counter() - start, 1))
    top = b"".join(groups)
    (directory / "top").write_bytes(top)
    pub = dict(
        W=blake3(top, key=WKEY).hexdigest(),
        Wkey=blake3(WKEY).hexdigest(),
        revision=REV,
        decode=os.environ["Q32_DECODE_REV"],
        bytes=layout.data_bytes,
        groups=len(groups),
        matrix_rows=rows,
        shard_s=hash_s,
        total_s=perf_counter() - start,
        manifest_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
    )
    # Check every retained subtree against the reference implementation.
    partial(directory, pub)
    with manifest.open("x") as f:
        json.dump(pub, f, indent=2)
        f.write("\n")
    print(pub)


def partial(directory, pub):
    layout = bc.groups_layout("W", DIMS)
    ht = bc.HierTree.__new__(bc.HierTree)
    ht.trees = {}
    ht.digest_msgs = {}
    ht.top_msg = np.fromfile(directory / "top", np.uint8)
    ht.top = b3.Tree(ht.top_msg, WKEY)
    ht.root = ht.top.root
    if ht.root != pub["W"] or bc.key_commitment(WKEY) != pub["Wkey"]:
        raise ValueError("unapproved W")
    for name in KEEP:
        msg = np.fromfile(directory / name.replace("/", "_"), np.uint8)
        if layout.row_mode(name):
            ht.digest_msgs[name] = msg
        t = ht.trees[name] = b3.Tree(msg, WKEY, bc.KEEP_FROM)
        lo = layout.index[name] * 32
        if t.root != ht.top_msg[lo : lo + 32].tobytes().hex():
            raise ValueError("independent implementation mismatch")
    return ht


if __name__ == "__main__":
    root = Path(os.environ["POE_DIR"])
    public = root / "q32/results"
    generate(root / "private/q32/wtree", public / "model.json", public / "decode_weights.json")
