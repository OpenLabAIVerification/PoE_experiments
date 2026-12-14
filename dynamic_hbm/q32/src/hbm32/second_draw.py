"""Public sampling for a single distributed batch. No access to private inputs."""

import hashlib
import json
import secrets
from pathlib import Path

from kvproof.ledger import derive, encode


def create(roots_file, path):
    # The local witness process draws only after seeing the fixed roots.
    payload = Path(roots_file).read_bytes()
    receipt = dict(roots_sha256=hashlib.sha256(payload).hexdigest(), draw=secrets.token_hex(32))
    data = encode(receipt)
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def challenge(packet, roots_file, path, sha):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("unapproved second witness receipt")
    receipt = json.loads(payload)
    fixed = Path(roots_file).read_bytes()
    if hashlib.sha256(fixed).hexdigest() != receipt["roots_sha256"]:
        raise ValueError("changed post-step roots")
    public = json.loads(fixed)
    roots = public["roots"]
    if (
        public["profile"] != "q32/vllm-v-16-v1"
        or public["statement"] != hashlib.sha256(packet.statement()).hexdigest()
        or set(roots) != {"W", "Wkey", "R1", "R1key", "R2", "R2key"}
        or any(len(bytes.fromhex(r)) != 32 for r in roots.values())
    ):
        raise ValueError("wrong secondary commitment")
    if len(bytes.fromhex(receipt["draw"])) != 32:
        raise ValueError("invalid secondary draw")
    seed = derive("q32/v1/value", fixed, bytes.fromhex(receipt["draw"]))
    _, _, t, pair = packet.selection()
    chosen = sorted(range(256), key=lambda j: derive("q32/v1/pick", seed, bytes([j])))[:8]
    specs = [("embed",), ("rms", 0, 1)] + [("gemm", 0, "v", pair * 256 + j) for j in chosen]
    return t, roots, specs


def bridge_statement(packet, roots):
    return packet.statement() + bytes.fromhex(roots["R1"] + roots["R1key"])
