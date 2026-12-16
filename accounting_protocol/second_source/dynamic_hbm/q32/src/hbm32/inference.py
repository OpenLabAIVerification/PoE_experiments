"""Private openings linking the real worker's last batch to sampled layer-zero V."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from poc import b3commit as bc
from poc import blake3 as b3
from poc import emu, layer0, r1, zk
from poc.slices import Token, rmsnorm

from kvproof.challenges.paths import Tree
from kvproof.ledger import derive, encode

from .decode_weights import DIMS, WKEY, checkpoint, partial
from .norm import normalized
from .proving import opening, window_prefix
from .second_draw import bridge_statement, challenge


def flat(a):
    rows = a["kv"].view("<u2").reshape(16, 64, 8, 2, 128)
    return dict(
        tokens=a["tokens"].astype("<u4"),
        hidden=a["hidden"].view("<u2"),
        k=rows[:, :, :, 0].transpose(1, 0, 2, 3),
        v=rows[:, :, :, 1].transpose(1, 0, 2, 3),
    )


def validate_all(E, ck, path, window):
    """Private differential test only. Use all rows, never pick a matching row."""
    gt = ck.group("L0/v.w")
    gamma = ck.group("L0/rms1.w").reshape(-1)
    weights = ck.group("embed.w")
    count, upstream, local = 0, 0, 0
    for i in range(window.packet.start + 1, window.packet.end + 1):
        with np.load(path / f"{i}.npz") as f:
            a = flat(f)
        rows = weights[a["tokens"]]
        y = a["v"][0].reshape(16, 1024)
        own = normalized(E, rows, gamma)
        for j, row in enumerate(rows):
            old = rmsnorm(E, row, gamma, DIMS.eps, 16)
            upstream += int((layer0._gemv(E, old, gt) != y[j]).sum())
            local += int((layer0._gemv(E, own[j], gt) != y[j]).sum())
            count += 1024
    return dict(total=count, stock_differences=upstream, adapted_differences=local)


class ProofInput:
    def __init__(self, window, approved, compare=False):
        self.window = window
        self.packet = p = window.packet
        self.approved = approved
        self.prefix = window_prefix(window)
        state = window.validate()
        _, _, t, pair = p.selection()
        self.token = Token(DIMS, 16, t, [], [], layer0=True)
        self.ck = ck = checkpoint()
        self.folder = window.path
        E = emu.Emulator()
        if compare:
            self.stats = validate_all(E, ck, self.folder, window)
            print("private differential test", self.stats)
            if self.stats["adapted_differences"]:
                raise ValueError("unsupported deployed arithmetic")
        with np.load(self.folder / f"{p.end}.npz") as f:
            a = flat(f)
            self.slot = int(f["slots"][t])
            raw = f["kv"][t].tobytes()
        entry = state.table[self.slot]
        self.id = int(a["tokens"][t])
        if (
            int(entry["step"]) != p.end
            or int(entry["token"]) != self.id
            or not 0 <= self.id < DIMS.vocab
        ):
            raise ValueError("entry not from last cut")
        self.build(a, entry, raw, state.blind, E)

    def build(self, a, entry, raw, blind, E):
        p = self.packet
        _, _, t, pair = p.selection()
        ck = self.ck
        approved = self.approved
        native = Tree(raw, derive("q32/v1/row", blind), bytes(entry["kv"]))
        key = derive("q32/v1/interior", blind, p.statement())
        self.keys = {"W": WKEY, "R1": bc.key(key, "R1"), "R2": bc.key(key, "L0")}
        self.msg = r1.message(a, DIMS, 16)
        self.r1 = b3.Tree(self.msg, self.keys["R1"])
        tree = Tree(self.msg.tobytes(), self.keys["R1"], bytes.fromhex(self.r1.root))
        embed = ck.group("embed.w")[self.id]
        x = normalized(E, embed, ck.group("L0/rms1.w"))
        expected = layer0._gemv(E, x, ck.group("L0/v.w"))
        if not np.array_equal(a["v"][0, t].reshape(-1), expected):
            raise ValueError("projection disagrees with vLLM")
        # These proofs never refer to a key projection or RoPE. Reserve
        # their standard R2 positions under a canonical zero encoding.
        self.interior = {
            "embed": embed,
            "L0/rms1": x,
            "L0/k_proj": np.zeros(1024, "<u2"),
            "L0/k_norm": np.zeros((8, 128), "<u2"),
        }
        self.r2 = bc.HierTree(self.token.layouts["R2"], self.interior.__getitem__, self.keys["R2"])
        self.roots = {
            **{k: approved[k] for k in ("W", "Wkey")},
            "R1": self.r1.root,
            "R1key": bc.key_commitment(self.keys["R1"]),
            "R2": self.r2.root,
            "R2key": bc.key_commitment(self.keys["R2"]),
        }
        v0 = 193 + 2 * t + pair // 2
        self.bridge = (
            self.prefix
            + self.keys["R1"]
            + opening(tree, 0, 13)
            + opening(tree, v0, 13)
            + opening(native, pair, 8)
        )

    def publish_roots(self, public):
        with (public / "roots.json").open("xb") as f:
            f.write(
                encode(
                    dict(
                        profile="q32/vllm-v-16-v1",
                        statement=hashlib.sha256(self.packet.statement()).hexdigest(),
                        roots=self.roots,
                    )
                )
            )

    def publish(self, public):
        self.publish_roots(public)
        (self.folder / "bridge.private").write_bytes(self.bridge)
        (self.folder / "bridge.public").write_bytes(bridge_statement(self.packet, self.roots))

    def read(self, ref):
        tree, name, start, count = ref
        layout = self.token.layouts[tree]
        args = (self.keys[tree], layout, tree, name, int(start), count)
        if tree == "R1":
            return bc.open_leaves(self.r1, lambda lo, hi: self.msg[lo:hi], *args)
        if tree == "R2":
            return bc.open_hier(self.r2, self.interior.__getitem__, *args)
        if tree != "W":
            raise ValueError("tree")
        return bc.open_hier(self.wtree, self.ck.group, *args)

    def inputs(self, spec):
        aux = {"token_id": self.id} if spec[0] == "embed" else None
        inp = [self.read(r) for r in self.token.inputs(spec, aux)]
        out = self.token.output(spec)
        o = self.read((*out[:3], 1))
        return dict(element=list(spec), roots=self.roots), dict(
            witness=dict(inputs=inp, output=o, aux=aux)
        )

    def prove(self, public, sha, cmd):
        t, authoritative, specs = challenge(
            self.packet, public / "roots.json", public / "second.json", sha
        )
        if t != self.token.t or authoritative != self.roots:
            raise ValueError("wrong interior commitments")
        start = perf_counter()
        self.wtree = partial(Path(os.environ["POE_DIR"]) / "private/q32/wtree", self.approved)
        data = [self.inputs(s) for s in specs]
        prep = perf_counter() - start
        out, stats = zk.prove_token(str(self.folder), {}, self.token, data, cmd=cmd)
        if (
            stats["failed"]
            or stats["proven"] != len(specs)
            or any(x.get("system") != "zk" or "error" in x for _, x in out)
        ):
            (self.folder / "failure.json").write_text(json.dumps(stats))
            raise ValueError("an inference proof was omitted or failed")
        if cmd == "prove":
            src = Path(zk._proofs(str(self.folder), self.token))
            dst = Path(zk._proofs(str(public), self.token))
            if not src.is_dir() or dst.exists():
                raise ValueError("invalid proof directory")
            dst.parent.mkdir(exist_ok=True)
            dst.mkdir()
            for k in range(len(stats["batches"])):
                proof = src / f"{k}.bin"
                if proof.exists():
                    (dst / proof.name).write_bytes(proof.read_bytes())
            stats.update(
                preparation_s=prep,
                second_receipt=sha,
                coordinates=[s[-1] for s in specs[2:]],
                binary_sha256=hashlib.sha256(Path(os.environ["POC_ZK"]).read_bytes()).hexdigest(),
                patch_sha256=hashlib.sha256(
                    (Path(os.environ["Q32"]) / "patches/vllm_rmsnorm.patch").read_bytes()
                ).hexdigest(),
            )
            (public / "inference.json").write_text(json.dumps(stats, indent=2) + "\n")
        return stats
