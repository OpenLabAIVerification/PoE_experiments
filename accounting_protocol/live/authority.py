"""Supply the verifier's SPEC §4 filler as bytes from a CPU-only process.

The local machine simulates both parties. The authority owns a key file. The
protocol worker's interface to the authority receives only an anonymous file
of bytes. Offline the verifier independently generates the same bytes on GPU.
"""
import json
import multiprocessing
import os
import secrets
import subprocess
import sys

import torch

import b3k
import verify as spec


def _write(task):
    fd, first, kind, start, n, key = task
    _, tag = spec.FILLER[kind]
    block = b3k.fill_ref(key, tag, start, n)
    if os.pwrite(fd, block, first) != n:
        raise IOError("short filler write")


def _generate(fd, key_path, regions):
    secret = secrets.token_bytes(32)
    with open(key_path, "xb") as f:
        f.write(secret)
    keys = spec.filler_keys(secret)
    work, first = [], 0
    for kind, lo, hi in regions:
        key = keys[spec.FILLER[kind][0]]
        for a, b in spec.filler_segments(lo, hi):
            work.append((fd, first, kind, a, b-a, key))
            first += b-a
    os.ftruncate(fd, first)
    # The subprocess has no visible CUDA devices and never initializes CUDA.
    with multiprocessing.get_context("fork").Pool(8) as pool:
        pool.map(_write, work, chunksize=4)


def seed(key_path):
    """The bf512 path (live/seedfill.py): a fresh 32-byte filler seed for this session from the OS random source, in
    place of filler bytes. The seed is not secret; the authority keeps it to check the prover's record against."""
    value = secrets.token_bytes(32)
    with open(key_path, "xb") as f:
        f.write(value)
    return value


def supply(key_path, public, buffers, host):
    """Populate only filler regions and retain a pinned host copy for actual resets."""
    regions = [(x["kind"], x["lo"], x["hi"]) for x in spec.filler_map(public)]
    fd = os.memfd_create("verifier-filler")
    with os.fdopen(fd, "rb", buffering=0) as f:
        subprocess.run([sys.executable, __file__, str(fd), str(key_path), json.dumps(regions)],
                       pass_fds=(fd,), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True)
        for kind, lo, hi in regions:
            x = buffers[kind]
            if lo or x.nbytes != hi:
                raise ValueError("this live layout requires whole filler regions")
            src = host.get(kind)
            if src is None:  # no CPU copy retained for the static pad
                src = torch.empty_like(x, device="cpu")
            # A single read(2) is capped below 2 GiB on Linux.
            raw = memoryview(src.numpy()).cast("B")
            for offset in range(0, hi, 1 << 30):
                piece = raw[offset:offset+(1 << 30)]
                if f.readinto(piece) != len(piece):
                    raise IOError("short filler stream")
            x.copy_(src)
        if f.read(1):
            raise IOError("unconsumed filler bytes")


if __name__ == "__main__":
    _generate(int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]))
