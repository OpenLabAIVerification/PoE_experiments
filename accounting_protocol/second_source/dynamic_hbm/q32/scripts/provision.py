"""Simulate the independent pad issuer with a local process. No GPU or service secret."""

import argparse
import json
import os
import time
from pathlib import Path

from blake3 import blake3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--gib", type=int, default=32)
    a = parser.parse_args()
    if a.gib <= 0 or a.manifest.exists():
        raise ValueError("use a new manifest and positive GiB count")
    start = time.monotonic()
    os.umask(0o077)
    sizes = []
    h = blake3(max_threads=8)
    with a.corpus.open("xb") as f:
        for i in range(16 * a.gib):
            data = os.urandom(64 << 20)
            f.write(data)
            h.update(data)
            sizes.append(blake3(data, max_threads=8).hexdigest())
            if i % 16 == 15:
                print((i + 1) // 16, "GiB", round(time.monotonic() - start, 1), "s")
        f.flush()
        os.fsync(f.fileno())
    # Only the research issuer and the private checker receive the corpus.
    d = dict(
        bytes=a.corpus.stat().st_size,
        blake3=h.hexdigest(),
        segment_bytes=64 << 20,
        segments=sizes,
        source="one-time OS random test corpus",
        seconds=time.monotonic() - start,
    )
    a.manifest.write_text(json.dumps(d, indent=2) + "\n")
    print(d["blake3"])


if __name__ == "__main__":
    main()
