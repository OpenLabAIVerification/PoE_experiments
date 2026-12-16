"""Private reference audit. Reads the private journal and returns only aggregate diagnostics."""

import argparse
import json

from hbm32.coverage import inspect
from hbm32.image import PRIVATE, RESULTS

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seconds", type=int)
    args = p.parse_args()
    folder = RESULTS / args.name
    # Matched pairs use a nested path such as long_2/0, with one common issuer.
    out = inspect(folder, PRIVATE / args.name, args.seconds, corpus=PRIVATE / "corpus.bin")
    (folder / "coverage.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for label, w in out["windows"].items():
        print(label, w["duration_s"], w["fraction_of_nonweight"])
