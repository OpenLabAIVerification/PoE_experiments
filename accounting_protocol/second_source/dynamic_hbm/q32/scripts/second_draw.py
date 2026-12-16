"""Local witness. The private path and model are never inputs."""

import argparse
from pathlib import Path

from hbm32.second_draw import create

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("public", type=Path)
    folder = ap.parse_args().public
    print(create(folder / "roots.json", folder / "second.json"))
