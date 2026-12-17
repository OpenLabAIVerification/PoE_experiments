"""Build chain.cu in scratch, with chal.py's own helpers (mix, smid, ldcg) pasted in."""
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import chal  # noqa: E402


def source():
    c = chal.SRC
    helpers = c[c.index("#define GOLD"):c.index("@B3@")]
    src = (HERE / "chain.cu").read_text()
    if src.count("@HELPERS@") != 1:
        raise ValueError("chain.cu has changed at @HELPERS@")
    return src.replace("@HELPERS@", helpers)


def digest():
    return hashlib.sha256(source().encode()).hexdigest()


def build():
    from torch.utils.cpp_extension import load
    code = source()
    tag = "side_" + digest()[:12]
    root = Path(os.environ["POE_SCRATCH"]) / "side-by-side" / "build" / tag
    root.mkdir(exist_ok=True, parents=True)
    file = root / "chain.cu"
    if not file.exists() or file.read_text() != code:
        file.write_text(code)
    return load(name=tag, sources=[str(file)], build_directory=str(root),
                extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "-lineinfo", "-Xptxas=-v"])


if __name__ == "__main__":
    print(build().__name__)
