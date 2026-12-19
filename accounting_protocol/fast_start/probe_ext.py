"""Build only in scratch. Reuse chal's actual lane body and b3k's actual tree."""
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import b3k
import chal


def once(text, anchor, repl):
    if text.count(anchor) != 1:
        raise ValueError(f"source has changed at {anchor!r}")
    return text.replace(anchor, repl)


def source():
    b = b3k.SRC.replace("@ROUNDS@", b3k._rounds_src())
    b = (b[b.index("typedef unsigned long long"):b.index("#define RT")] +
         b[b.index("// chunk CVs of a contiguous"):b.index("// PRF filler:")])
    c = chal.SRC
    helpers = c[c.index("#define GOLD"):c.index("@B3@")]
    k = c[c.index("template <int MODE>"):c.index("void chain(")]
    plain = k
    # Match the 56-register baseline. Rounding 62 to 64 per thread would
    # leave no registers for the parked gate beside two logged blocks.
    k = once(k, "__launch_bounds__(512, 2) chain_kernel", "__maxnreg__(56) traced_chain")
    k = once(k, "u64* __restrict__ sink)", "u64* __restrict__ sink, Stamp* __restrict__ stamps)")
    k = once(k, "  const u32 g = L % G;", """  if (t == 0) {
    stamps[L].start = now_ns();
    stamps[L].sm = smid();
  }
  const u32 g = L % G;""")
    k = once(k, "  if (MODE == 0) {", """  if (t == 0) stamps[L].last = now_ns();
  if (MODE == 0) {""")
    src = (HERE / "probe.cu").read_text()
    return once(once(once(src, "@BLAKE3@", b), "@CHAIN@", plain + k), "@HELPERS@", helpers)


def build():
    from torch.utils.cpp_extension import load
    code = source()
    tag = "start_" + hashlib.sha256(code.encode()).hexdigest()[:12]
    root = Path(os.environ["POE_SCRATCH"]) / "lab-fast-start" / "build" / tag
    root.mkdir(exist_ok=True, parents=True)
    file = root / "probe.cu"
    if not file.exists() or file.read_text() != code:
        file.write_text(code)
    return load(name=tag, sources=[str(file)], build_directory=str(root),
                extra_cuda_cflags=["-O3", "-arch=sm_90", "-std=c++17", "-lineinfo", "-Xptxas=-v"])


if __name__ == "__main__":
    print(build().__name__)
