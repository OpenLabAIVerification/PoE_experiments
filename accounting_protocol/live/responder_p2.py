"""Generate the live two-chain implementation from the tested side_by_side kernel.

Only the benchmark's timestamps and SM bitmap are removed. A 256-thread
block has eight warps, each claiming two lanes. The existing launch grid,
nonce words, skip flag, page table, checkpoint layout and keyed root apply.
"""
from pathlib import Path

CHAIN = Path(__file__).resolve().parents[1] / "side_by_side" / "chain.cu"


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"source has changed at {old!r}")
    return text.replace(old, new)


def _between(text, start, end):
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError(f"source has changed between {start!r} and {end!r}")
    return text[text.index(start):text.index(end)]


def specialize(src):
    kernel = _between(CHAIN.read_text(), "__device__ __forceinline__ u32 claim(", "__global__ void mark(")
    kernel = _once(kernel, ", u64* __restrict__ stamp)", ")")
    kernel = _once(kernel, _between(kernel, "  const u64 t0 = now_ns();", "  u32 L[LPW];"), "")
    kernel = _once(kernel, _between(kernel, "  if (t == 0) {\n    const u32 sm = smid();", "  const u64 npg ="), "")
    kernel = _once(kernel, """  if (t == 0) atomicMax(stamp + LAST, now_ns());
  if (lead) {
    stamp[CLK0] = c0; stamp[NS0] = t0;
    stamp[CLK1] = clock64(); stamp[NS1] = now_ns();
  }
""", "")
    src = _once(src, "chain_kernel<MODE>(pt, npages, G, nlanes, S, C, nw[0], nw[1], qcnt, contig, ck, sink);",
                "side_chain<2, 2, true>(pt, npages, G, nlanes, S, nw[0], nw[1], qcnt, ck);")
    src = _once(src, "rsp_chain<1><<<(unsigned)(nlanes / 16), 512,",
                "rsp_chain<1><<<(unsigned)(nlanes / 16), 256,")
    src = _once(src, '  TORCH_CHECK(wait_ns > 0, "responder: wait");',
                '''  TORCH_CHECK(C == 1 && contig == 1 && npages >= G, "p2 needs every checkpoint and equal slices");
  TORCH_CHECK(wait_ns > 0, "responder: wait");''')
    return kernel, src
