"""Launch-only diagnostic. Limit active challenge blocks per SM to two on the test H100."""
import responder

DYNAMIC = 80 * 1024


def once(text, key, new):
    if text.count(key) != 1:
        raise ValueError(f"source mismatch at {key!r}")
    return text.replace(key, new)


def limited(text):
    # The p2 device function uses 2048 bytes of static shared memory. Do
    # not touch it. Reserve additional shared memory in the launch only.
    block = """
  constexpr int reservation = @BYTES@;
  int occupancy = 0;
  TORCH_CHECK(cudaFuncSetAttribute(rsp_chain<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   reservation) == cudaSuccess, "reserve dynamic shared memory");
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, rsp_chain<1>, 256, reservation)
                 == cudaSuccess && occupancy == 2, "requires two blocks per SM");
""".replace("@BYTES@", str(DYNAMIC))
    key = "  s->g[2] = 0;"
    text = once(text, key, key + block)
    text = once(text, "rsp_chain<1><<<(unsigned)(nlanes / 16), 256, 0, s->st>>>",
                "rsp_chain<1><<<(unsigned)(nlanes / 16), 256, reservation, s->st>>>")
    if "answer_resources()" in text:
        text = once(text, "&blocks, rsp_chain<1>, 256, 0)", f"&blocks, rsp_chain<1>, 256, {DYNAMIC})")
    return text


def apply():
    old = responder.source

    def source(p2=False):
        if not p2:
            raise ValueError("use p2")
        return limited(old(p2))

    responder.source = source
