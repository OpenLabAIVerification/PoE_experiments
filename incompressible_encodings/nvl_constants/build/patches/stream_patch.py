# patch kernels.cu: streaming (sequential, coalesced) variant of k_rand and the mixed butterfly-like op (OPK 4)
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) >= 1, old[:80]
    s = s.replace(old, new) if cnt == 0 else s.replace(old, new, cnt)

rep("// OPK: 0 none (XOR fold only), 1 IMAD (mad.lo.u32), 2 Montgomery 64-bit modmul, 3 Goldilocks modmul.\ntemplate <int U, int OPK>",
    "// OPK: 0 none (XOR fold only), 1 IMAD (mad.lo.u32), 2 Montgomery 64-bit modmul, 3 Goldilocks modmul,\n"
    "// 4 mixed (IMAD, LOP3, funnel shift, XOR in turn, as a butterfly keystream decoder would).\n"
    "// SEQ: streaming instead of random: load k of iteration it reads the 16 B at index ((it * L + k) * nth + gid) from\n"
    "// base (fully coalesced; the whole grid reads one contiguous range of nth * iters * 64 bytes).\ntemplate <int U, int OPK, bool SEQ>")
rep("__launch_bounds__(256, 4) k_rand(const unsigned char* __restrict__ base, u32 nunits, u32 iters, u32 M,",
    "__launch_bounds__(256, 4) k_rand(const unsigned char* __restrict__ base, u32 nunits, u32 iters, u32 M,")
rep("  const u64 gid = blockIdx.x * (u64)blockDim.x + threadIdx.x;\n  uint4 cur[L], nxt[L];",
    "  const u64 gid = blockIdx.x * (u64)blockDim.x + threadIdx.x;\n  const u64 nth = gridDim.x * (u64)blockDim.x;\n  uint4 cur[L], nxt[L];")
rep("  for (int k = 0; k < L; ++k) cur[k] = __ldcg(raddr<U, UPW>(base, t, wid, iters, 0u, k, seed, nunits));",
    "  for (int k = 0; k < L; ++k) cur[k] = SEQ ? __ldcs(reinterpret_cast<const uint4*>(base) + ((u64)k * nth + gid))\n"
    "                                         : __ldcg(raddr<U, UPW>(base, t, wid, iters, 0u, k, seed, nunits));")
rep("      for (int k = 0; k < L; ++k) nxt[k] = __ldcg(raddr<U, UPW>(base, t, wid, iters, it + 1, k, seed, nunits));",
    "      for (int k = 0; k < L; ++k)\n"
    "        nxt[k] = SEQ ? __ldcs(reinterpret_cast<const uint4*>(base) + (((u64)(it + 1) * L + k) * nth + gid))\n"
    "                     : __ldcg(raddr<U, UPW>(base, t, wid, iters, it + 1, k, seed, nunits));")
rep("    if (OPK == 0 || OPK == 1) {\n      a0 ^= x0; a1 ^= x1; a2 ^= x2; a3 ^= x3;\n    }",
    "    if (OPK == 0 || OPK == 1 || OPK == 4) {\n      a0 ^= x0; a1 ^= x1; a2 ^= x2; a3 ^= x3;\n    }\n"
    "    if (OPK == 4) {                          // groups of 4: IMAD, LOP3, funnel shift, XOR (each feeds the next)\n"
    "#pragma unroll 4\n"
    "      for (u32 i = 0; i < q; ++i) {\n"
    "        a0 = p_mad(a0, a3, x0); a1 = p_lop3(a1, a0, x1); a2 = p_shf(a2, a1, x2); a3 = a3 ^ a2;\n"
    "      }\n"
    "      if (rem > 0) a0 = p_mad(a0, a3, x0);\n"
    "      if (rem > 1) a1 = p_lop3(a1, a0, x1);\n"
    "      if (rem > 2) a2 = p_shf(a2, a1, x2);\n"
    "    }")
rep("  if (OPK == 0 || OPK == 1) r = ((u64)(a0 ^ a2) << 32", "  if (OPK == 0 || OPK == 1 || OPK == 4) r = ((u64)(a0 ^ a2) << 32")
# launchers
rep("template <int U, int OPK> static int64_t rand_t(", "template <int U, int OPK, bool SEQ = false> static int64_t rand_t(")
rep("  auto kern = k_rand<U, OPK>;\n", "  auto kern = k_rand<U, OPK, SEQ>;\n")
rep("""int64_t grid_threads(int64_t kind, int64_t U, int64_t opk) {
  int b = 0;
  if (kind == 0) {
    if (U == 128) { if (opk == 0) b = occ(k_rand<128, 0>); else if (opk == 1) b = occ(k_rand<128, 1>);
                    else if (opk == 2) b = occ(k_rand<128, 2>); else b = occ(k_rand<128, 3>); }
    else b = occ(k_rand<1024, 0>);
  } else b = occ(k_bulk);""",
"""int64_t grid_threads(int64_t kind, int64_t U, int64_t opk) {
  int b = 0;
  if (kind == 0) {
    if (U == 128) { if (opk == 0) b = occ(k_rand<128, 0, false>); else if (opk == 1) b = occ(k_rand<128, 1, false>);
                    else if (opk == 2) b = occ(k_rand<128, 2, false>); else b = occ(k_rand<128, 3, false>); }
    else b = occ(k_rand<1024, 0, false>);
  } else if (kind == 2) {
    b = opk == 4 ? occ(k_rand<128, 4, true>) : occ(k_rand<128, 0, true>);
  } else b = occ(k_bulk);""")
rep("""int64_t bulk(int64_t base, int64_t n16, int64_t out, int64_t clk, int64_t blocks) {""",
"""// streaming reads (+ OPK 0 or 4 work): the grid reads nth * iters * 64 contiguous bytes from base (<= avail_bytes)
int64_t stream_read(int64_t opk, int64_t base, int64_t avail_bytes, int64_t iters, int64_t M, int64_t out, int64_t clk,
                    int64_t blocks) {
  TORCH_CHECK(iters >= 1 && iters < (1LL << 31) && M >= 0 && M < (1LL << 24) && base % 16 == 0 && out % 8 == 0, "args");
  TORCH_CHECK((opk == 0 && M == 0) || opk == 4, "opk / M");
  const int64_t g = blocks > 0 ? blocks : grid_threads(2, 128, opk) / 256;
  TORCH_CHECK(g * 256 * iters * 64 <= avail_bytes, "stream range exceeds the region");
  if (opk == 4) return rand_t<128, 4, true>(base, 1, iters, M, 0, 0, 0, out, clk, g);
  return rand_t<128, 0, true>(base, 1, iters, M, 0, 0, 0, out, clk, g);
}
int64_t bulk(int64_t base, int64_t n16, int64_t out, int64_t clk, int64_t blocks) {""")
open(p, "w").write(s)
print("patched")
