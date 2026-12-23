"""OFTM (Orthogonal Fast-Transform Masking) CPU reference, quantizers, and entropy tools.

CPU only: do not initialize CUDA. Run with CUDA_VISIBLE_DEVICES="".
Construction:
  For weight matrix W of shape (m, n), choose the larger side L = max(m, n)
  (output side if m >= n, input side if n > m; L must be a multiple of block_size=256).
  From a fresh per-matrix seed:
    Q = prod_{r=0}^{D-1} (H_256 @ diag(s_r) @ Pi_r)     [exact orthogonal: Q^T Q = I]
    B = sparse matrix (m, n) with k_B = 4 non-zeros per row, uniform matrix-RMS
        sigma_B = (beta / sqrt(k_B)) * max(||W||_F / sqrt(m * n / k_B * ...))
        Specifically, so E[||B||_F^2] = beta^2 * max(||W||_F^2, m*n*sigma_floor^2):
        each of the k_B non-zeros per row has std = beta * max(rms(W), sigma_floor) * sqrt(n / k_B).
        Wait: check! Each row has n entries, total E[||row_W||^2] = n * rms(W)^2.
        With k_B non-zeros in row i of B, E[||row_B||^2] = k_B * sigma_nz^2.
        Setting k_B * sigma_nz^2 = beta^2 * n * rms_eff^2 => sigma_nz = beta * rms_eff * sqrt(n / k_B).
        (Matches phase1b uniform Frobenius ||B||_F = beta ||W||_F, with an absolute floor for W=0!)
  Encode (deterministic):
    Output side (m >= n): M = Q @ (W + B),   C = quant(M),   infer: y = Q^T (C x) - B x
    Input  side (n >  m): M = (W + B) @ Q,   C = quant(M),   infer: y = C (Q^T x) - B x
"""
import math
import os
import json
import lzma
import numpy as np
import torch
from scipy import sparse as sp
from scipy.stats import norm
from safetensors import safe_open

TILE = 128
H_BLK = 256
LN2 = math.log(2.0)
DM_PRIORS = (16, 64, 256, 1024, 4096, 16384)


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (H_256, normalized by 1/16)
# ---------------------------------------------------------------------------
def _make_hadamard(n=H_BLK):
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


H256_F64 = torch.from_numpy(_make_hadamard(H_BLK))
H256_F32 = H256_F64.float()
H256_BF16 = H256_F32.bfloat16()


def apply_h256(X, axis=0):
    """Apply normalized H_256 along `axis` (0 or 1) of 2D tensor X (or 1D tensor)."""
    is_1d = (X.ndim == 1)
    if is_1d:
        X = X.unsqueeze(1)
        axis = 0
    if X.dtype == torch.float64:
        H = H256_F64
    elif X.dtype == torch.float32:
        H = H256_F32
    elif X.dtype == torch.bfloat16:
        H = H256_BF16
    else:
        H = H256_F32.to(X.dtype)

    if axis == 0:
        m, n = X.shape
        assert m % H_BLK == 0, f"m={m} not divisible by {H_BLK}"
        # reshape (m//256, 256, n) -> H @ block
        Y = torch.matmul(H, X.reshape(m // H_BLK, H_BLK, n)).reshape(m, n)
    else:
        m, n = X.shape
        assert n % H_BLK == 0, f"n={n} not divisible by {H_BLK}"
        # (m, n//256, 256) @ H (H is symmetric!)
        Y = torch.matmul(X.reshape(m, n // H_BLK, H_BLK), H).reshape(m, n)
    return Y.squeeze(1) if is_1d else Y


# ---------------------------------------------------------------------------
# OFTM Specification: Q = prod_{r=0}^{D-1} (H_256 @ diag(s_r) @ Pi_r)
# ---------------------------------------------------------------------------
class OFTMSpec:
    """Deterministic per-matrix orthogonal transform Q and sparse additive mask B."""

    def __init__(self, m, n, D=12, beta=0.3, k_B=4, seed=42, sigma_floor=0.02, w_rms=None):
        self.m = int(m)
        self.n = int(n)
        self.side = "left" if m >= n else "right"
        self.L = max(m, n)
        assert self.L % H_BLK == 0, f"L={self.L} not divisible by {H_BLK}"
        self.D = int(D)
        self.beta = float(beta)
        self.k_B = int(k_B)
        self.seed = int(seed)
        self.sigma_floor = float(sigma_floor)

        rng = np.random.default_rng(seed)
        self.perms = []
        self.inv_perms = []
        self.signs_f64 = []
        self.signs_f32 = []
        self.signs_bf16 = []
        for _ in range(D):
            p = rng.permutation(self.L).astype(np.int64)
            inv_p = np.empty_like(p)
            inv_p[p] = np.arange(self.L, dtype=np.int64)
            s = rng.choice([-1.0, 1.0], size=self.L).astype(np.float64)
            self.perms.append(torch.from_numpy(p))
            self.inv_perms.append(torch.from_numpy(inv_p))
            self.signs_f64.append(torch.from_numpy(s))
            self.signs_f32.append(torch.from_numpy(s.astype(np.float32)))
            self.signs_bf16.append(torch.from_numpy(s.astype(np.float32)).bfloat16())

        # Build sparse B with k_B distinct columns per row, uniform matrix-RMS
        # Note: draw unit-variance template first, scale by beta * max(w_rms, sigma_floor) * sqrt(n / k_B)
        rows = np.repeat(np.arange(m, dtype=np.int32), k_B)
        # Fast collision-free k_B column indices per row using stratified random offsets or per-row choice
        # Vectorized: pick k_B indices in [0, n) with rare collision repair
        cols = rng.integers(0, n, size=(m, k_B), dtype=np.int32)
        for j in range(1, k_B):
            dup = np.any(cols[:, :j] == cols[:, j:j + 1], axis=1)
            while np.any(dup):
                cols[dup, j] = rng.integers(0, n, size=int(dup.sum()), dtype=np.int32)
                dup = np.any(cols[:, :j] == cols[:, j:j + 1], axis=1)
        vals_unit = rng.standard_normal(size=(m, k_B), dtype=np.float64)
        self.B_rows = rows
        self.B_cols = cols.reshape(-1)
        self.B_vals_unit = vals_unit.reshape(-1)
        self.B_scale = None
        self.B_csr = None
        if w_rms is not None:
            self.set_w_rms(w_rms)

    def set_w_rms(self, w_rms):
        eff_rms = max(float(w_rms), self.sigma_floor)
        self.B_scale = self.beta * eff_rms * math.sqrt(self.n / self.k_B)
        self.B_csr = sp.csr_matrix(
            (self.B_vals_unit * self.B_scale, (self.B_rows, self.B_cols)),
            shape=(self.m, self.n),
            dtype=np.float64,
        )

    def _signs(self, r, dtype):
        if dtype == torch.float64:
            return self.signs_f64[r]
        if dtype == torch.float32:
            return self.signs_f32[r]
        if dtype == torch.bfloat16:
            return self.signs_bf16[r]
        return self.signs_f32[r].to(dtype)

    def apply_Q_vec(self, x, transpose=False, rounds=None):
        """Apply Q (or Q^T) to vector/batch X of shape (L,) or (L, B).
        Q = F_{D-1} ... F_1 F_0 where F_r = H_256 @ diag(s_r) @ Pi_r.
        Note: Pi_r v = v[perm_r]; Pi_r^T v = v[inv_perm_r].
        So F_r(v)   = H_256(s_r * v[perm_r]).
           F_r^T(v) = (s_r * H_256(v))[inv_perm_r].
        """
        is_1d = (x.ndim == 1)
        Y = x.unsqueeze(1) if is_1d else x
        assert Y.shape[0] == self.L
        if rounds is None:
            r_list = range(self.D - 1, -1, -1) if transpose else range(self.D)
        else:
            r_list = rounds
        for r in r_list:
            s = self._signs(r, Y.dtype).unsqueeze(1)
            if not transpose:
                Y = Y[self.perms[r]] * s
                Y = apply_h256(Y, axis=0)
            else:
                Y = apply_h256(Y, axis=0) * s
                Y = Y[self.inv_perms[r]]
        return Y.squeeze(1) if is_1d else Y

    def apply_Q_mat(self, M, transpose=False, rounds=None):
        """Apply Q (or Q^T) to matrix M on self.side ('left': Q @ M, 'right': M @ Q).
        For right side:
          M @ Q = (Q^T @ M^T)^T
          M @ Q^T = (Q @ M^T)^T
        """
        if self.side == "left":
            return self.apply_Q_vec(M, transpose=transpose, rounds=rounds)
        else:
            # M @ Q = (Q^T @ M^T)^T
            return self.apply_Q_vec(M.t().contiguous(), transpose=(not transpose), rounds=rounds).t().contiguous()

    def add_B_to_dense(self, W):
        """Return W + B (dense float64/float32 tensor, does not mutate W)."""
        assert self.B_csr is not None, "Call set_w_rms first"
        out = W.clone()
        rows_t = torch.from_numpy(self.B_rows.astype(np.int64))
        cols_t = torch.from_numpy(self.B_cols.astype(np.int64))
        vals_t = torch.from_numpy((self.B_vals_unit * self.B_scale)).to(out.dtype)
        out[rows_t, cols_t] += vals_t
        return out

    def matmul_B(self, X):
        """Compute B @ X where X has shape (n, batch) -> (m, batch), preserving dtype."""
        assert self.B_csr is not None
        x_np = X.float().numpy()
        y_np = self.B_csr.dot(x_np)
        return torch.from_numpy(y_np).to(X.dtype)

    def encode_exact_float(self, W, rounds=None, include_B=True):
        """Compute M = Q(W+B) [left] or (W+B)Q [right] in W's dtype."""
        WB = self.add_B_to_dense(W) if (include_B and self.beta > 0) else W
        return self.apply_Q_mat(WB, transpose=False, rounds=rounds)

    def infer_from_C(self, C_deq, X, corr_dtype=torch.float32, act_fp8=False):
        """Compute Y = W_hat @ X from dequantized C_deq (m, n) and activations X (n, B).
        If act_fp8=True, quantize the GEMM input activation per-token to E4M3 (matching W8A8 serving).
        """
        def _q_act(A):
            if not act_fp8:
                return A.to(torch.float32)
            # per-token (per-column of A) E4M3 quantization
            amax = A.float().abs().amax(dim=0, keepdim=True).clamp_min(1e-12)
            sc = amax / 448.0
            q = (A.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc
            return q

        if self.side == "left":
            # y = Q^T (C @ x) - B @ x
            Cx = torch.matmul(C_deq.float(), _q_act(X))
            y_q = self.apply_Q_vec(Cx.to(corr_dtype), transpose=True).float()
            y_b = self.matmul_B(X.to(corr_dtype)).float() if self.beta > 0 else 0.0
            return y_q - y_b
        else:
            # y = C @ (Q^T @ x) - B @ x
            qtx = self.apply_Q_vec(X.to(corr_dtype), transpose=True)
            y_c = torch.matmul(C_deq.float(), _q_act(qtx))
            y_b = self.matmul_B(X.to(corr_dtype)).float() if self.beta > 0 else 0.0
            return y_c - y_b


# ---------------------------------------------------------------------------
# Quantizers: Block-FP8 E4M3 (128x128 tile) & Analytical Gaussian f^a Codebook
# ---------------------------------------------------------------------------
def gaussian_fa_levels(a=0.75, n_levels=256):
    """Exact universal codebook for standard Gaussian Z ~ N(0,1) under density g ~ f^a ~ N(0, 1/a)."""
    q = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels
    lv = norm.ppf(q) / math.sqrt(a)
    return torch.from_numpy(lv.astype(np.float32))


def tile_rms(W):
    o, i = W.shape
    assert o % TILE == 0 and i % TILE == 0
    Wf = W.float().reshape(o // TILE, TILE, i // TILE, TILE)
    return Wf.pow(2).mean(dim=(1, 3)).sqrt().clamp_min(1e-30)


def tile_amax(W):
    o, i = W.shape
    assert o % TILE == 0 and i % TILE == 0
    Wf = W.float().reshape(o // TILE, TILE, i // TILE, TILE)
    return Wf.abs().amax(dim=(1, 3)).clamp_min(1e-30)


def expand_tile(S, o, i):
    return S.repeat_interleave(TILE, 0).repeat_interleave(TILE, 1)


def quant_e4m3_tile(W):
    """Block-FP8 E4M3 with one FP32 amax/448 scale per 128x128 tile.
    Returns (codes_uint8, deq_fp32, scales_fp32).
    """
    S = tile_amax(W) / 448.0
    Se = expand_tile(S, *W.shape)
    q_fp8 = (W.float() / Se).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    codes = q_fp8.view(torch.uint8)
    deq = q_fp8.float() * Se
    return codes, deq, S


def quant_cb8_tile(W, levels):
    """8-bit codebook quantization with one FP32 RMS scale per 128x128 tile.
    Returns (codes_uint8, deq_fp32, scales_fp32).
    """
    S = tile_rms(W)
    Se = expand_tile(S, *W.shape)
    z = W.float() / Se
    mids = (levels[1:] + levels[:-1]) * 0.5
    codes = torch.bucketize(z, mids).to(torch.uint8)
    deq = levels[codes.long()] * Se
    return codes, deq, S


def quant_bf16(W):
    q = W.to(torch.bfloat16)
    return q.view(torch.uint16), q.float(), None


# ---------------------------------------------------------------------------
# Entropy & Compressibility Metrics (matching committed_formats/tradeoff.py)
# ---------------------------------------------------------------------------
def _H_mm(counts):
    c = counts.double()
    n = c.sum().item()
    if n == 0:
        return 0.0
    nz = c[c > 0]
    p = nz / n
    h = -(p * torch.log2(p)).sum().item()
    mm = (nz.numel() - 1) / (2.0 * n * LN2)
    return h + mm


def cond_entropy(ctx, nctx, x, nsym=256):
    j = torch.bincount((ctx.long() * nsym + x.long()).flatten(), minlength=nctx * nsym).reshape(nctx, nsym)
    return _H_mm(j.flatten()) - _H_mm(j.sum(1))


def tile_dm_bits(codes):
    """Exact tile-adaptive Dirichlet-mixture code length (from tradeoff.py)."""
    o, i = codes.shape
    cl = codes.long()
    tid = (torch.arange(o)[:, None] // TILE) * (i // TILE) + torch.arange(i)[None] // TILE
    th = torch.bincount((tid * 256 + cl).flatten(), minlength=(o // TILE) * (i // TILE) * 256).reshape(-1, 256).double()
    hist = th.sum(0)
    p = (hist + 0.5) / (hist.sum() + 128.0)
    n = th.sum(1)
    best = math.inf
    for A in DM_PRIORS:
        ap = A * p
        L = (torch.lgamma(n + A) - math.lgamma(A) - (torch.lgamma(th + ap) - torch.lgamma(ap)).sum(1)).sum().item() / LN2
        best = min(best, L)
    return (best + math.log2(len(DM_PRIORS))) / codes.numel()


def entropy_report(codes_u8, scales=None, run_lzma=True):
    """Compute marginal, left/up conditional, tile_dm, and LZMA bits/byte."""
    flat = codes_u8.flatten().long()
    h0 = _H_mm(torch.bincount(flat, minlength=256))
    h_left = cond_entropy(codes_u8[:, :-1], 256, codes_u8[:, 1:], 256)
    h_up = cond_entropy(codes_u8[:-1, :], 256, codes_u8[1:, :], 256)
    h_dm = tile_dm_bits(codes_u8)
    out = dict(
        H0=round(h0, 4),
        H_left=round(h_left, 4),
        H_up=round(h_up, 4),
        H_tile_dm=round(h_dm, 4),
        saving_H0_pct=round(100.0 * (1.0 - h0 / 8.0), 3),
        saving_best_pct=round(100.0 * (1.0 - min(h0, h_left, h_up, h_dm) / 8.0), 3),
    )
    if run_lzma:
        # Compress first 4 MiB (fast & representative)
        raw = codes_u8.numpy().tobytes()[: 4 * 1024 * 1024]
        comp = lzma.compress(raw, preset=3)
        out["lzma_bits_per_byte"] = round(8.0 * len(comp) / len(raw), 4)
        out["lzma_saving_pct"] = round(100.0 * (1.0 - len(comp) / len(raw)), 3)
    return out


# ---------------------------------------------------------------------------
# Safetensors Loader for Qwen3-8B and Qwen3-32B
# ---------------------------------------------------------------------------
SNAPSHOTS = {
    "8B": __import__("common.paths", fromlist=["snapshot"]).snapshot("Qwen/Qwen3-8B"),
    "32B": __import__("common.paths", fromlist=["snapshot"]).snapshot("Qwen/Qwen3-32B"),
}


class ModelLoader:
    def __init__(self, size="8B"):
        self.root = SNAPSHOTS[size]
        with open(os.path.join(self.root, "model.safetensors.index.json")) as f:
            self.wmap = json.load(f)["weight_map"]

    def load(self, name):
        shard = self.wmap[name]
        with safe_open(os.path.join(self.root, shard), framework="pt", device="cpu") as f:
            return f.get_tensor(name).float()

    def load_layer_matrices(self, layer):
        p = f"model.layers.{layer}"
        q = self.load(f"{p}.self_attn.q_proj.weight")
        k = self.load(f"{p}.self_attn.k_proj.weight")
        v = self.load(f"{p}.self_attn.v_proj.weight")
        o = self.load(f"{p}.self_attn.o_proj.weight")
        gate = self.load(f"{p}.mlp.gate_proj.weight")
        up = self.load(f"{p}.mlp.up_proj.weight")
        down = self.load(f"{p}.mlp.down_proj.weight")
        norm_in = self.load(f"{p}.input_layernorm.weight")
        norm_post = self.load(f"{p}.post_attention_layernorm.weight")
        return {
            "qkv": torch.cat([q, k, v], dim=0),
            "o_proj": o,
            "gate": gate,
            "up": up,
            "gate_up": torch.cat([gate, up], dim=0),
            "down": down,
            "norm_in": norm_in,
            "norm_post": norm_post,
        }
