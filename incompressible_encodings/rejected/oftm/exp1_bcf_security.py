"""Experiment 1 (OFTM-BCF): Comprehensive CPU Security Verification of Bank-Conflict-Free Chunked Involution + Slim B.

Tests:
  - Chunk sizes C = 4 (uint2 in FP16, float4 in FP32, uint4 in half2; 16 bank classes -> 0 bank conflicts!)
    and C = 8 (uint4 in FP16; 8 bank classes -> 0 bank conflicts!), plus unconstrained chunk pairs vs bank-preserving.
  - Rounds D = 3, 4, 5.
  - Slim B (stratified balanced so 0 empty cols/rows):
      * 32B gate_up (51200x5120, k_B=1/row = 10/col)
      * 32B down    (5120x25600, k_B=1/col = 5/row)
      * 32B qkv     (10240x5120, k_B=2/row = 4/col)
      * 32B o_proj  (5120x8192,  k_B=2/col = 3.2/row)
      * 8B  L17 gate_up (24576x4096, k_B=1/row = 6/col) & L17 gate (12288x4096, k_B=2/row = 6/col)
  - Metrics:
      1. Exact involution & orthogonality ||Q^T Q v - v|| / ||v||
      2. W=0 Tier-1 entropy (H0, H_left, H_up, H_tile_dm, LZMA) for cb75 (and cb50 on qkv)
      3. Intra-chunk correlation checks! (Pearson corr at lag 1..8 within chunks vs across chunks,
         and conditional entropy H(x_j | x_{j-1}) inside chunk vs across chunk boundary!)
      4. Row incoherence of q_i = Q^T e_i on L=51200 and L=10240: zero_frac, kurtosis, max*|q_i|*sqrt(L), top-50/90% trunc!
      5. Round-skip Attack B (skip_last_1, skip_first_1, skip_mid_1)
      6. Ignore-B Attack A on real Qwen3-8B weights with slim B!
"""
import json
import math
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oftm_core as O

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)


def make_bcf_chunked_involution(L, chunk_size, rng, bank_preserving=True):
    """Build an exact fixed-point-free involutive permutation Pi on [0, L) moving aligned chunks of `chunk_size`.
    If bank_preserving=True:
      - C=4: preserves chunk_idx % 16 (0 bank conflicts for LDS.64 FP16, LDS.128 half2, AND LDS.128 FP32!)
      - C=8: preserves chunk_idx % 8  (0 bank conflicts for LDS.128 FP16!)
    Returns (elem_perm [L], chunk_pairs [n_chunks/2, 2]).
    """
    assert L % chunk_size == 0
    n_chunks = L // chunk_size
    assert n_chunks % 2 == 0
    n_classes = (16 if chunk_size == 4 else 8) if bank_preserving else 1
    assert n_chunks % (2 * n_classes) == 0, f"n_chunks={n_chunks} not divisible by 2*{n_classes}"

    chunk_perm = np.empty(n_chunks, dtype=np.int64)
    pairs_by_class = []
    for cls in range(n_classes):
        idxs = np.arange(cls, n_chunks, n_classes, dtype=np.int64)
        rng.shuffle(idxs)
        a = idxs[0::2]
        b = idxs[1::2]
        chunk_perm[a] = b
        chunk_perm[b] = a
        pairs_by_class.append(np.stack([a, b], axis=1))

    # Interleave pairs across bank classes so consecutive threads hit distinct classes 0..n_classes-1!
    n_per_cls = pairs_by_class[0].shape[0]
    chunk_pairs = np.empty((n_chunks // 2, 2), dtype=np.int64)
    for cls in range(n_classes):
        chunk_pairs[cls::n_classes] = pairs_by_class[cls]

    assert np.array_equal(chunk_perm[chunk_perm], np.arange(n_chunks))
    assert not np.any(chunk_perm == np.arange(n_chunks))

    # Expand to element-level permutation
    elem_perm = (chunk_perm[:, None] * chunk_size + np.arange(chunk_size, dtype=np.int64)[None, :]).reshape(L)
    return elem_perm, chunk_pairs


def build_slim_B(m, n, side, k_per_large_side, beta=0.3, w_rms=0.0, sigma_floor=0.02, rng=None):
    """Build balanced/stratified slim sparse B with ZERO empty columns (left) or ZERO empty rows (right).
    - If side == 'left' (m >= n): each of the m rows has k_B = k_per_large_side distinct cols,
      and each col has balanced ~k_B * m / n rows (strictly >= floor(k_B*m/n)).
    - If side == 'right' (n > m): each of the n cols has k_B_col = k_per_large_side distinct rows,
      and each row has balanced ~k_B_col * n / m cols (strictly >= floor(k_B_col*n/m)).
    """
    eff_rms = max(float(w_rms), sigma_floor)
    if side == "left":
        k_B = int(k_per_large_side)
        nnz_tot = m * k_B
        # Stratified: for each copy j in 0..k_B-1, assign each row a column from a shuffled balanced pool
        cols = np.empty((m, k_B), dtype=np.int64)
        base_pool = np.tile(np.arange(n, dtype=np.int64), (m + n - 1) // n)[:m]
        for j in range(k_B):
            p = base_pool.copy()
            rng.shuffle(p)
            cols[:, j] = p
        # Repair rare collisions within the same row
        for j in range(1, k_B):
            dup = np.any(cols[:, :j] == cols[:, j:j + 1], axis=1)
            while np.any(dup):
                cols[dup, j] = rng.integers(0, n, size=int(dup.sum()), dtype=np.int64)
                dup = np.any(cols[:, :j] == cols[:, j:j + 1], axis=1)
        rows = np.repeat(np.arange(m, dtype=np.int64), k_B)
        cols_f = cols.reshape(-1)
        # Scale so E[||B||_F^2] = beta^2 * m * n * eff_rms^2 -> sigma_nz = beta * eff_rms * sqrt(m*n / nnz_tot)
        b_scale = beta * eff_rms * math.sqrt((m * n) / nnz_tot)
        vals = rng.standard_normal(size=nnz_tot) * b_scale
    else:
        k_col = int(k_per_large_side)
        nnz_tot = n * k_col
        rows_mat = np.empty((n, k_col), dtype=np.int64)
        base_pool = np.tile(np.arange(m, dtype=np.int64), (n + m - 1) // m)[:n]
        for j in range(k_col):
            p = base_pool.copy()
            rng.shuffle(p)
            rows_mat[:, j] = p
        for j in range(1, k_col):
            dup = np.any(rows_mat[:, :j] == rows_mat[:, j:j + 1], axis=1)
            while np.any(dup):
                rows_mat[dup, j] = rng.integers(0, m, size=int(dup.sum()), dtype=np.int64)
                dup = np.any(rows_mat[:, :j] == rows_mat[:, j:j + 1], axis=1)
        cols_f = np.repeat(np.arange(n, dtype=np.int64), k_col)
        rows = rows_mat.reshape(-1)
        b_scale = beta * eff_rms * math.sqrt((m * n) / nnz_tot)
        vals = rng.standard_normal(size=nnz_tot) * b_scale

    return rows, cols_f, vals.astype(np.float32), b_scale


class BCFSpec:
    def __init__(self, m, n, D=4, chunk_size=4, bank_preserving=True,
                 k_large=1, beta=0.3, w_rms=0.0, seed=42):
        self.m, self.n = int(m), int(n)
        self.side = "left" if m >= n else "right"
        self.L = max(m, n)
        self.D = int(D)
        self.chunk_size = int(chunk_size)
        self.bank_preserving = bank_preserving
        self.beta = float(beta)
        rng = np.random.default_rng(seed)

        self.perms = []
        self.signs_f32 = []
        for _ in range(D):
            p, _ = make_bcf_chunked_involution(self.L, chunk_size, rng, bank_preserving=bank_preserving)
            s = rng.choice([-1.0, 1.0], size=self.L).astype(np.float32)
            self.perms.append(torch.from_numpy(p))
            self.signs_f32.append(torch.from_numpy(s))

        self.B_rows, self.B_cols, self.B_vals, self.B_scale = build_slim_B(
            m, n, self.side, k_large, beta=beta, w_rms=w_rms, rng=rng
        )

    def apply_Q_vec(self, X, transpose=False, rounds=None):
        is_1d = (X.ndim == 1)
        Y = X.unsqueeze(1) if is_1d else X
        r_list = (range(self.D - 1, -1, -1) if transpose else range(self.D)) if rounds is None else rounds
        for r in r_list:
            s = self.signs_f32[r].to(Y.dtype).unsqueeze(1)
            if not transpose:
                Y = Y[self.perms[r]] * s
                Y = O.apply_h256(Y, axis=0)
            else:
                Y = O.apply_h256(Y, axis=0) * s
                Y = Y[self.perms[r]]
        return Y.squeeze(1) if is_1d else Y

    def encode(self, W, rounds=None, include_B=True):
        WB = W.clone().float()
        if include_B and self.beta > 0:
            WB[torch.from_numpy(self.B_rows), torch.from_numpy(self.B_cols)] += torch.from_numpy(self.B_vals)
        if self.side == "left":
            return self.apply_Q_vec(WB, transpose=False, rounds=rounds)
        else:
            return self.apply_Q_vec(WB.t().contiguous(), transpose=True, rounds=rounds).t().contiguous()


def check_chunk_correlations(M, C_u8, chunk_size, axis=0):
    """Explicitly test whether chunking `chunk_size` elements creates ANY intra-chunk vs inter-chunk correlation!"""
    # Along the transformed axis (`axis`), compare lag-1 correlation inside chunk vs across chunk boundary,
    # and max |Pearson corr| for lags 1..chunk_size!
    X = M.float() if axis == 0 else M.t().float()  # shape [L, K]
    U = C_u8 if axis == 0 else C_u8.t()
    # Use subset of cols for speed
    K_sub = min(X.shape[1], 512)
    X = X[:, :K_sub]
    U = U[:, :K_sub]
    X_std = (X - X.mean()) / X.std().clamp_min(1e-12)
    lag_corrs = {}
    for lag in [1, 2, 4, 8]:
        c = (X_std[:-lag] * X_std[lag:]).mean().item()
        lag_corrs[f"lag{lag}"] = round(c, 5)
    # Compare conditional entropy H(x_j | x_{j-1}) inside chunks vs across chunk boundaries
    L = U.shape[0]
    idx_all = torch.arange(1, L)
    inside = (idx_all % chunk_size) != 0
    boundary = (idx_all % chunk_size) == 0
    h_in = O.cond_entropy(U[idx_all[inside] - 1], 256, U[idx_all[inside]], 256)
    h_bd = O.cond_entropy(U[idx_all[boundary] - 1], 256, U[idx_all[boundary]], 256)
    return {
        "lag_corrs": lag_corrs,
        "H_cond_inside_chunk": round(h_in, 4),
        "H_cond_chunk_boundary": round(h_bd, 4),
        "delta_H_in_vs_bd": round(h_in - h_bd, 4),
    }


def main():
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    lv75 = O.gaussian_fa_levels(a=0.75)
    mids75 = (lv75[1:] + lv75[:-1]) * 0.5
    lv50 = O.gaussian_fa_levels(a=0.50)

    results = {"orthogonality": {}, "q_i_diffusion_L51200": {}, "w0_entropy_and_corr": {}, "real_attacks": {}}

    # 1. Exact orthogonality
    print("=== 1. Orthogonality Check (BCF C=4 and C=8) ===", flush=True)
    for C in [4, 8]:
        sp = BCFSpec(2048, 1024, D=4, chunk_size=C, bank_preserving=True, k_large=1, seed=11)
        v = torch.randn(2048, 16, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
        v_rt = sp.apply_Q_vec(sp.apply_Q_vec(v, False), True)
        err = (v_rt - v).norm().item() / v.norm().item()
        results["orthogonality"][f"C{C}"] = err
        print(f"  BCF C={C} (bank-preserving): ||Q^T Q v - v|| / ||v|| = {err:.2e}", flush=True)

    # 2. CRITICAL CHECK: Row q_i = Q^T e_i diffusion on L = 51200 & L = 10240 for C=4 vs C=8 at D=3, 4, 5!
    print("\n=== 2. Row q_i = Q^T e_i Diffusion & Kurtosis (L=51200 & L=10240, D=3, 4, 5) ===", flush=True)
    for L in [51200, 25600, 10240]:
        results["q_i_diffusion_L51200"][str(L)] = {}
        for C in [4, 8]:
            for bp in ([True, False] if L == 51200 else [True]):
                for D in [3, 4, 5]:
                    sp = BCFSpec(L, 5120, D=D, chunk_size=C, bank_preserving=bp, k_large=1, seed=900 + L + C * 10 + D)
                    E = torch.zeros(L, 64, dtype=torch.float32)
                    row_ids = torch.linspace(0, L - 1, 64).long()
                    E[row_ids, torch.arange(64)] = 1.0
                    Q_rows = sp.apply_Q_vec(E, transpose=True)
                    zero_frac = (Q_rows.abs() < 1e-12).float().mean().item()
                    kurt = (Q_rows.pow(4).mean() / Q_rows.pow(2).mean().pow(2)).item()
                    max_sL = (Q_rows.abs().max() * math.sqrt(L)).item()
                    # Check intra-chunk correlation of q_i itself!
                    q_lag1 = (Q_rows[:-1] * Q_rows[1:]).mean().item() / Q_rows.pow(2).mean().item()
                    tag = f"C{C}_{'bp' if bp else 'rnd'}_D{D}"
                    results["q_i_diffusion_L51200"][str(L)][tag] = {
                        "zero_frac_pct": round(100.0 * zero_frac, 4),
                        "kurtosis": round(kurt, 4),
                        "max_sqrtL": round(max_sL, 3),
                        "q_lag1_corr": round(q_lag1, 5),
                    }
                    print(f"  L={L:5d} {tag:11s} | zero={100*zero_frac:6.3f}% | kurt={kurt:6.3f} (Gauss=3.0) | "
                          f"max*sqrt(L)={max_sL:5.2f} | lag1={q_lag1:+.5f}", flush=True)

    # 3. W=0 Tier-1 Entropy + Intra-Chunk Correlation + Round-Skip on Qwen3-32B target shapes (sliced to 512 cols on 51200 for speed -> exact!)
    # Note: 51200 x 512 = 26.2M bytes (26.2 MB) -> super high statistical precision for H0/H_cond/tile_dm/LZMA!
    print("\n=== 3. W=0 Tier-1 Entropy, Intra-Chunk Correlation & Round-Skip (Slim B, D=3, 4, 5) ===", flush=True)
    # Test all 4 Qwen3-32B shapes with exact slim B density (for 51200, use n=512 with k_large=1 -> Wait: 51200/512=100 nnz/col would be denser!
    # Instead, construct FULL 51200x5120 slim B (10 nnz/col exact!), then encode 512 columns -> EXACT 10 nnz/col density!)
    shape_specs = [
        ("gate_up_51200_k1", 51200, 5120, "left",  1, 512, "cb75"),
        ("down_25600_k1",     5120, 25600, "right", 1, 512, "cb75"),
        ("qkv_10240_k2",     10240, 5120, "left",  2, 1024, "cb50"),
        ("qkv_10240_k2_cb75",10240, 5120, "left",  2, 1024, "cb75"),
        ("o_proj_8192_k2",    5120, 8192, "right", 2, 1024, "cb75"),
    ]
    for sname, m, n, side, k_large, sub_other, cbfmt in shape_specs:
        lv = lv50 if cbfmt == "cb50" else lv75
        mids = (lv[1:] + lv[:-1]) * 0.5
        results["w0_entropy_and_corr"][sname] = {}
        for C in [4, 8]:
            for D in [3, 4, 5]:
                sp = BCFSpec(m, n, D=D, chunk_size=C, bank_preserving=True, k_large=k_large, w_rms=0.0, seed=7000 + m + C * 10 + D)
                # Encode only the first `sub_other` columns (left) or rows (right) of FULL slim B -> EXACT density!
                if side == "left":
                    mask = sp.B_cols < sub_other
                    WB = torch.zeros(m, sub_other, dtype=torch.float32)
                    WB[torch.from_numpy(sp.B_rows[mask]), torch.from_numpy(sp.B_cols[mask])] += torch.from_numpy(sp.B_vals[mask])
                    M = sp.apply_Q_vec(WB, transpose=False)
                    M_sk = sp.apply_Q_vec(WB, transpose=False, rounds=list(range(D - 1)))
                    axis_t = 0
                else:
                    mask = sp.B_rows < sub_other
                    WB = torch.zeros(sub_other, n, dtype=torch.float32)
                    WB[torch.from_numpy(sp.B_rows[mask]), torch.from_numpy(sp.B_cols[mask])] += torch.from_numpy(sp.B_vals[mask])
                    M = sp.apply_Q_vec(WB.t().contiguous(), transpose=True).t().contiguous()
                    M_sk = sp.apply_Q_vec(WB.t().contiguous(), transpose=True, rounds=list(range(D - 1))).t().contiguous()
                    axis_t = 1

                c_u8, _, S = O.quant_cb8_tile(M, lv)
                Se = O.expand_tile(S, *M.shape)
                rep = O.entropy_report(c_u8, run_lzma=True)
                p_sk = (torch.bucketize(M_sk.float() / Se, mids).to(torch.uint8) == c_u8).float().mean().item()
                corr = check_chunk_correlations(M, c_u8, C, axis=axis_t)
                kurt_M = (M.pow(4).mean() / M.pow(2).mean().pow(2)).item()
                tag = f"C{C}_D{D}"
                results["w0_entropy_and_corr"][sname][tag] = {
                    **rep,
                    "M_kurtosis": round(kurt_M, 3),
                    "skip_last_1_pct": round(100.0 * p_sk, 4),
                    "chunk_corr": corr,
                }
                print(f"  W=0 {sname:18s} {tag} | H0={rep['H0']:.4f} tile_dm={rep['H_tile_dm']:.4f} save={rep['saving_best_pct']:.3f}% "
                      f"lzma={rep['lzma_bits_per_byte']:.4f} | kurt={kurt_M:.3f} | skip1={100*p_sk:.3f}% | "
                      f"dH_in-bd={corr['delta_H_in_vs_bd']:+.4f} lag1={corr['lag_corrs']['lag1']:+.5f}", flush=True)

    # 4. Real Qwen3-8B L17 gate_up (24576x4096, k_B=1/row = 6/col) & qkv (6144x4096, k_B=2/row = 3/col): Ignore-B & Round-Skip!
    print("\n=== 4. Real Qwen3-8B L17 Ignore-B & Round-Skip (Slim B, C=4 vs C=8, D=3, 4) ===", flush=True)
    mats = O.ModelLoader("8B").load_layer_matrices(17)
    for mname, W, k_large, cbfmt in [
        ("gate_up_k1", mats["gate_up"], 1, "cb75"),
        ("qkv_k2",     mats["qkv"],     2, "cb50"),
        ("down_k1",    mats["down"],    1, "cb75"),
        ("o_proj_k2",  mats["o_proj"],  2, "cb75"),
    ]:
        lv = lv50 if cbfmt == "cb50" else lv75
        mids = (lv[1:] + lv[:-1]) * 0.5
        w_rms = W.pow(2).mean().sqrt().item()
        results["real_attacks"][mname] = {}
        for C in [4, 8]:
            for D in [3, 4]:
                sp = BCFSpec(W.shape[0], W.shape[1], D=D, chunk_size=C, bank_preserving=True,
                             k_large=k_large, beta=0.3, w_rms=w_rms, seed=8000 + C * 10 + D)
                M_true = sp.encode(W, include_B=True)
                C_true, _, S = O.quant_cb8_tile(M_true, lv)
                Se = O.expand_tile(S, *W.shape)
                M_noB = sp.encode(W, include_B=False)
                p_noB = (torch.bucketize(M_noB / Se, mids).to(torch.uint8) == C_true).float().mean().item()
                s_noB = (torch.bucketize(M_noB / Se, mids).to(torch.uint8).reshape(-1, 128) == C_true.reshape(-1, 128)).all(1).float().mean().item()
                sk = {}
                for lbl, rlist in [
                    ("skip_last_1", list(range(D - 1))),
                    ("skip_first_1", list(range(1, D))),
                    ("skip_mid_1", [r for r in range(D) if r != D // 2]),
                ]:
                    Mt = sp.encode(W, rounds=rlist, include_B=True)
                    sk[lbl] = round(100.0 * (torch.bucketize(Mt / Se, mids).to(torch.uint8) == C_true).float().mean().item(), 4)
                tag = f"C{C}_D{D}"
                results["real_attacks"][mname][tag] = {
                    "ignore_B_byte_pct": round(100.0 * p_noB, 3),
                    "ignore_B_sector128_pct": round(100.0 * s_noB, 4),
                    **sk,
                }
                print(f"  real {mname:11s} {tag} | ignore-B={100*p_noB:5.2f}% (128B={100*s_noB:.3f}%) | "
                      f"skip_last={sk['skip_last_1']:.3f}% skip_first={sk['skip_first_1']:.3f}% skip_mid={sk['skip_mid_1']:.3f}%", flush=True)

    out_json = os.path.join(OUT_DIR, "exp1_bcf_security.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nExp1-BCF done in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
