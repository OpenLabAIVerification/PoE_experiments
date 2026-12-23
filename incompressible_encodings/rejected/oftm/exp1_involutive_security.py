"""Experiment 1: Security verification of involutive permutations (Pi_r^2 = I) vs general permutations.

CPU-only script (run with CUDA_VISIBLE_DEVICES="").
Verifies:
  1. Exact involution property Pi_r^2 = I (fixed-point-free disjoint random pairs) and Q^T Q = I.
  2. Attack B (round-skipping) at D = 6, 8, 12 on real Qwen3-8B L17 gate AND on W = 0.
  3. Tier-1 entropy (H0, H_left, H_up, H_tile_dm, LZMA) on W = 0, real_L17_gate, lowrank_r8, rowconc_r01 at D = 6, 8, 12.
  4. Attack A (ignore B) and Attack D (row incoherence / kurtosis / top-p truncation of q_i) at D = 6, 8.
  5. Side-by-side comparison of involutive vs general permutations at D = 6, 8.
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


def make_involutive_perm(L, rng):
    """Generate a uniformly random fixed-point-free involution Pi on [0, L): Pi(Pi(i)) = i, Pi(i) != i."""
    assert L % 2 == 0
    order = rng.permutation(L).astype(np.int64)
    a = order[0::2]
    b = order[1::2]
    perm = np.empty(L, dtype=np.int64)
    perm[a] = b
    perm[b] = a
    return perm, np.stack([a, b], axis=1)


class InvolutiveOFTMSpec(O.OFTMSpec):
    """OFTMSpec using keyed involutive permutations Pi_r^2 = I (disjoint random pairs)."""

    def __init__(self, m, n, D=8, beta=0.3, k_B=4, seed=42, sigma_floor=0.02, w_rms=None, involutive=True):
        self.involutive = involutive
        super().__init__(m, n, D=D, beta=beta, k_B=k_B, seed=seed, sigma_floor=sigma_floor, w_rms=w_rms)
        if involutive:
            rng = np.random.default_rng(seed + 1_000_003)
            self.perms = []
            self.inv_perms = []
            self.pairs = []
            self.signs_f64 = []
            self.signs_f32 = []
            self.signs_bf16 = []
            for _ in range(D):
                p, pairs = make_involutive_perm(self.L, rng)
                # Verify Pi^2 == I and fixed-point-free
                assert np.array_equal(p[p], np.arange(self.L)), "Not an involution!"
                assert not np.any(p == np.arange(self.L)), "Has fixed point!"
                s = rng.choice([-1.0, 1.0], size=self.L).astype(np.float64)
                pt = torch.from_numpy(p)
                self.perms.append(pt)
                self.inv_perms.append(pt)  # Pi^T = Pi!
                self.pairs.append(pairs)
                self.signs_f64.append(torch.from_numpy(s))
                self.signs_f32.append(torch.from_numpy(s.astype(np.float32)))
                self.signs_bf16.append(torch.from_numpy(s.astype(np.float32)).bfloat16())


def rel_l2(a, b):
    return (a.double() - b.double()).norm().item() / max(b.double().norm().item(), 1e-30)


def main():
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    lv_075 = O.gaussian_fa_levels(a=0.75)
    mids_75 = (lv_075[1:] + lv_075[:-1]) * 0.5

    loader8 = O.ModelLoader("8B")
    W_real = loader8.load_layer_matrices(17)["gate"]  # 12288 x 4096
    m, n = W_real.shape
    w_rms = W_real.pow(2).mean().sqrt().item()
    W_zero = torch.zeros_like(W_real)
    g = torch.Generator().manual_seed(99)
    U = torch.randn(m, 8, generator=g)
    V = torch.randn(n, 8, generator=g)
    W_lowrank = U @ V.t()
    W_lowrank = W_lowrank * (w_rms / W_lowrank.pow(2).mean().sqrt())
    W_rowconc = torch.full_like(W_real, 1e-6)
    W_rowconc[:8] = W_real[:8]

    results = {"orthogonality": {}, "entropy": {}, "round_skip": {}, "incoherence_and_ignoreB": {}}

    # 1. Orthogonality check
    print("=== 1. Orthogonality & Involution Exactness ===")
    for side_name, (mm, nn) in [("left", (1024, 512)), ("right", (512, 1024))]:
        sp = InvolutiveOFTMSpec(mm, nn, D=8, beta=0.3, seed=101, w_rms=0.02, involutive=True)
        v = torch.randn(sp.L, 16, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
        v_rt = sp.apply_Q_vec(sp.apply_Q_vec(v, transpose=False), transpose=True)
        err = rel_l2(v_rt, v)
        results["orthogonality"][side_name] = err
        print(f"  {side_name:6s} (D=8, involutive): ||Q^T Q v - v|| / ||v|| = {err:.2e}")

    # 2. Tier-1 Entropy & Compressibility on W=0, real, lowrank, rowconc for involutive (D=6,8,12) vs general (D=6,8)
    print("\n=== 2. Tier-1 Entropy: Involutive (D=6, 8, 12) vs General (D=6, 8) ===")
    configs = [
        ("involutive", 6),
        ("involutive", 8),
        ("involutive", 12),
        ("general", 6),
        ("general", 8),
    ]
    plaintexts = [
        ("W=0", W_zero),
        ("real_L17_gate", W_real),
        ("lowrank_r8", W_lowrank),
        ("rowconc_r01", W_rowconc),
    ]
    for ptype, D in configs:
        key = f"{ptype}_D{D}"
        results["entropy"][key] = {}
        print(f"\n  --- {key} ---")
        for wname, W in plaintexts:
            sp = InvolutiveOFTMSpec(m, n, D=D, beta=0.3, k_B=4, seed=777,
                                    w_rms=W.pow(2).mean().sqrt().item(),
                                    involutive=(ptype == "involutive"))
            M = sp.encode_exact_float(W)
            c_cb75, _, _ = O.quant_cb8_tile(M, lv_075)
            c_e4m3, _, _ = O.quant_e4m3_tile(M)
            rep75 = O.entropy_report(c_cb75, run_lzma=True)
            rep8 = O.entropy_report(c_e4m3, run_lzma=False)
            results["entropy"][key][wname] = {"cb75": rep75, "e4m3": rep8}
            print(f"    {wname:14s} | cb75: H0={rep75['H0']:.4f} H_left={rep75['H_left']:.4f} "
                  f"H_up={rep75['H_up']:.4f} tile_dm={rep75['H_tile_dm']:.4f} "
                  f"(best_save={rep75['saving_best_pct']:.3f}%, lzma={rep75['lzma_bits_per_byte']:.4f} b/B) "
                  f"| E4M3 H0={rep8['H0']:.4f}")

    # 3. Round-skip Attack B (skip last 1, skip first 1, skip mid 1, first half)
    print("\n=== 3. Round-Skip Attack B: Involutive (D=6, 8, 12) vs General (D=6, 8) ===")
    for ptype, D in configs:
        key = f"{ptype}_D{D}"
        results["round_skip"][key] = {}
        for wname, W in [("real_L17_gate", W_real), ("W=0", W_zero)]:
            sp = InvolutiveOFTMSpec(m, n, D=D, beta=0.3, k_B=4, seed=4242,
                                    w_rms=W.pow(2).mean().sqrt().item(),
                                    involutive=(ptype == "involutive"))
            M_true = sp.encode_exact_float(W)
            C75, _, S75 = O.quant_cb8_tile(M_true, lv_075)
            C8, _, S8 = O.quant_e4m3_tile(M_true)
            Se75 = O.expand_tile(S75, m, n)
            Se8 = O.expand_tile(S8, m, n)
            sub = {}
            for label, rlist in [
                ("skip_last_1", list(range(D - 1))),
                ("skip_first_1", list(range(1, D))),
                ("skip_mid_1", [r for r in range(D) if r != D // 2]),
                ("first_half", list(range(D // 2))),
            ]:
                M_tr = sp.encode_exact_float(W, rounds=rlist)
                p75 = (torch.bucketize(M_tr.float() / Se75, mids_75).to(torch.uint8) == C75).float().mean().item()
                p8 = ((M_tr.float() / Se8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8) == C8).float().mean().item()
                sub[label] = {"cb75_pct": round(100.0 * p75, 4), "e4m3_pct": round(100.0 * p8, 4)}
            results["round_skip"][key][wname] = sub
            print(f"  {key:14s} {wname:14s} | " + " | ".join(
                f"{k}: cb75={v['cb75_pct']:.3f}% E4M3={v['e4m3_pct']:.3f}%" for k, v in sub.items()
            ))

    # 4. Incoherence of q_i = Q^T e_i & Ignore-B Attack A at D = 6, 8 (involutive vs general)
    print("\n=== 4. Row Incoherence (q_i = Q^T e_i) & Ignore-B at D = 6, 8 ===")
    for ptype, D in [("involutive", 6), ("involutive", 8), ("general", 6), ("general", 8)]:
        key = f"{ptype}_D{D}"
        sp = InvolutiveOFTMSpec(m, n, D=D, beta=0.3, k_B=4, seed=4242, w_rms=w_rms,
                                involutive=(ptype == "involutive"))
        M_true = sp.encode_exact_float(W_real)
        C75, _, S75 = O.quant_cb8_tile(M_true, lv_075)
        Se75 = O.expand_tile(S75, m, n)
        M_noB = sp.encode_exact_float(W_real, include_B=False)
        p75_noB = (torch.bucketize(M_noB.float() / Se75, mids_75).to(torch.uint8) == C75).float().mean().item()

        # Sample 32 rows of Q^T e_i
        row_ids = torch.linspace(0, m - 1, 32).long()
        E = torch.zeros(m, 32, dtype=torch.float32)
        E[row_ids, torch.arange(32)] = 1.0
        Q_rows = sp.apply_Q_vec(E, transpose=True)
        kurt = (Q_rows.pow(4).mean() / Q_rows.pow(2).mean().pow(2)).item()
        max_sqrtL = (Q_rows.abs().max() * math.sqrt(m)).item()

        # Also check W=0 top-50% and top-90% truncation of q_i
        sp_z = InvolutiveOFTMSpec(m, n, D=D, beta=0.3, k_B=4, seed=4242, w_rms=0.0,
                                  involutive=(ptype == "involutive"))
        M_z = sp_z.encode_exact_float(W_zero)
        Cz75, _, Sz75 = O.quant_cb8_tile(M_z, lv_075)
        Sez75 = O.expand_tile(Sz75, m, n)
        B_dense = torch.from_numpy(sp_z.B_csr.toarray()).float()
        trunc = {}
        for frac in [0.50, 0.90]:
            k_keep = int(round(frac * m))
            Q_tr = torch.zeros_like(Q_rows)
            _, idx = torch.topk(Q_rows.abs(), k_keep, dim=0)
            Q_tr.scatter_(0, idx, Q_rows.gather(0, idx))
            M_hat = Q_tr.t() @ B_dense
            acc = (torch.bucketize(M_hat / Sez75[row_ids], mids_75).to(torch.uint8) == Cz75[row_ids]).float().mean().item()
            trunc[str(frac)] = round(100.0 * acc, 3)

        results["incoherence_and_ignoreB"][key] = {
            "ignore_B_cb75_pct": round(100.0 * p75_noB, 3),
            "q_kurtosis": round(kurt, 4),
            "q_max_sqrtL": round(max_sqrtL, 3),
            "trunc_W0_cb75_pct": trunc,
        }
        print(f"  {key:14s} | ignore-B cb75={100*p75_noB:.2f}% | q_i kurt={kurt:.3f} max*sqrt(L)={max_sqrtL:.2f} | "
              f"W=0 top50%={trunc['0.5']:.2f}% top90%={trunc['0.9']:.2f}%")

    out_json = os.path.join(OUT_DIR, "exp1_involutive_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nExp1 done in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
