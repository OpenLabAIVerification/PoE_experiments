"""Experiment 4 (OFTM-BCF): Full 146-Window WikiText-2 Quality on Qwen3-8B (All 36 Layers).

Evaluates:
  - BF16 Master (baseline)
  - OFTM-BCF (C=4, D=3 & D=4; C=8, D=4):
      * cb75 on gate_up/down/o_proj + cb50 on qkv, WITH Q_res folded, slim B (gate_up k=1, down k_col=1, qkv k=2, o_proj k=2)
      * W8A16 (FP32 Q^T/B), W8A16 (BF16 Q^T/B), W8A8 per-token (-B @ q(x)), W8A8 1x128 group (-B @ q(x))
  - OFTM-BCF-E4M3 (C=4, D=3 & D=4, slim B, no Q_res):
      * W8A16 (FP32 Q^T/B) & W8A8 per-token (-B @ q(x))
"""
import gc
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp2_qwen3_8b_quality as E2
import exp1_bcf_security as E1

# Set HF_HOME in the environment if using a custom cache
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
torch.backends.cuda.matmul.allow_tf32 = True


class BCFMatrixGPU:
    """Exact GPU OFTM-BCF operator (bank-preserving chunked involution + slim B + cb75/cb50/E4M3)."""

    def __init__(self, W_bf16, H256_f32, quant_mode, lv=None, mids=None,
                 D=4, chunk_size=4, k_large=1, beta=0.3, seed=42,
                 act_mode="none", corr_dtype=torch.float32, b_uses_qact=True):
        self.m, self.n = W_bf16.shape
        self.side = "left" if self.m >= self.n else "right"
        self.L = max(self.m, self.n)
        self.D = D
        self.H256_f32 = H256_f32
        self.H256_bf16 = H256_f32.bfloat16()
        self.act_mode = act_mode
        self.corr_dtype = corr_dtype
        self.b_uses_qact = b_uses_qact
        device = W_bf16.device

        rng = np.random.default_rng(seed)
        self.perms = []
        self.signs_f32 = []
        for _ in range(D):
            eperm, _ = E1.make_bcf_chunked_involution(self.L, chunk_size, rng, bank_preserving=True)
            self.perms.append(torch.from_numpy(eperm).to(device))
            s = rng.choice([-1.0, 1.0], size=self.L).astype(np.float32)
            self.signs_f32.append(torch.from_numpy(s).to(device))
        self.signs_bf16 = [s.bfloat16() for s in self.signs_f32]

        Wf = W_bf16.float()
        w_rms = Wf.pow(2).mean().sqrt().item()
        b_rows, b_cols, b_vals, _ = E1.build_slim_B(
            self.m, self.n, self.side, k_large, beta=beta, w_rms=w_rms, sigma_floor=0.02, rng=rng
        )
        # Build CSR on GPU
        ord_r = np.argsort(b_rows, kind="mergesort")
        rs, cs, vs = b_rows[ord_r], b_cols[ord_r], b_vals[ord_r]
        rcnt = np.bincount(rs, minlength=self.m)
        rowptr = np.zeros(self.m + 1, dtype=np.int32)
        rowptr[1:] = np.cumsum(rcnt)
        self.B_csr_f32 = torch.sparse_csr_tensor(
            torch.from_numpy(rowptr).to(device),
            torch.from_numpy(cs.astype(np.int32)).to(device),
            torch.from_numpy(vs.astype(np.float32)).to(device),
            size=(self.m, self.n), device=device,
        )

        WB = Wf.clone()
        WB[torch.from_numpy(rs).to(device), torch.from_numpy(cs).to(device)] += torch.from_numpy(vs).to(device)

        if self.side == "left":
            M = self.apply_Q_rows(WB.t().contiguous(), transpose=False, dtype=torch.float32).t().contiguous()
        else:
            M = self.apply_Q_rows(WB, transpose=True, dtype=torch.float32)

        if quant_mode == "e4m3":
            C_deq = E2.quant_e4m3_tile_gpu(M)
        elif quant_mode == "cb":
            C_deq = E2.quant_cb75_tile_gpu(M, lv, mids)
        else:
            raise ValueError(quant_mode)

        self.C_deq_f32 = C_deq.contiguous()
        del WB, M

    def apply_Q_rows(self, X, transpose=False, dtype=None):
        T, L = X.shape
        dt = dtype if dtype is not None else self.corr_dtype
        Y = X.to(dt)
        H = self.H256_f32 if dt == torch.float32 else self.H256_bf16
        signs = self.signs_f32 if dt == torch.float32 else self.signs_bf16
        if not transpose:
            for r in range(self.D):
                Y = Y[:, self.perms[r]] * signs[r]
                Y = torch.matmul(Y.view(T, L // 256, 256), H).view(T, L)
        else:
            for r in range(self.D - 1, -1, -1):
                Y = torch.matmul(Y.view(T, L // 256, 256), H).view(T, L)
                Y = (Y * signs[r])[:, self.perms[r]]
        return Y

    def _q_act(self, X):
        if self.act_mode == "none":
            return X
        elif self.act_mode == "pertoken":
            return E2.quant_act_e4m3_pertoken(X)
        elif self.act_mode == "group128":
            return E2.quant_act_e4m3_group128(X)
        raise ValueError(self.act_mode)

    def _matmul_B(self, X2d):
        Xf = X2d.to(self.corr_dtype).float()
        return torch.sparse.mm(self.B_csr_f32, Xf.t()).t()

    def forward_2d(self, X2d):
        if self.side == "left":
            Xq = self._q_act(X2d)
            Cx = torch.matmul(Xq.float(), self.C_deq_f32.t())
            Yq = self.apply_Q_rows(Cx, transpose=True, dtype=self.corr_dtype).float()
            Yb = self._matmul_B(Xq if self.b_uses_qact else X2d)
            return (Yq - Yb).to(X2d.dtype)
        else:
            Xrot = self.apply_Q_rows(X2d, transpose=True, dtype=self.corr_dtype)
            Xrot_q = self._q_act(Xrot)
            Yc = torch.matmul(Xrot_q.float(), self.C_deq_f32.t())
            Yb = self._matmul_B(X2d)
            return (Yc - Yb).to(X2d.dtype)


@torch.no_grad()
def build_bcf_model(Q_res, use_qres, mode, D, chunk_size, H256, lv75, mids75, lv50, mids50):
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(E2.MODEL_PATH, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    if use_qres:
        E2.fold_and_rotate_qres(model, Q_res)

    for l_idx, layer in enumerate(model.model.layers):
        att = layer.self_attn
        mlp = layer.mlp
        qmode = "e4m3" if mode == "e4m3" else "cb"

        # 1. qkv [6144, 4096]: slim k_B = 2/row, cb50 if cb mode!
        Wq, Wk, Wv = att.q_proj.weight.data, att.k_proj.weight.data, att.v_proj.weight.data
        sq, sk, sv = Wq.shape[0], Wk.shape[0], Wv.shape[0]
        op_qkv = BCFMatrixGPU(
            torch.cat([Wq, Wk, Wv], 0).contiguous(), H256, quant_mode=qmode,
            lv=lv50, mids=mids50, D=D, chunk_size=chunk_size, k_large=2, seed=20000 + l_idx * 10 + 1
        )
        qc = E2.SharedSliceCache(op_qkv, [(0, sq), (sq, sq + sk), (sq + sk, sq + sk + sv)])
        att.q_proj, att.k_proj, att.v_proj = E2.MergedSliceLinear(qc, 0), E2.MergedSliceLinear(qc, 1), E2.MergedSliceLinear(qc, 2)
        del Wq, Wk, Wv

        # 2. o_proj [4096, 4096]: slim k_B = 2/row, cb75
        op_o = BCFMatrixGPU(
            att.o_proj.weight.data, H256, quant_mode=qmode,
            lv=lv75, mids=mids75, D=D, chunk_size=chunk_size, k_large=2, seed=20000 + l_idx * 10 + 2
        )
        att.o_proj = E2.SingleOFTMLinear(op_o)

        # 3. gate_up [24576, 4096]: slim k_B = 1/row (6 nnz/col!), cb75
        Wg, Wu = mlp.gate_proj.weight.data, mlp.up_proj.weight.data
        sg, su = Wg.shape[0], Wu.shape[0]
        op_gu = BCFMatrixGPU(
            torch.cat([Wg, Wu], 0).contiguous(), H256, quant_mode=qmode,
            lv=lv75, mids=mids75, D=D, chunk_size=chunk_size, k_large=1, seed=20000 + l_idx * 10 + 3
        )
        gc_ = E2.SharedSliceCache(op_gu, [(0, sg), (sg, sg + su)])
        mlp.gate_proj, mlp.up_proj = E2.MergedSliceLinear(gc_, 0), E2.MergedSliceLinear(gc_, 1)
        del Wg, Wu

        # 4. down_proj [4096, 12288]: right-side, slim k_col = 1/col (3 nnz/row!), cb75
        op_d = BCFMatrixGPU(
            mlp.down_proj.weight.data, H256, quant_mode=qmode,
            lv=lv75, mids=mids75, D=D, chunk_size=chunk_size, k_large=1, seed=20000 + l_idx * 10 + 4
        )
        mlp.down_proj = E2.SingleOFTMLinear(op_d)

    torch.cuda.synchronize()
    print(f"  (built BCF mode={mode} C={chunk_size} D={D} qres={use_qres} in {time.time()-t0:.1f}s)", flush=True)
    return model


def set_modes(model, act_mode, corr_dtype=torch.float32, b_uses_qact=True):
    for mod in model.modules():
        if isinstance(mod, E2.SingleOFTMLinear):
            mod.op.act_mode = act_mode
            mod.op.corr_dtype = corr_dtype
            mod.op.b_uses_qact = b_uses_qact
        elif isinstance(mod, E2.MergedSliceLinear):
            mod.cache.op.act_mode = act_mode
            mod.cache.op.corr_dtype = corr_dtype
            mod.cache.op.b_uses_qact = b_uses_qact


def main():
    t0 = time.time()
    E2.verify_gpu_isolated()
    H256 = E2.make_h256("cuda")
    lv75, mids75 = E2.gaussian_fa_levels(a=0.75, n_levels=256, device="cuda")
    lv50, mids50 = E2.gaussian_fa_levels(a=0.50, n_levels=256, device="cuda")

    tok = AutoTokenizer.from_pretrained(E2.MODEL_PATH, local_files_only=True)
    windows = E2.load_wikitext2_windows(tok, seq_len=2048)
    master = AutoModelForCausalLM.from_pretrained(E2.MODEL_PATH, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    Q_res = E2.haar_orthogonal(master.config.hidden_size, seed=1000, device="cuda")

    results = []
    results.append(E2.eval_against_master(master, master, windows, "bf16_master"))

    # 1. OFTM-BCF cb75+cb50(qkv)+Q_res at C=4, D=3
    m = build_bcf_model(Q_res, True, "cb", D=3, chunk_size=4, H256=H256, lv75=lv75, mids75=mids75, lv50=lv50, mids50=mids50)
    set_modes(m, "none", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D3_cb75_qkv50_Qres_w8a16"))
    set_modes(m, "none", torch.bfloat16, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D3_cb75_qkv50_Qres_bf16corr"))
    set_modes(m, "pertoken", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D3_cb75_qkv50_Qres_w8a8_Bqx"))
    set_modes(m, "group128", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D3_cb75_qkv50_Qres_w8a8_g128"))
    del m; gc.collect(); torch.cuda.empty_cache()

    # 2. OFTM-BCF cb75+cb50(qkv)+Q_res at C=4, D=4
    m = build_bcf_model(Q_res, True, "cb", D=4, chunk_size=4, H256=H256, lv75=lv75, mids75=mids75, lv50=lv50, mids50=mids50)
    set_modes(m, "none", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D4_cb75_qkv50_Qres_w8a16"))
    set_modes(m, "none", torch.bfloat16, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D4_cb75_qkv50_Qres_bf16corr"))
    set_modes(m, "pertoken", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D4_cb75_qkv50_Qres_w8a8_Bqx"))
    set_modes(m, "group128", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C4_D4_cb75_qkv50_Qres_w8a8_g128"))
    del m; gc.collect(); torch.cuda.empty_cache()

    # 3. OFTM-BCF cb75+cb50(qkv)+Q_res at C=8, D=4 (verify C=8 identical quality!)
    m = build_bcf_model(Q_res, True, "cb", D=4, chunk_size=8, H256=H256, lv75=lv75, mids75=mids75, lv50=lv50, mids50=mids50)
    set_modes(m, "none", torch.float32, True)
    results.append(E2.eval_against_master(master, m, windows, "bcf_C8_D4_cb75_qkv50_Qres_w8a16"))
    del m; gc.collect(); torch.cuda.empty_cache()

    # 4. OFTM-BCF-E4M3 at C=4, D=3 & D=4 (no Q_res)
    for D in [3, 4]:
        m = build_bcf_model(Q_res, False, "e4m3", D=D, chunk_size=4, H256=H256, lv75=lv75, mids75=mids75, lv50=lv50, mids50=mids50)
        set_modes(m, "none", torch.float32, True)
        results.append(E2.eval_against_master(master, m, windows, f"bcf_C4_D{D}_e4m3_w8a16"))
        set_modes(m, "pertoken", torch.float32, True)
        results.append(E2.eval_against_master(master, m, windows, f"bcf_C4_D{D}_e4m3_w8a8_Bqx"))
        del m; gc.collect(); torch.cuda.empty_cache()

    out_path = os.path.join(OUT_DIR, "exp4_bcf_quality.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": "Qwen3-8B",
            "layers": 36,
            "seq_len": 2048,
            "n_windows": int(windows.shape[0]),
            "slim_B": {"gate_up": "k=1/row", "down": "k=1/col", "qkv": "k=2/row", "o_proj": "k=2/row"},
            "codebook": "cb75 on gate_up/down/o_proj + cb50 on qkv",
            "results": results,
        }, f, indent=2)
    print(f"\nExp4-BCF completed in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
