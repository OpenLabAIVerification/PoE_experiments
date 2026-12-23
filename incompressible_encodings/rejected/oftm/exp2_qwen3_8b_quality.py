"""Experiment 2: Full model-level WikiText-2 KL divergence & Perplexity on Qwen3-8B (all 36 layers).

Run on an isolated GPU with:
  env \
    CUDA_VISIBLE_DEVICES=0 \
    HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python3 ./exp2_qwen3_8b_quality.py

Evaluates ALL 36 layers of Qwen3-8B (merged qkv, o_proj, merged gate_up, down_proj) on WikiText-2 test
(all 2048-token windows, reporting both full test set and first-32-window subset):
  1. BF16 master (baseline)
  2. BF16 + Q_res (folding + Haar residual rotation sanity check)
  3. Plain block-FP8 E4M3 (128x128 RTN): W8A16, W8A8 (per-token), W8A8 (1x128 group)
  4. Plain block-FP8 E4M3 + Q_res: W8A16, W8A8 (per-token)
  5. OFTM-E4M3 (D=8, beta=0.3, involutive): W8A16, W8A8 (per-token)
  6. OFTM-cb75 WITHOUT Q_res (D=8, beta=0.3, involutive): W8A16 (ablation showing down_proj super-weight clipping)
  7. OFTM-cb75 + Q_res (D=8, beta=0.3, involutive): W8A16 (FP32 corr), W8A16 (BF16 corr),
     W8A8 (per-token E4M3 act), W8A8 (1x128 group E4M3 act), W8A8 (per-token with B@q(x) diagnostic)
"""
import gc
import json
import math
import os
import sys
import time
import numpy as np
import pynvml
import torch
import torch.nn as nn
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset, load_dataset

# Set HF_HOME in the environment if using a custom cache
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODEL_PATH = __import__("common.paths", fromlist=["snapshot"]).snapshot("Qwen/Qwen3-8B")
WIKITEXT_ARROW = os.environ.get("POE_WIKITEXT_ARROW", "")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

TILE = 128
H_BLK = 256
D_ROUNDS = 8
BETA = 0.3
K_B = 4
SIGMA_FLOOR = 0.02
SEQ_LEN = 2048

torch.backends.cuda.matmul.allow_tf32 = True


def verify_gpu_isolated():
    pynvml.nvmlInit()
    uuid = os.environ.get("POE_GPU_UUID", "") or (
        os.environ.get("CUDA_VISIBLE_DEVICES", "") if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") else ""
    )
    handle = pynvml.nvmlDeviceGetHandleByUUID(uuid) if uuid else pynvml.nvmlDeviceGetHandleByIndex(0)
    procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    my_pid = os.getpid()
    other = [p for p in procs if p.pid != my_pid]
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)
    used_mib = mem.used / (1024 ** 2)
    res_mib = mem.reserved / (1024 ** 2)
    assert len(other) == 0, f"Other compute processes on target GPU: {other}"
    assert used_mib < 500.0, f"Target GPU already has {used_mib:.1f} MiB used!"
    pwr_lim = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
    print(f"[GPU OK] used={used_mib:.1f} MiB reserved={res_mib:.1f} MiB power_limit={pwr_lim:.0f} W", flush=True)
    return handle


def make_h256(device):
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < H_BLK:
        H = np.block([[H, H], [H, -H]])
    H = H / math.sqrt(H_BLK)
    return torch.from_numpy(H.astype(np.float32)).to(device)


def gaussian_fa_levels(a=0.75, n_levels=256, device="cuda"):
    q = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels
    lv = norm.ppf(q) / math.sqrt(a)
    t = torch.from_numpy(lv.astype(np.float32)).to(device)
    mids = ((t[1:] + t[:-1]) * 0.5).contiguous()
    return t, mids


def quant_e4m3_tile_gpu(W):
    """Block-FP8 E4M3 (128x128 tile amax/448) on GPU. Returns dequantized FP32 tensor."""
    o, i = W.shape
    assert o % TILE == 0 and i % TILE == 0
    Wf = W.float().view(o // TILE, TILE, i // TILE, TILE)
    S = Wf.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-30) / 448.0
    q = (Wf / S).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * S).view(o, i)


def quant_cb75_tile_gpu(W, lv, mids):
    """8-bit analytical Gaussian f^0.75 codebook (128x128 tile RMS) on GPU. Returns dequantized FP32 tensor."""
    o, i = W.shape
    assert o % TILE == 0 and i % TILE == 0
    Wf = W.float().view(o // TILE, TILE, i // TILE, TILE)
    S = Wf.pow(2).mean(dim=(1, 3), keepdim=True).sqrt().clamp_min(1e-30)
    z = (Wf / S).reshape(-1)
    codes = torch.bucketize(z, mids)
    return (lv[codes].view_as(Wf) * S).view(o, i)


def quant_act_e4m3_pertoken(X):
    """Per-token dynamic E4M3 quantization on X of shape (..., K). Returns BF16/FP32 dequantized tensor."""
    Xf = X.float()
    sc = Xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
    q = (Xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * sc).to(X.dtype)


def quant_act_e4m3_group128(X):
    """1x128 per-token-group dynamic E4M3 quantization (DeepSeek-V3 / Qwen3 block-FP8 style)."""
    orig_shape = X.shape
    K = orig_shape[-1]
    assert K % TILE == 0
    Xf = X.float().view(-1, K // TILE, TILE)
    sc = Xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
    q = (Xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * sc).view(orig_shape).to(X.dtype)


def haar_orthogonal(d, seed=1000, device="cuda"):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=torch.float64).to(device)
    Q, R = torch.linalg.qr(A)
    return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)


@torch.no_grad()
def fold_and_rotate_qres(model, Q_res):
    """Exact residual-stream norm folding + orthogonal rotation Q_res (matching master_rotation.py)."""
    Qd = Q_res.to(model.device, dtype=torch.float64)
    # Verify untied
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()

    norms = []
    for layer in model.model.layers:
        att = layer.self_attn
        g_in = layer.input_layernorm.weight.data.double()
        norms.append(layer.input_layernorm)
        for name in ("q_proj", "k_proj", "v_proj"):
            p = getattr(att, name).weight
            p.data = ((p.data.double() * g_in) @ Qd).to(p.dtype).contiguous()
        po = att.o_proj.weight
        po.data = (Qd.T @ po.data.double()).to(po.dtype).contiguous()

        g_post = layer.post_attention_layernorm.weight.data.double()
        norms.append(layer.post_attention_layernorm)
        for name in ("gate_proj", "up_proj"):
            p = getattr(layer.mlp, name).weight
            p.data = ((p.data.double() * g_post) @ Qd).to(p.dtype).contiguous()
        pd = layer.mlp.down_proj.weight
        pd.data = (Qd.T @ pd.data.double()).to(pd.dtype).contiguous()

    # Final norm -> lm_head (in row chunks)
    g_fin = model.model.norm.weight.data.double()
    norms.append(model.model.norm)
    lm = model.lm_head.weight.data
    for i in range(0, lm.shape[0], 16384):
        lm[i:i + 16384] = ((lm[i:i + 16384].double() * g_fin) @ Qd).to(lm.dtype)

    # Embeddings (in row chunks)
    E = model.model.embed_tokens.weight.data
    for i in range(0, E.shape[0], 16384):
        E[i:i + 16384] = (E[i:i + 16384].double() @ Qd).to(E.dtype)

    for nm in norms:
        nm.weight.data.fill_(1.0)


def make_involutive_perm_gpu(L, rng, device):
    order = rng.permutation(L).astype(np.int64)
    a = order[0::2]
    b = order[1::2]
    perm = np.empty(L, dtype=np.int64)
    perm[a] = b
    perm[b] = a
    return torch.from_numpy(perm).to(device)


class OFTMMatrixGPU:
    """Exact GPU OFTM operator for one matrix W of shape (m, n), involutive Pi_r^2 = I."""

    def __init__(self, W_bf16, H256_f32, quant_mode, lv_cb75=None, mids_cb75=None,
                 D=D_ROUNDS, beta=BETA, k_B=K_B, seed=42,
                 act_mode="none", corr_dtype=torch.float32, b_uses_qact=False):
        self.m, self.n = W_bf16.shape
        self.side = "left" if self.m >= self.n else "right"
        self.L = max(self.m, self.n)
        assert self.L % H_BLK == 0
        self.D = D
        self.beta = beta
        self.H256_f32 = H256_f32
        self.H256_bf16 = H256_f32.bfloat16()
        self.act_mode = act_mode          # "none", "pertoken", "group128"
        self.corr_dtype = corr_dtype      # torch.float32 or torch.bfloat16
        self.b_uses_qact = b_uses_qact
        device = W_bf16.device

        rng = np.random.default_rng(seed)
        self.perms = [make_involutive_perm_gpu(self.L, rng, device) for _ in range(D)]
        self.signs_f32 = [
            torch.from_numpy(rng.choice([-1.0, 1.0], size=self.L).astype(np.float32)).to(device)
            for _ in range(D)
        ]
        self.signs_bf16 = [s.bfloat16() for s in self.signs_f32]

        # Sparse B: k_B distinct columns per row, uniform matrix-RMS floor
        Wf = W_bf16.float()
        w_rms = Wf.pow(2).mean().sqrt().item()
        eff_rms = max(w_rms, SIGMA_FLOOR)
        b_scale = beta * eff_rms * math.sqrt(self.n / k_B)

        cols = rng.integers(0, self.n, size=(self.m, k_B), dtype=np.int64)
        for j in range(1, k_B):
            dup = np.any(cols[:, :j] == cols[:, j:j + 1], axis=1)
            while np.any(dup):
                cols[dup, j] = rng.integers(0, self.n, size=int(dup.sum()), dtype=np.int64)
                dup = np.any(cols[:, :j] == cols[:, j:j + 1], axis=1)
        vals = (rng.standard_normal(size=(self.m, k_B)) * b_scale).astype(np.float32)

        # Build CSR on GPU for ultra-fast B @ X^T
        crow = torch.arange(0, (self.m + 1) * k_B, k_B, dtype=torch.int32, device=device)
        col_t = torch.from_numpy(cols.reshape(-1).astype(np.int32)).to(device)
        val_t = torch.from_numpy(vals.reshape(-1)).to(device)
        self.B_csr_f32 = torch.sparse_csr_tensor(crow, col_t, val_t, size=(self.m, self.n), device=device)
        self.B_cols = torch.from_numpy(cols).to(device)
        self.B_vals_f32 = torch.from_numpy(vals).to(device)

        # Encode M = Q(W + B) [left] or (W + B)Q [right]
        WB = Wf.clone()
        row_idx = torch.arange(self.m, device=device).unsqueeze(1).expand(-1, k_B)
        WB[row_idx, self.B_cols] += self.B_vals_f32

        if self.side == "left":
            M = self.apply_Q_rows(WB.t().contiguous(), transpose=False, dtype=torch.float32).t().contiguous()
        else:
            M = self.apply_Q_rows(WB, transpose=True, dtype=torch.float32)

        if quant_mode == "exact":
            C_deq = M
        elif quant_mode == "e4m3":
            C_deq = quant_e4m3_tile_gpu(M)
        elif quant_mode == "cb75":
            C_deq = quant_cb75_tile_gpu(M, lv_cb75, mids_cb75)
        else:
            raise ValueError(quant_mode)

        # Store dequantized C in BF16 for fast Tensor Core GEMM (note: E4M3 and cb75 levels
        # represented in BF16 or FP32 — wait: in real serving, GEMM uses FP8/BF16 Tensor Cores
        # or fused cb75->FP32 FMA; keep C_deq as BF16 to stay well inside VRAM and match real TC GEMM,
        # OR wait: for cb75, levels have >8 bits of mantissa so keep C_deq in FP16/BF16? Let's check!)
        # Wait: 8B model in FP32 is 30 GB, in BF16 is 15 GB. On 94 GB H100 NVL we have plenty of VRAM
        # for FP16/FP32! In fact keeping C_deq in FP32 for cb75 avoids double-quantizing cb75 levels to BF16!
        # Let's check VRAM: BF16 master (16.4 GB) + test model FP32 C_deq (28 GB) = 44.4 GB << 94 GB!
        # Wait: BF16 matmul vs FP32 matmul: for fair comparison vs plain E4M3 (which dequants to BF16 in Qwen/vLLM
        # or FP32 in Tensor Core accum), keeping C_deq in FP32 and doing matmul in FP32 (allow_tf32=False)
        # gives EXACT dequantized codebook values with zero BF16-rounding artifact on cb75 levels!
        # Let's keep C_deq in float32 (28 GB total for 36 layers -> 45 GB total VRAM out of 94 GB!).
        self.C_deq_f32 = C_deq.contiguous()
        del WB, M

    def apply_Q_rows(self, X, transpose=False, dtype=None):
        """Apply Q (or Q^T) to each row of 2D tensor X of shape (T, L)."""
        T, L = X.shape
        assert L == self.L
        dt = dtype if dtype is not None else self.corr_dtype
        Y = X.to(dt)
        H = self.H256_f32 if dt == torch.float32 else self.H256_bf16
        signs = self.signs_f32 if dt == torch.float32 else self.signs_bf16
        if not transpose:
            for r in range(self.D):
                Y = Y[:, self.perms[r]] * signs[r]
                Y = torch.matmul(Y.view(T, L // H_BLK, H_BLK), H).view(T, L)
        else:
            for r in range(self.D - 1, -1, -1):
                Y = torch.matmul(Y.view(T, L // H_BLK, H_BLK), H).view(T, L)
                Y = (Y * signs[r])[:, self.perms[r]]
        return Y

    def _q_act(self, X):
        if self.act_mode == "none":
            return X
        elif self.act_mode == "pertoken":
            return quant_act_e4m3_pertoken(X)
        elif self.act_mode == "group128":
            return quant_act_e4m3_group128(X)
        raise ValueError(self.act_mode)

    def _matmul_B(self, X2d):
        """Compute (B @ X2d^T)^T in corr_dtype -> float32."""
        Xf = X2d.to(self.corr_dtype).float()
        # torch.sparse.mm expects (m, n) @ (n, T) -> (m, T)
        return torch.sparse.mm(self.B_csr_f32, Xf.t()).t()

    def forward_2d(self, X2d):
        # X2d: (T, n) in BF16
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


class SingleOFTMLinear(nn.Module):
    def __init__(self, op: OFTMMatrixGPU):
        super().__init__()
        self.op = op

    def forward(self, x):
        orig = x.shape
        y = self.op.forward_2d(x.reshape(-1, orig[-1]))
        return y.view(*orig[:-1], self.op.m)


class SharedSliceCache:
    def __init__(self, op: OFTMMatrixGPU, splits):
        self.op = op
        self.splits = splits
        self._ptr = None
        self._out = None

    def get_slice(self, x, idx):
        ptr = x.data_ptr()
        if idx == 0 or self._ptr != ptr:
            orig = x.shape
            y = self.op.forward_2d(x.reshape(-1, orig[-1])).view(*orig[:-1], self.op.m)
            self._ptr = ptr
            self._out = y
        s0, s1 = self.splits[idx]
        res = self._out[..., s0:s1]
        if idx == len(self.splits) - 1:
            self._ptr = None
            self._out = None
        return res


class MergedSliceLinear(nn.Module):
    def __init__(self, cache: SharedSliceCache, idx: int):
        super().__init__()
        self.cache = cache
        self.idx = idx

    def forward(self, x):
        return self.cache.get_slice(x, self.idx)


class PlainQuantLinear(nn.Module):
    """Plain block-FP8 E4M3 (128x128 tile) Linear with optional W8A8 activation quantization."""

    def __init__(self, W_bf16, act_mode="none"):
        super().__init__()
        self.W_deq_f32 = quant_e4m3_tile_gpu(W_bf16).contiguous()
        self.act_mode = act_mode
        self.out_features = W_bf16.shape[0]

    def forward(self, x):
        orig = x.shape
        X2d = x.reshape(-1, orig[-1])
        if self.act_mode == "pertoken":
            X2d = quant_act_e4m3_pertoken(X2d)
        elif self.act_mode == "group128":
            X2d = quant_act_e4m3_group128(X2d)
        y = torch.matmul(X2d.float(), self.W_deq_f32.t()).to(x.dtype)
        return y.view(*orig[:-1], self.out_features)


def unit_test_oftm_gpu(H256):
    """Verify exact algebraic identity for both left-side and right-side involutive OFTM on GPU."""
    g = torch.Generator(device="cuda").manual_seed(123)
    for name, (m, n) in [("left (2048x1024)", (2048, 1024)), ("right (1024x2048)", (1024, 2048))]:
        W = (torch.randn(m, n, generator=g, device="cuda") * 0.02).bfloat16()
        X = torch.randn(16, n, generator=g, device="cuda").bfloat16()
        op = OFTMMatrixGPU(W, H256, quant_mode="exact", D=D_ROUNDS, beta=BETA, seed=77,
                           act_mode="none", corr_dtype=torch.float32)
        y_ref = torch.matmul(X.float(), W.float().t())
        y_got = op.forward_2d(X).float()
        err = (y_got - y_ref).norm().item() / y_ref.norm().item()
        print(f"  [UnitTest] {name}: rel_l2(OFTM_exact, W@X) = {err:.2e}", flush=True)
        assert err < 5e-3, f"Unit test failed for {name}: err={err}"


def load_wikitext2_windows(tokenizer, seq_len=SEQ_LEN):
    try:
        ds = Dataset.from_file(WIKITEXT_ARROW)
        text = "\n\n".join(ds["text"])
    except Exception:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // seq_len
    windows = ids[: n * seq_len].view(n, seq_len)
    print(f"[WikiText-2] total_tokens={ids.numel()}, seq_len={seq_len}, n_windows={n}", flush=True)
    return windows


@torch.no_grad()
def eval_against_master(master_model, test_model, windows, label):
    """Compute exact PPL, KL(P_master || P_test), mean/max |logit diff| on ALL windows & first-32 subset."""
    t0 = time.time()
    n_win = windows.shape[0]
    nll_all = 0.0
    ntok_all = 0
    kl_all = 0.0
    abs_diff_sum_all = 0.0
    n_logits_all = 0
    max_diff_all = 0.0

    nll_32 = 0.0
    ntok_32 = 0
    kl_32 = 0.0
    abs_diff_sum_32 = 0.0
    n_logits_32 = 0
    max_diff_32 = 0.0

    for i in range(n_win):
        x = windows[i:i + 1].cuda(non_blocking=True)
        logits_ref = master_model(x).logits[0, :-1].float()
        if test_model is master_model:
            logits_tst = logits_ref
        else:
            logits_tst = test_model(x).logits[0, :-1].float()

        logp_tst = torch.log_softmax(logits_tst, dim=-1)
        targets = x[0, 1:, None]
        nll = -logp_tst.gather(-1, targets).sum().item()
        nt = x.shape[1] - 1
        nll_all += nll
        ntok_all += nt

        if test_model is not master_model:
            logp_ref = torch.log_softmax(logits_ref, dim=-1)
            kl_val = (logp_ref.exp() * (logp_ref - logp_tst)).sum().item()
            diff = (logits_tst - logits_ref).abs()
            d_sum = diff.sum().item()
            d_max = diff.max().item()
            d_cnt = diff.numel()
        else:
            kl_val, d_sum, d_max, d_cnt = 0.0, 0.0, 0.0, logits_ref.numel()

        kl_all += kl_val
        abs_diff_sum_all += d_sum
        n_logits_all += d_cnt
        if d_max > max_diff_all:
            max_diff_all = d_max

        if i < 32:
            nll_32 += nll
            ntok_32 += nt
            kl_32 += kl_val
            abs_diff_sum_32 += d_sum
            n_logits_32 += d_cnt
            if d_max > max_diff_32:
                max_diff_32 = d_max

    dt = time.time() - t0
    rec = {
        "variant": label,
        "n_windows_all": int(n_win),
        "ppl_all": math.exp(nll_all / ntok_all),
        "kl_all": kl_all / ntok_all,
        "mean_logit_diff_all": abs_diff_sum_all / n_logits_all,
        "max_logit_diff_all": max_diff_all,
        "ppl_32": math.exp(nll_32 / ntok_32),
        "kl_32": kl_32 / ntok_32,
        "mean_logit_diff_32": abs_diff_sum_32 / n_logits_32,
        "max_logit_diff_32": max_diff_32,
        "eval_sec": round(dt, 2),
    }
    print(
        f"  [{label:32s}] ALL({n_win}w): PPL={rec['ppl_all']:.4f} KL={rec['kl_all']:.6f} "
        f"mean|dL|={rec['mean_logit_diff_all']:.5f} max|dL|={rec['max_logit_diff_all']:.4f} | "
        f"32w: PPL={rec['ppl_32']:.4f} KL={rec['kl_32']:.6f} [{dt:.1f}s]",
        flush=True,
    )
    return rec


@torch.no_grad()
def build_test_model(master_sd_cpu, cfg_path, use_qres, Q_res, mode, H256, lv_cb75, mids_cb75,
                     act_mode="none", corr_dtype=torch.float32, b_uses_qact=False):
    """Clone model from CPU state_dict onto the GPU, optionally apply Q_res, then replace all 36 layer linears."""
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(cfg_path, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    if use_qres:
        fold_and_rotate_qres(model, Q_res)

    if mode == "bf16":
        return model

    for l_idx, layer in enumerate(model.model.layers):
        att = layer.self_attn
        mlp = layer.mlp
        if mode == "plain_e4m3":
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(att, pname)
                setattr(att, pname, PlainQuantLinear(lin.weight.data, act_mode=act_mode))
                del lin
            for pname in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(mlp, pname)
                setattr(mlp, pname, PlainQuantLinear(lin.weight.data, act_mode=act_mode))
                del lin
        elif mode in ("oftm_e4m3", "oftm_cb75"):
            qmode = "e4m3" if mode == "oftm_e4m3" else "cb75"
            # 1. Merged QKV [6144, 4096]
            Wq = att.q_proj.weight.data
            Wk = att.k_proj.weight.data
            Wv = att.v_proj.weight.data
            s_q, s_k, s_v = Wq.shape[0], Wk.shape[0], Wv.shape[0]
            Wqkv = torch.cat([Wq, Wk, Wv], dim=0).contiguous()
            op_qkv = OFTMMatrixGPU(
                Wqkv, H256, quant_mode=qmode, lv_cb75=lv_cb75, mids_cb75=mids_cb75,
                D=D_ROUNDS, beta=BETA, k_B=K_B, seed=10000 + l_idx * 10 + 1,
                act_mode=act_mode, corr_dtype=corr_dtype, b_uses_qact=b_uses_qact,
            )
            qkv_cache = SharedSliceCache(op_qkv, [(0, s_q), (s_q, s_q + s_k), (s_q + s_k, s_q + s_k + s_v)])
            att.q_proj = MergedSliceLinear(qkv_cache, 0)
            att.k_proj = MergedSliceLinear(qkv_cache, 1)
            att.v_proj = MergedSliceLinear(qkv_cache, 2)
            del Wq, Wk, Wv, Wqkv

            # 2. o_proj [4096, 4096]
            Wo = att.o_proj.weight.data
            op_o = OFTMMatrixGPU(
                Wo, H256, quant_mode=qmode, lv_cb75=lv_cb75, mids_cb75=mids_cb75,
                D=D_ROUNDS, beta=BETA, k_B=K_B, seed=10000 + l_idx * 10 + 2,
                act_mode=act_mode, corr_dtype=corr_dtype, b_uses_qact=b_uses_qact,
            )
            att.o_proj = SingleOFTMLinear(op_o)
            del Wo

            # 3. Merged gate_up [24576, 4096]
            Wg = mlp.gate_proj.weight.data
            Wu = mlp.up_proj.weight.data
            s_g, s_u = Wg.shape[0], Wu.shape[0]
            Wgu = torch.cat([Wg, Wu], dim=0).contiguous()
            op_gu = OFTMMatrixGPU(
                Wgu, H256, quant_mode=qmode, lv_cb75=lv_cb75, mids_cb75=mids_cb75,
                D=D_ROUNDS, beta=BETA, k_B=K_B, seed=10000 + l_idx * 10 + 3,
                act_mode=act_mode, corr_dtype=corr_dtype, b_uses_qact=b_uses_qact,
            )
            gu_cache = SharedSliceCache(op_gu, [(0, s_g), (s_g, s_g + s_u)])
            mlp.gate_proj = MergedSliceLinear(gu_cache, 0)
            mlp.up_proj = MergedSliceLinear(gu_cache, 1)
            del Wg, Wu, Wgu

            # 4. down_proj [4096, 12288] (right-side!)
            Wd = mlp.down_proj.weight.data
            op_d = OFTMMatrixGPU(
                Wd, H256, quant_mode=qmode, lv_cb75=lv_cb75, mids_cb75=mids_cb75,
                D=D_ROUNDS, beta=BETA, k_B=K_B, seed=10000 + l_idx * 10 + 4,
                act_mode=act_mode, corr_dtype=corr_dtype, b_uses_qact=b_uses_qact,
            )
            mlp.down_proj = SingleOFTMLinear(op_d)
            del Wd
        else:
            raise ValueError(mode)

    torch.cuda.synchronize()
    print(f"    (built {mode} qres={use_qres} act={act_mode} corr={corr_dtype} in {time.time()-t0:.1f}s, "
          f"vram={torch.cuda.memory_allocated()/1024**3:.1f} GiB)", flush=True)
    return model


def main():
    t_start = time.time()
    verify_gpu_isolated()
    H256 = make_h256("cuda")
    lv_cb75, mids_cb75 = gaussian_fa_levels(a=0.75, n_levels=256, device="cuda")

    print("\n=== Unit Test: Exact GPU OFTM Identity ===", flush=True)
    unit_test_oftm_gpu(H256)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    windows = load_wikitext2_windows(tokenizer, seq_len=SEQ_LEN)

    print("\n=== Loading Qwen3-8B BF16 Master onto the GPU ===", flush=True)
    master = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    Q_res = haar_orthogonal(master.config.hidden_size, seed=1000, device="cuda")

    results = []
    # 1. BF16 Master
    results.append(eval_against_master(master, master, windows, "bf16_master"))

    # Sweep configurations
    # Note: for variants that share weights (e.g. same quantized weights, different act_mode/corr_dtype),
    # we reuse the built model and just toggle act_mode/corr_dtype to save model build time!
    def set_model_modes(model, act_mode, corr_dtype=torch.float32, b_uses_qact=False):
        for mod in model.modules():
            if isinstance(mod, PlainQuantLinear):
                mod.act_mode = act_mode
            elif isinstance(mod, SingleOFTMLinear):
                mod.op.act_mode = act_mode
                mod.op.corr_dtype = corr_dtype
                mod.op.b_uses_qact = b_uses_qact
            elif isinstance(mod, MergedSliceLinear):
                mod.cache.op.act_mode = act_mode
                mod.cache.op.corr_dtype = corr_dtype
                mod.cache.op.b_uses_qact = b_uses_qact

    # 2. BF16 + Q_res sanity check
    m_qres = build_test_model(None, MODEL_PATH, True, Q_res, "bf16", H256, lv_cb75, mids_cb75)
    results.append(eval_against_master(master, m_qres, windows, "bf16_Qres_sanity"))
    del m_qres; gc.collect(); torch.cuda.empty_cache()

    # 3. Plain block-FP8 E4M3 (128x128 RTN)
    m_pe = build_test_model(None, MODEL_PATH, False, Q_res, "plain_e4m3", H256, lv_cb75, mids_cb75, act_mode="none")
    results.append(eval_against_master(master, m_pe, windows, "plain_e4m3_w8a16"))
    set_model_modes(m_pe, act_mode="pertoken")
    results.append(eval_against_master(master, m_pe, windows, "plain_e4m3_w8a8_pertoken"))
    set_model_modes(m_pe, act_mode="group128")
    results.append(eval_against_master(master, m_pe, windows, "plain_e4m3_w8a8_grp128"))
    del m_pe; gc.collect(); torch.cuda.empty_cache()

    # 4. Plain block-FP8 E4M3 + Q_res (control)
    m_peq = build_test_model(None, MODEL_PATH, True, Q_res, "plain_e4m3", H256, lv_cb75, mids_cb75, act_mode="none")
    results.append(eval_against_master(master, m_peq, windows, "plain_e4m3_Qres_w8a16"))
    set_model_modes(m_peq, act_mode="pertoken")
    results.append(eval_against_master(master, m_peq, windows, "plain_e4m3_Qres_w8a8_pertoken"))
    del m_peq; gc.collect(); torch.cuda.empty_cache()

    # 5. OFTM-E4M3 (D=8, beta=0.3, involutive, all 36 layers)
    m_oe = build_test_model(None, MODEL_PATH, False, Q_res, "oftm_e4m3", H256, lv_cb75, mids_cb75, act_mode="none")
    results.append(eval_against_master(master, m_oe, windows, "oftm_e4m3_w8a16"))
    set_model_modes(m_oe, act_mode="pertoken")
    results.append(eval_against_master(master, m_oe, windows, "oftm_e4m3_w8a8_pertoken"))
    set_model_modes(m_oe, act_mode="group128")
    results.append(eval_against_master(master, m_oe, windows, "oftm_e4m3_w8a8_grp128"))
    del m_oe; gc.collect(); torch.cuda.empty_cache()

    # 6. OFTM-cb75 WITHOUT Q_res (ablation)
    m_oc_noq = build_test_model(None, MODEL_PATH, False, Q_res, "oftm_cb75", H256, lv_cb75, mids_cb75, act_mode="none")
    results.append(eval_against_master(master, m_oc_noq, windows, "oftm_cb75_noQres_w8a16"))
    del m_oc_noq; gc.collect(); torch.cuda.empty_cache()

    # 7. OFTM-cb75 + Q_res (D=8, beta=0.3, involutive, all 36 layers)
    m_ocq = build_test_model(None, MODEL_PATH, True, Q_res, "oftm_cb75", H256, lv_cb75, mids_cb75, act_mode="none")
    results.append(eval_against_master(master, m_ocq, windows, "oftm_cb75_Qres_w8a16"))
    set_model_modes(m_ocq, act_mode="none", corr_dtype=torch.bfloat16)
    results.append(eval_against_master(master, m_ocq, windows, "oftm_cb75_Qres_w8a16_bf16corr"))
    set_model_modes(m_ocq, act_mode="pertoken", corr_dtype=torch.float32, b_uses_qact=False)
    results.append(eval_against_master(master, m_ocq, windows, "oftm_cb75_Qres_w8a8_pertoken"))
    set_model_modes(m_ocq, act_mode="group128", corr_dtype=torch.float32, b_uses_qact=False)
    results.append(eval_against_master(master, m_ocq, windows, "oftm_cb75_Qres_w8a8_grp128"))
    set_model_modes(m_ocq, act_mode="pertoken", corr_dtype=torch.float32, b_uses_qact=True)
    results.append(eval_against_master(master, m_ocq, windows, "oftm_cb75_Qres_w8a8_pt_Bqx"))
    del m_ocq; gc.collect(); torch.cuda.empty_cache()

    out_path = os.path.join(OUT_DIR, "exp2_qwen3_8b_quality.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": "Qwen3-8B",
            "layers": 36,
            "D": D_ROUNDS,
            "beta": BETA,
            "k_B": K_B,
            "sigma_floor": SIGMA_FLOOR,
            "involutive": True,
            "seq_len": SEQ_LEN,
            "results": results,
        }, f, indent=2)
    print(f"\nExp2 completed in {time.time() - t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
