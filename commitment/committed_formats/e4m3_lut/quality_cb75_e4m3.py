"""Evaluate Qwen3-8B WikiText-2 quality when static cb75 (a=0.75) MLP weights are mapped
through a 1-byte E4M3 lookup table for native FP8 Tensor Cores vs BF16 LUT vs direct E4M3.

Requires:
  POE_MODEL_CACHE (or HF_HOME) with Qwen/Qwen3-8B and WikiText-2 test split.
  Run from the repository root with PYTHONPATH=.
"""
import json
import math
import os
import time
import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.paths import snapshot


def load_wikitext2_windows(tokenizer, n_windows=32, seq_len=2048):
    arrow = os.environ.get("POE_WIKITEXT_ARROW", "")
    if arrow and os.path.isfile(arrow):
        ds = Dataset.from_file(arrow)
    else:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    total = min(n_windows, ids.numel() // seq_len)
    return [ids[i * seq_len:(i + 1) * seq_len].unsqueeze(0).cuda() for i in range(total)]


def make_cb75_tables(device="cuda"):
    a = 0.75
    p = (torch.arange(256, dtype=torch.float64) + 0.5) / 256.0
    lv = torch.tensor(norm.ppf(p.numpy()) / math.sqrt(a), dtype=torch.float32, device=device)
    mids = 0.5 * (lv[:-1] + lv[1:])
    w_gauss = torch.tensor(norm.pdf(lv.cpu().numpy()), dtype=torch.float32, device=device)
    best_c, best_mse = float(448.0 / lv.abs().max()), 1e9
    for mult in torch.linspace(0.5, 1.0, 201):
        c = float(448.0 / lv.abs().max()) * float(mult)
        lv_e = (lv * c).to(torch.float8_e4m3fn).float() / c
        mse = float(((lv - lv_e) ** 2 * w_gauss).sum() / w_gauss.sum())
        if mse < best_mse:
            best_mse, best_c = mse, c
    lv_bf16 = lv.to(torch.bfloat16).float()
    lv_e4 = (lv * best_c).to(torch.float8_e4m3fn).float() / best_c
    n_unique = int((lv * best_c).to(torch.float8_e4m3fn).view(torch.uint8).unique().numel())
    return lv, mids, lv_bf16, lv_e4, best_c, n_unique


def make_fwht_12288(device="cuda"):
    m3 = torch.tensor(
        [
            [1.0 / math.sqrt(3), 1.0 / math.sqrt(3), 1.0 / math.sqrt(3)],
            [1.0 / math.sqrt(2), -1.0 / math.sqrt(2), 0.0],
            [1.0 / math.sqrt(6), 1.0 / math.sqrt(6), -2.0 / math.sqrt(6)],
        ],
        device=device,
        dtype=torch.float32,
    )

    def fwht(x, inv=False):
        n = x.shape[-1]
        if n == 4096:
            y = x.reshape(-1, 4096)
            h = 1
            while h < 4096:
                y = y.reshape(-1, 4096 // (2 * h), 2, h)
                a0, b0 = y[:, :, 0, :], y[:, :, 1, :]
                y = torch.stack((a0 + b0, a0 - b0), dim=2).reshape(-1, 4096)
                h *= 2
            return (y / 64.0).reshape(x.shape)
        y = x.reshape(*x.shape[:-1], 3, 4096)
        if not inv:
            y = fwht(y)
            y = torch.einsum("ij,...jk->...ik", m3, y)
        else:
            y = torch.einsum("ij,...jk->...ik", m3.T, y)
            y = fwht(y)
        return y.reshape(x.shape)

    return fwht


def add_act_hooks(model):
    hooks = []

    def pre_hook(_mod, inp):
        x = inp[0]
        sc = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
        return ((x / sc).to(torch.float8_e4m3fn).to(x.dtype) * sc,)

    for layer in model.model.layers:
        for mod in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            hooks.append(mod.register_forward_pre_hook(pre_hook))
    return hooks


@torch.no_grad()
def eval_model(model, windows, ref_lp=None):
    nll, ntok, kl_sum = 0.0, 0, 0.0
    outs = []
    for idx, w in enumerate(windows):
        logits = model(w).logits[:, :-1, :].float()
        targets = w[:, 1:]
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item()
        ntok += targets.numel()
        if ref_lp is None:
            outs.append(F.log_softmax(logits, dim=-1).to(torch.float16).cpu())
        else:
            rl = ref_lp[idx].cuda().float()
            cl = F.log_softmax(logits, dim=-1)
            kl_sum += (rl.exp() * (rl - cl)).sum(dim=-1).sum().item()
    return math.exp(nll / ntok), (kl_sum / ntok if ref_lp is not None else 0.0), outs


def quant_e4m3_tile(w):
    m, n = w.shape
    wt = w.float().reshape(m // 128, 128, n // 128, 128)
    sc = wt.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-8) / 448.0
    return ((wt / sc).to(torch.float8_e4m3fn).float() * sc).reshape(m, n)


def quant_cb75_tile(w, mids, table):
    m, n = w.shape
    wt = w.float().reshape(m // 128, 128, n // 128, 128)
    rms = wt.pow(2).mean(dim=(1, 3), keepdim=True).sqrt().clamp(min=1e-8)
    idx = torch.searchsorted(mids, (wt / rms).contiguous())
    return (table[idx] * rms).reshape(m, n)


def main():
    model_dir = snapshot("Qwen/Qwen3-8B")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    windows = load_wikitext2_windows(tok, n_windows=32)

    _, mids, lv_bf16, lv_e4, best_c, n_uniq = make_cb75_tables()
    fwht = make_fwht_12288()
    g = torch.Generator(device="cuda").manual_seed(123)
    a_mat = torch.randn(4096, 4096, generator=g, device="cuda")
    q_res, r_mat = torch.linalg.qr(a_mat)
    q_res = q_res * torch.sign(torch.diag(r_mat))[None, :]

    ppl_bf16, _, ref_lp = eval_model(model, windows)
    orig_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    print(f"BF16 master (32w): PPL={ppl_bf16:.4f} (opt E4M3 scale={best_c:.3f}, unique={n_uniq}/256)")

    rows = []
    for name, mlp_mode, use_rot in (
        ("Plain E4M3 (no rotation)", "e4m3", False),
        ("Rotated MLP + E4M3", "e4m3", True),
        ("Rotated MLP + cb75 -> BF16", "cb75_bf16", True),
        ("Rotated MLP + cb75 -> E4M3 LUT", "cb75_e4m3", True),
    ):
        model.load_state_dict({k: v.cuda() for k, v in orig_sd.items()}, strict=True)
        with torch.no_grad():
            for li, layer in enumerate(model.model.layers):
                for mod in (
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                    layer.self_attn.o_proj,
                ):
                    mod.weight.data.copy_(quant_e4m3_tile(mod.weight.data).to(torch.bfloat16))
                g_s = torch.Generator(device="cuda").manual_seed(500 + li)
                s_u = (torch.randint(0, 2, (12288,), generator=g_s, device="cuda") * 2 - 1).float()
                for mod, is_down in (
                    (layer.mlp.gate_proj, False),
                    (layer.mlp.up_proj, False),
                    (layer.mlp.down_proj, True),
                ):
                    w = mod.weight.data.float()
                    if use_rot:
                        wr = fwht((q_res @ w) * s_u[None, :]) if is_down else fwht(((w @ q_res.T) * s_u[:, None]).T).T
                    else:
                        wr = w
                    if mlp_mode == "e4m3":
                        wq = quant_e4m3_tile(wr)
                    elif mlp_mode == "cb75_bf16":
                        wq = quant_cb75_tile(wr, mids, lv_bf16)
                    else:
                        wq = quant_cb75_tile(wr, mids, lv_e4)
                    if use_rot:
                        w_back = (
                            q_res.T @ (fwht(wq, inv=True) * s_u[None, :])
                            if is_down
                            else (fwht(wq.T, inv=True).T * s_u[:, None]) @ q_res
                        )
                    else:
                        w_back = wq
                    mod.weight.data.copy_(w_back.to(torch.bfloat16))
        ppl16, kl16, _ = eval_model(model, windows, ref_lp)
        hooks = add_act_hooks(model)
        ppl8, kl8, _ = eval_model(model, windows, ref_lp)
        for h in hooks:
            h.remove()
        print(f"{name:32s} | W8A16: PPL={ppl16:.4f} KL={kl16:.5f} | W8A8: PPL={ppl8:.4f} KL={kl8:.5f}")
        rows.append(
            {
                "variant": name,
                "w8a16_ppl": round(ppl16, 4),
                "w8a16_kl": round(kl16, 5),
                "w8a8_ppl": round(ppl8, 4),
                "w8a8_kl": round(kl8, 5),
            }
        )
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "quality_32w.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"bf16_master_ppl": round(ppl_bf16, 4), "rows": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
