"""Round trip on real Qwen3-32B weights (README.md, test 3): decode(encode(W)) == W bit for bit, for one full matrix of
each shape (layer 0 q, k, v, o, gate, up, down; lm_head) and for vLLM's merged qkv and gate_up of layer 0; whole-matrix
decode and decode in ~16 MiB row panels into one scratch (the integration pattern); copy_rows of the panels returns
the encoded bytes; two rows of each matrix checked against the CPU reference encoder.
Safetensors: <POE_MODEL_CACHE>, Qwen/Qwen3-32B revision 9216db57. Usage: python tests/test_weights.py"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402

torch = common.start(__file__)
from safetensors import safe_open  # noqa: E402

import reference as ref  # noqa: E402
import s2w  # noqa: E402

SNAP = os.path.join(os.environ.get("POE_MODEL_CACHE") or sys.exit(
    "POE_MODEL_CACHE is not set. It must point to the Hugging Face hub cache with the model snapshots (e.g. "
    "~/.cache/huggingface/hub); see 'Placeholders' in the repository's README.md."),
    "models--Qwen--Qwen3-32B", "snapshots", "9216db5781bf21249d130ec9da846c4624c16137")
SK = common.SESSION_KEY
PANEL = 16 * 2 ** 20
idx = json.load(open(os.path.join(SNAP, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(SNAP, idx[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


names = {"q": "model.layers.0.self_attn.q_proj.weight", "k": "model.layers.0.self_attn.k_proj.weight",
         "v": "model.layers.0.self_attn.v_proj.weight", "o": "model.layers.0.self_attn.o_proj.weight",
         "gate": "model.layers.0.mlp.gate_proj.weight", "up": "model.layers.0.mlp.up_proj.weight",
         "down": "model.layers.0.mlp.down_proj.weight", "lm_head": "lm_head.weight"}
mats = {k: get(v) for k, v in names.items()}
mats["qkv (merged)"] = torch.cat([mats["q"], mats["k"], mats["v"]], 0)
mats["gate_up (merged)"] = torch.cat([mats["gate"], mats["up"]], 0)
fails, rows = [], []
t0 = time.time()
for mid, (key, wc) in enumerate(mats.items(), start=1000):
    assert wc.dtype == torch.bfloat16 and wc.is_contiguous()
    w = wc.to("cuda")
    N, K = w.shape
    enc = w.clone()
    torch.cuda.synchronize()
    te = time.perf_counter()
    s2w.encode_(enc, mid, SK)
    torch.cuda.synchronize()
    te = time.perf_counter() - te
    changed = float((enc.view(torch.int64) != w.view(torch.int64)).float().mean())
    out = torch.empty_like(w)
    s2w.decode_rows(enc, out, 0, N, mid, SK)
    torch.cuda.synchronize()
    whole = torch.equal(out.view(torch.int16), w.view(torch.int16))
    pr = max(1, PANEL // (2 * K))
    scratch = torch.empty(pr * K, dtype=torch.bfloat16, device="cuda")
    cscratch = torch.empty(pr * K, dtype=torch.bfloat16, device="cuda")
    panels_ok, copy_ok, npan = True, True, 0
    for r0 in range(0, N, pr):
        nr = min(pr, N - r0)
        s2w.decode_rows(enc, scratch, r0, nr, mid, SK)
        s2w.copy_rows(enc, cscratch, r0, nr, mid, SK)
        panels_ok &= torch.equal(scratch[:nr * K].view(nr, K).view(torch.int16), w[r0:r0 + nr].view(torch.int16))
        copy_ok &= torch.equal(cscratch[:nr * K].view(nr, K).view(torch.int16), enc[r0:r0 + nr].view(torch.int16))
        npan += 1
    torch.cuda.synchronize()
    cpu_ok = True
    for r in (0, N - 1):
        pb = wc[r:r + 1].contiguous().view(torch.uint8).numpy().tobytes()
        cpu_ok &= ref.encode_rows(pb, K, mid, r, SK) == enc[r:r + 1].cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ok = whole and panels_ok and copy_ok and cpu_ok and changed > 0.999
    row = dict(matrix=key, name=names.get(key, "concat"), shape=[N, K], bytes=N * K * 2, matrix_id=mid,
               words_changed_by_encode=changed, round_trip_whole=whole, panels=npan, panel_rows=pr,
               round_trip_panels=panels_ok, copy_rows_panels=copy_ok, cpu_reference_rows_0_and_last=cpu_ok,
               encode_s_event_free_wallclock=te, ok=ok)
    rows.append(row)
    print(f"{'ok  ' if ok else 'FAIL'} {key:17s} [{N:6d}, {K:5d}] {N * K * 2 / 2 ** 20:8.1f} MiB  changed {changed:.6f}  "
          f"whole {whole}  {npan} panels {panels_ok}  copy {copy_ok}  cpu {cpu_ok}  encode {te * 1e3:.0f} ms", flush=True)
    if not ok:
        fails.append(key)
    del w, enc, out
    torch.cuda.empty_cache()
print(f"FAILURES: {fails if fails else 'none'}  ({time.time() - t0:.0f} s)")
common.write("test_weights.json", dict(meta=common.meta(__file__, notes=f"safetensors {SNAP}"), rows=rows,
                                       failures=fails))
sys.exit(1 if fails else 0)
