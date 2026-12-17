"""Check actual KV contents at multiple pauses inside real vLLM forwards.

Run via live/job.sh GPU python live/gates_test.py in the study's vLLM
environment. The listener reads one live token's KV in all layers twice on
an independent stream during each park. Compare every byte with the final and
initial states on the appropriate side of the reported gate. This is a
correctness test, not a benchmark. It never writes requests or KV to disk.

--cut PLAN (cut.py's command line form): with the decode attention cut and its
gates; the test's one request makes one group, so of the cut's gates only the
GEMM gates (+gemm) show.
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0")

import torch

import gates
import rowmeta
from vllm import LLM, SamplingParams
from vllm.forward_context import get_forward_context
from vllm_obs.runner import MODEL, REVISION
from vllm_obs.serve import close_llm, runner_of


@torch.inference_mode()
def check(llm, bank, legal):
    runner = runner_of(llm)
    bank.validate()
    caches = [c.permute(0, 2, 1, 3).view(-1, 2048) for c in runner.kv_caches]
    if len(caches) != bank.depth or any(c.dtype != torch.uint8 for c in caches):
        raise ValueError("the gate test expects Qwen3 FP8 KV")
    stream = torch.cuda.Stream(priority=-1)
    buf = torch.empty((bank.depth, 2048), dtype=torch.uint8, device="cuda")
    host = torch.empty_like(buf, device="cpu", pin_memory=True)
    torch.cuda.synchronize()

    def sample(slot):
        with torch.cuda.stream(stream):
            for dst, src in zip(buf, caches, strict=True):
                dst.copy_(src[slot])
            host.copy_(buf, non_blocking=True)
            stream.synchronize()
        return host.numpy().copy()

    @torch.inference_mode()
    def listener(slot, ready, done):
        # Warm the thread's CUDA context and independent stream before arming.
        sample(slot)
        snapshots = []
        for _ in range(3):
            bank.request()
            ready.set()
            until = time.monotonic() + 30
            try:
                while (gid := bank.parked()) is None:
                    if done.is_set():
                        return snapshots
                    if time.monotonic() >= until:
                        raise TimeoutError("neither parked nor finished")
                    time.sleep(0)
                snap = sample(slot)
                time.sleep(0.001)
                if (snap != sample(slot)).any() or bank.parked() != gid:
                    raise AssertionError("a parked forward moved")
                snapshots.append((gid, snap))
            finally:
                bank.release()
        return snapshots

    original = runner._model_forward
    rows = []

    def forward(*args, **kwargs):
        table = runner.input_batch.block_table[0]
        slot = int(table.slot_mapping.gpu[0].item())
        if not 0 <= slot < len(caches[0]):
            raise ValueError("expected an active first token")
        mode = get_forward_context().cudagraph_runtime_mode.name
        before = sample(slot)
        ready, done = threading.Event(), threading.Event()
        future = pool.submit(listener, slot, ready, done)
        if not ready.wait(30):
            future.result()
            raise TimeoutError("listener not ready")
        try:
            result = original(*args, **kwargs)
            torch.cuda.current_stream().synchronize()
        finally:
            done.set()
        snaps = future.result(timeout=30)
        after = sample(slot)
        if len(snaps) < 2:
            raise AssertionError("expected repeated in-forward parks")
        last = 0
        for gid, snap in snaps:
            if gid <= last or gid not in legal:
                raise AssertionError(f"unexpected gate sequence: {last}, {gid}")
            last = gid
            k = gid // 1000
            if (snap[:k] != after[:k]).any() or (snap[k:] != before[k:]).any():
                raise AssertionError(f"wrong KV layer boundary at {gid}")
        rows.append(dict(mode=mode, gates=[g for g, _ in snaps],
                         changed_layers=int((before != after).any(axis=1).sum())))
        return result

    runner._model_forward = forward
    try:
        # Qwen chat prose plus a continuation crossing from the large prefill
        # through a captured tail into FULL decode graphs.
        with ThreadPoolExecutor(max_workers=1) as pool:
            tokenizer = llm.get_tokenizer()
            raw = tokenizer.encode(" Explain continuous batching for language model inference." * 1600)
            ids = raw[:8192 + 256]
            if len(ids) != 8448:
                raise ValueError("test prompt too short")
            llm.generate([{"prompt_token_ids": ids}],
                         SamplingParams(max_tokens=4, ignore_eos=True, temperature=0), use_tqdm=False)
    finally:
        runner._model_forward = original
    if {r["mode"] for r in rows} != {"NONE", "PIECEWISE", "FULL"}:
        raise AssertionError(f"incomplete dispatch coverage: {rows}")
    # Missing the last gate must not strand the next request.
    bank.request()
    assert bank.parked() is None
    bank.release()
    return rows


if __name__ == "__main__":
    if not os.getenv("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise SystemExit("use one free GPU via live/job.sh")
    profile = dict(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype="bfloat16",
                   quantization="fp8_per_tensor", kv_cache_dtype="fp8", max_model_len=32768,
                   max_num_batched_tokens=8192, max_num_seqs=256, async_scheduling=False,
                   disable_cascade_attn=True, attention_backend="FLASH_ATTN",
                   block_size=16, seed=0, gpu_memory_utilization=0.92)
    plan = None
    if sys.argv[1:2] == ["--cut"]:
        import cut
        plan = cut.parse(sys.argv[2])
    files = [gates.__file__, gates.b3k.__file__, sys.modules["vllm_obs.runner"].__file__,
             sys.modules["vllm_obs.serve"].__file__, rowmeta.__file__]
    if plan is not None:
        files += [sys.modules["cut"].__file__, os.path.join(os.path.dirname(gates.__file__), "gemm_gates.py")]
    start = rowmeta.meta(__file__, extra_files=files)
    start["job_id"] = os.environ.get("POE_JOB_ID", start["job_id"])
    bank = gates.GateBank(cut=None if plan is None else cut.Cut(plan)).install()
    legal = bank.gate_ids if plan is None else cut.legal_gates(plan, bank.depth, profile["max_num_seqs"])
    model = LLM(**profile)
    try:
        rows = check(model, bank, legal)
        print(json.dumps(dict(profile=profile, decode_attention_cut=plan,
                              meta=rowmeta.recheck(start, __file__, files), rows=rows)))
    finally:
        close_llm(model)
        bank.uninstall()
