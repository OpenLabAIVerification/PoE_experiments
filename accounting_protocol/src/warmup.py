"""Every kernel the prover (and the harness around it) launches, run once on small inputs, so that nothing is loaded,
created or grown on the GPU after setup: module code (lazy loading), cuBLAS handles and their per-stream
workspaces, local memory for the stack, the default generator's CUDA-graph state.

Used by prover.Image(prealloc=True) before it sizes the pad, and by scripts/ctx_floor.py (a light process that loads
the same libraries and runs the same kernels without the 92 GB image) to measure the CUDA context floor.
"""
import time

import numpy as np
import torch

import b3k
import chal
import chal_kb

L, SLOT, HID = 64, 4096, 5120


def kernels(ctl, streams=()):
    """The custom kernels (records, BLAKE3 roots/chunks/levels, filler, KV rows, gate, both challenge chains) and the
    PyTorch kernels of the allocation-free paths, each on tiny buffers. Returns the number of launches made."""
    e = b3k.ext()
    key = b3k.key_tensor(bytes(range(32)))
    nsl = 32
    lb = nsl * SLOT
    kv = torch.empty(L * lb, dtype=torch.uint8, device="cuda")               # 8 MiB: 8,192 chunks, two reduce levels
    e.fill(kv.data_ptr(), kv.numel(), 0, key, b3k.TAG_KV)
    slots = torch.arange(4, dtype=torch.int64, device="cuda")
    e.fill_rows(kv.data_ptr(), lb, L, SLOT, slots, key, 1, 0)
    hid = torch.zeros(4, HID, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(4, dtype=torch.int32, device="cuda")
    req = torch.zeros(4, dtype=torch.int32, device="cuda")
    pos = torch.zeros(4, dtype=torch.int64, device="cuda")
    rec, kvd = (torch.zeros(4, 8, dtype=torch.int32, device="cuda") for _ in range(2))
    led, hd = (torch.zeros(nsl, 8, dtype=torch.int32, device="cuda") for _ in range(2))
    e.records(kv.data_ptr(), lb, L, SLOT, hid, ids, pos, slots, req, key, rec, led, hd, kvd)
    out = torch.zeros(8, dtype=torch.int32, device="cuda")
    e.root(kv.data_ptr(), kv.numel(), key, b3k.root_scratch(kv.numel()), out)
    cv = torch.empty(kv.numel() // 1024, 8, dtype=torch.int32, device="cuda")
    e.chunk_cvs(kv.data_ptr(), kv.numel(), key, cv)
    b3k.gpu_levels(cv, key)
    sc = torch.empty(L * SLOT // 1024, 8, dtype=torch.int32, device="cuda")
    e.slot_chunks(kv.data_ptr(), lb, L, SLOT, slots[:1], key, sc)
    assert int(ctl[0]) == 0
    e.gate(ctl.data_ptr(), 0)                                                # not paused: passes at once
    # both challenge kinds, both modes (read-only, full) on 16 pages
    P = chal.PAGE
    buf = torch.empty(16 * P, dtype=torch.uint8, device="cuda")
    e.fill(buf.data_ptr(), buf.numel(), 0, key, b3k.TAG_BUF)
    pt = buf.data_ptr() + torch.arange(16, dtype=torch.int64, device="cuda") * P
    c1 = chal.Challenge(pt, G=16, S=4, C=1, contig=1)
    c2 = chal_kb.ChallengeKB(pt, G=16, S=4, C=1, contig=1, share=c1)
    for st in (torch.cuda.current_stream(), *streams):
        with torch.cuda.stream(st):
            for m in (0, 1):
                c1.run(b"warm", m)
                c2.run(b"warm", m)
    # PyTorch kernels of the allocation-free paths (prover and harness): H2D/D2H copies, dtype and strided copies,
    # clamp, index_select / index_copy_ / index_fill_ (per-step digests, cheats), fills, arange
    w = torch.zeros(8, 3, dtype=torch.int64, device="cuda")
    w.copy_(torch.from_numpy(np.arange(24, dtype=np.int64).reshape(8, 3)))
    i32 = torch.empty(8, dtype=torch.int32, device="cuda")
    i32.copy_(w[:, 0])
    i64 = torch.empty(8, dtype=torch.int64, device="cuda")
    i64.copy_(w[:, 1])
    torch.clamp(w[:, 2], min=0, out=i64)
    sel = torch.empty(8, 8, dtype=torch.int32, device="cuda")
    torch.index_select(led, 0, i64, out=sel)
    led.index_copy_(0, i64, sel)
    chk = torch.empty(32, 1024, dtype=torch.uint8, device="cuda")       # prover._gather_chunks: 1 KiB chunks of a
    for k in (4, 32):                                                    # region (few and many indices: two kernels)
        torch.index_select(kv.view(-1, 1024), 0, torch.arange(k, dtype=torch.int64, device="cuda") * 7, out=chk[:k])
    kv3 = kv.view(L, nsl, SLOT)
    g3 = torch.empty(L, 4, SLOT, dtype=torch.uint8, device="cuda")
    torch.index_select(kv3, 1, slots, out=g3)
    kv3.index_copy_(1, slots, g3)
    kv3.index_fill_(1, slots, 0)
    i32.fill_(7)
    torch.arange(8, out=i64)
    hid.copy_(hid.flip(0))
    out2 = torch.empty_like(out)
    out2.copy_(out)
    buf[:4096].zero_()
    led.zero_()
    hid.view(torch.uint8).view(-1)[:4096].copy_(torch.from_numpy(np.zeros(4096, np.uint8)))
    _ = (rec.cpu(), kvd.cpu(), sel.cpu(), buf[:1024].cpu())
    torch.cuda.synchronize()
    return dict(streams=1 + len(streams))


def gemms(Wg, Wd, stream, max_tokens=8192, rows=None):
    """The stand-in forward's GEMMs (one layer, exact shapes and strides) for every padded row count it can see
    (16, 32, ..., max_tokens; the GEMM pieces as prover.act_pieces), plus its tanh_ and seeded normal_, on stream.
    Lazy loading loads a cuBLAS kernel at its first use, and the kernel depends on the shape."""
    import prover
    rows = rows if rows is not None else list(range(16, max_tokens + 1, 16))
    big = prover.act_layout(max(rows), prover.act_pieces(max(rows)))["end"]
    ws = torch.empty(big, dtype=torch.uint8, device="cuda")
    gen = torch.Generator(device="cuda")
    t0 = time.time()
    n_mm = 0
    with torch.cuda.stream(stream):
        for m in rows:
            pieces = prover.act_pieces(m)
            lay = prover.act_layout(m, pieces)
            o = lay["o"]
            x0 = ws[:lay["x0_bytes"]].view(torch.bfloat16).view(m, HID)
            x1p = [ws[a:a + lay["piece_bytes"]].view(torch.bfloat16).view(m, o) for a in lay["pieces"]]
            gen.manual_seed(m)
            x0.normal_(0, 0.01, generator=gen)
            for p in range(pieces):
                torch.mm(x0, Wg[p * o:(p + 1) * o].t(), out=x1p[p])
            for p in range(pieces):
                if p == 0:
                    torch.mm(x1p[0], Wd[:, :o].t(), out=x0)
                else:
                    x0.addmm_(x1p[p], Wd[:, p * o:(p + 1) * o].t())
            x0.tanh_()
            n_mm += 2 * pieces
        x0.normal_(0, 0.01)                         # unseeded (default generator), as act_init without a seed
    torch.cuda.synchronize()
    del ws
    return dict(rows=len(rows), gemms=n_mm, seconds=round(time.time() - t0, 2))


def anchor(pool, ctl, stream):
    """A one-kernel graph (a gate) captured into pool and kept for the process's lifetime. While any graph of a pool
    lives, the pool stays registered with PyTorch's (device and pinned-host) caching allocators, so later captures can
    reuse it and its cached blocks; once its last graph is gone, PyTorch 2.13 refuses to capture into it again
    (CachingHostAllocator use_count assert)."""
    e = b3k.ext()
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        g.capture_begin(pool=pool.id)
        try:
            e.gate(ctl.data_ptr(), 0)
        finally:
            g.capture_end()
    torch.cuda.synchronize()
    return g


def graph(Wg, Wd, ctl, stream, n=16, layers=1, pool=None, replay=True):
    """A captured, gated stand-in forward as step_with_pause captures it (gates before every GEMM piece and KV write,
    the KV rows of each layer, the output rows at the end; here on small KV and output buffers), optionally replayed
    (gates open), then destroyed. pool: a torch.cuda.MemPool, captured into it without torch.cuda.graph() (as
    prover.Image._capture with prealloc); None: torch.cuda.graph() with a private pool (as the default path).
    Returns the device memory the instantiated graph held and kept (bytes, cudaMemGetInfo) and PyTorch's cudaMalloc
    count during the capture."""
    import prover
    e = b3k.ext()
    pieces = prover.act_pieces(n)
    lay = prover.act_layout(n, pieces)
    ws = torch.empty(lay["end"], dtype=torch.uint8, device="cuda")
    o, m = lay["o"], lay["m"]
    x0 = ws[:lay["x0_bytes"]].view(torch.bfloat16).view(m, HID)
    x1p = [ws[a:a + lay["piece_bytes"]].view(torch.bfloat16).view(m, o) for a in lay["pieces"]]
    x0.zero_()
    nsl = 8
    kv = torch.zeros(L * nsl * SLOT, dtype=torch.uint8, device="cuda")
    out = torch.zeros(nsl, HID, dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(nsl, dtype=torch.int64, device="cuda")
    key = b3k.key_tensor(bytes(32))
    torch.cuda.synchronize()

    def body():
        for l in range(layers):
            for p in range(pieces):
                e.gate(ctl.data_ptr(), l * 1000 + p)
                torch.mm(x0, Wg[p * o:(p + 1) * o].t(), out=x1p[p])
            for p in range(pieces):
                e.gate(ctl.data_ptr(), l * 1000 + pieces + p)
                if p == 0:
                    torch.mm(x1p[0], Wd[:, :o].t(), out=x0)
                else:
                    x0.addmm_(x1p[p], Wd[:, p * o:(p + 1) * o].t())
            x0.tanh_()
            e.gate(ctl.data_ptr(), l * 1000 + 999)
            e.fill_rows(kv.data_ptr(), nsl * SLOT, 1, SLOT, slots, key, 5, l)
        e.gate(ctl.data_ptr(), layers * 1000)
        e.fill(out.data_ptr(), out.numel() * 2, 0, key, 5)
    if pool is None:                                # the default path warms the shapes eagerly on the capture stream
        with torch.cuda.stream(stream):
            body()
    torch.cuda.synchronize()
    st0 = torch.cuda.memory_stats()
    f0 = torch.cuda.mem_get_info()[0]
    g = torch.cuda.CUDAGraph()
    if pool is None:
        with torch.cuda.graph(g, stream=stream):
            body()
    else:
        with torch.cuda.stream(stream):
            g.capture_begin(pool=pool.id)
            try:
                body()
            finally:
                g.capture_end()
    torch.cuda.synchronize()
    f1 = torch.cuda.mem_get_info()[0]
    st1 = torch.cuda.memory_stats()
    if replay:
        g.replay()
        torch.cuda.synchronize()
    f2 = torch.cuda.mem_get_info()[0]
    del g
    torch.cuda.synchronize()
    f3 = torch.cuda.mem_get_info()[0]
    del ws, x0, x1p, kv, out
    return dict(n=n, layers=layers, pieces=pieces, after_capture=f0 - f1, after_replay=f0 - f2, after_delete=f0 - f3,
                capture_cudamalloc=st1.get("num_device_alloc", 0) - st0.get("num_device_alloc", 0),
                capture_cudafree=st1.get("num_device_free", 0) - st0.get("num_device_free", 0))
