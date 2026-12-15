"""The panel op, independent of vLLM (used by the vLLM plugin in __init__.py and by the kernel-level benchmarks).

s2wdemo::panel_linear(x, weight, matrix_id) -> x @ W^T, W decoded panel by panel: for each row panel of W, decode
(decode_rows; copy_rows in mode copy) into a persistent scratch buffer, then one stock cuBLAS GEMM (torch.mm) of x
against the panel over the full K, written into the panel's column slice of the output (ldc = N; no copy). Every
output element comes from one GEMM over the full K, so modes s2w and copy compute bit-identical outputs.

Options (environment, read at import; set_* functions for benchmarks):
  S2W_MODE=s2w|copy; S2W_DECODER=standin|real
  S2W_PANEL_MIB: one size ("16") or a schedule by tokens per call M ("0:16,1024:32,4096:64" = 16 MiB for M < 1024,
                 32 MiB for 1024 <= M < 4096, 64 MiB above). Panel rows: near the target, equal panels, multiple of
                 S2W_ROW_MULT (64) rows.
  S2W_PIPE=1: two scratch buffers and a side stream: panel i+1 is decoded on the side stream while the GEMM of
              panel i runs (event-ordered; capture-safe fork/join). Default 0: decode then GEMM on one stream.
  S2W_PIPE_MAX_M=T: with S2W_PIPE=1, pipeline only calls with fewer than T tokens (sequential above).
  S2W_VERIFY=1: at registration, decode every panel and compare bit for bit with the original weights.
"""
import os
import re
import sys
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
VLLM_DIR = os.path.dirname(HERE)
DEMO = os.path.dirname(VLLM_DIR)
SESSION_KEY = 0x5332574549474854
MODE = os.environ.get("S2W_MODE", "s2w")
DECODER = os.environ.get("S2W_DECODER", "standin")
ROW_MULT = int(os.environ.get("S2W_ROW_MULT", "64"))
PIPE = os.environ.get("S2W_PIPE", "0") == "1"
PIPE_MAX_M = int(os.environ.get("S2W_PIPE_MAX_M", str(1 << 30)))   # pipeline only calls with fewer tokens than this
VERIFY = os.environ.get("S2W_VERIFY", "0") == "1"
assert MODE in ("s2w", "copy"), MODE


def parse_schedule(s):
    out = []
    for part in str(s).split(","):
        if ":" in part:
            m, mib = part.split(":")
        else:
            m, mib = 0, part
        out.append((int(m), int(float(mib) * 2 ** 20)))
    out.sort()
    assert out[0][0] == 0, s
    return out


SCHEDULE = parse_schedule(os.environ.get("S2W_PANEL_MIB", "16"))

_dec_path = os.path.join(DEMO, "decoder") if DECODER == "real" else os.path.join(VLLM_DIR, "standin")
sys.path.insert(0, _dec_path)
import s2w as dec  # noqa: E402
sys.path.remove(_dec_path)
assert os.path.dirname(os.path.dirname(os.path.abspath(dec.__file__))) == _dec_path, (dec.__file__, _dec_path)
IS_STANDIN = bool(getattr(dec, "STANDIN", False))

KIND = {"qkv_proj": 1, "o_proj": 2, "gate_up_proj": 3, "down_proj": 4}
MATS = {}          # matrix_id -> dict(prefix, N, K)
LAYERS = []        # (prefix, module or None, weight tensor) of every registered matrix
VERIFY_ROWS = []
_BUFS = []         # scratch buffers (1, or 2 with PIPE), bf16, sized to the largest panel of any schedule entry
_VIEWS = {}        # (matrix_id, panel_bytes) -> [(r0, n, [view of each buffer as W_panel^T])]
_STATE = dict(fn=None, side=None, ev=None)
_W = {}            # matrix_id -> the registered (encoded) weight tensor


def _fn():
    return dec.decode_rows if MODE == "s2w" else dec.copy_rows


def set_mode(mode):
    """For benchmarks: switch copy/s2w (affects launches made from now on, e.g. the next graph capture)."""
    global MODE
    assert mode in ("s2w", "copy")
    MODE = mode


def set_schedule(s):
    global SCHEDULE
    SCHEDULE = parse_schedule(s)
    _grow_buffers()


def set_pipe(on):
    global PIPE
    PIPE = bool(on)
    _grow_buffers()


def matrix_id(prefix):
    if prefix == "lm_head" or prefix.endswith(".lm_head"):
        return 1
    m = re.search(r"layers\.(\d+)\.", prefix)
    kind = prefix.rsplit(".", 1)[-1]
    if m and kind in KIND:
        return (int(m.group(1)) + 1) * 16 + KIND[kind]
    return 0x100000 + (zlib.crc32(prefix.encode()) & 0xFFFFFFF)


def plan(n_rows, k, pbytes):
    """Row panels near pbytes: equal panels, a multiple of ROW_MULT rows."""
    target = max(1, pbytes // (2 * k))
    n_p = -(-n_rows // target)
    rows = -(-n_rows // n_p)
    rows = min(-(-rows // ROW_MULT) * ROW_MULT, n_rows)
    return [(r0, min(rows, n_rows - r0)) for r0 in range(0, n_rows, rows)]


def _need():
    need = 0
    for m in MATS.values():
        for _, pb in SCHEDULE:
            need = max(need, max(n for _, n in plan(m["N"], m["K"], pb)) * m["K"])
    return need


def _grow_buffers(device=None):
    need = _need()
    nbuf = 2 if PIPE else 1
    if need == 0:
        return
    if len(_BUFS) >= nbuf and all(b.numel() >= need for b in _BUFS[:nbuf]):
        return
    _VIEWS.clear()
    dev_ = device or (_BUFS[0].device if _BUFS else "cuda")
    _BUFS[:] = [torch.empty(need, dtype=torch.bfloat16, device=dev_) for _ in range(nbuf)]


def register(w, prefix=None, mid=None, layer=None):
    """Register (and in mode s2w encode in place) one [N, K] bf16 weight; returns its matrix id."""
    assert w.dim() == 2 and w.dtype == torch.bfloat16 and w.is_contiguous() and w.is_cuda, (prefix, w.shape, w.dtype)
    n_rows, k = w.shape
    assert k % 4 == 0
    mid = matrix_id(prefix) if mid is None else mid
    assert mid not in MATS, f"matrix id {mid} of {prefix} already used by {MATS[mid]['prefix']}"
    if not MATS and hasattr(dec, "load"):
        dec.load(w.device)                       # load the decoder's cubin before any graph capture
    MATS[mid] = dict(prefix=prefix, N=n_rows, K=k)
    _grow_buffers(w.device)
    orig = w.clone() if VERIFY else None
    if MODE == "s2w":
        dec.encode_(w, mid, SESSION_KEY)
    if VERIFY:
        fn, sc = _fn(), _BUFS[0]
        rows = []
        for _, pb in SCHEDULE:
            panels = plan(n_rows, k, pb)
            n_eq = 0
            for r0, n in panels:
                fn(w, sc, r0, n, mid, SESSION_KEY)
                n_eq += int(torch.equal(sc[: n * k].view(n, k), orig[r0:r0 + n]))
            rows.append(dict(panel_bytes=pb, panels=len(panels), panels_equal=n_eq))
        changed = float((w.view(torch.int64) != orig.view(torch.int64)).double().mean())
        VERIFY_ROWS.append(dict(prefix=prefix, matrix_id=mid, shape=[n_rows, k], by_schedule=rows,
                                words_changed_by_encoding=changed))
        del orig
    LAYERS.append((prefix, layer, w))
    _W[mid] = w
    return mid


def _panel_bytes(m):
    pb = SCHEDULE[0][1]
    for m0, b in SCHEDULE:
        if m >= m0:
            pb = b
    return pb


def _views(mid, pb):
    v = _VIEWS.get((mid, pb))
    if v is None:
        mt = MATS[mid]
        k = mt["K"]
        v = [(r0, n, [b[: n * k].view(n, k).t() for b in _BUFS]) for r0, n in plan(mt["N"], k, pb)]
        _VIEWS[(mid, pb)] = v
    return v


@torch.library.custom_op("s2wdemo::panel_linear", mutates_args=())
def panel_linear(x: torch.Tensor, weight: torch.Tensor, matrix_id: int) -> torch.Tensor:
    n_rows, k = weight.shape
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    y = torch.empty((m, n_rows), dtype=x.dtype, device=x.device)
    fn = _fn()
    panels = _views(matrix_id, _panel_bytes(m))
    if not PIPE or m >= PIPE_MAX_M:
        sc = _BUFS[0]
        for r0, n, wts in panels:
            fn(weight, sc, r0, n, matrix_id, SESSION_KEY)
            torch.mm(x2, wts[0], out=y[:, r0:r0 + n])
    else:
        if _STATE["side"] is None:
            _STATE["side"] = torch.cuda.Stream(device=x.device)
            _STATE["ev"] = [torch.cuda.Event() for _ in range(5)]
        side, (e_fork, d0, d1, u0, u1) = _STATE["side"], _STATE["ev"]
        main = torch.cuda.current_stream()
        e_fork.record(main)
        side.wait_event(e_fork)                          # fork: earlier work on main (users of the buffers) done
        dev_ev, use_ev = (d0, d1), (u0, u1)
        for i, (r0, n, wts) in enumerate(panels):
            b = i & 1
            if i >= 2:
                side.wait_event(use_ev[b])               # GEMM i-2 has finished reading buffer b
            with torch.cuda.stream(side):
                fn(weight, _BUFS[b], r0, n, matrix_id, SESSION_KEY)
            dev_ev[b].record(side)
            main.wait_event(dev_ev[b])                   # panel i decoded (the last wait also joins side into main)
            torch.mm(x2, wts[b], out=y[:, r0:r0 + n])
            use_ev[b].record(main)
    return y if x.dim() == 2 else y.view(*x.shape[:-1], n_rows)


@panel_linear.register_fake
def _(x, weight, matrix_id):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def decode_full(mid, out):
    """Decode a whole registered matrix into out (contiguous [N, K]) through the panels of the first schedule entry."""
    w = _W[mid]
    k = MATS[mid]["K"]
    sc = _BUFS[0]
    fn = _fn()
    for r0, n in plan(MATS[mid]["N"], k, SCHEDULE[0][1]):
        fn(w, sc, r0, n, mid, SESSION_KEY)
        out[r0:r0 + n].copy_(sc[: n * k].view(n, k))
    return out


def summary():
    enc = sum(m["N"] * m["K"] * 2 for m in MATS.values())
    by_sched = []
    for m0, pb in SCHEDULE:
        kinds = {}
        for mt in MATS.values():
            kind = (mt["prefix"] or "").rsplit(".", 1)[-1]
            kinds.setdefault(kind, set()).update(n * mt["K"] * 2 for _, n in plan(mt["N"], mt["K"], pb))
        by_sched.append(dict(min_tokens=m0, panel_target_bytes=pb,
                             panels_per_pass=sum(len(plan(mt["N"], mt["K"], pb)) for mt in MATS.values()),
                             panel_bytes_by_kind={k: sorted(v) for k, v in kinds.items()}))
    cub = getattr(dec, "cubin_path", None)
    if cub and os.path.exists(cub):
        import hashlib
        cub = dict(path=cub, sha256=hashlib.sha256(open(cub, "rb").read()).hexdigest(),
                   loaded_image_sha256=hashlib.sha256(next(iter(dec._dev.values()))["image"]).hexdigest()
                   if getattr(dec, "_dev", None) else None)
    return dict(mode=MODE, decoder="standin" if IS_STANDIN else "real", decoder_path=os.path.abspath(dec.__file__),
                cubin=cub,
                standin_copy=getattr(dec, "KIND", None), session_key=hex(SESSION_KEY), row_multiple=ROW_MULT,
                pipelined=PIPE, pipeline_below_tokens=PIPE_MAX_M if PIPE else None, matrices=len(MATS), encoded_bytes=enc, scratch_buffers=len(_BUFS),
                scratch_bytes_each=_BUFS[0].numel() * 2 if _BUFS else 0, schedule=by_sched)
