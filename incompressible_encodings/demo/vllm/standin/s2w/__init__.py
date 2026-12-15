"""Stand-in for demo/decoder/s2w (same signatures), used until demo/decoder/READY exists.

encode_ is a no-op; decode_rows and copy_rows copy rows [row0, row0 + nrows) of enc into the first nrows*K elements of
out. Torch CUDA tensors, current stream, no host sync, no allocation, graph-capture safe.
S2W_STANDIN_COPY=sm (default): an SM elementwise kernel (int32 OR 0, bit exact); =memcpy: cudaMemcpyAsync DtoD.
"""
import os

import torch

STANDIN = True
KIND = os.environ.get("S2W_STANDIN_COPY", "sm")


def encode_(w, matrix_id, session_key):
    return None


def _copy_memcpy(enc, out, row0, nrows, matrix_id, session_key):
    k = enc.shape[1]
    out.view(-1)[: nrows * k].copy_(enc[row0:row0 + nrows].reshape(-1))


def _copy_sm(enc, out, row0, nrows, matrix_id, session_key):
    k = enc.shape[1]
    torch.bitwise_or(enc[row0:row0 + nrows].reshape(-1).view(torch.int32), 0,
                     out=out.view(-1)[: nrows * k].view(torch.int32))


copy_rows = _copy_sm if KIND == "sm" else _copy_memcpy
decode_rows = copy_rows
