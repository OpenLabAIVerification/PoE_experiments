"""Development: where the host time of one decode_rows call goes."""
import os, sys, time, timeit
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common
torch = common.start(__file__)
import s2w
K = 5120
enc = torch.zeros(4096, K, dtype=torch.bfloat16, device="cuda")
out = torch.empty(1638 * K, dtype=torch.bfloat16, device="cuda")
s2w.load()
n = 20000
def t(stmt, g):
    v = timeit.timeit(stmt, globals=g, number=n) / n * 1e6
    print(f"{v:6.2f} us  {stmt}")
g = dict(s2w=s2w, enc=enc, out=out, torch=torch, SK=common.SESSION_KEY)
t("s2w.decode_rows(enc, out, 0, 1, 1, SK)", g)
t("s2w._rows_args(enc, out, 0, 1)", g)
t("s2w._base0(1, SK)", g)
t("s2w._plan(1280, 1, 2, 132)", g)
t("s2w._raw_stream(0)", g)
t("enc.is_contiguous()", g)
t("enc.data_ptr()", g)
t("enc.shape[1] * enc.element_size()", g)
t("enc.device.index", g)
t("enc.device != out.device", g)
t("enc.is_cuda", g)
d = s2w.load(0); fn = d['fns']['s2w_copy_v2']
g.update(fn=fn, P=s2w._P, lib=s2w._cuda)
t("lib.cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, P.ptrs, None)", g)
torch.cuda.synchronize()
