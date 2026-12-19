"""SPEC §§3–6. Register vLLM storage in the existing lane128 page table."""
import time

import blake3
import numpy as np
import torch

import account
import authority
import b3k
import chal
import chal_kb
import combined
import devmem
import engine as e
import remainder
import rowmeta
import seedfill
import verify as spec
from vllm_obs.serve import runner_of

G = 16
N = e.BLOCKS * e.BS
KV_BYTES = e.SLOT * e.LAYERS
MiB = 1 << 20
# --account fixed: a fixed budget for the runner, graphs, activation workspace and allocator. Both parties recompute
# the layout and account with the same independent limit, and the pad leaves exactly that much unchallenged.
# --account profile (bf512 only): the pad takes the free memory less the profile's growth while serving and margin,
# and the check uses the profile's measured parts (remainder.py, SPEC §9); the verifier takes the pad's size from the
# opened record.
MAX_REMAINDER = 5760 * MiB
FIXED_PROFILE = "h100nvl_fp8_v1_48g"
ACCOUNTS = ("fixed", "profile")
BOARD = account.GPU_MEMORY["NVIDIA H100 NVL"]
AGES = {"prefill": 0, "decode": 256}
STRIDE = 1
# The filler's source (SPEC §4, examples): the authority's bytes kept in a pinned host copy, or bf512 from a seed.
FILLERS = ("host", "bf512")


def host_memory():
    """This process's resident host memory (VmRSS) and its peak so far (VmHWM), bytes."""
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                out[key.lower()] = int(value.split()[0]) * 1024
    return out


def snapshot(tag):
    """Device memory (devmem.state: NVML, CUDA, PyTorch) and this process's host memory."""
    return dict(devmem.state(tag), host=host_memory())


def check_profile(public):
    name = public["account_profile"]
    if name == FIXED_PROFILE:
        check = account.check_account(BOARD, account.challenged_bytes(public), MAX_REMAINDER, 0)
    else:
        pr = remainder.PROFILES.get(name)
        filler = public["filler"]["method"] if isinstance(public.get("filler"), dict) else "host"
        if pr is None or pr["unit"] != public["replay"]["unit"] or pr["filler"] != filler:
            raise spec.Reject("undeclared or mismatched account profile")
        check = account.check_account(BOARD, account.challenged_bytes(public), remainder.expected(pr, public["G"]),
                                      pr["tolerance"])
    if not check["ok"] or check["remainder"] < 0:
        raise spec.Reject("out-of-profile uncovered memory")
    return dict(check, profile=name)


def _setup_fill(ext, buffers, public, verifier_secret):
    """Hash all regions. Only the offline verifier regenerates filler on this GPU."""
    fkeys = {}
    if verifier_secret is not None:
        fkeys = {k: b3k.key_tensor(v) for k, v in spec.filler_keys(verifier_secret).items()}
    digest_key = b3k.key_tensor(spec.FILLER_DIGEST_KEY)
    scratch = b3k.root_scratch(spec.FILLER_SEG)
    entries = spec.filler_map(public)
    for entry in entries:
        base = buffers[entry["kind"]].data_ptr()
        lo, hi = entry["lo"], entry["hi"]
        if fkeys:
            ext.fill(base + lo, hi - lo, lo, fkeys[entry["key"]], entry["tag"])
        segments = spec.filler_segments(lo, hi)
        out = torch.empty((len(segments), 8), device="cuda", dtype=torch.int32)
        for i, (start, end) in enumerate(segments):
            ext.root(base + start, end - start, digest_key, scratch, out[i])
        entry["digest"] = spec.filler_digest([out.cpu().numpy().tobytes()])
    for key in fkeys.values():
        key.zero_()
    return entries


def weights(runner, key, key_t, ext):
    """Hash live parameters in physical order, including scales and tensor tails."""
    tensors = sorted(runner.get_model().named_parameters())
    if sum(t.dtype == torch.float8_e4m3fn for _, t in tensors) != 4 * e.LAYERS:
        raise ValueError("not a Qwen3-32B W8A8 profile")
    methods = [m.quant_method for m in runner.get_model().modules()
               if getattr(getattr(m, "quant_method", None), "activation_quant_key", None) is not None]
    if len(methods) != 4 * e.LAYERS or any(m.activation_quant_key.dtype != torch.float8_e4m3fn
                                            or m.activation_quant_key.scale.group_shape.row != 1
                                            for m in methods):
        raise ValueError("expected per-token activation scaling for subset replay")
    scratch = b3k.root_scratch(max(t.nbytes for _, t in tensors))
    out = torch.empty(8, device="cuda", dtype=torch.int32)
    digests = []
    for _, t in tensors:
        if not t.is_cuda or not (t.is_contiguous() or (t.ndim == 2 and t.T.is_contiguous())):
            raise ValueError("non-dense weight storage")
        if t.nbytes >= 2048 and t.nbytes % 1024 == 0:
            ext.root(t.data_ptr(), t.nbytes, key_t, scratch, out)
            digests.append(out.cpu().numpy().tobytes())
        else:
            data = t.detach().reshape(-1).view(torch.uint8).cpu().numpy()
            digests.append(blake3.blake3(data, key=key).digest())
    return tensors, blake3.blake3(b"".join(digests), key=key).digest()


class Image:
    def __init__(self, llm, unit, secret, verifier_secret=None, *, authority_file=None, cut=None, filler="host",
                 account="fixed", opened=None, ingress_chunk=0, calibration=None):
        """cut: the decode attention cut's plan (cut.py), a dispatch setting of the record; None: no cut."""
        if (verifier_secret is None) == (authority_file is None):
            raise ValueError("specify one setup source")
        if filler not in FILLERS or account not in ACCOUNTS:
            raise ValueError("unknown filler source or account method")
        profile = FIXED_PROFILE if account == "fixed" else remainder.name(unit, filler)
        if combined.enabled(cut):
            combined.validate(cut, unit)
            combined.check_ingress(cut, ingress_chunk)
            if filler != "bf512" or (calibration is not None) != (account == "profile"):
                raise ValueError("incorrect combined configuration")
            if calibration is not None:
                profile = combined.calibration(unit, calibration, cut)
        elif calibration is not None:
            raise ValueError("unexpected combined profile")
        if profile != FIXED_PROFILE and profile not in remainder.PROFILES:
            raise ValueError(f"no measured account profile {profile}")
        if account == "profile" and (verifier_secret is None) != (opened is None):
            raise ValueError("the verifier sizes the pad from the opened record, the prover from its free memory")
        if not (isinstance(ingress_chunk, int) and 0 <= ingress_chunk and ingress_chunk % e.BS == 0):
            raise ValueError("incoming-KV chunk: whole blocks")
        self.ingress_chunk = ingress_chunk
        if rowmeta.gpu()["memory_total_mib"] * MiB != BOARD:
            raise ValueError("unknown board memory budget")
        self.method = filler
        self.stages = [snapshot("before setup")]
        clock = time.perf_counter()
        self.timing = {}
        self.ext = b3k.ext()
        self.keys = {k: spec.derive(secret, k) for k in spec.KEY_NAMES}
        self.salt = spec.derive(secret, "layout salt")
        self.genesis = spec.derive(self.keys["chain"], "genesis")
        self.kp = dict(keys=self.keys)
        self.kt = {k: b3k.key_tensor(self.keys[k]) for k in ("w", "rec", "led", "resp")}
        tensors, root = weights(runner_of(llm), self.keys["w"], self.kt["w"], self.ext)
        self.timing["weights"] = time.perf_counter() - clock
        self.kv = e.pool(llm)
        self.led = torch.zeros((N, 8), dtype=torch.int32, device="cuda")
        self.hid = torch.empty_like(self.led)
        self.ch = chal.Challenge(torch.empty(G, device="cuda", dtype=torch.int64), G=G, C=1, contig=1)
        self.response = torch.empty(8, dtype=torch.int32, device="cuda")
        self.response_host = torch.empty_like(self.response, device="cpu", pin_memory=True)
        self.ch_scratch = b3k.root_scratch(self.ch.ck.nbytes)
        self.ld_scratch = b3k.root_scratch(self.led.nbytes)
        self.ld_root = torch.empty_like(self.response)
        self.zero = torch.zeros((1, e.HIDDEN), dtype=torch.bfloat16, device="cuda")
        self.rec = torch.empty_like(self.led)
        self.kvd = torch.empty_like(self.led)
        self.rec_host = torch.empty((N+1, 8), dtype=torch.int32, pin_memory=True)
        self.hdr = [torch.empty(N, dtype=d, device="cuda") for d in
                    (torch.int32, torch.int64, torch.int32, torch.int64)]
        self.hdr_host = [torch.empty_like(x, device="cpu", pin_memory=True) for x in self.hdr]
        self.stream = torch.cuda.Stream(priority=-1)
        self._mev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        self.seeds = seedfill.SeedFiller(self.kv, self.hid) if filler == "bf512" else None
        self.publication = None
        if combined.enabled(cut) and cut.get("commitment") == "staged":
            from publication import Publication
            self.publication = Publication(self)
            if self.publication.chunk != cut["record_chunk"]:
                raise ValueError("incorrect record group size")
        self.stages.append(snapshot("protocol buffers"))
        regs, pages, ranges = [], [], []

        def register(kind, idx, tensor):
            ptr, nb = tensor.data_ptr(), tensor.nbytes
            count = nb // chal.PAGE
            if (kind != "w" and nb % chal.PAGE) or ptr % min(16, tensor.element_size()):
                raise ValueError("unsupported physical layout")
            ranges.append((ptr, ptr + nb))
            if count:
                if ptr % 16:
                    raise ValueError("unaligned pages")
                regs.append(dict(kind=kind, idx=idx, pages=count, first=len(pages)))
                pages.extend(range(ptr, ptr + count * chal.PAGE, chal.PAGE))

        for i, (_, t) in enumerate(tensors):
            register("w", i, t)
        register("kv", 0, self.kv)
        register("led", 0, self.led)
        register("hid", 0, self.hid)
        if account == "fixed":
            target = (BOARD - MAX_REMAINDER + G * chal.PAGE - 1) // (G * chal.PAGE) * G
        elif opened is not None:
            target = opened["npages"]
            if (type(target) is not int or target < len(pages) or target % G or target * chal.PAGE > BOARD):
                raise spec.Reject("invalid size of opened memory image")
        else:
            # Everything else, less the growth of PyTorch's reserve and the context while serving (measured in the
            # profile) and the profile's margin, in whole pages and a page count that is a multiple of G.
            pr = remainder.PROFILES[profile]
            free = torch.cuda.mem_get_info()[0] - pr["growth"] - pr["margin"]
            target = (len(pages) + free // chal.PAGE) // G * G
        if target <= len(pages) or (target - len(pages)) * chal.PAGE >= torch.cuda.mem_get_info()[0]:
            raise ValueError("insufficient free device memory for the declared pad")
        self.pad = torch.empty((target - len(pages)) * chal.PAGE, dtype=torch.uint8, device="cuda")
        register("pad", 0, self.pad)
        self.stages.append(snapshot("pad"))
        ranges.sort()
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError("overlapping storage")
        self.ch.pt = torch.tensor(pages, device="cuda", dtype=torch.int64)
        self.public = dict(regions=regs, npages=len(pages), nslots=N, nled=N, wroot=root,
                           wnames=[name for name, _ in tensors], wbytes=[t.nbytes for _, t in tensors],
                           layer_bytes=N*e.SLOT, ws_chain=False, G=G, C=1, S=self.ch.S,
                           nlanes=self.ch.nlanes, resp_bytes=self.ch.ck.nbytes,
                           key_commitment=spec.key_commitment(self.keys),
                           replay=dict(unit=unit, kv_age=AGES[unit], ws_age=0),
                           engine=dict(**e.PROFILE, version=e.VLLM, scheduling="synchronous V1",
                                       gate_stride=STRIDE, workspace="declared by inference",
                                       **({} if cut is None else {"decode_attention_cut": dict(cut)})),
                           account_profile=profile)
        if ingress_chunk:   # incoming KV in chunks with a gate after each (engine.py); absent: 0
            self.public["engine"]["ingress_chunk"] = ingress_chunk
        clock = time.perf_counter()
        regions = spec.filler_map(self.public)
        if self.seeds is None:
            self.filler = torch.empty_like(self.kv, device="cpu", pin_memory=True)
            self.hid_fill = torch.empty_like(self.hid, device="cpu", pin_memory=True)
            self.timing["pin"] = time.perf_counter() - clock
            self.stages.append(snapshot("pinned host copy"))
            buffers = dict(kv=self.kv, pad=self.pad, hid=self.hid)
            if authority_file is not None:
                authority.supply(authority_file, self.public, buffers, dict(kv=self.filler, hid=self.hid_fill))
            self.public["filler"] = _setup_fill(self.ext, buffers, self.public, verifier_secret)
            if verifier_secret is not None:
                self.filler.copy_(self.kv, non_blocking=True)
                self.hid_fill.copy_(self.hid)
            self.host = dict(pinned_filler=self.filler.nbytes + self.hid_fill.nbytes,
                             authority_stream=sum(x["hi"] - x["lo"] for x in regions))
        else:
            seed = verifier_secret if verifier_secret is not None else authority.seed(authority_file)
            self.public["filler"] = seedfill.record(seed, regions)
            self.seeds.bind(seed, self.pad).setup()
            self.seeds.warm()
            self.host = dict(pinned_filler=0, authority_stream=0)
        torch.cuda.synchronize()
        self.timing["filler"] = time.perf_counter() - clock
        self.account = check_profile(self.public)
        self.layout = spec.layout_commitment(self.public, self.salt)
        self.answer(bytes(32), None)  # preload chain and response kernels
        self.wbytes = sum(self.public["wbytes"])
        self.stages.append(snapshot("setup end"))
        self.memory = self.measure()

    def measure(self):
        free, total = torch.cuda.mem_get_info()
        return dict(free=free, cuda_visible=total, torch_allocated=torch.cuda.memory_allocated(),
                    torch_reserved=torch.cuda.memory_reserved(), torch_peak=torch.cuda.max_memory_allocated(),
                    weights=self.wbytes, kv=self.kv.nbytes, pad=self.pad.nbytes, checkpoints=self.ch.ck.nbytes,
                    ledger=self.led.nbytes, hidden_digests=self.hid.nbytes, filler=self.method,
                    host=dict(host_memory(), **self.host), **self.account)

    def detail(self):
        """After serving: PyTorch's reserved and allocated bytes per memory pool (vLLM's CUDA graphs use their own),
        and the cuBLAS workspaces, as the allocated bytes that clearing them frees (so call it last)."""
        pools = {}
        for sg in torch.cuda.memory_snapshot():
            p = pools.setdefault(str(sg.get("segment_pool_id")), dict(reserved=0, allocated=0, segments=0))
            p["reserved"] += sg["total_size"]
            p["allocated"] += sg["allocated_size"]
            p["segments"] += 1
        state = snapshot("after serving")
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch._C._cuda_clearCublasWorkspaces()
        return dict(pools=pools, state=state, cublas_workspaces=before - torch.cuda.memory_allocated(),
                    cublas_workspace_size=torch._C._cuda_getCublasWorkspaceSize(),
                    cublaslt_workspace_size=torch._C._cuda_getCublasLtWorkspaceSize())

    def fresh(self):
        if self.seeds is None:
            self.kv.copy_(self.filler, non_blocking=True)
            self.hid.copy_(self.hid_fill, non_blocking=True)
        else:
            self.seeds.setup(("kv", "hid"))
        self.led.zero_()
        torch.cuda.synchronize()

    def answer(self, nonce, gate):
        if not hasattr(self, "_ev"):
            self._ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        with torch.cuda.stream(self.stream):
            self._ev[0].record(self.stream)
            self.ch.run(nonce if gate is None else chal_kb.gate_nonce(nonce, gate))
            self.ext.root(self.ch.ck.data_ptr(), self.ch.ck.nbytes, self.kt["resp"],
                          self.ch_scratch, self.response)
            self._ev[1].record(self.stream)
            self.response_host.copy_(self.response, non_blocking=True)
            self.stream.synchronize()
            return self.response_host.numpy().tobytes()

    def answer_gpu_ns(self):
        """Diagnostic: GPU time of the last answer, challenge and response root."""
        return int(self._ev[0].elapsed_time(self._ev[1]) * 1e6)

    def reset(self, rs):
        if self.seeds is not None:
            self.seeds.reset(rs)
            return
        for _, i, n in e.runs(rs):
            e.copy_slots(self.kv, i, self.filler, i, n)

    def meta_reset(self, rs):
        for _, i, n in e.runs(rs):
            self.led[i:i+n].zero_()
            if self.seeds is None:
                self.hid[i:i+n].copy_(self.hid_fill[i:i+n], non_blocking=True)
        if self.seeds is not None:
            self.seeds.entries(rs)

    def meta_reset_ns(self):
        """Diagnostic: stream time of the last commit's ledger and digest-array resets."""
        return int(self._mev[0].elapsed_time(self._mev[1]) * 1e6)

    def records(self, rows, ni, hidden):
        n = len(rows)
        if not (0 <= ni <= n <= N and hidden.shape == (n-ni, e.HIDDEN)
                and hidden.is_contiguous() and hidden.dtype == torch.bfloat16):
            raise ValueError("invalid forward output")
        for i, (gpu, cpu) in enumerate(zip(self.hdr, self.hdr_host)):
            cpu.numpy()[:n] = rows[:, i]
            gpu[:n].copy_(cpu[:n], non_blocking=True)
        for a, b, h in ((0, ni, self.zero.expand(ni, -1)), (ni, n, hidden)):
            if a < b:
                q, pos, tok, sl = [v[a:b] for v in self.hdr]
                self.ext.records(self.kv.data_ptr(), self.public["layer_bytes"], e.LAYERS, e.SLOT, h,
                                 tok, pos, sl, q, self.kt["rec"], self.rec[a:b], self.led, self.hid, self.kvd[a:b])
        self.rec_host[:n].copy_(self.rec[:n], non_blocking=True)

    def commit(self, step, hidden):
        self._mev[0].record()
        self.meta_reset(step.rs)
        self._mev[1].record()
        self.records(step.rows, step.ni, hidden)
        self.ext.root(self.led.data_ptr(), self.led.nbytes, self.kt["led"], self.ld_scratch, self.ld_root)
        n = len(step.rows)
        self.rec_host[n].copy_(self.ld_root, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        out = self.rec_host.numpy()
        step.records = out[:n].tobytes()
        return out[n].tobytes()
