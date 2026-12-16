"""The prover's side: memory image, per-step commitments, challenges, evidence for sampled elements.

Image (one GPU), in logical (challenge) order:
  weights: every tensor of Qwen3-32B (BF16), sorted by name; its whole 2-MiB pages are in the challenge space
  KV pool: nblocks × 16 slots, vLLM's layout (layer-major, 4 KiB per (layer, slot)); setup: verifier filler
  pad: the rest of free memory, verifier filler
Not in the challenge space: weight tails below a page and small tensors, the ledger and its side array, the step's
output (hidden) rows, an activation workspace of the size vLLM needs, the CUDA context, a margin.

Per step: records of the written tokens → ledger[slot] (+ the rest CV); ledger root Λ_t; chain R_t on the host.

Option meta_chain (default off): the ledger, the per-slot output digests and the checkpoint buffer live in one
2-MiB-aligned allocation made before the pad, and two more region kinds join the challenge (after the KV pool):
  led  the ledger's pages: entries (bound by Λ_T, which the reply carries anyway), then the verifier's filler
  hid  the output-digest array's pages: per slot the output digest inside the record the ledger names, filler for
       slots without a record and for the page tail
The checkpoint buffer is the challenge's own working memory: every challenge writes it, and its evidence is built
from it before the next challenge starts (ck_of), so it is not challenged and holds no earlier challenge's output
that a later one would depend on. (Until 2026-12-15 two buffers alternated and the previous challenge's checkpoints
were challenged as a region ckp; the rows of that time record it.)
"""
import gc
import glob
import hashlib
import os
import struct
import time

import numpy as np
import torch

import b3k
import paths
import chal
import chal_kb
import witness as witness_mod
import verify as vf
from verify import sched_commitment
import devmem

L, SLOT, HID, BS = 64, 4096, 5120, 16
TAG_SIM = 0x53494D55
KEPT = ("nstep", "n", "n_inj", "rows", "recs", "resets", "restores", "release", "bind", "inject")
TAG_INJ = 0x494E4A54          # stand-in for a decode unit's injected prompt KV (a transfer from a prefill unit): KV rows
#                               (key sim, tag TAG_INJ ^ engine step, layer, slot), as fill_rows writes them
TOKEN_OVERRIDE = {}          # (req, pos) -> token id, for the cheat tests' fake headers
WATCH = None                 # devmem.Watch of the harness (--watch): lowest free memory while a step's graph exists


def token_of(req, pos):
    """Stand-in token id of (request, position) (the traces have no token ids)."""
    return TOKEN_OVERRIDE.get((int(req), int(pos)), int((req * 1000003 + pos) % 151936))


TAG_ACT = b3k.TAG_ACT


def act_pieces(n):
    """GEMM pieces of the stand-in forward for an n-token step (no kernel between two gates much over ~0.1 ms): the
    engine settings of the public record (verify.ENGINE)."""
    return vf.act_pieces(n)


PART_KERNELS = 1024          # kernels per launched part of a step's forward graph (launch_parts)
PARTS_AHEAD = 2              # parts launched ahead of the one the GPU has finished


def launch_parts(n, pieces):
    """The gated forward of an n-token step as graphs of whole layers, at most PART_KERNELS kernels each (per layer:
    2 x pieces GEMMs, as many gates and one more, the tanh and the KV write): [(first layer, end layer), ...].
    One graph per step (results/challenge_stall/quick_r6_1hz): the launch call of an 8,192-token step (about 8,400
    kernels) returns only when about a quarter of the forward is left (the launch queue is full); it releases the
    GIL, but while it is blocked no other host thread can launch the challenge either, so a forward parked by the
    control word would wait for a challenge that cannot start. Graphs up to 4,300 kernels (2,048 tokens) launch in
    about 2 ms. In parts, PARTS_AHEAD ahead, no launch call blocks and the host can run the challenge at once."""
    k = max(1, PART_KERNELS // (4 * pieces + 3))
    return [(a, min(a + k, L)) for a in range(0, L, k)]


def act_layout(n, pieces):
    """Where the stand-in forward keeps its activations. Rows are padded to m = n rounded up to 16 (as vLLM pads
    batches to its graph sizes) and all m rows are computed, so every tensor covers whole 1 KiB chunks: x0
    (m x 5,120 BF16) at 0, then the gate GEMM's pieces (m x 25,600/pieces BF16 each), back to back."""
    o = 25600 // pieces
    m = -(-n // vf.ENGINE["row_pad"]) * vf.ENGINE["row_pad"]
    x0b = m * HID * 2
    pb = m * o * 2
    assert x0b % 1024 == 0 and pb % 1024 == 0
    starts = [x0b + p * pb for p in range(pieces)]
    return dict(o=o, m=m, x0_bytes=x0b, piece_bytes=pb, pieces=starts, npieces=pieces, end=starts[-1] + pb)


def scrub_stats():
    """What the age limit's work did (SPEC 3.2): KV slots reset (filler from the host copy before the step's
    forward), runs of consecutive slots (one 2-D copy each), bytes; restored and injected slots; GPU ms of the
    pre-forward work (resets, restores, injection: kv_ms); ledger and digest entries reset or restored at the commit;
    workspace bytes scrubbed at the commit; host ms of issuing all of it."""
    return dict(kv_slots=0, kv_runs=0, kv_bytes=0, kv_ms=0.0, led_ms=0.0, ws_bytes=0, ws_scrubs=0, ws_ms=0.0,
                host_ms=0.0, steps_with_kv=0, restore_slots=0, restore_bytes=0, inject_slots=0)


def runs_of(slots):
    """Sorted slots as runs [(first, end)) of consecutive slots."""
    a = np.asarray(slots, dtype=np.int64)
    if not len(a):
        return []
    cut = np.nonzero(np.diff(a) != 1)[0] + 1
    return [(int(x[0]), int(x[-1]) + 1) for x in np.split(a, cut)]


_MEMCPY2D = None


def memcpy2d_h2d(dst, dpitch, src, spitch, width, height, stream):
    """cudaMemcpy2DAsync host to device on a stream, from the CUDA runtime PyTorch loaded (the libcudart.so.* mapped
    in this process): one copy of height rows of width bytes (no kernel, no device allocation)."""
    global _MEMCPY2D
    if _MEMCPY2D is None:
        import ctypes
        libs = {ln.split()[-1] for ln in open("/proc/self/maps") if "/libcudart.so" in ln}
        assert len(libs) == 1, f"CUDA runtime libraries mapped: {sorted(libs)}"
        f = ctypes.CDLL(libs.pop()).cudaMemcpy2DAsync
        f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                      ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        f.restype = ctypes.c_int
        _MEMCPY2D = f
    rc = _MEMCPY2D(dst, dpitch, src, spitch, width, height, 1, stream)      # 1: cudaMemcpyHostToDevice
    assert rc == 0, f"cudaMemcpy2DAsync: error {rc}"


def derive(secret: bytes, tag: str) -> bytes:
    return hashlib.blake2b(secret, digest_size=32, person=tag.encode()[:16].ljust(16, b"\0")).digest()


class Keys:
    def __init__(self, prover_secret: bytes, verifier_secret: bytes):
        self.rec, self.led, self.resp, self.w, self.chain, self.dstep = (derive(prover_secret, t) for t in
                                                                           ("rec", "led", "resp", "w", "chain", "dstep"))
        self.salt = derive(prover_secret, "layout salt")   # the layout commitment's salt (verify.layout_commitment)
        # filler keys belong to the verifier: in deployment the prover receives the filler BYTES, never these keys
        # (the emulation fills its memory itself; verify.filler_keys derives them on the verifier's side)
        fk = vf.filler_keys(verifier_secret)
        self.kvfill, self.pad = fk["kvfill"], fk["pad"]
        self.sim = derive(prover_secret, "sim")          # stand-in for the forward's KV values (simulation only)

    @classmethod
    def opened(cls, keys, sim, salt, fkeys):
        """The verifier's side (verify_replay): the prover's keys as the private inputs open them (verify.KEY_NAMES),
        the stand-in forward's key (the emulation's stand-in for the model a replay runs), the layout salt, and the
        verifier's own filler keys."""
        k = cls.__new__(cls)
        for name in vf.KEY_NAMES:
            setattr(k, name, keys[name])
        k.sim, k.salt, k.kvfill, k.pad = sim, salt, fkeys["kvfill"], fkeys["pad"]
        return k


class Image:
    def __init__(self, nblocks, keys: Keys, workspace_bytes, margin_bytes=160 << 20, G=16, load_weights=True, max_tokens=8192,
                 C=1, ws_chain=False, meta_chain=False, prealloc=False, limits=None, stage_rows=2048,
                 pre_pad_hook=None, account_profile=None, replay=None, pad_pages=None):
        """prealloc: allocation-free serving. Everything the prover (and the harness's checks) touches after setup is
        allocated, loaded or created before the pad is sized (src/warmup.py; per-step index buffers; scratch in buffers
        that are idle between steps), the allocator's cache is emptied, and nothing is allocated afterwards, so the
        margin only has to cover a stated safety. limits: dict {CU_LIMIT_*: bytes} (or True: devmem.FIXED_LIMITS) set
        on the context first. stage_rows: rows of the batched-decode staging buffer (0: none; batching then off).
        pre_pad_hook(img): called right before the pad is sized (the cheat tests inflate the context there).
        account_profile: the name of the software profile (account.PROFILES) the prover declares for the account check;
        part of the public record it commits at setup end (layout_commitment).
        replay: the revision of 2026-12-15, night (SPEC 3.2, 5): dict(unit, kv_age, ws_age), part of the public record
        (needs ws_chain). Then announcements cover each step's resets and restores, chain values bind its scheduler
        events (E_t), the workspace bytes whose last writer is more than ws_age commits old get the filler back at
        every commit (from the host copy, filler_copies), and every commit's rows and records are kept (kept_metadata).
        The KV age limit is src/agelimit.py's rule, which the caller runs: it passes each step's resets, restores and
        events (ops of step, step_with_pause).
        pad_pages: the pad's size in pages (the verifier rebuilds the prover's image: same pages); default: the free
        memory less margin_bytes."""
        t0 = time.time()
        self.prealloc = prealloc
        self.limits = devmem.set_fixed_limits(None if limits is True else limits) if limits else None
        self.keys, self.G = keys, G
        self.meta_chain = meta_chain
        self.kv_hiddig_from_log = False     # KV openings take output digests from the host log, not GPU memory (a test)
        self.kt = {k: b3k.key_tensor(getattr(keys, k)) for k in ("rec", "led", "resp", "w", "kvfill", "pad", "sim")}
        self.kt["fdig"] = b3k.key_tensor(vf.FILLER_DIGEST_KEY)      # filler digests (layout commitment), public key
        self.weights = []
        if load_weights:
            from safetensors import safe_open
            for f in sorted(glob.glob(f"{paths.model_snapshot()}/*.safetensors")):
                with safe_open(f, "pt", device="cuda") as sf:
                    for name in sf.keys():
                        self.weights.append((name, sf.get_tensor(name)))
            self.weights.sort(key=lambda x: x[0])
        self.wmap = dict(self.weights)
        torch.cuda.synchronize()
        self.t_weights = time.time() - t0
        self.nslots = nblocks * BS
        self.layer_bytes = self.nslots * SLOT
        self.kv = torch.empty(L * self.layer_bytes, dtype=torch.uint8, device="cuda")
        b3k.ext().fill(self.kv.data_ptr(), self.kv.numel(), 0, self.kt["kvfill"], b3k.TAG_KV)
        self.nled = -(-self.nslots // 32) * 32          # whole 1-KiB chunks of 32 entries; extra entries stay zero
        if self.meta_chain:
            self._meta_alloc(C)                         # ledger, digests, checkpoint buffer: whole pages, before the pad
        else:
            self.ledger = torch.zeros(self.nled, 8, dtype=torch.int32, device="cuda")
            self.hiddig = torch.zeros(self.nslots, 8, dtype=torch.int32, device="cuda")   # per slot: its record's output-row digest
        self.hidden = torch.empty(max_tokens, HID, dtype=torch.bfloat16, device="cuda")
        self.stage = torch.empty(stage_rows, HID, dtype=torch.bfloat16, device="cuda") if stage_rows else None   # batched decode commits (20 MB)
        self.rec = torch.empty(max_tokens, 8, dtype=torch.int32, device="cuda")
        self.kvd = torch.empty(max_tokens, 8, dtype=torch.int32, device="cuda")
        self.root_out = torch.empty(8, dtype=torch.int32, device="cuda")
        self.root_scr = b3k.root_scratch(self.nled * 32)
        # activation workspace (vLLM's per-step peak, sized from the step shapes); the forward stand-in keeps its
        # activations here. ws_chain: the workspace is challenged as it is (stale and live activations); offline, every
        # sampled read is attributed to the step (and point in its forward) that last wrote it, or to the setup filler
        wsb = -(-workspace_bytes // chal.PAGE) * chal.PAGE if workspace_bytes else 0
        self.workspace = torch.empty(wsb, dtype=torch.uint8, device="cuda") if wsb else None
        self.ws_chain = ws_chain and wsb > 0
        self.replay = dict(replay) if replay else None
        assert not self.replay or (self.ws_chain and set(self.replay) == {"unit", "kv_age", "ws_age"}), \
            "replay needs ws_chain and (unit, kv_age, ws_age)"
        self.ws_age = int(self.replay["ws_age"]) if self.replay else None
        self.fill_host = None                                # filler_copies(): pinned host copies of the filler
        self.zrow = torch.zeros(1, HID, dtype=torch.bfloat16, device="cuda")   # injected rows' output row (none: zero)
        if self.ws_chain:
            b3k.ext().fill(self.workspace.data_ptr(), wsb, 0, b3k.key_tensor(keys.pad), TAG_ACT)
            self.act_owner = np.full(wsb // 1024, -1, dtype=np.int64)     # per 1 KiB: commit index of the last writer
            self.fwdlog = {}                                  # forward id (commit, step in it) -> tokens of its forward
        self.cur_fwds = []                                   # forwards of the commit being built: (forward id, tokens)
        # the weights' BLAKE3 trees (chunk CVs and all levels) go to host memory at setup; the GPU keeps only a small
        # scratch for the ledger's and the reply's trees (prover working memory, not covered)
        self.wlev_host = {}
        maxc = max([t.numel() * t.element_size() // 1024 for _, t in self.weights] + [1])
        scr = torch.empty(2 * maxc + 64, 8, dtype=torch.int32, device="cuda") if self.weights else None
        for i, (name, t) in enumerate(self.weights):
            nb = t.numel() * t.element_size()
            if nb < chal.PAGE:
                continue
            n = nb // 1024
            b3k.ext().chunk_cvs(t.data_ptr(), nb, self.kt["w"], scr[:n])
            lev = b3k.gpu_levels(scr[:n], self.kt["w"], scr[n:])
            self.wlev_host[i] = [lv.cpu().numpy() for lv in lev]
        del scr
        if prealloc:
            lev = None                     # (the last tensor's levels are views of scr: they kept its 93 MiB segment)
        torch.cuda.empty_cache()
        resp_chunks = (4224 * (600 // C) * 8) // 1024
        self.lvbuf = torch.empty(2 * max(resp_chunks, self.nslots * 32 // 1024 + 1) + 64, 8, dtype=torch.int32, device="cuda")
        # weights commitment (setup): keyed BLAKE3 per tensor, root over the digests in name order
        self.wdig = []
        for name, t in self.weights:
            nb = t.numel() * t.element_size()
            if nb >= 2048 and nb % 1024 == 0:
                b3k.ext().root(t.data_ptr(), nb, self.kt["w"], b3k.root_scratch(nb), self.root_out)
                self.wdig.append(self.root_out.cpu().numpy().tobytes())
            else:
                import blake3
                self.wdig.append(blake3.blake3(t.contiguous().view(torch.uint8).cpu().numpy().tobytes(), key=keys.w).digest())
        import blake3
        self.wroot = blake3.blake3(b"".join(self.wdig), key=keys.w).digest()
        # layout: weights pages, KV pages, then pad pages chosen so that the total is a multiple of G
        regions = []
        for i, (name, t) in enumerate(self.weights):
            np_ = (t.numel() * t.element_size()) // chal.PAGE
            if np_:
                regions.append(("w", i, t.data_ptr(), np_))
        assert self.kv.numel() % chal.PAGE == 0
        regions.append(("kv", 0, self.kv.data_ptr(), self.kv.numel() // chal.PAGE))
        if self.meta_chain:
            mp = self.meta_pages
            regions.append(("led", 0, self.led_region.data_ptr(), mp["led"]))
            regions.append(("hid", 0, self.hid_region.data_ptr(), mp["hid"]))
        npre = sum(r[3] for r in regions) + (self.workspace.numel() // chal.PAGE if self.ws_chain else 0)
        if prealloc:
            self._prealloc_setup(max_tokens, npre, G, C)
        else:
            # the forward's streams and their cuBLAS workspaces exist before the pad takes the free memory
            a_ = torch.zeros(64, 64, dtype=torch.bfloat16, device="cuda")
            for st in (torch.cuda.current_stream(), *self.streams()):
                with torch.cuda.stream(st):
                    torch.mm(a_, a_)
            torch.cuda.synchronize()
            del a_
        if pre_pad_hook is not None:
            pre_pad_hook(self)
        self.margin_bytes = margin_bytes
        self.pre_pad_state = devmem.state("before the pad")
        free = torch.cuda.mem_get_info()[0] - margin_bytes
        if self.meta_chain and not prealloc:
            # the checkpoint buffer chal.Challenge allocates after the pad (out of the margin) is given back below: its
            # room belongs to the pad (the margin only has to hold it for a moment)
            free += self.meta_pages["ck"] * chal.PAGE
        padp = free // chal.PAGE
        padp -= (npre + padp) % G
        if pad_pages is not None:                    # the verifier's rebuild: the prover's pad, if it fits
            assert pad_pages <= padp + G, f"the pad of {pad_pages} pages does not fit ({padp} free)"
            padp = int(pad_pages)
        self.pad_rounding = (free // chal.PAGE - padp) * chal.PAGE       # free pages left over by the G-slice rule
        self.pad = torch.empty(padp * chal.PAGE, dtype=torch.uint8, device="cuda")
        b3k.ext().fill(self.pad.data_ptr(), self.pad.numel(), 0, self.kt["pad"], b3k.TAG_BUF)
        regions.append(("pad", 0, self.pad.data_ptr(), padp))
        if prealloc and getattr(self, "_g0", None) is not None:
            torch.cuda.synchronize()
            del self._g0          # its pool keeps the capture's cuBLAS workspace (and the driver the graph memory) for reuse
            self._g0 = None
        if self.ws_chain:
            regions.append(("act", 0, self.workspace.data_ptr(), self.workspace.numel() // chal.PAGE))
        self.regions, first = [], 0
        for kind, idx, ptr, np_ in regions:
            self.regions.append(dict(kind=kind, idx=idx, ptr=ptr, pages=np_, first=first))
            first += np_
        self.npages = first
        if prealloc:                       # page table and challenge buffers were allocated before the pad
            assert self.npages <= self._pt_buf.numel()
            self.pt = self._pt_buf[:self.npages]
            self.pt.copy_(torch.tensor([r["ptr"] + i * chal.PAGE for r in self.regions for i in range(r["pages"])],
                                       dtype=torch.int64))
            self.chal.pt = self.pt
            self.chal_kb.pt = self.pt
        else:
            self.pt = torch.tensor([r["ptr"] + i * chal.PAGE for r in self.regions for i in range(r["pages"])],
                                   dtype=torch.int64, device="cuda")
        self.page_region = np.repeat(np.arange(len(self.regions)), [r["pages"] for r in self.regions])
        if not prealloc:
            self.chal = chal.Challenge(self.pt, G=G, C=C, contig=1)
            self.chal_kb = chal_kb.ChallengeKB(self.pt, G=G, C=C, contig=1, share=self.chal)   # 1 KiB reads, same buffers
        if self.meta_chain and not prealloc:
            # both challenge kinds write their checkpoints into the meta allocation's buffer (they read .ck at run time);
            # the buffer chal.Challenge made for itself goes back to the driver (prealloc: it was never kept,
            # _prealloc_setup)
            assert self.chal.ck.numel() == self.ck_t.numel(), "checkpoint buffer size"
            self.chal.ck = self.chal_kb.ck = self.ck_t
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        # online state (host): the chain the witness receives, each step's record digests and writes, last writes
        self.t, self.nstep = 0, 0                                  # chain entries, engine steps
        self.chainlog = [derive(keys.chain, "genesis")]
        self.dmsg, self.wlog = {}, {}
        self.last_t = np.zeros(self.nslots, dtype=np.int64)      # 0: setup filler
        self.last_i = np.zeros(self.nslots, dtype=np.int64)
        self.last_req = np.full(self.nslots, -1, dtype=np.int64)
        self.kvdlog, self.hidlog, self.wstep = {}, {}, {}
        self.schedlog, self.schedslots = {}, {}                  # (t, j) -> S_{t,j} / the slot list it commits
        self.schedresets, self.resetlog, self.cur_resets = {}, {}, []   # (t, j) -> reset list; t -> its resets
        self.schedrestores, self.cur_restores, self.ninj_log = {}, [], {}   # (t, j) -> restore list; t -> injected rows
        self.kept = {k: [] for k in KEPT}                          # replay: every commit's rows, records, events
        self._kv_ev = []                                           # KV scrubs' events, read at the commit
        self.last_reset = np.zeros(self.nslots, dtype=np.int64)  # commit of a slot's last reset (0: none)
        self.scrub = scrub_stats()
        self.link = None                                          # the witness (online messages), if attached
        self._kp = dict(keys=dict(chain=keys.chain, led=keys.led))  # for verify's chain_value / stair_hash
        self.stair = []                                           # workspace last-writer map (ws_chain), latest first
        self.ledger_root = self.ledger_root_now()
        self.ledlog, self.Wlog, self.stairlog = {0: self.ledger_root}, {0: vf.stair_hash(self._kp, [])}, {0: []}
        self._led_cache = None
        # per slot, the contents of the record the ledger names (KV digest, output-row digest, request, position, the
        # engine step that wrote it): what a KV read opens. Bounded by the pool, not by the history.
        self.slot_kvd = np.zeros((self.nslots, 32), dtype=np.uint8)
        self.slot_hid = np.zeros((self.nslots, 32), dtype=np.uint8)
        self.slot_rp = np.zeros((self.nslots, 2), dtype=np.int64)
        self.slot_step = np.zeros(self.nslots, dtype=np.int64)
        self._led_base = (0, None)                   # ledger after commit u0 (None: all zero), for transition openings
        self.pruned_to = 0                           # per-commit logs before this commit are gone (see prune)
        self.host_s = 0.0
        self.set_batching(0)
        self.account_profile = account_profile
        self._commit_layout()
        torch.cuda.synchronize()
        self.setup_state = devmem.state("setup end")
        self.t_setup = time.time() - t0

    def _commit_layout(self):
        """SPEC 4: the prover holds its public record (layout, sizes, engine settings, where the verifier's filler lies
        with a digest of the filler bytes it holds, the declared account profile) and commits to it at setup end,
        before any step: C_L = verify.layout_commitment(public, salt), sent with R_0 in the witness's genesis message.
        The filler digests are computed here on the GPU over the bytes memory holds (keyed BLAKE3 of each 16 MiB
        segment, as verify.filler_segment_digest regenerates them; nothing is allocated: scratch in lvbuf)."""
        t0 = time.time()
        segs_n = 0
        fl = []
        for e in vf.filler_map(dict(regions=self.regions, nled=self.nled)):
            r = next(r for r in self.regions if (r["kind"], r["idx"]) == (e["kind"], e["idx"]))
            src = self._region_tensor(r)
            segs = []
            for a, b in vf.filler_segments(e["lo"], e["hi"]):
                if b - a >= 2048 and (b - a) % 1024 == 0:
                    b3k.ext().root(src.data_ptr() + a, b - a, self.kt["fdig"], self._root_scratch(b - a), self.root_out)
                    segs.append(self.root_out.cpu().numpy().tobytes())
                else:
                    import blake3
                    segs.append(blake3.blake3(src[a:b].cpu().numpy().tobytes(), key=vf.FILLER_DIGEST_KEY).digest())
            segs_n += len(segs)
            fl.append(dict(e, digest=vf.filler_digest(segs)))
        self.filler = fl
        self.layout_commitment = vf.layout_commitment(self.public(), self.keys.salt)
        self.t_layout = time.time() - t0
        self.layout_info = dict(seconds=self.t_layout, segments=segs_n,
                                filler_bytes=sum(e["hi"] - e["lo"] for e in fl), regions=len(fl))

    # ---------------- allocation-free serving (prealloc) ----------------
    def _prealloc_setup(self, max_tokens, npre, G, C):
        """Before the pad: buffers for every later device-side need, every kernel loaded, the largest step's graph
        captured once, then the allocator's cache emptied (its slack goes to the pad)."""
        import warmup
        T, dev = max_tokens, "cuda"
        self.nstep = 0                     # (the warm-up capture's KV-row tag; reset with the online state below)
        st = [devmem.state("prealloc: start")]
        ctl = self.pause_ctl()
        sA, sB = self.streams()
        self.chal = chal.Challenge(torch.zeros(G, dtype=torch.int64, device=dev), G=G, C=C, contig=1)
        self.chal_kb = chal_kb.ChallengeKB(self.chal.pt, G=G, C=C, contig=1, share=self.chal)
        # one arena for every small persistent buffer (no allocator segment left part-empty): the ledger and its side
        # array, scratch for trees and roots, the step's digests, per-step index buffers, the page table (upper bound on
        # its length), the challenge's checkpoints and counters
        nch_led = self.nled * 32 // 1024
        spec = [("ledger", (self.nled, 8), torch.int32), ("hiddig", (self.nslots, 8), torch.int32),
                ("lvbuf", tuple(self.lvbuf.shape), torch.int32), ("root_scr", tuple(self.root_scr.shape), torch.int32),
                ("rec", (T, 8), torch.int32), ("kvd", (T, 8), torch.int32), ("root_out", (8,), torch.int32),
                ("root_out2", (8,), torch.int32), ("pw", (T, 3), torch.int64), ("pslot", (T,), torch.int64),
                ("ppos", (T,), torch.int64), ("pidx", (T,), torch.int64), ("preq", (T,), torch.int32),
                ("pids", (T,), torch.int32), ("phid", (T, 8), torch.int32),
                ("_pt_buf", (npre + torch.cuda.mem_get_info()[1] // chal.PAGE + G,), torch.int64),
                ("ck", tuple(self.chal.ck.shape), torch.int64), ("qcnt", tuple(self.chal.qcnt.shape), torch.int32),
                ("sink", tuple(self.chal.sink.shape), torch.int64)]
        if self.meta_chain:                # ledger, digest array, checkpoints: in the meta allocation
            spec = [x for x in spec if x[0] not in ("ledger", "hiddig", "ck")]
        offs, o = [], 0
        for name, shape, dt in spec:
            nb = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
            offs.append(o)
            o += -(-nb // 512) * 512
        assert nch_led <= self.lvbuf.shape[0]
        self.chal.ck = self.chal.qcnt = self.chal.sink = None
        self.chal_kb.ck = self.chal_kb.qcnt = self.chal_kb.sink = None
        if not self.meta_chain:
            self.ledger = self.hiddig = None
        self.lvbuf = self.root_scr = self.rec = self.kvd = self.root_out = None
        torch.cuda.empty_cache()
        self._arena = torch.zeros(o, dtype=torch.uint8, device=dev)
        for (name, shape, dt), off in zip(spec, offs):
            nb = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
            v = self._arena[off:off + nb].view(dt).view(shape)
            if name in ("ck", "qcnt", "sink"):
                setattr(self.chal, name, v)
                setattr(self.chal_kb, name, v)
            else:
                setattr(self, name, v)
        self.chal.pt = self.chal_kb.pt = self._pt_buf[:G]
        if self.meta_chain:
            self.chal.ck = self.chal_kb.ck = self.ck_t
        self.arena_bytes = o
        self._gen = torch.Generator(device=dev)                              # reseeded per step (act_init)
        st.append(devmem.state("prealloc: arena"))
        # eager GEMMs (steps, replays) run on the current stream only; sA only captures and replays graphs (the capture's
        # cuBLAS workspace lives in the graph pool), sB only runs challenges (no GEMM): one eager cuBLAS workspace
        a_ = torch.zeros(64, 64, dtype=torch.bfloat16, device=dev)
        torch.mm(a_, a_)
        del a_
        st.append(devmem.state("prealloc: cuBLAS"))
        self.warm = dict(kernels=warmup.kernels(ctl))
        st.append(devmem.state("prealloc: kernels"))
        lw = ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.down_proj.weight")
        if all(k in self.wmap for k in lw):
            self.warm["gemms"] = warmup.gemms(self.wmap[lw[0]], self.wmap[lw[1]], torch.cuda.current_stream(), T)
        st.append(devmem.state("prealloc: GEMM sweep"))
        # the largest step's graph (T rows, every layer, gate and KV write), captured in parts as step_with_pause
        # captures it (launch_parts) into the pool all later captures use; not replayed, deleted once the pad exists.
        # The driver keeps the graphs' device memory for reuse, the pool the capture's cuBLAS workspace.
        self._gpool = torch.cuda.MemPool()
        self._ganchor = warmup.anchor(self._gpool, ctl, sA)                  # keeps the pool capturable (see there)
        self._g0 = None
        if all(k in self.wmap for k in lw) and self.workspace is not None and \
                act_layout(T, act_pieces(T))["end"] <= self.workspace.numel():
            f0 = torch.cuda.mem_get_info()[0]
            self._g0 = [self._capture(self.pslot, T, ctl, act_pieces(T), True, None, first=a_, layers=b_)
                        for a_, b_ in launch_parts(T, act_pieces(T))]
            self.warm["graph_bytes"] = f0 - torch.cuda.mem_get_info()[0]
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        st.append(devmem.state("prealloc: largest graph"))
        self.warm["stages"] = [{k: s_[k] for k in ("tag", "nontorch", "torch_reserved", "torch_allocated", "cuda_free",
                                                    "device_allocs")} for s_ in st]

    def _capture(self, slots_t, n, ctl, pieces, fine, seed, first=0, layers=L):
        """CUDA graph of the gated forward (or of its layers first .. layers-1, launch_parts), captured into the
        persistent pool. (torch.cuda.graph() is not used: it empties the allocator's cache on entry, so every capture
        would allocate its blocks anew.)"""
        sA, _ = self.streams()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.stream(sA):
            g.capture_begin(pool=self._gpool.id)
            try:
                self.forward_proxy(slots_t, n, ctl=ctl, pieces=pieces, fine=fine, seed_t=seed, init=False, first=first,
                                   layers=layers, tail=layers == L)
            finally:
                g.capture_end()
        torch.cuda.synchronize()
        return g

    def _slots_dev(self, writes):
        n = writes.shape[0]
        s = self.pslot[:n]
        s.copy_(torch.from_numpy(np.ascontiguousarray(writes[:, 2], dtype=np.int64)))
        return s

    def _root_scratch(self, nbytes):
        """Scratch for a BLAKE3 root: a fresh tensor, or (prealloc) the front of the evidence trees' buffer, which is
        idle whenever a root is computed."""
        if not self.prealloc:
            return b3k.root_scratch(nbytes)
        n = nbytes // 1024
        need = n * 8 + ((n + 1023) // 1024) * 8 + 64
        assert need <= self.lvbuf.numel()
        return self.lvbuf.view(-1)[:need]

    def _scratch(self, off, nbytes):
        """(prealloc) Evidence scratch in the step output rows: they are idle between steps (each step's records are
        computed before its evidence is built, and the next step overwrites them)."""
        hb = self.hidden.view(-1).view(torch.uint8)
        assert off + nbytes <= hb.numel()
        return hb[off:off + nbytes]

    def _slot_levels_host(self, s, off=4 << 20):
        """(prealloc) A slot's record tree (chunk CVs of its 64 KV rows and all levels), built in scratch, on the host."""
        nch = L * SLOT // 1024
        sc = self._scratch(off, nch * 32).view(torch.int32).view(nch, 8)
        lvb = self._scratch(off + nch * 32, nch * 32).view(torch.int32).view(nch, 8)
        idx = self.pidx[:1]
        idx.fill_(int(s))
        b3k.ext().slot_chunks(self.kv.data_ptr(), self.layer_bytes, L, SLOT, idx, self.kt["rec"], sc)
        return [lv.cpu().numpy() for lv in b3k.gpu_levels(sc, self.kt["rec"], lvb)]

    @staticmethod
    def _path_host(levels, c):
        """b3k.path_from_levels on host arrays."""
        sib = []
        for lv in levels[:-1]:
            s = c ^ 1
            sib.append(lv[s].tobytes() if s < lv.shape[0] else None)
            c >>= 1
        return sib

    def ledger_root_now(self):
        b3k.ext().root(self.ledger.data_ptr(), self.nled * 32, self.kt["led"], self.root_scr, self.root_out)
        return self.root_out.cpu().numpy().tobytes()

    # ---------------- meta_chain: the prover's own buffers in the challenge ----------------
    def _meta_alloc(self, C):
        """One allocation of whole 2-MiB pages (2-MiB-aligned): ledger pages, digest-array pages, the checkpoint
        buffer. Setup content: ledger entries zero, everything else the verifier's filler (its pad key; per region
        its own tag, offset = byte offset in the region)."""
        P = chal.PAGE
        self.led_bytes, self.hid_bytes = self.nled * 32, self.nslots * 32
        self.ck_bytes = 4224 * (600 // C) * 8              # chal.Challenge's checkpoints (nlanes 4,224, S 600)
        pg = lambda b: -(-b // P)
        self.meta_pages = dict(led=pg(self.led_bytes), hid=pg(self.hid_bytes), ck=pg(self.ck_bytes))
        n = self.meta_pages["led"] + self.meta_pages["hid"] + self.meta_pages["ck"]
        buf = torch.empty(n * P, dtype=torch.uint8, device="cuda")
        o0 = 0
        if buf.data_ptr() % P:                              # not page-aligned: one page more, aligned inside
            del buf
            buf = torch.empty((n + 1) * P, dtype=torch.uint8, device="cuda")
            o0 = (-buf.data_ptr()) % P
        self.meta_buf, self.meta_align_waste = buf, o0
        o, views = o0, {}
        for k, np_ in (("led", self.meta_pages["led"]), ("hid", self.meta_pages["hid"]), ("ck", self.meta_pages["ck"])):
            views[k] = buf[o:o + np_ * P]
            o += np_ * P
        self.led_region, self.hid_region, self.ck_region = views["led"], views["hid"], views["ck"]
        assert all(v.data_ptr() % P == 0 for v in views.values())
        self.ledger = self.led_region[:self.led_bytes].view(torch.int32).view(self.nled, 8)
        self.hiddig = self.hid_region[:self.hid_bytes].view(torch.int32).view(self.nslots, 8)
        self.ck_t = self.ck_region[:self.ck_bytes].view(torch.int64)
        self.ck_seq, self.replies = 0, []
        self.meta_reset()
        b3k.ext().fill(self.ck_region.data_ptr(), self.ck_region.numel(), 0, self.kt["pad"], b3k.TAG_CKP)
        torch.cuda.synchronize()

    def meta_reset(self):
        """Ledger and digest array back to the setup state (ledger entries zero, the rest filler)."""
        self.ledger.zero_()
        lt = self.led_region.numel() - self.led_bytes
        if lt:
            b3k.ext().fill(self.led_region.data_ptr() + self.led_bytes, lt, self.led_bytes, self.kt["pad"], b3k.TAG_LED)
        b3k.ext().fill(self.hid_region.data_ptr(), self.hid_region.numel(), 0, self.kt["pad"], b3k.TAG_HID)

    def filler_copies(self):
        """The age limit's source (SPEC 3.2): pinned host copies of the verifier's filler as the prover received it,
        taken while memory holds it (setup state: call it after reset_online and before any step): the KV pool, the
        workspace (ws_age), the digest array (meta_chain). The prover never has the filler keys: a scrub copies bytes
        back from here. Host memory only; nothing on the device changes."""
        t0 = time.time()
        torch.cuda.synchronize()
        assert self.t == 0, "filler copies are taken in the setup state"

        def pinned(src):
            h = torch.empty(src.numel(), dtype=torch.uint8, pin_memory=True)
            h.copy_(src)
            return h
        self.fill_host = dict(kv=pinned(self.kv))
        if self.ws_age is not None:
            self.fill_host["act"] = pinned(self.workspace)
        if self.meta_chain:
            self.fill_host["hid"] = pinned(self.hid_region[:self.hid_bytes])
        torch.cuda.synchronize()
        return dict(bytes={k: v.numel() for k, v in self.fill_host.items()}, seconds=round(time.time() - t0, 1))

    def reset_digests(self):
        """The per-slot output digests back to the setup state (zero, or filler under meta_chain)."""
        if self.meta_chain:
            b3k.ext().fill(self.hid_region.data_ptr(), self.hid_region.numel(), 0, self.kt["pad"], b3k.TAG_HID)
        else:
            self.hiddig.zero_()

    def _ck_info(self):
        """For the challenge record: this challenge's number among replies (seq), to tie its evidence to the
        checkpoint buffer's current content."""
        if not self.meta_chain:
            return {}
        return dict(seq=self.ck_seq)

    def _rotate_ck(self, resp):
        """After a reply (a challenge that wrote checkpoints): count it. The buffer keeps this challenge's checkpoints
        until the next challenge overwrites them; nothing is swapped and no region changes."""
        if not self.meta_chain:
            return
        self.replies.append(resp)
        self.ck_seq += 1

    def ck_of(self, ch):
        """The checkpoints of challenge ch: in the buffer until the next challenge overwrites them, so its evidence is
        built before then (SPEC 6.4)."""
        if not self.meta_chain:
            return self.chal.ck
        assert ch["seq"] + 1 == self.ck_seq, "evidence must be built before the next challenge"
        return self.ck_t

    # ---------------- per step ----------------
    def simulate_forward(self, slots_t, n):
        """Stand-in for the forward: KV rows of the written slots and the step's output rows get fresh bytes."""
        b3k.ext().fill_rows(self.kv.data_ptr(), self.layer_bytes, L, SLOT, slots_t, self.kt["sim"], TAG_SIM ^ self.nstep, 0)
        b3k.ext().fill(self.hidden.data_ptr(), n * HID * 2, (self.nstep % 4096) << 26, self.kt["sim"], TAG_SIM)

    def commit(self, req_t, pos_t, ids_t, slots_t, n, hid=None):
        """The GPU's online work: the records of the given tokens, scattered into the ledger."""
        hid = self.hidden[:n] if hid is None else hid
        b3k.ext().records(self.kv.data_ptr(), self.layer_bytes, L, SLOT, hid, ids_t, pos_t, slots_t, req_t,
                          self.kt["rec"], self.rec, self.ledger, self.hiddig, self.kvd)

    def set_batching(self, k):
        """Decode steps (<= 256 tokens) are committed together, k steps at a time: each such step only copies its
        output rows to a staging buffer (its KV rows stay in their slots). A batch is flushed before any of its
        slots would be written again, before a larger step, and at a challenge."""
        assert k == 0 or self.stage is not None, "batching needs the staging buffer (stage_rows > 0)"
        self.batch_k = k
        self.pend, self.pend_n, self.pend_steps, self.pend_nsteps = [], 0, 0, []
        self.pend_mask = np.zeros(self.nslots, dtype=bool)

    def _rows_dev(self, rows):
        """A chunk of rows (request, position, slot) as the record kernel's device inputs (prealloc: in the per-step
        buffers, at most max_tokens rows)."""
        k = rows.shape[0]
        if self.prealloc:                     # into the preallocated per-step buffers (same values as below)
            wa = np.ascontiguousarray(rows, dtype=np.int64)
            w = self.pw[:k]
            w.copy_(torch.from_numpy(wa))
            req_t, pos_t, slots_t, ids_t = self.preq[:k], self.ppos[:k], self.pslot[:k], self.pids[:k]
            req_t.copy_(w[:, 0])
            pos_t.copy_(w[:, 1])
            slots_t.copy_(w[:, 2])
            ids = np.array([token_of(a, b) for a, b in wa[:, :2]], dtype=np.int32) if TOKEN_OVERRIDE else \
                ((wa[:, 0] * 1000003 + wa[:, 1]) % 151936).astype(np.int32)
            ids_t.copy_(torch.from_numpy(ids))
        else:
            w = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.int64)).cuda()
            req_t = w[:, 0].to(torch.int32).contiguous()
            pos_t = w[:, 1].contiguous()
            slots_t = w[:, 2].contiguous()
            ids_t = torch.tensor([token_of(a, b) for a, b in rows[:, :2]], dtype=torch.int32, device="cuda") \
                if TOKEN_OVERRIDE else ((w[:, 0] * 1000003 + w[:, 1]) % 151936).to(torch.int32).contiguous()
        return req_t, pos_t, slots_t, ids_t

    def _chunk_out(self, k, slots_t):
        """The last record launch's outputs on the host: records, KV digests, output digests (k rows)."""
        recs = self.rec[:k].cpu().numpy().tobytes()
        kvd = self.kvd[:k].cpu().numpy().tobytes()
        if self.prealloc:
            idx = torch.clamp(slots_t, min=0, out=self.pidx[:k])
            hid = torch.index_select(self.hiddig, 0, idx, out=self.phid[:k]).cpu().numpy().tobytes()
        else:
            hid = self.hiddig[slots_t.clamp(min=0)].cpu().numpy().tobytes()
        return recs, kvd, hid

    def _put_rows(self, dst, slots, vals):
        """dst[slots] = vals (int32 [k, 8]) on the GPU; prealloc: through the per-step buffers, max_tokens at a time."""
        if not len(slots):
            return
        if not self.prealloc:
            dst.index_copy_(0, torch.from_numpy(np.ascontiguousarray(slots, dtype=np.int64)).cuda(),
                            torch.from_numpy(np.ascontiguousarray(vals)).cuda())
            return
        T = self.pidx.shape[0]
        for a in range(0, len(slots), T):
            k = min(T, len(slots) - a)
            self.pidx[:k].copy_(torch.from_numpy(np.ascontiguousarray(slots[a:a + k], dtype=np.int64)))
            self.phid[:k].copy_(torch.from_numpy(np.ascontiguousarray(vals[a:a + k])))
            dst.index_copy_(0, self.pidx[:k], self.phid[:k])

    def _commit_and_chain(self, writes, hid, nsteps=None, n_inj=0, events=None):
        """Records for these writes, then the host side: the chain entry that the witness receives. n_inj: the first
        rows are a decode unit's injected prompt KV (no output row: their output digest is that of a zero row), in
        launches of at most max_tokens rows; the forward's rows follow (hid: their output rows). With replay (SPEC 5):
        the step's resets zero their ledger entries (output digests back to filler), its restores put back the record
        and output digest the reset removed, both before the records; the chain value binds the events (E_t); the
        commit's rows and records are kept (kept_metadata)."""
        n = writes.shape[0]
        self.t += 1
        self.wstep[self.t] = np.full(n, self.nstep, dtype=np.int64) if nsteps is None else nsteps
        self.ninj_log[self.t] = n_inj
        rs = np.sort(np.concatenate(self.cur_resets)) if self.cur_resets else np.zeros(0, dtype=np.int64)
        rst = np.concatenate(self.cur_restores) if self.cur_restores else np.zeros((0, 3), dtype=np.int64)
        self.cur_resets, self.cur_restores, er = [], [], None
        if len(rs) or len(rst):          # SPEC 3.2, 5: reset slots' ledger entries zero, digests back to filler; restores
            h1 = time.perf_counter()
            er = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            er[0].record()
            for a, b in runs_of(rs):
                self.ledger[a:b].zero_()
                if self.meta_chain:
                    self.hid_region[32 * a:32 * b].copy_(self.fill_host["hid"][32 * a:32 * b], non_blocking=True)
                else:
                    self.hiddig[a:b].zero_()
            if len(rst):
                rr = np.stack([np.frombuffer(self.dmsg[u], dtype=np.int32).reshape(-1, 8)[i] for _, u, i in rst.tolist()])
                hh = np.stack([np.frombuffer(self.hidlog[u], dtype=np.int32).reshape(-1, 8)[i] for _, u, i in rst.tolist()])
                self._put_rows(self.ledger, rst[:, 0], rr)
                self._put_rows(self.hiddig, rst[:, 0], hh)
            er[1].record()
            self.scrub["host_ms"] += 1e3 * (time.perf_counter() - h1)
        T_ = self.hidden.shape[0]
        parts = [(a, min(a + T_, n_inj), True) for a in range(0, n_inj, T_)] + \
            [(a, min(a + T_, n), False) for a in range(n_inj, n, T_)]
        if getattr(self, "cheat_garbage_slot", None) is not None:    # CHEAT garbage: other KV before the records
            b3k.ext().fill_rows(self.kv.data_ptr(), self.layer_bytes, L, SLOT,
                                torch.tensor([self.cheat_garbage_slot], dtype=torch.int64, device="cuda"), self.kt["sim"],
                                0xBAD0BAD, 0)
            self.cheat_garbage_slot = None
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        outs, last = [], None
        for pi, (a, b, inj) in enumerate(parts):
            if last is not None:                             # the buffers are reused: the previous launch's outputs first
                outs.append(self._chunk_out(*last))
            req_t, pos_t, slots_t, ids_t = self._rows_dev(writes[a:b])
            h = self.zrow.expand(b - a, HID) if inj else hid[a - n_inj:b - n_inj]
            self.commit(req_t, pos_t, ids_t, slots_t, b - a, h)
            last = (b - a, slots_t)
        b3k.ext().root(self.ledger.data_ptr(), self.nled * 32, self.kt["led"], self.root_scr, self.root_out)   # Λ_t
        e1.record()
        h0 = time.perf_counter()
        if last is not None:
            outs.append(self._chunk_out(*last))
        recs = b"".join(o[0] for o in outs)                  # n × 32 bytes to the host (the step syncs anyway)
        Lt = self.root_out.cpu().numpy().tobytes()
        self.kvdlog[self.t] = b"".join(o[1] for o in outs)
        self.hidlog[self.t] = b"".join(o[2] for o in outs)
        import blake3
        D = blake3.blake3(recs, key=self.keys.dstep).digest()
        if self.ws_chain:                                      # each forward of this commit overwrote a prefix, in order
            for f, nf in self.cur_fwds:
                assert vf.fid_split(f)[0] == self.t and vf.act_end(nf) == act_layout(nf, act_pieces(nf))["end"]
                self.stair = vf.stair_update(self.stair, vf.act_end(nf), f)
        self.cur_fwds = []
        if self.ws_age is not None:         # SPEC 3.2: forwards M commits old leave the map; their bytes get the filler
            st2 = vf.stair_expire(self.stair, self.t, self.ws_age)
            if len(st2) < len(self.stair):
                h1 = time.perf_counter()
                a, b = (st2[-1][0] if st2 else 0), self.stair[-1][0]
                ew = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                ew[0].record()
                self.workspace[a:b].copy_(self.fill_host["act"][a:b], non_blocking=True)
                ew[1].record()
                self.act_owner[a // 1024:b // 1024] = -1
                ew[1].synchronize()                            # done before R_t goes out
                self.scrub["host_ms"] += 1e3 * (time.perf_counter() - h1)
                self.scrub["ws_bytes"] += b - a
                self.scrub["ws_scrubs"] += 1
                self.scrub["ws_ms"] += ew[0].elapsed_time(ew[1])
            self.stair = st2
        if er is not None:
            self.scrub["led_ms"] += er[0].elapsed_time(er[1])
        for ev_ in self._kv_ev:
            self.scrub["kv_ms"] += ev_[0].elapsed_time(ev_[1])
        self._kv_ev = []
        Wt = vf.stair_hash(self._kp, self.stair)
        self.ledlog[self.t], self.Wlog[self.t], self.stairlog[self.t] = Lt, Wt, list(self.stair)
        self.ledger_root = Lt
        E = None
        if self.replay:
            ev = dict(events or {}, restore=rst)
            E = vf.events_hash(self._kp, ev)
            k = self.kept
            k["nstep"].append(int(self.nstep))
            k["n"].append(n)
            k["n_inj"].append(n_inj)
            k["rows"].append(np.asarray(writes, dtype=np.int64))
            k["recs"].append(recs)
            k["resets"].append(rs)
            k["restores"].append(rst)
            for f_, w_ in (("release", 1), ("bind", 4), ("inject", 3)):
                k[f_].append(np.asarray(ev.get(f_, ()), dtype=np.int64).reshape(-1, w_))
        self.chainlog.append(vf.chain_value(self._kp, self.chainlog[-1], self.t, n, D, Lt, Wt, E))
        if self.link is not None:
            self.link.commit(self.t, self.chainlog[-1])        # 32 bytes to the witness
        self.dmsg[self.t] = recs
        self.wlog[self.t] = writes
        self.resetlog[self.t] = rs
        if len(rs):                                            # reset slots: setup state, the reset's commit noted
            self.last_t[rs], self.last_i[rs], self.last_req[rs] = 0, 0, -1
            self.slot_kvd[rs], self.slot_hid[rs], self.slot_rp[rs], self.slot_step[rs] = 0, 0, 0, 0
            self.last_reset[rs] = self.t
        for s_, u, i in rst.tolist():                           # restored slots: the write they hold again
            self.last_t[s_], self.last_i[s_], self.last_req[s_] = u, i, self.wlog[u][i, 0]
            self.slot_kvd[s_] = np.frombuffer(self.kvdlog[u], dtype=np.uint8).reshape(-1, 32)[i]
            self.slot_hid[s_] = np.frombuffer(self.hidlog[u], dtype=np.uint8).reshape(-1, 32)[i]
            self.slot_rp[s_], self.slot_step[s_] = self.wlog[u][i, :2], self.wstep[u][i]
        ok = writes[:, 2] >= 0
        self.last_t[writes[ok, 2]] = self.t
        self.last_i[writes[ok, 2]] = np.nonzero(ok)[0]
        self.last_req[writes[ok, 2]] = writes[ok, 0]
        so = writes[ok, 2]
        self.slot_kvd[so] = np.frombuffer(self.kvdlog[self.t], dtype=np.uint8).reshape(-1, 32)[ok]
        self.slot_hid[so] = np.frombuffer(self.hidlog[self.t], dtype=np.uint8).reshape(-1, 32)[ok]
        self.slot_rp[so] = writes[ok, :2]
        self.slot_step[so] = self.wstep[self.t][ok]
        self.host_s += time.perf_counter() - h0
        self.last_commit_ms = e0.elapsed_time(e1)
        return self.last_commit_ms

    def region_digests(self, piece=16 << 20):
        """Debugging (run_replay.py --digests): per region of the image as memory holds it now (KV per layer, ledger,
        digest array, workspace, pad; not the weights), keyed BLAKE3 (key led) over the keyed BLAKE3 roots of its
        16 MiB pieces. On the challenge's stream, with a scratch made once (a parked forward holds its stream; an
        allocation could wait for the device)."""
        parts = [(f"kv{l}", self.kv[l * self.layer_bytes:(l + 1) * self.layer_bytes]) for l in range(L)]
        if self.meta_chain:
            parts += [("led", self.led_region), ("hid", self.hid_region)]
        if self.ws_chain:
            parts.append(("act", self.workspace))
        parts.append(("pad", self.pad))
        if getattr(self, "_dig_scr", None) is None:
            self._dig_scr = (b3k.root_scratch(piece), torch.empty(8192, 8, dtype=torch.int32, device="cuda"))
        scr, outs = self._dig_scr
        import blake3
        out = {}
        _, sB = self.streams()
        with torch.cuda.stream(sB):
            for name, t in parts:
                hs = b""
                for a0 in range(0, t.numel(), piece * outs.shape[0]):
                    k = 0
                    for a in range(a0, min(t.numel(), a0 + piece * outs.shape[0]), piece):
                        b3k.ext().root(t.data_ptr() + a, min(piece, t.numel() - a), self.kt["led"], scr, outs[k])
                        k += 1
                    hs += outs[:k].cpu().numpy().tobytes()
                out[name] = blake3.blake3(hs, key=self.keys.led).hexdigest()
        return out

    def kept_metadata(self):
        """What the prover keeps for the verifier's replay (SPEC 10; replay only), per commit t = 1, 2, ...: the engine
        step (the emulation's stand-in KV and output rows depend on it), the rows (request, position, slot; injected
        first), their records (the preimage of D_t), the events (releases, binds, injected prompt KV) and, for
        diagnosis only (the verifier recomputes them), its resets and restores. Arrays for numpy.savez."""
        k = self.kept
        cat = lambda xs, w, dt=np.int64: np.concatenate(xs) if xs else np.zeros((0, w) if w > 1 else 0, dtype=dt)
        out = dict(nstep=np.array(k["nstep"], dtype=np.int64), n=np.array(k["n"], dtype=np.int64),
                   n_inj=np.array(k["n_inj"], dtype=np.int64), rows=cat(k["rows"], 3),
                   recs=np.frombuffer(b"".join(k["recs"]), dtype=np.uint8).reshape(-1, 32))
        for f_, w_ in (("resets", 1), ("restores", 3), ("release", 1), ("bind", 4), ("inject", 3)):
            xs = [np.asarray(x, dtype=np.int64).reshape(-1, w_) for x in k[f_]]
            out[f_] = cat(xs, w_).reshape(-1, w_) if w_ > 1 else cat([x.reshape(-1) for x in xs], 1)
            out[f_ + "_lens"] = np.array([len(x) for x in xs], dtype=np.int64)
        return out

    def head(self, t):
        """Commit t's opening for the reply: n, D_t, Λ_t, W_t (→ R_t) and the last-writer map itself."""
        import blake3
        if t == 0:
            return dict(n=0, D=bytes(32), L=self.ledlog[0], W=self.Wlog[0], stair=[])
        return dict(n=len(self.dmsg[t]) // 32, D=blake3.blake3(self.dmsg[t], key=self.keys.dstep).digest(),
                    L=self.ledlog[t], W=self.Wlog[t], stair=list(self.stairlog[t]))

    def step_open(self, t):
        """Commit t's record list with what R_t needs besides it."""
        return dict(n=len(self.dmsg[t]) // 32, msg=self.dmsg[t], R_prev=self.chainlog[t - 1], L=self.ledlog[t], W=self.Wlog[t])

    def slot_rows(self, slots):
        """The table rows of these slots (a copy): {slot: (KV digest, output digest, request, position, step)}."""
        return {int(s): (self.slot_kvd[s].tobytes(), self.slot_hid[s].tobytes(), int(self.slot_rp[s, 0]),
                         int(self.slot_rp[s, 1]), int(self.slot_step[s])) for s in slots if s >= 0}

    def rec_of(self, s, snap=None):
        """Slot s's record contents at the challenge: from the pause snapshot for slots the parked step was writing,
        else from the table (which equals the state at T for every other slot)."""
        if snap is not None and s in snap.get("old_tab", {}):
            return snap["old_tab"][s]
        return self.slot_rows([s])[s]

    def prune(self, T):
        """After the challenge at commit T has been answered and its evidence built: with every commit's update
        checked (v1), nothing before T is needed except the commits the workspace's last-writer map still names (their
        chain values bind workspace reads) and the ledger after T (the base of the next window's openings)."""
        if T <= self.pruned_to:
            return
        base = self.ledger_at(T)
        keep = {vf.fid_split(f)[0] for _, f in self.stairlog.get(T, [])} | {T}
        assert not self.replay, "with replay every commit's rows and records are kept (kept_metadata)"
        for d in (self.dmsg, self.wlog, self.kvdlog, self.hidlog, self.wstep, self.ledlog, self.Wlog, self.stairlog,
                  self.resetlog):
            for t in [t for t in d if 0 < t < T and t not in keep]:
                del d[t]
        for k in [k for k in self.schedslots if k[0] < T and k[0] not in keep]:
            del self.schedslots[k]
            self.schedresets.pop(k, None)
            self.schedlog.pop(k, None)
        for f in [f for f in getattr(self, "fwdlog", {}) if 0 < vf.fid_split(f)[0] < T and vf.fid_split(f)[0] not in keep]:
            del self.fwdlog[f]
        for t in range(max(1, self.pruned_to), T - 1):
            if t + 1 not in keep:
                self.chainlog[t] = None                # R_t is needed only as R_prev of a kept commit
        self._led_base, self._led_cache, self.pruned_to = (T, base), None, T

    def history_bytes(self):
        """Host bytes the prover keeps for later proofs: per-commit logs, the per-slot table, the ledger base, the
        chain values."""
        b = sum(len(v) for v in self.dmsg.values()) + sum(len(v) for v in self.kvdlog.values()) + \
            sum(len(v) for v in self.hidlog.values()) + sum(v.nbytes for v in self.wlog.values()) + \
            sum(v.nbytes for v in self.wstep.values()) + 64 * len(self.ledlog) + 8 * len(self.schedslots) + \
            sum(len(v) for v in self.schedslots.values()) + sum(len(v) for v in self.schedresets.values()) + \
            sum(v.nbytes for v in self.resetlog.values())
        b += self.slot_kvd.nbytes + self.slot_hid.nbytes + self.slot_rp.nbytes + self.slot_step.nbytes
        b += 0 if self._led_base[1] is None else self._led_base[1].nbytes
        b += 32 * sum(1 for r in self.chainlog if r is not None)
        return dict(bytes=b, commits_kept=len(self.dmsg), slot_table=self.slot_kvd.nbytes * 2 + self.slot_rp.nbytes +
                    self.slot_step.nbytes)

    def ledger_at(self, u):
        """The ledger after commit u, from the host logs (entries 32 bytes per slot)."""
        if self._led_cache is None or self._led_cache[0] > u:
            u0, base = self._led_base
            if u < u0:
                raise KeyError(f"ledger after commit {u}: logs before commit {u0} were pruned")
            self._led_cache = (u0, np.zeros((self.nled, 32), dtype=np.uint8) if base is None else base.copy())
        v0, led = self._led_cache
        for v in range(v0 + 1, u + 1):
            w = self.wlog[v]
            ok = w[:, 2] >= 0
            led[self.resetlog.get(v, [])] = 0                  # SPEC 3.2 (disjoint from the commit's writes)
            led[w[ok, 2]] = np.frombuffer(self.dmsg[v], dtype=np.uint8).reshape(-1, 32)[ok]
        self._led_cache = (u, led)
        return led.copy()

    def transition_opening(self, t):
        """Commit t's update on its own (verify.verify_transition): its records' digests and headers, the touched
        ledger chunks before the update, each with its path in the tree after the chunks before it were updated, and
        the last-writer maps before and after."""
        import blake3
        w, recs = self.wlog[t], self.dmsg[t]
        kvd, hd = self.kvdlog[t], self.hidlog[t]
        ro = [dict(kvdig=kvd[32 * i:32 * i + 32], hiddig=hd[32 * i:32 * i + 32],
                   hdr=dict(req=int(w[i, 0]), pos=int(w[i, 1]), tok=token_of(w[i, 0], w[i, 1]), slot=int(w[i, 2])))
              for i in range(w.shape[0])]
        upd = {int(s): bytes(32) for s in self.resetlog.get(t, [])}       # SPEC 3.2: reset entries go back to zero
        upd.update({int(s): recs[32 * i:32 * i + 32] for i, s in enumerate(w[:, 2]) if s >= 0})
        before = self.ledger_at(t - 1).reshape(-1)
        led = before.copy()
        for s_, r in upd.items():
            led[32 * s_:32 * s_ + 32] = np.frombuffer(r, dtype=np.uint8)
        nb, nc = self.nled * 32, self.nled * 32 // 1024
        buf = self.lvbuf

        def levels(arr):                     # the tree on the GPU, in scratch (the output rows, idle between steps)
            dev = self.hidden.view(-1).view(torch.uint8)[:nb]
            dev.copy_(torch.from_numpy(arr))
            b3k.ext().chunk_cvs(dev.data_ptr(), nb, self.kt["led"], buf[:nc])
            return [lv.cpu().numpy() for lv in b3k.gpu_levels(buf[:nc], self.kt["led"], buf[nc:])]
        lb, la = levels(before), levels(led)
        # chunks are updated in increasing order: when chunk c is opened, siblings left of it already hold the
        # update (tree after), siblings right of it not yet (tree before)
        chunks = []
        for c in sorted({s_ * 32 // 1024 for s_ in upd}):
            pb, pa = self._path_host(lb, c), self._path_host(la, c)
            chunks.append((c, before[1024 * c:1024 * c + 1024].tobytes(),
                           [pa[i] if (c >> i) & 1 else pb[i] for i in range(len(pb))]))
        assert blake3.blake3(led.tobytes(), key=self.keys.led).digest() == self.ledlog[t], "ledger replay"
        k = 0
        while (t, k) in self.schedslots:
            k += 1
        op = dict(t=t, n=w.shape[0], recs=ro, chunks=chunks, L=self.ledlog[t], W=self.Wlog[t],
                  fwd_slots=[self.schedslots[(t, j)] for j in range(k)],
                  fwd_resets=[self.schedresets.get((t, j), b"") for j in range(k)],
                  stair_prev=list(self.stairlog[t - 1]), stair=list(self.stairlog[t]))
        if t > 1:
            op["prev"] = dict(n=len(self.dmsg[t - 1]) // 32, D=blake3.blake3(self.dmsg[t - 1], key=self.keys.dstep).digest(),
                              L=self.ledlog[t - 1], W=self.Wlog[t - 1])
        return op

    def reset_online(self):
        """Back to the setup state of everything online (after a benchmark that wrote random slots)."""
        self.ledger.zero_()
        self.reset_digests()
        self.t, self.chainlog, self.dmsg, self.wlog = 0, self.chainlog[:1], {}, {}
        self.kvdlog, self.hidlog, self.wstep, self.schedlog, self.schedslots = {}, {}, {}, {}, {}
        self.schedresets, self.resetlog, self.cur_resets, self._kv_ev = {}, {}, [], []
        self.schedrestores, self.cur_restores, self.ninj_log = {}, [], {}
        self.kept = {k: [] for k in KEPT}
        self.last_reset[:] = 0
        self.scrub = scrub_stats()
        self.last_t[:] = 0
        self.last_i[:] = 0
        self.last_req[:] = -1
        if self.ws_chain:
            self.act_reset()
        self.stair, self.cur_fwds = [], []
        self.ledger_root = self.ledger_root_now()
        self.ledlog, self.Wlog, self.stairlog = {0: self.ledger_root}, {0: vf.stair_hash(self._kp, [])}, {0: []}
        self._led_cache = None
        # per slot, the contents of the record the ledger names (KV digest, output-row digest, request, position, the
        # engine step that wrote it): what a KV read opens. Bounded by the pool, not by the history.
        self.slot_kvd = np.zeros((self.nslots, 32), dtype=np.uint8)
        self.slot_hid = np.zeros((self.nslots, 32), dtype=np.uint8)
        self.slot_rp = np.zeros((self.nslots, 2), dtype=np.int64)
        self.slot_step = np.zeros(self.nslots, dtype=np.int64)
        self._led_base = (0, None)                   # ledger after commit u0 (None: all zero), for transition openings
        self.pruned_to = 0                           # per-commit logs before this commit are gone (see prune)
        self.host_s = 0.0

    def announce(self, slots: np.ndarray, j: int = 0, resets=None, restores=None):
        """Before a step's forward: S_{t,j} = H_chain(R_{t-1} ‖ "sched" ‖ t ‖ j ‖ H_chain(slot list)), the slot list
        of the j-th step that the next commit t will cover, to the witness (32 bytes). With replay (SPEC 5) also
        ‖ "reset" ‖ H_chain(the slots it resets, sorted) ‖ "restore" ‖ H_chain(its restores: slot, commit, row; sorted
        by slot), both possibly empty."""
        t = self.t + 1
        sl = np.asarray(slots, dtype="<i8").tobytes()
        rb = rsb = None
        if self.replay:
            rb = np.asarray(resets if resets is not None else (), dtype="<i8").tobytes()
            rsb = np.asarray(restores if restores is not None else (), dtype="<i8").reshape(-1, 3).tobytes()
        else:
            assert resets is None and restores is None, "resets and restores need replay"
        S = sched_commitment(self.keys.chain, self.chainlog[self.t], t, j, sl, rb, rsb)
        self.schedlog[(t, j)], self.schedslots[(t, j)] = S, sl
        if rb:
            self.schedresets[(t, j)] = rb
        if rsb:
            self.schedrestores[(t, j)] = rsb
        if self.link is not None:
            self.link.schedule(t, j, S)
        return sl

    def flush(self):
        if not self.pend_n:
            return 0.0
        writes = np.concatenate(self.pend)
        ms = self._commit_and_chain(writes, self.stage[:self.pend_n], np.concatenate(self.pend_nsteps))
        self.pend_mask[:] = False                            # the batch's writes and resets
        self.pend, self.pend_n, self.pend_steps, self.pend_nsteps = [], 0, 0, []
        return ms

    def _join(self, writes, decode_only, ops=None):
        """The batching rule: a decode step (<= 256 tokens) joins the pending batch; the batch is committed first if
        the step does not join (a larger step), or the batch is full, or the staging buffer would overflow, or the step
        writes one of the batch's slots again. Returns (joins, GPU ms of that commit). Steps with ops (replay) are
        never batched: one commit per step."""
        n = writes.shape[0]
        assert not (ops and self.batch_k), "replay commits every step on its own (no batching)"
        batch = self.batch_k > 0 and decode_only and n <= 256
        again = self.pend_mask[writes[:, 2]].any()
        if self.pend_n and (not batch or self.pend_steps >= self.batch_k or self.pend_n + n > self.stage.shape[0]
                            or again):
            return batch, self.flush()
        return batch, 0.0

    def row_tag(self, u, i):
        """The stand-in KV rows' tag of row i of commit u: injected prompt KV or the forward's, with its engine step."""
        return (TAG_INJ if i < self.ninj_log.get(u, 0) else TAG_SIM) ^ int(self.wstep[u][i])

    def fill_slots(self, slots, tag, layers=L):
        """The stand-in KV rows of these slots, layers 0 .. layers-1 (default all), with one tag (on the current
        stream; prealloc: through the per-step index buffer, max_tokens slots at a time)."""
        e = b3k.ext()
        slots = np.ascontiguousarray(slots, dtype=np.int64)
        if not len(slots):
            return
        if not self.prealloc:
            e.fill_rows(self.kv.data_ptr(), self.layer_bytes, layers, SLOT, torch.from_numpy(slots).cuda(), self.kt["sim"],
                        tag, 0)
            return
        T_ = self.pidx.shape[0]
        for a in range(0, len(slots), T_):
            k = min(T_, len(slots) - a)
            self.pidx[:k].copy_(torch.from_numpy(slots[a:a + k]))
            e.fill_rows(self.kv.data_ptr(), self.layer_bytes, layers, SLOT, self.pidx[:k], self.kt["sim"], tag, 0)

    def _pre_ops(self, ops, writes, stream):
        """SPEC 3.2, 5: after the step's announcement and before its forward, on the forward's stream (before its first
        gate): resets (KV rows back to filler from the host copy), restores (the content a reset removed comes back:
        in the emulation regenerated, a stand-in for the copy from host memory) and a decode unit's injected prompt KV
        (the first n_inj rows; stand-in content). The ledger and digest entries change at the commit."""
        if not ops:
            return
        rs = np.asarray(ops.get("resets", ()), dtype=np.int64).reshape(-1)
        rst = np.asarray(ops.get("restores", ()), dtype=np.int64).reshape(-1, 3)
        ni = int(ops.get("n_inj", 0))
        h0 = time.perf_counter()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        sc = self.scrub
        with torch.cuda.stream(stream):
            ev[0].record()
            if len(rs):
                assert not np.isin(rs, writes[:, 2]).any(), "a step resets a slot it writes"
                assert self.fill_host is not None, "resets need the filler copies (filler_copies)"
                rr = runs_of(rs) if ops.get("cheat") != "keep" else []      # CHEAT keep: announced, not scrubbed
                for a, b in rr:
                    memcpy2d_h2d(self.kv.data_ptr() + a * SLOT, self.layer_bytes, self.fill_host["kv"].data_ptr() + a * SLOT,
                                 self.layer_bytes, (b - a) * SLOT, L, stream.cuda_stream)
                sc["kv_slots"] += len(rs)
                sc["kv_runs"] += len(rr)
                sc["kv_bytes"] += len(rs) * L * SLOT
                sc["steps_with_kv"] += 1
            if len(rst):
                tags = np.array([self.row_tag(u, i) for _, u, i in rst.tolist()], dtype=np.int64)
                for tg in np.unique(tags).tolist():
                    self.fill_slots(rst[tags == tg, 0], tg)
                sc["restore_slots"] += len(rst)
                sc["restore_bytes"] += len(rst) * L * SLOT
            if ni:
                self.fill_slots(writes[:ni, 2], TAG_INJ ^ self.nstep)
                sc["inject_slots"] += ni
            ev[1].record()
        self._kv_ev.append(ev)
        self.cur_resets.append(rs)
        self.cur_restores.append(rst)
        sc["host_ms"] += 1e3 * (time.perf_counter() - h0)

    def _stage(self, writes):
        """A batched decode step after its forward: its output rows to the staging buffer, its writes to the pending
        batch (committed by flush). Returns the copy's GPU time (ms)."""
        n = writes.shape[0]
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        self.stage[self.pend_n:self.pend_n + n].copy_(self.hidden[:n])
        e1.record()
        e1.synchronize()
        self.pend.append(writes)
        self.pend_nsteps.append(np.full(n, self.nstep, dtype=np.int64))
        self.pend_mask[writes[:, 2]] = True
        self.pend_n += n
        self.pend_steps += 1
        return e0.elapsed_time(e1)

    def step(self, writes: np.ndarray, decode_only=False, ops=None):
        """One engine step's online work; returns the GPU time it added (ms). ops (replay; SPEC 3.2, 5): dict(resets,
        restores, n_inj, events): the slots the step resets to filler (none of them written by it), its restores
        (slot, commit, row), how many of the first rows are injected prompt KV (written without the forward) and its
        scheduler events (release, bind, inject)."""
        n = writes.shape[0]
        self.nstep += 1
        ni = int(ops.get("n_inj", 0)) if ops else 0
        nf = n - ni
        if n == 0:
            assert not self.replay, "with replay every step is announced and committed"
            return 0.0
        batch, ms = self._join(writes, decode_only, ops)
        j = self.pend_steps if batch else 0                  # this step's place in the commit it goes into
        self.announce(writes[:, 2], j, *((ops.get("resets"), ops.get("restores")) if ops else (None, None)))
        self._pre_ops(ops, writes, torch.cuda.current_stream())
        if nf:
            wf = writes[ni:]
            slots_t = self._slots_dev(wf) if self.prealloc else torch.from_numpy(wf[:, 2]).cuda()
            if self.ws_chain:
                f = vf.fid(self.t + 1, j)
                self.forward_proxy(slots_t, nf, pieces=act_pieces(nf), seed_t=f)
                self.fwdlog[f] = nf
                self.act_mark(f, nf)
                self.cur_fwds.append((f, nf))
            else:
                self.simulate_forward(slots_t, nf)
        if not batch:
            return ms + self._commit_and_chain(writes, self.hidden[:nf], n_inj=ni,
                                               events=ops.get("events") if ops else None)
        return ms + self._stage(writes)

    # ---------------- a challenge during a step that writes KV ----------------
    def act_init(self, n, pieces, seed_t, ws=None):
        """The step's start activations (x0, all m padded rows) from a generator seeded by its forward id."""
        lay = act_layout(n, pieces)
        wsb = self.workspace if ws is None else ws
        x0 = wsb[:lay["x0_bytes"]].view(torch.bfloat16).view(lay["m"], HID)
        if seed_t is None:
            x0.normal_(0, 0.01)
            return
        gen = self._gen if self.prealloc else torch.Generator(device="cuda")
        gen.manual_seed(int.from_bytes(hashlib.blake2b(self.keys.sim + struct.pack("<q", seed_t), digest_size=8).digest(),
                                       "little") & ((1 << 63) - 1))
        x0.normal_(0, 0.01, generator=gen)

    def forward_proxy(self, slots_t, n, layers=L, write_kv=True, ctl=None, pieces=1, fine=True, seed_t=None, ws=None,
                      stop_at=None, init=True, first=0, tail=True):
        """Stand-in forward that writes KV the way vLLM does: per layer, the MLP's two GEMMs on the image's real
        weights (activations in the workspace), then that layer's KV rows of the step's slots.
        ctl: pause gates (host-mapped control words) before every GEMM piece and every KV write; gate id
        = layer * 1000 + k, so a stream parked at gate id has written the KV of layers < id // 1000.
        pieces: each GEMM cut into this many pieces (gate GEMM along N, down GEMM along K).
        seed_t: the start activations come from a generator seeded by the step's forward id, so the step can be
        replayed; ws: another buffer in the workspace's place (replay); stop_at: stop where gate stop_at sits.
        first, tail: layers first .. layers-1 only, and the end (last gate, output rows) only with tail: one part of
        the forward, captured as its own graph (launch_parts)."""
        e = b3k.ext()
        wsb = self.workspace if ws is None else ws
        lay = act_layout(n, pieces)
        m = lay["m"]
        x0 = wsb[:lay["x0_bytes"]].view(torch.bfloat16).view(m, HID)
        x1p = [wsb[a:a + lay["piece_bytes"]].view(torch.bfloat16).view(m, lay["o"]) for a in lay["pieces"]]
        o = lay["o"]

        def point(i):                       # True: stop here (replay up to a parked gate)
            if stop_at is not None and i == stop_at:
                return True
            if ctl is not None and (fine or i % 1000 == 0):
                e.gate(ctl.data_ptr(), i)
            return False

        if init:
            self.act_init(n, pieces, seed_t, ws)
        for l in range(first, layers):
            Wg = self.wmap[f"model.layers.{l}.mlp.gate_proj.weight"]      # [25600, 5120]
            Wd = self.wmap[f"model.layers.{l}.mlp.down_proj.weight"]      # [5120, 25600]
            for p in range(pieces):
                if point(l * 1000 + p):
                    return
                torch.mm(x0, Wg[p * o:(p + 1) * o].t(), out=x1p[p])
            for p in range(pieces):
                if point(l * 1000 + pieces + p):
                    return
                if p == 0:
                    torch.mm(x1p[0], Wd[:, :o].t(), out=x0)
                else:
                    x0.addmm_(x1p[p], Wd[:, p * o:(p + 1) * o].t())
            x0.tanh_()                        # keeps activations at a stable, nonzero scale (no underflow)
            if point(l * 1000 + 999):
                return
            if write_kv:
                e.fill_rows(self.kv.data_ptr(), self.layer_bytes, 1, SLOT, slots_t, self.kt["sim"], TAG_SIM ^ self.nstep, l)
        if not tail or point(layers * 1000):
            return
        if write_kv:
            e.fill(self.hidden.data_ptr(), n * HID * 2, (self.nstep % 4096) << 26, self.kt["sim"], TAG_SIM)

    def act_reset(self):
        """Back to the setup state: the workspace holds the verifier's filler, no step owns any of it."""
        b3k.ext().fill(self.workspace.data_ptr(), self.workspace.numel(), 0,
                       self.kt["pad"] if self.prealloc else b3k.key_tensor(self.keys.pad), TAG_ACT)
        self.act_owner[:] = -1
        self.fwdlog = {}

    def act_mark(self, t, n, gate=None):
        """Owner map: the 1 KiB chunks of the workspace that forward t (its id) has written (up to gate, if parked)."""
        lay = act_layout(n, act_pieces(n))
        self.act_owner[0:lay["x0_bytes"] // 1024] = t
        k_written = lay["npieces"] if gate is None or gate // 1000 >= 1 else min(gate % 1000, lay["npieces"])
        for a in lay["pieces"][:k_written]:
            self.act_owner[a // 1024:(a + lay["piece_bytes"]) // 1024] = t

    def act_replay(self, t, n, stop, scratch):
        """Replay of forward t's stand-in forward (id t, n tokens) up to gate stop (None: to the end) in scratch; returns the
        written prefix on the host. Stands in for the inference replay a ZK proof would carry."""
        lay = act_layout(n, act_pieces(n))
        sA, _ = self.streams()
        if self.prealloc:                     # eager GEMMs only on the current stream (its cuBLAS workspace exists)
            sA = torch.cuda.current_stream()
        with torch.cuda.stream(sA):
            self.forward_proxy(None, n, write_kv=False, pieces=act_pieces(n), seed_t=t, ws=scratch, stop_at=stop)
        torch.cuda.synchronize()
        return scratch[:lay["end"]].cpu().numpy().tobytes()

    def pause_ctl(self):
        if not hasattr(self, "_ctl"):
            self._ctl = torch.zeros(4, dtype=torch.int32, pin_memory=True)   # cudaHostAlloc: device-visible under UVA
        return self._ctl

    def chal_of(self, kind):
        return self.chal_kb if kind == "kb" else self.chal

    def respond(self, nonce, kind="lane128"):
        """The challenge and its reply (checkpoints, response root, back on the host)."""
        co = self.chal_of(kind)
        _, sB = self.streams()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        with torch.cuda.stream(sB):
            ev[0].record()
            n0, n1 = co.run(nonce, 1)
            ev[1].record()
            nb = co.ck.numel() * 8
            b3k.ext().root(co.ck.data_ptr(), nb, self.kt["resp"], self._root_scratch(nb), self.root_out)
            ev[2].record()
            resp = self.root_out.cpu().numpy().tobytes()
        return n0, n1, resp, ev

    def idle_response_ms(self, nonce, kind="lane128"):
        """Trigger → reply on the host with nothing else on the GPU (the reference for the paused case)."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n0, n1, resp, ev = self.respond(nonce, kind)
        t1 = time.perf_counter()
        torch.cuda.synchronize()                               # a timing run outside the protocol: no buffer swap
        return 1e3 * (t1 - t0), ev[0].elapsed_time(ev[1])

    def step_with_pause(self, writes, nonce, delay_s, pieces=1, cheat_zero=False, cheat_gate=0, cheat_reply=0, fine=True,
                        graph=True, kind="lane128", issue=None, reply=None, decode_only=False, at_gate=None,
                        arrival=None, hold=None, listen=None, ops=None):
        """One engine step whose forward writes KV layer by layer; a challenge arrives after delay_s: the forward parks
        at its next gate, the challenge runs alone, the reply names how many KV layers the step had written, then the
        forward resumes. The step's slot list is chained before the forward; its records after it.
        The parked gate's position enters the challenge's nonce before anything is read (chal_kb.gate_nonce).
        Batching as in step (decode_only): a decode step joins the pending batch as step j of commit T+1; the pending
        steps' forwards have finished (several announced steps in flight, SPEC 6.3). The commit of the step (with its
        batch) comes after the reply.
        cheat_gate: run the challenge as if parked that many gate ids later (the layer count follows);
        cheat_reply: run it with the true position but state another one in the reply.
        issue, reply: the witness's calls (nonce = None): issue() when the challenge arrives gives (id, nonce);
        reply(id, T, gate, response root) right after the reply gives nonce2.
        at_gate (a test): no timed park; the forward runs eagerly up to that gate and stops there (forward_proxy's
        stop_at: every kernel before the gate has run, none after it), the challenge runs, then the forward runs again
        from its start (the stand-in forward is deterministic: the same bytes).
        arrival (the witness as a separate process, witness_proc.Link): polled from the launch until the forward ends,
        returns (id, nonce) once the witness's challenge has arrived, else None. If none arrives, the step ends as step
        ends it and (None, None) comes back. If one does: the forward parks at its next gate, and resumes right after
        the reply is sent, or (hold, SPEC 6.4) after hold(id, challenge) has returned: it waits for the draw and copies
        out what the drawn elements read (copy_reads) while the forward stays parked; the state at T is kept after
        that (the forward changes none of it).
        listen (with arrival): listen(c) right before the launch, listen(None) once the challenge is taken or the forward
        has ended. In between, the caller's receiving thread sets the control word c[0] = 1 as soon as a nonce arrives
        (as a deployment's would), so the forward parks at its next gate whatever the host thread is doing.
        With prealloc the forward is launched in parts (launch_parts), PARTS_AHEAD ahead, by every wait loop here.
        out["stamps"]: time.monotonic_ns() at launch, when the first launch calls returned, arrival seen (challenge
        start), park, reply sent, resume, end.
        ops (replay; as in step): the resets, restores and injected prompt KV are done on the forward's stream before
        its first gate, so a challenge at any gate finds them done; writes holds the injected rows first."""
        import blake3
        ni = int(ops.get("n_inj", 0)) if ops else 0
        wall, writes = writes, writes[ni:]                   # all rows; the forward's
        n = writes.shape[0]
        assert n > 0, "a step with a forward"
        batch, _ = self._join(wall, decode_only, ops)         # a step that does not join commits the batch first
        self.nstep += 1
        T = self.t
        j = self.pend_steps if batch else 0
        sl_bytes = self.announce(wall[:, 2], j, *((ops.get("resets"), ops.get("restores")) if ops else (None, None)))
        ann = [self.schedslots[(T + 1, i)] for i in range(j + 1)]
        annr = [self.schedresets.get((T + 1, i), b"") for i in range(j + 1)]
        snap = self._snapshot(T, ann, annr) if arrival is None else None
        cki = self._ck_info()
        slots_t = self._slots_dev(writes) if self.prealloc else torch.from_numpy(writes[:, 2]).cuda()
        ctl = self.pause_ctl()
        c = ctl.numpy()
        c[:] = 0
        sA, _ = self.streams()
        ef = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        torch.cuda.synchronize()
        if cheat_zero:                                         # a cheater that keeps neither old nor new content there
            with torch.cuda.stream(sA):
                kv3 = self.kv.view(L, self.nslots, SLOT)
                if self.prealloc:
                    kv3.index_fill_(1, slots_t, 0)
                else:
                    kv3[:, slots_t] = 0
            torch.cuda.synchronize()
        g, parts, pev = None, None, []
        seed = vf.fid(T + 1, j) if self.ws_chain else None
        if at_gate is not None:
            pass
        elif graph and self.prealloc:                          # every GEMM shape was warmed at setup; persistent pool
            # in parts of whole layers (launch_parts), launched PARTS_AHEAD ahead by pump(): no launch call blocks
            parts = [self._capture(slots_t, n, ctl, pieces, fine, seed, first=a, layers=b)
                     for a, b in launch_parts(n, pieces)]
            pev = [torch.cuda.Event() for _ in parts]
            if WATCH is not None:
                WATCH.note_free(f"step_with_pause: graph of {n} tokens captured ({len(parts)} parts)")
        elif graph:                                            # one launch, so the trigger can land anywhere in the step
            scratch = self.pad[:act_layout(n, pieces)["end"]] if self.ws_chain else None
            with torch.cuda.stream(sA):                        # cuBLAS warm-up for these shapes (no KV written)
                self.forward_proxy(slots_t, n, layers=1, write_kv=False, pieces=pieces, ws=scratch)
            torch.cuda.synchronize()
            if scratch is not None:                            # the workspace stays untouched; the pad gets its filler back
                b3k.ext().fill(self.pad.data_ptr(), scratch.numel(), 0, self.kt["pad"], b3k.TAG_BUF)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=sA):
                self.forward_proxy(slots_t, n, ctl=ctl, pieces=pieces, fine=fine, seed_t=seed, init=False)
            torch.cuda.synchronize()
            if WATCH is not None:
                WATCH.note_free(f"step_with_pause: graph of {n} tokens captured")
        launched = [0]

        def pump():
            """Launch the next parts of the forward while at most PARTS_AHEAD of them are unfinished; True once every
            part is launched (ef[1] recorded after the last). Without parts the forward was launched whole."""
            while parts is not None and launched[0] < len(parts) and \
                    (launched[0] < PARTS_AHEAD or pev[launched[0] - PARTS_AHEAD].query()):
                with torch.cuda.stream(sA):
                    parts[launched[0]].replay()
                    pev[launched[0]].record()
                    launched[0] += 1
                    if launched[0] == len(parts):
                        ef[1].record()
            return parts is None or launched[0] == len(parts)

        def ended():
            return pump() and ef[1].query()

        self._pre_ops(ops, wall, sA)                           # SPEC 3.2: on the forward's stream, before its first gate
        stamps = dict(launch=time.monotonic_ns())
        t_launch = time.perf_counter()
        if listen is not None:
            listen(c)                                          # from now on a nonce's arrival sets c[0] at once
        with torch.cuda.stream(sA):
            ef[0].record()
            if at_gate is not None:
                self.forward_proxy(slots_t, n, pieces=pieces, seed_t=seed, stop_at=at_gate)
            elif parts is not None or g is not None:
                self.act_init(n, pieces, seed)                 # outside the graph (seeded generator), same stream
                if g is not None:
                    g.replay()
            else:
                self.forward_proxy(slots_t, n, ctl=ctl, pieces=pieces, fine=fine, seed_t=seed)
            if parts is None:
                ef[1].record()
        pump()
        stamps["launched"] = time.monotonic_ns()               # the first launch calls have returned
        if at_gate is not None:
            ef[1].synchronize()                                # the forward stands at the gate
        while time.perf_counter() < t_launch + delay_s:
            pump()
        cid = None
        if arrival is not None:                                # the witness's challenge, whenever it comes
            got = None
            while got is None and not ended():
                got = arrival()
            if listen is not None:
                listen(None)                                   # a later nonce waits for the step's end
            if got is None:                                    # none during this step: it ends as step ends it
                torch.cuda.synchronize()
                del g, parts
                if self.ws_chain:
                    f = vf.fid(T + 1, j)
                    self.fwdlog[f] = n
                    self.act_mark(f, n)
                    self.cur_fwds.append((f, n))
                self._stage(writes) if batch else self._commit_and_chain(wall, self.hidden[:n], n_inj=ni, events=ops.get("events") if ops else None)
                return None, None
            cid, nonce = got
        if issue is not None:
            cid, nonce = issue()                               # the witness sends the challenge
        t0 = time.perf_counter()
        stamps["start"] = time.monotonic_ns()
        c[0] = 1                                               # the challenge arrives (listen: it was set on arrival)
        while c[1] == 0 and not ended():
            pass
        t_park = time.perf_counter()
        stamps["park"] = time.monotonic_ns()
        gid = int(c[1]) - 1 if at_gate is None else at_gate
        used = gid + cheat_gate if gid >= 0 else gid
        n0, n1, resp, ev = self.respond(chal_kb.gate_nonce(nonce, used), kind)
        stated = used + cheat_reply
        t1 = time.perf_counter()
        nonce2 = reply(cid, T, stated, resp) if reply is not None else None
        stamps["reply"] = time.monotonic_ns()
        still = at_gate is not None or int(c[1]) - 1 == gid   # nothing on the forward's stream moved meanwhile
        if hold is not None:                                   # SPEC 6.4: parked until the draw and the copy-out
            hold(cid, dict(n0=n0, n1=n1, kind=kind))
        if arrival is not None:                                # resume now: nothing below touches what the forward writes
            c[0] = 0
            stamps["resume"] = time.monotonic_ns()
            pump()
            snap = self._snapshot(T, ann, annr)
        f = vf.fid(T + 1, j)
        if self.ws_chain:                                      # bookkeeping after the reply (not timed): owner map as parked
            self.fwdlog[f] = n
            self.act_mark(f, n, gid if gid >= 0 else None)
            snap["act_owner"] = self.act_owner.copy()
        c[0] = 0
        if at_gate is not None:                                # the rest of the forward (again from its start)
            with torch.cuda.stream(sA):
                self.forward_proxy(slots_t, n, pieces=pieces, seed_t=seed)
        while not pump():                                      # the parts not yet launched
            pass
        torch.cuda.synchronize()
        del g, parts
        self._rotate_ck(resp)                                  # the forward has resumed and finished: no deadlock
        if self.ws_chain:
            self.act_mark(f, n)                                # the step finished: all of its footprint is its own
            self.cur_fwds.append((f, n))
        if batch:                                              # commit T+1: the pending steps and this one
            self._stage(writes)
            ms_rec = self.flush()
        else:
            ms_rec = self._commit_and_chain(wall, self.hidden[:n], n_inj=ni, events=ops.get("events") if ops else None)
        stamps["end"] = time.monotonic_ns()
        return dict(n0=n0, n1=n1, response=resp, ms_chain=ev[0].elapsed_time(ev[1]), ms_response=ev[1].elapsed_time(ev[2]),
                    stamps=stamps,
                    response_ms=1e3 * (t1 - t0), pause_ms=1e3 * (t_park - t0), parked_gate=gid, frozen=still, nonce=nonce,
                    gate=stated, kind=kind,
                    ms_step=ef[0].elapsed_time(ef[1]), ms_records=ms_rec, t=T, inflight=T + 1, announced=ann,
                    announced_resets=annr,
                    inflight_slots=sl_bytes, paused_layers=chal_kb.layers_of_gate(stated, L), labels=snap["labels"],
                    last_step=snap["last_step"], cid=cid, nonce2=nonce2, head=self.head(T), **cki), snap

    def _snapshot(self, T, announced, resets=()):
        """The state at T that the announced steps' commit will change, taken before it: the ledger, the slots' last
        writes and record contents (announced: the steps' slot lists in order; run: the last one's), the labels, the
        last commit's records; meta_chain: what the ledger and digest pages hold; the slots the announced steps reset
        (resets: their reset lists; SPEC 3.2) and every slot's last reset. Evidence opens old versions from it."""
        slots = np.concatenate([np.frombuffer(sl, dtype="<i8") for sl in announced])
        snap = dict(T=T, led=self.ledger.cpu().numpy().tobytes(), slots=slots, run=np.frombuffer(announced[-1], dtype="<i8"),
                    last_t=self.last_t.copy(), last_i=self.last_i.copy(), labels=self.labels().tobytes(),
                    old_tab=self.slot_rows(slots), last_step=self.last_step_records(),
                    resets={s for rb in resets for s in np.frombuffer(rb, dtype="<i8").tolist()},
                    last_reset=self.last_reset.copy())
        if self.meta_chain:
            snap.update(led_region=self.led_region.cpu().numpy().tobytes(), hid_region=self.hid_region.cpu().numpy().tobytes())
        return snap

    def streams(self):
        """The forward's stream and the challenge's high-priority stream, made once (each new stream would get its own
        cuBLAS workspace)."""
        if not hasattr(self, "_streams"):
            lo, hi = torch.cuda.Stream.priority_range()
            self._streams = (torch.cuda.Stream(priority=lo), torch.cuda.Stream(priority=hi))
        return self._streams

    def old_record_evidence(self, s, l, sub, snap=None):
        """A slot's record from before the running step, rebuilt by replaying the stand-in forward that wrote it (in a
        real deployment: by replaying the inference step, as the decode branch does)."""
        kvd_o, hid_o, req_o, pos_o, nst = self.rec_of(s, snap)
        rows = b"".join(b3k.row_ref(self.keys.sim, TAG_SIM ^ nst, ll, s) for ll in range(L))
        assert len(rows) == L * SLOT
        import blake3
        assert blake3.blake3(rows, key=self.keys.rec).digest() == kvd_o, "replay"
        ci = l * (SLOT // 1024) + sub
        if self.prealloc:                     # rows, chunk CVs and levels in scratch; the tree on the host
            nch = L * SLOT // 1024
            buf = self._scratch(8 << 20, len(rows))
            buf.copy_(torch.frombuffer(bytearray(rows), dtype=torch.uint8))
            cv = self._scratch((8 << 20) + len(rows), nch * 32).view(torch.int32).view(nch, 8)
            lvb = self._scratch((8 << 20) + len(rows) + nch * 32, nch * 32).view(torch.int32).view(nch, 8)
            b3k.ext().chunk_cvs(buf.data_ptr(), len(rows), self.kt["rec"], cv)
            rpath = self._path_host([lv.cpu().numpy() for lv in b3k.gpu_levels(cv, self.kt["rec"], lvb)], ci)
        else:
            buf = torch.frombuffer(bytearray(rows), dtype=torch.uint8).cuda()
            cv = torch.empty(L * SLOT // 1024, 8, dtype=torch.int32, device="cuda")
            b3k.ext().chunk_cvs(buf.data_ptr(), len(rows), self.kt["rec"], cv)
            rpath = b3k.path_from_levels(b3k.gpu_levels(cv, self.kt["rec"]), ci)
        return dict(chunk=rows[1024 * ci:1024 * ci + 1024], record_path=rpath, hiddig=hid_o,
                    hdr=dict(req=req_o, pos=pos_o, tok=token_of(req_o, pos_o), slot=int(s)))

    def new_record_evidence(self, s, l, sub):
        t_, i_ = int(self.last_t[s]), int(self.last_i[s])
        ci = l * (SLOT // 1024) + sub
        if self.prealloc:
            rpath = self._path_host(self._slot_levels_host(s), ci)
        else:
            sc = torch.empty(L * SLOT // 1024, 8, dtype=torch.int32, device="cuda")
            b3k.ext().slot_chunks(self.kv.data_ptr(), self.layer_bytes, L, SLOT, torch.tensor([s], dtype=torch.int64, device="cuda"),
                                  self.kt["rec"], sc)
            rpath = b3k.path_from_levels(b3k.gpu_levels(sc, self.kt["rec"]), ci)
        _, hid_n, req_n, pos_n, _ = self.rec_of(s)
        o = l * self.layer_bytes + s * SLOT + sub * 1024
        # an announced step's record: committed after the reply (commit T+1, in the next window), opened through that
        # commit's step list
        return dict(chunk=self.kv[o:o + 1024].cpu().numpy().tobytes(), record_path=rpath, hiddig=hid_n,
                    write_t=t_, write_i=i_, hdr=dict(req=req_n, pos=pos_n, tok=token_of(req_n, pos_n), slot=int(s)))

    # ---------------- accounting ----------------
    def account(self):
        P = chal.PAGE
        wb = sum(t.numel() * t.element_size() for _, t in self.weights)
        wcov = sum(r["pages"] for r in self.regions if r["kind"] == "w") * P
        free, total = torch.cuda.mem_get_info()
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
        nv = pynvml.nvmlDeviceGetMemoryInfo(h)
        reserved = torch.cuda.memory_reserved()
        out = dict(nvml_total=nv.total, cuda_total=total, cuda_free=free, nvml_used=nv.used, torch_reserved=reserved,
                   torch_allocated=torch.cuda.memory_allocated(),
                   covered=self.npages * P, covered_weights=wcov, covered_kv=self.kv.numel(), covered_pad=self.pad.numel(),
                   weights_bytes=wb, weights_uncovered=wb - wcov, n_weight_tensors=len(self.weights),
                   ledger_bytes=2 * self.nled * 32, hidden_bytes=self.hidden.numel() * 2,
                   workspace_bytes=0 if self.workspace is None else self.workspace.numel())
        if self.meta_chain:
            mp = self.meta_pages
            out.update(covered_led=mp["led"] * P, covered_hid=mp["hid"] * P,
                       meta_alloc_bytes=self.meta_buf.numel(), ck_cur_uncovered=mp["ck"] * P,
                       meta_align_waste=self.meta_align_waste)
        return out

    # ---------------- challenge ----------------
    def challenge(self, nonce: bytes, mode=1, kind="lane128", protocol=True, cid=None, reply=None, hold=None):
        """Reply: (T, response root); the ledger root Λ_T went into the chain with commit T. Decode steps waiting for a
        batched commit are announced steps whose forwards have finished (SPEC 6.3, amendment 3): the reply states T
        and gate -1 (effective nonce chal_kb.gate_nonce(nonce, -1)); they are committed after the reply, and the state
        at T they change is kept first (out["snap"], for evidence). reply(cid, T, gate, response root): the witness's
        call, made right after the response (gives out["nonce2"]). protocol=False: a timing run outside the protocol
        (no witness, no evidence): it writes the checkpoint buffer the next challenge overwrites anyway and swaps
        nothing. hold(cid, challenge) (SPEC 6.4, as in step_with_pause): called right after the reply, before anything
        changes memory (the pending steps' commit): it waits for the draw and copies out what the drawn elements read. out["stamps"]: time.monotonic_ns() at the start, after the reply is sent, when
        the prover may go on (after hold), at the end."""
        stamps = dict(start=time.monotonic_ns())
        e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        nb = self.chal.ck.numel() * 8
        rs = self._root_scratch(nb)
        T = self.t
        announced = [self.schedslots[(T + 1, j)] for j in range(self.pend_steps)] if (self.pend_n and protocol) else []
        annr = [self.schedresets.get((T + 1, j), b"") for j in range(len(announced))]
        gate = -1 if announced else None
        cki = self._ck_info() if (mode == 1 and protocol) else {}
        e[0].record()
        n0, n1 = self.chal_of(kind).run(nonce if gate is None else chal_kb.gate_nonce(nonce, gate), mode)
        e[1].record()
        b3k.ext().root(self.chal.ck.data_ptr(), nb, self.kt["resp"], rs, self.root_out)
        e[2].record()
        resp = self.root_out.cpu().numpy().tobytes()
        nonce2 = reply(cid, T, gate, resp) if reply is not None else None
        stamps["reply"] = time.monotonic_ns()
        if hold is not None:
            hold(cid, dict(n0=n0, n1=n1, kind=kind))
        stamps["resume"] = time.monotonic_ns()
        labels = self.labels()                 # the prover's own count (not sent; the verifier labels sampled reads)
        out = dict(n0=n0, n1=n1, nonce=nonce, kind=kind, response=resp, ms_flush=0.0, ms_chain=e[0].elapsed_time(e[1]),
                   ms_response=e[1].elapsed_time(e[2]), t=T,
                   chain=self.chainlog[T], labels=labels.tobytes(), last_step=self.last_step_records(),
                   announced=announced, announced_resets=annr, head=self.head(T), cid=cid, nonce2=nonce2)
        if announced:
            out.update(gate=gate, inflight=T + 1, inflight_slots=announced[-1], paused_layers=chal_kb.layers_of_gate(gate, L),
                       snap=self._snapshot(T, announced, annr))
            out["ms_flush"] = self.flush()     # commit T+1, after the reply
        if cki:
            out.update(cki)
            self._rotate_ck(resp)
        stamps["end"] = time.monotonic_ns()
        out["stamps"] = stamps
        return out

    def labels(self):
        """One byte per slot: 0 headroom (setup filler), 1 active (its record's request wrote in the last step),
        2 inactive (any other record: finished, preempted or only prefix-cached)."""
        lab = np.zeros(self.nslots, dtype=np.uint8)
        written = self.last_t > 0
        running = set(self.wlog[self.t][:, 0].tolist()) if self.t in self.wlog else set()
        act = written & np.isin(self.last_req, list(running))
        lab[written] = 2
        lab[act] = 1
        return lab

    def last_step_records(self):
        """The last step's records opened to (KV digest, output digest, header): the verifier learns which requests
        ran in that step, checked against the chained step digest."""
        if self.t not in self.wlog:
            return []
        w = self.wlog[self.t]
        kvd, hd = self.kvdlog[self.t], self.hidlog[self.t]
        out = []
        for i in range(w.shape[0]):
            s_ = int(w[i, 2])
            out.append(dict(kvdig=kvd[32 * i:32 * i + 32], hiddig=hd[32 * i:32 * i + 32],
                            hdr=dict(req=int(w[i, 0]), pos=int(w[i, 1]), tok=token_of(w[i, 0], w[i, 1]), slot=s_)))
        return out

    def region_of(self, page):
        r = self.regions[self.page_region[page]]
        return r, (page - r["first"]) * chal.PAGE

    def read_block(self, page, blk):
        r, off = self.region_of(page)
        o = off + blk * 128
        return self._region_tensor(r)[o:o + 128].cpu().numpy().tobytes()

    def _region_tensor(self, r):
        if r["kind"] == "w":
            t = self.weights[r["idx"]][1]
            return t.view(-1).view(torch.uint8)
        if r["kind"] in ("led", "hid"):
            return dict(led=self.led_region, hid=self.hid_region)[r["kind"]]
        return dict(kv=self.kv, pad=self.pad, ws=self.workspace, act=self.workspace)[r["kind"]]

    def _gather_chunks(self, need):
        """need: {region number: set of 1 KiB chunk indices}. In batches of up to 256 chunks: per region one
        index_select over the region's chunks into the step's record buffer (rec, max_tokens x 32 bytes; the indices
        in kvd), then one copy to the host, in the current stream. Those two buffers are idle until the step's commit
        writes them (the previous commit's records and KV digests went to the host when it was made). Not the step
        output rows: a forward that ended before the challenge (gate -1) has its output rows there, and its commit
        still reads them. Returns {(region number, chunk): bytes}."""
        order = [(ri, c) for ri in sorted(need) for c in sorted(need[ri])]
        cap = self.rec.numel() * 4 // 1024                     # chunks per batch
        rec_b, kvd_i = self.rec.view(-1).view(torch.uint8), self.kvd.view(-1).view(torch.int64)
        got = {}
        for b in range(0, len(order), cap):
            part = order[b:b + cap]
            nk = len(part)
            out, idx = rec_b[:nk * 1024].view(nk, 1024), kvd_i[:nk]
            idx.copy_(torch.from_numpy(np.array([c for _, c in part], dtype=np.int64)))
            o = 0
            for ri in sorted({ri for ri, _ in part}):
                k = sum(1 for r_, _ in part if r_ == ri)
                src = self._region_tensor(self.regions[ri])
                torch.index_select(src[:src.numel() // 1024 * 1024].view(-1, 1024), 0, idx[o:o + k], out=out[o:o + k])
                o += k
            host = out.cpu().numpy()                            # one copy to the host per batch
            got.update({key: host[i].tobytes() for i, key in enumerate(part)})
        return got

    def copy_reads(self, ch, nonce2: bytes, m: int):
        """SPEC 6.4: while memory is as the challenge read it (its forward parked, no new step, its checkpoints still
        in the current buffer), what the drawn elements read, copied to the host: every read's 1 KiB chunk, gathered
        on the GPU in the challenge's stream (_gather_chunks: per round of the elements, in batches of up to 256 chunks,
        an index_select per region and one copy to the host). Each element's rounds are folded again from the copied
        bytes and must give its checkpoint. ch: n0, n1, kind. Returns ({(region kind, index, chunk): bytes}, elements
        whose fold disagreed). Nothing the step still needs is touched: _gather_chunks writes only the record buffers
        the step's commit refills."""
        S, C, G, nl = self.chal.S, self.chal.C, self.G, self.chal.nlanes
        NCK = S // C
        cm = chal_kb.kind(ch.get("kind"))
        K = cm.fold_keys(ch["n1"])
        _, sB = self.streams()
        got = {}
        with torch.cuda.stream(sB):
            ck = self.chal_of(ch.get("kind")).ck.view(nl, NCK).cpu().numpy().view(np.uint64)
            picks = witness_mod.draw(nonce2, m, nl, G, NCK)
            xs = [chal.lane_x0(ch["n0"], L_) if k == 0 else int(ck[L_][k - 1]) for L_, k in picks]
            for _ in range(C):                                  # a round's addresses follow from the previous fold
                reads, need = [], {}
                for (L_, k), x in zip(picks, xs):
                    rr = []
                    for page, blk in cm.round_addrs(x, L_ % G, G, self.npages, 1):
                        ri = int(self.page_region[page])
                        o = (page - self.regions[ri]["first"]) * chal.PAGE + blk * cm.RB
                        rr.append((ri, o))
                        need.setdefault(ri, set()).add(o // 1024)
                    reads.append(rr)
                new = {ri: cs - {c for r_, c in got if r_ == ri} for ri, cs in need.items()}
                got.update(self._gather_chunks({ri: cs for ri, cs in new.items() if cs}))
                xs = [cm.round_fold(x, [got[(ri, o // 1024)][o % 1024:o % 1024 + cm.RB] for ri, o in rr], K)
                      for x, rr in zip(xs, reads)]
        bad = sum(x != int(ck[L_][k]) for x, (L_, k) in zip(xs, picks))
        out = {(self.regions[ri]["kind"], self.regions[ri]["idx"], c): b for (ri, c), b in got.items()}
        return out, bad

    def evidence(self, ch, nonce2: bytes, m: int, snap=None, picks=None):
        """Openings for m elements (lane, segment) drawn by nonce2 after the response. Pass 1 replays the elements and
        collects their reads; pass 2 builds each touched tree once (into preallocated scratch) and attaches paths.
        picks: explicit (lane, segment) list instead of the draw (tests of rules on small regions, find_elements).
        snap: the state at T of step_with_pause, or (None) challenge's, if batched steps were pending."""
        t0 = time.time()
        if snap is None:
            snap = ch.get("snap")
        S, C, G, nl = self.chal.S, self.chal.C, self.G, self.chal.nlanes
        NCK = S // C
        if picks is None:
            picks = witness_mod.draw(nonce2, m, nl, G, NCK)    # the witness's sample (verify.check_sample)
        ck_t = self.ck_of(ch)               # this challenge's checkpoints (meta_chain: the meta allocation's buffer)
        ck = ck_t.view(nl, NCK).cpu().numpy().view(np.uint64)
        resp_bytes = ck_t.cpu().numpy().tobytes()
        if not self.prealloc:
            torch.cuda.empty_cache()
        meta_src = {}                       # meta_chain: host copies of what the challenge read in the new regions
        if self.meta_chain:
            meta_src["led"] = snap["led_region"] if snap is not None else self.led_region
            meta_src["hid"] = snap["hid_region"] if snap is not None else self.hid_region
        mreads = []
        owner = None
        if self.ws_chain:
            owner = self.act_owner if snap is None or "act_owner" not in snap else snap["act_owner"]
        led_host = self.ledger.cpu().numpy().tobytes() if snap is None else snap["led"]
        inflight = set() if snap is None else set(snap["slots"].tolist())
        rset = set() if snap is None else snap.get("resets", set())    # reset by an announced step (SPEC 3.2)
        run = inflight if snap is None or "run" not in snap else set(snap["run"].tolist())     # the last announced step
        # announced steps always come with a gate (-1: all finished; SPEC 6.3): exactly one version per read
        assert not inflight or ch.get("paused_layers") is not None, "announced steps without a gate"
        cm = chal_kb.kind(ch.get("kind"))
        K = cm.fold_keys(ch["n1"])
        els, wreads, kvreads = [], {}, []
        for (L_, k) in picks:                                   # pass 1
            g = L_ % G
            x = chal.lane_x0(ch["n0"], L_) if k == 0 else int(ck[L_][k - 1])
            el = dict(lane=L_, seg=k, x_in=x, reads=[], steps={})
            for r_ in range(C):
                blocks = []
                for page, blk in cm.round_addrs(x, g, G, self.npages, 1):
                    reg, off = self.region_of(page)
                    o = off + blk * cm.RB
                    c = o // 1024
                    if reg["kind"] in meta_src:
                        src = meta_src[reg["kind"]]
                        chunk = bytes(src[1024 * c:1024 * c + 1024]) if isinstance(src, bytes) else \
                            src[1024 * c:1024 * c + 1024].cpu().numpy().tobytes()
                    else:
                        chunk = self._region_tensor(reg)[1024 * c:1024 * c + 1024].cpu().numpy().tobytes()
                    rd = dict(page=page, blk=blk, kind=reg["kind"], idx=reg["idx"], c=c, chunk=chunk)
                    if reg["kind"] in meta_src:
                        rd["o"] = o
                        mreads.append(rd)
                    if reg["kind"] == "act":
                        f_ = int(owner[c])
                        rd["owner"] = f_
                        t_, j_ = vf.fid_split(f_) if f_ >= 0 else (-1, 0)
                        if snap is not None and "act_owner" in snap:
                            # the parked step has resumed since: memory no longer holds what the challenge read here.
                            # The attribution alone fixes those bytes; the verifier computes them (filler or replay)
                            rd["chunk"] = None
                        if 0 < t_ <= self.t and t_ != ch.get("inflight"):
                            import blake3
                            rd["bind"] = dict(n=len(self.dmsg[t_]) // 32, slots=self.schedslots[(t_, j_)],
                                              R_prev=self.chainlog[t_ - 1],
                                              D=blake3.blake3(self.dmsg[t_], key=self.keys.dstep).digest(),
                                              L=self.ledlog[t_], W=self.Wlog[t_])
                    if reg["kind"] == "w":
                        wreads.setdefault(reg["idx"], []).append(rd)
                    elif reg["kind"] == "kv":
                        l, rem = divmod(o, self.layer_bytes)
                        s, within = divmod(rem, SLOT)
                        rd.update(layer=l, slot=s, sub=within // 1024)
                        if s in inflight:
                            rd["inflight"] = True
                        elif s in rset:
                            rd["reset"] = True               # filler since the step's scrub: nothing to open
                        kvreads.append((el, rd))
                    el["reads"].append(rd)
                    blocks.append(chunk[o % 1024:o % 1024 + cm.RB] if rd["chunk"] is not None else bytes(cm.RB))
                if not any(r.get("inflight") or r.get("chunk", b"") is None for r in el["reads"]):
                    x = cm.round_fold(x, blocks, K)
                    assert x == int(ck[L_][k]), "prover's own replay disagrees with its checkpoint"
                else:
                    x = int(ck[L_][k])       # a slot being written (its version fixed by the gate) or bytes not kept
            els.append(el)
        t_reads = time.time() - t0
        buf = self.lvbuf                                        # pass 2: trees
        for idx, rds in wreads.items():
            lev = self.wlev_host[idx]                           # the weights' trees, kept on the host since setup
            for rd in rds:
                c, sib = rd["c"], []
                for lv in lev[:-1]:
                    sib.append(lv[c ^ 1].tobytes() if (c ^ 1) < lv.shape[0] else None)
                    c >>= 1
                rd["path"] = sib
        nl_ = self.nled * 32 // 1024
        if snap is None:
            ledsrc = self.ledger
        elif self.prealloc:
            ledsrc = self._scratch(0, len(led_host))
            ledsrc.copy_(torch.frombuffer(bytearray(led_host), dtype=torch.uint8))
        else:
            ledsrc = torch.frombuffer(bytearray(led_host), dtype=torch.uint8).cuda()
        b3k.ext().chunk_cvs(ledsrc.data_ptr(), self.nled * 32, self.kt["led"], buf[:nl_])
        llev = b3k.gpu_levels(buf[:nl_], self.kt["led"], buf[nl_:])
        rec_lev = {}
        for el, rd in kvreads:
            s = rd["slot"]
            if rd.get("reset"):
                continue
            lc = s * 32 // 1024
            rd["ledger_chunk"] = led_host[1024 * lc:1024 * lc + 1024]
            rd["ledger_path"] = b3k.path_from_levels(llev, lc)
            if rd.get("inflight"):
                # announced steps: a finished one's slots hold its new record at every layer; the last one's below
                # paused_layers (its gate), the old content above
                rd["chunk"] = None
                if rd["layer"] < (ch["paused_layers"] if s in run else L):
                    rd["new"] = self.new_record_evidence(s, rd["layer"], rd["sub"])
                    t_n = rd["new"]["write_t"]
                    if t_n not in el["steps"]:
                        el["steps"][t_n] = self.step_open(t_n)
                elif led_host[32 * s:32 * s + 32] == bytes(32):
                    rd["old"] = dict(filler=True)
                else:
                    rd["old"] = self.old_record_evidence(s, rd["layer"], rd["sub"], snap)
                continue
            if led_host[32 * s:32 * s + 32] == bytes(32):
                continue
            if s not in rec_lev and self.prealloc:
                rec_lev[s] = self._slot_levels_host(s)
            elif s not in rec_lev:
                sc = torch.empty(L * SLOT // 1024, 8, dtype=torch.int32, device="cuda")
                b3k.ext().slot_chunks(self.kv.data_ptr(), self.layer_bytes, L, SLOT,
                                      torch.tensor([s], dtype=torch.int64, device="cuda"), self.kt["rec"], sc)
                rec_lev[s] = b3k.gpu_levels(sc, self.kt["rec"])
            rd["record_path"] = (self._path_host if self.prealloc else b3k.path_from_levels)(
                rec_lev[s], rd["layer"] * (SLOT // 1024) + rd["sub"])
            _, hid_s, req_s, pos_s, _ = self.rec_of(s)
            rd["hiddig"] = hid_s if self.kv_hiddig_from_log else self.hiddig[s].cpu().numpy().tobytes()
            rd["hdr"] = dict(req=req_s, pos=pos_s, tok=token_of(req_s, pos_s), slot=int(s))
        del rec_lev
        if mreads:                                              # meta_chain regions (uses llev, then reuses buf)
            self._meta_openings(mreads, ch, snap, led_host, llev, buf, cm)
        ncv = len(resp_bytes) // 1024                           # checkpoint openings
        b3k.ext().chunk_cvs(ck_t.data_ptr(), len(resp_bytes), self.kt["resp"], buf[:ncv])
        rlev = b3k.gpu_levels(buf[:ncv], self.kt["resp"], buf[ncv:])

        def open_ck(L_, k):
            off = (L_ * NCK + k) * 8
            c = off // 1024
            return dict(c=c, chunk=resp_bytes[1024 * c:1024 * c + 1024], path=b3k.path_from_levels(rlev, c))
        for el in els:
            el["open_in"] = None if el["seg"] == 0 else open_ck(el["lane"], el["seg"] - 1)
            el["open_out"] = open_ck(el["lane"], el["seg"])
        torch.cuda.synchronize()
        return dict(elements=els, picks=picks, seconds=time.time() - t0, seconds_reads=t_reads)

    def _meta_openings(self, mreads, ch, snap, led_host, llev, buf, cm):
        """Openings of reads in the meta_chain regions.
        led: entry chunks get their path to Λ_T (the page tail is filler: nothing to open).
        hid: the ledger chunk with the same index (32 bytes per slot in both arrays) and its path to Λ_T; for every
             slot in the read whose ledger entry is a record: (KV digest, header) of that record, so the verifier can
             recompute record = H(KV digest ‖ digest read ‖ header) and compare it with the entry."""
        last_t = self.last_t if snap is None else snap["last_t"]
        last_i = self.last_i if snap is None else snap["last_i"]
        nlc = self.led_bytes // 1024
        for rd in mreads:
            if rd["kind"] == "led" and rd["c"] < nlc:
                rd["path"] = b3k.path_from_levels(llev, rd["c"])
            elif rd["kind"] == "hid":
                s0 = rd["o"] // 32
                slots = [s for s in range(s0, s0 + cm.RB // 32) if s < self.nslots]
                if not slots:
                    continue
                c = rd["c"]
                rd["ledger_chunk"] = led_host[1024 * c:1024 * c + 1024]
                rd["ledger_path"] = b3k.path_from_levels(llev, c)
                op = {}
                for s in slots:
                    t_ = int(last_t[s])
                    if led_host[32 * s:32 * s + 32] == bytes(32) or t_ == 0:
                        continue                                # filler (or nothing the prover could open)
                    kvd_s, _, req_s, pos_s, _ = self.rec_of(s, snap)
                    op[s] = dict(kvdig=kvd_s, hdr=dict(req=req_s, pos=pos_s, tok=token_of(req_s, pos_s), slot=int(s)))
                rd["open"] = op

    def find_elements(self, ch, targets, per_target=4, seed=0):
        """(lane, segment) pairs whose round reads a byte range of a region, for tests of the rules on small regions
        (random sampling reaches a 4 MiB region about once in 10 challenges of 128 elements). targets: list of
        (kind, lo, hi), byte offsets in the region. Addresses as chal.round_addrs / chal_kb.round_addrs (contiguous
        slices), vectorized: page in slice = umulhi(m, npg), unit in page = umulhi(m, npg·units) mod units.
        Returns {target index: [(lane, segment), ...]} (up to per_target each, distinct)."""
        cm = chal_kb.kind(ch.get("kind"))
        nl, NCK, G, P = self.chal.nlanes, self.chal.S // self.chal.C, self.G, chal.PAGE
        units = P // cm.RB
        npg = self.npages // G
        ck = self.ck_of(ch).view(nl, NCK).cpu().numpy().view(np.uint64)
        u64 = np.uint64
        M32 = u64(0xffffffff)

        def mix(z):
            z = (z ^ (z >> u64(30))) * u64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> u64(27))) * u64(0x94D049BB133111EB)
            return z ^ (z >> u64(31))

        def umulhi(m, n):                                   # n < 2^32
            n = u64(n)
            return ((m >> u64(32)) * n + (((m & M32) * n) >> u64(32))) >> u64(32)

        rng = np.random.default_rng(seed)
        out = {}
        with np.errstate(over="ignore"):
            for ti, (kind, lo, hi) in enumerate(targets):
                reg = next(r for r in self.regions if r["kind"] == kind)
                gs = sorted({(reg["first"] + lo // P) // npg, (reg["first"] + (hi - 1) // P) // npg})
                hits = []
                for g in gs:
                    lanes = np.arange(g, nl, G)
                    X = np.empty((len(lanes), NCK), dtype=np.uint64)
                    X[:, 0] = mix(u64(ch["n0"]) ^ mix(lanes.astype(np.uint64) + u64(1)))
                    X[:, 1:] = ck[lanes, :NCK - 1]
                    hit = np.zeros(X.shape, dtype=bool)
                    for b in range(cm.NB):
                        m = mix(X + u64(((b + 1) * chal.GOLD) & chal.M64))
                        page = umulhi(m, npg).astype(np.int64) + g * npg
                        unit = (umulhi(m, npg * units) % u64(units)).astype(np.int64)
                        ro = (page - reg["first"]) * P + unit * cm.RB
                        hit |= (ro >= lo) & (ro < hi)
                    li, ki = np.nonzero(hit)
                    hits += [(int(lanes[a]), int(k)) for a, k in zip(li, ki)]
                if len(hits) > per_target:
                    hits = [hits[j] for j in sorted(rng.choice(len(hits), per_target, replace=False))]
                out[ti] = hits
        return out

    def private_inputs(self):
        """The proof's private inputs besides the openings: the keys (published only as a commitment) and the
        per-tensor weight digests (published only as the weights root)."""
        return dict(keys={k: getattr(self.keys, k) for k in vf.KEY_NAMES}, wdig=list(self.wdig))

    def proof_view(self):
        """What the proof works on: public record plus private inputs (verify.statement)."""
        return vf.statement(self.public(), self.private_inputs())

    def public(self):
        """What the verifier gets besides the witness's log (verify.PUBLIC_FIELDS): layout, sizes, the weights root and
        the commitment to the keys."""
        return dict(wroot=self.wroot, wnames=[n for n, _ in self.weights],
                    wbytes=[t.numel() * t.element_size() for _, t in self.weights],
                    regions=[dict(kind=r["kind"], idx=r["idx"], pages=r["pages"], first=r["first"]) for r in self.regions],
                    npages=self.npages, nslots=self.nslots, ws_chain=self.ws_chain, layer_bytes=self.layer_bytes, G=self.G,
                    S=self.chal.S, C=self.chal.C, nlanes=self.chal.nlanes, resp_bytes=self.chal.ck.numel() * 8, nled=self.nled,
                    key_commitment=vf.key_commitment({k: getattr(self.keys, k) for k in vf.KEY_NAMES}),
                    engine=dict(vf.ENGINE, max_tokens=int(self.hidden.shape[0])), filler=self.filler,
                    account_profile=self.account_profile, **({"replay": dict(self.replay)} if self.replay else {}))
