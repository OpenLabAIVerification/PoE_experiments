"""One synthetic challenge image, private step placement, and two ways to commit."""
import ctypes as ct
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import blake3
import numpy as np
import torch

import b3k
import chal
import engine
from image import Image, N
import responder
import seedfill
from state import Step
import verify as spec

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "records"))
import staged

SEED = 19652
SOURCES = {"prefill": "p1", "decode": "d1"}
# In addition to every import, include full, partial and fragmented reset cases.
PREFILL_EXTRA = (1, 12, 45, 59, 60)
GATE = 0x7fffffff  # b3k.gate writes id + 1, the native responder's commit park word


def placements(archive, check):
    cases, seen = [], set()
    for role, name in SOURCES.items():
        run = archive / name
        public = json.loads((BASE / f"results/commit_time/{name}.json").read_bytes())
        ref = json.loads((run / "summary.json").read_bytes())
        assert ref["protocol"]["receipt"] == public["receipt"] and ref["unit"] == role
        assert ref["profile"]["kv_cache_memory_bytes"] == N*64*2048
        offsets = np.fromfile(run / "index.bin", "<u8")
        with (run / "steps.bin").open("rb") as f:
            for i, (start, end) in enumerate(zip(offsets, offsets[1:]), 1):
                step = Step.decode(i, f.read(int(end-start)))
                ni, n = step.ni, len(step.rows)
                assert [ni, n-ni, len(step.rs)] == [public["steps"][k][i-1]
                                                    for k in ("incoming", "forward", "reset_slots")]
                if check:
                    if i != (6 if role == "prefill" else 2721):
                        continue
                    # Remap a reduced fixture. Exercise integral and irregular BLAKE3 sizes.
                    step.inject = np.array([[1, 0, 40]], np.int32) if ni else step.inject
                    step.rows = np.concatenate((step.rows[:step.ni], step.rows[ni:ni+24]))
                    step.rows[:,3] = np.arange(16, 16+len(step.rows))
                    step.rs = np.array([3,5,6,9,10], np.int32)
                elif not ni:
                    if role=="prefill" and i not in PREFILL_EXTRA:
                        continue
                    if role=="decode" and not len(step.rs):
                        if n in seen:
                            continue
                        seen.add(n)
                sl = step.rows[:,3]
                assert sl.min() >= 0 and sl.max() < (1024 if check else N)
                assert len(np.unique(sl)) == len(sl) and not np.intersect1d(sl,step.rs).size
                if len(step.rs):
                    np.testing.assert_array_equal(units(step.rs),seedfill.units(step.rs))
                step.records = b""
                cases.append((role, i, step))
    return cases


def units(rs):
    width = seedfill.PER_BLOCK
    cut = np.flatnonzero((np.diff(rs)!=1) | ((rs[1:] % width)==0))+1
    lo = np.concatenate((rs[:1],rs[cut]))
    hi = np.concatenate((rs[cut-1],rs[-1:]))+1
    return np.column_stack((lo//width,lo,hi))


class Fixture(Image):
    """Reuse the actual stock commit, bf512 metadata reset, and Python challenge."""
    def __init__(self, check, capacity):
        torch.manual_seed(SEED)
        self.slot_count = ns = 1024 if check else N
        self.chunk = 8 if check else 2112
        self.keys = {k: spec.derive(bytes(range(32)), k) for k in spec.KEY_NAMES}
        self.kp = dict(keys=self.keys)
        self.kt = {k: b3k.key_tensor(v) for k,v in self.keys.items()}
        self.prev = spec.derive(self.keys["chain"], "genesis")
        self.ext, self.op = b3k.ext(), staged.Staged()
        self.kv = torch.randint(256, (64,ns,2048), dtype=torch.uint8, device="cuda")
        self.public = dict(layer_bytes=ns*2048)
        self.zero = torch.zeros((1,5120), dtype=torch.bfloat16, device="cuda")
        self.rec = torch.empty((capacity,8), dtype=torch.int32, device="cuda")
        self.kvd = torch.empty_like(self.rec)
        self.extra = torch.empty_like(self.rec)
        self.rec_host = torch.empty((capacity+2,8), dtype=torch.int32, pin_memory=True)
        self.hdr = [torch.empty(capacity, dtype=d, device="cuda") for d in
                    (torch.int32,torch.int64,torch.int32,torch.int64)]
        self.hdr_host = [torch.empty_like(x, device="cpu", pin_memory=True) for x in self.hdr]
        self._mev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        # The reduced check pads each array to a whole challenge page.
        self.meta = [torch.randint(1<<28, (max(ns,chal.PAGE//32),8), dtype=torch.int32,
                                   device="cuda") for _ in range(2)]
        self.led, self.hid = (x[:ns] for x in self.meta)
        self.original = [x.clone() for x in (self.led,self.hid)]
        self.seeds = seedfill.SeedFiller(self.kv,self.hid).bind(bytes(range(32)),torch.empty(32768,device="cuda",dtype=torch.uint8))
        self.ld_scratch = b3k.root_scratch(self.led.nbytes)
        self.ld_root = torch.empty(8, dtype=torch.int32, device="cuda")
        # Focus the real native responder on the changing regions. It challenges
        # all ledger and hidden pages, plus enough KV to make 16 equal slices.
        pages = [x.data_ptr()+a for x in self.meta for a in range(0,x.nbytes,chal.PAGE)]
        pages.extend(self.kv.data_ptr()+k*chal.PAGE for k in range(16-len(pages)))
        self.ch = chal.Challenge(torch.tensor(pages,dtype=torch.int64,device="cuda"),
                                 G=16, nlanes=256 if check else 4224, S=24 if check else 600, C=1, contig=1)
        self.ch_scratch = b3k.root_scratch(self.ch.ck.nbytes)
        self.response = torch.empty_like(self.ld_root)
        self.response_host = torch.empty_like(self.response, device="cpu", pin_memory=True)
        self.stream = torch.cuda.Stream(priority=-1)
        self.ctl = torch.zeros(4,dtype=torch.int32,pin_memory=True)
        self.words = self.ctl.numpy()
        torch.cuda.synchronize()
        self.rsp = responder.Responder.for_image(self,SimpleNamespace(_ptr=self.ctl.data_ptr()),p2=True)

    def restore(self):
        for x,y in zip((self.led,self.hid),self.original):
            x.copy_(y)
        self.rec.zero_()
        self.kvd.zero_()
        self.extra.zero_()
        torch.cuda.current_stream().synchronize()

    def reference(self, step):
        self.hidden = torch.randn((len(step.rows)-step.ni,5120),dtype=torch.bfloat16, device="cuda")
        self.restore()
        self.expected_root = self.commit(step,self.hidden)
        self.expected_rec = step.records
        self.expected = [x.clone() for x in self.outputs(step)]
        assert self.expected_root == blake3.blake3(self.led.cpu().numpy().tobytes(),key=self.keys["led"]).digest()
        # Independent CPU spot checks include both sides of the import/new split.
        indices = sorted({0,len(step.rows)-1,step.ni,max(0,step.ni-1)})
        for j in indices:
            q,p,t,s = map(int,step.rows[j])
            h = self.zero[0] if j < step.ni else self.hidden[j-step.ni]
            ref = b3k.record_ref(self.keys["rec"],self.kv[:,s].contiguous().cpu().numpy().tobytes(),
                                 h.view(torch.uint8).cpu().numpy().tobytes(),q,p,t,s)
            assert ref == step.records[j*32:(j+1)*32]
        return len(indices)

    def outputs(self, step):
        n = len(step.rows)
        return self.led,self.hid,self.rec[:n],self.kvd[:n]

    def verify_outputs(self, step, root, chain):
        assert self.words.tolist() == [0,0,step.t,0]
        assert step.records == self.expected_rec and root == self.expected_root
        assert chain == step.commit(self.kp,self.prev,self.expected_root)
        assert all(torch.equal(x,y) for x,y in zip(self.outputs(step), self.expected))

    def batch_reset(self, rs):
        """One indexed ledger clear, with the original bf512 hidden reset kernel."""
        if not len(rs):
            return
        f = self.seeds
        f._valid(rs, self.slot_count)
        # Reuse the slot-list buffers, charging the upload here even though
        # real KV resets leave this same list on device. The position column
        # is free after hashing and wide enough for a 64-bit index.
        f._upload(0, f.ids_host, f.ids, rs)
        assert len(rs) <= len(self.hdr[1])
        idx = self.hdr[1][:len(rs)]
        idx.copy_(f.ids[:len(rs)])
        self.led.index_fill_(0, idx, 0)
        # The same (block,lo,hi) list as seedfill.units, built in bulk.
        u = units(rs)
        f._upload(1, f.units_host, f.units, u)
        f._check(f.lib.live_fill(2, self.hid.data_ptr(), f.units.data_ptr(), len(u), 0,
                                 ct.byref(f.keys["hid"]), torch.cuda.current_stream().cuda_stream))

    def stage(self, step, probe=None):
        """All checkpoints before publication expose the same precommit image."""
        rows, ni = step.rows, step.ni
        n = len(rows)
        if probe:
            probe("entry")
        self.ext.gate(self.ctl.data_ptr(), GATE)
        for i,(gpu,cpu) in enumerate(zip(self.hdr,self.hdr_host)):
            cpu.numpy()[:n] = rows[:,i]
            gpu[:n].copy_(cpu[:n],non_blocking=True)
        for a,b,h in ((0,ni,self.zero.expand(ni,-1)), (ni,n,self.hidden)):
            if a < b:
                q,p,t,s = [x[a:b] for x in self.hdr]
                self.op.stage(self.kv.data_ptr(),self.public["layer_bytes"],h,t,p,s,q,self.kt["rec"],
                              self.rec[a:b],self.extra[a:b],self.kvd[a:b],self.ctl.data_ptr(),self.chunk)
        # Copying the records does not change the challenged arrays. For whole
        # chunks compute D_t here too, using the existing GPU keyed BLAKE3 root.
        device_digest = n >= 64 and n % 32 == 0
        if device_digest:
            self.ext.root(self.rec.data_ptr(),n*32,self.kt["dstep"],self.ld_scratch,self.ld_root)
            self.rec_host[n+1].copy_(self.ld_root,non_blocking=True)
        self.rec_host[:n].copy_(self.rec[:n],non_blocking=True)
        if probe:
            probe("final")
        # The sole operation that can advance word 2. A late nonce must now wait
        # for the matching commitment frame before reading either array.
        self.rsp.commit_gate(step.t)
        self._mev[0].record()
        self.batch_reset(step.rs)
        self._mev[1].record()
        self.op.publish(self.hdr[3][:n], self.rec[:n],self.extra[:n],self.led,self.hid)
        self.ext.root(self.led.data_ptr(),self.led.nbytes,self.kt["led"],self.ld_scratch,self.ld_root)
        self.rec_host[n].copy_(self.ld_root,non_blocking=True)
        torch.cuda.current_stream().synchronize()
        out = self.rec_host.numpy()
        root = out[n].tobytes()
        step.records = out[:n].tobytes()
        if device_digest:
            events = spec.events_hash(self.kp,dict(release=step.release,bind=step.bind,inject=step.inject))
            chain = spec.chain_value(self.kp,self.prev,step.t,n,out[n+1].tobytes(),root,spec.stair_hash(self.kp,[]),events)
        else:
            chain = step.commit(self.kp,self.prev,root)
        return root,chain

    def stock(self, step):
        self.rsp.commit_gate(step.t)
        root = self.commit(step,self.hidden)
        return root,step.commit(self.kp,self.prev,root)
