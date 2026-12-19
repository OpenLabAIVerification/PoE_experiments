"""Diagnostic clock samples for the native p2 worker. No edits to the serving tree.

Thread 0 of each CTA takes two pairs of samples around the original device
function. No atomics, additional synchronization or host copies on the
response path. Read after the final response, with the listener stopped.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "tails"))
import instrument
import responder

CAPACITY = 1536
# One row per (launch, block). The low bits of clock64 suffice for the
# subsecond interval and leave the high word available to record %smid.
MARK = r"""
constexpr unsigned answer_capacity = @CAP@;
__device__ __forceinline__ void answer_clock(u64* records, const u64* nw, unsigned side) {
  if (threadIdx.x == 0) {
    const unsigned seq = (unsigned)nw[3];
    if (seq && seq <= answer_capacity) {
      volatile u64* slot = records + 4*((seq-1)*gridDim.x + blockIdx.x) + 2*side;
      u64 ns, cycles;
      asm volatile("mov.u64 %0, %%globaltimer; mov.u64 %1, %%clock64;" : "=l"(ns), "=l"(cycles) :: "memory");
      slot[0] = ns;
      slot[1] = ((u64)smid()<<32) | (unsigned)cycles;
    }
  }
}
""".replace("@CAP@", str(CAPACITY))

READ = r"""
void answer_stall(int64_t microseconds) {
  RspState& s = rsp_state();
  TORCH_CHECK(!s.running.load() && microseconds >= 0 && microseconds <= 10000, "standalone probe only");
  s.stall_us = microseconds;
}
pybind11::bytes answer_stamps() {
  RspState& s = rsp_state();
  TORCH_CHECK(!s.running.load() && !s.failed.load(), "read samples only after the listener stops");
  TORCH_CHECK(s.seq <= answer_capacity, "answer clock capacity exceeded");
  std::string buf(size_t(s.seq)*s.blocks*4*sizeof(u64), 0);
  TORCH_CHECK(cudaStreamSynchronize(s.st)==cudaSuccess, "probe synchronize");
  TORCH_CHECK(cudaMemcpy(buf.data(), s.dbuf+8, buf.size(), cudaMemcpyDeviceToHost)==cudaSuccess, "probe download");
  return pybind11::bytes(buf);
}
std::vector<int64_t> answer_ids() {
  RspState& s = rsp_state();
  std::lock_guard<std::mutex> lk(s.log_mu);
  return s.answer_ids;
}
std::vector<int64_t> answer_resources() {
  cudaFuncAttributes a{};
  int blocks = 0;
  TORCH_CHECK(cudaFuncGetAttributes(&a, rsp_chain<1>) == cudaSuccess, "probe attributes");
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, rsp_chain<1>, 256, 0) == cudaSuccess, "probe occupancy");
  return {a.numRegs,(int64_t)a.localSizeBytes,(int64_t)a.sharedSizeBytes,blocks};
}
"""


def once(text, key, new):
    if text.count(key) != 1:
        raise ValueError(f"source mismatch at {key!r}")
    return text.replace(key, new)


def sampled(source):
    start = 'template <int MODE>\n__global__ void __launch_bounds__(512, 2) rsp_chain'
    body = '  side_chain<2, 2, true>(pt, npages, G, nlanes, S, nw[0], nw[1], qcnt, ck);'
    source = once(source, start, MARK + start)
    source = once(source, body, '  answer_clock(sink, nw, 0);\n' + body + '\n  answer_clock(sink, nw, 1);')
    source = once(source, 'struct RspState {', '''struct RspState {
  size_t blocks = 0;
  unsigned stall_us = 0;
  std::vector<int64_t> answer_ids;''')
    source = once(source, 'cudaMalloc(&p, 64) == cudaSuccess && cudaMemset(p, 0, 64)',
                  'cudaMalloc(&p, bytes) == cudaSuccess && cudaMemset(p, 0, bytes)')
    source = once(source, '  TORCH_CHECK(cudaMalloc(&p, bytes)', '''  s->blocks = nlanes / 16;
  const size_t bytes = 64 + answer_capacity * s->blocks * 4 * sizeof(u64);
  TORCH_CHECK(cudaMalloc(&p, bytes)''')
    # The p2 variant does not use the sink of the separate read-only benchmark.
    source = once(source, '(u64*)ck, (u64*)sink);', '(u64*)ck, s->dbuf + 8);')
    # A positive control only in the static microbenchmark. The live path never calls this function.
    source = once(source, '    if (rsp_launch(s)) ok = rsp_wait_done(s) && !rsp_expired(s);', '''
    if (rsp_launch(s)) {
      if (s.stall_us) usleep(s.stall_us);
      ok = rsp_wait_done(s) && !rsp_expired(s);
    }''')
    source = once(source, '    s.stages.insert', '''    s.answer_ids.push_back(cid);
    s.answer_ids.push_back(s.seq);
    s.answer_ids.push_back(c->t_begin);
    s.answer_ids.push_back(c->t_end);
    s.stages.insert''')
    return source + READ


def install():
    if responder._ext:
        raise RuntimeError("install before loading the native responder")
    original = responder.digest(True)
    instrument.install()
    host_only = responder.source

    def source(p2=False):
        if not p2:
            raise ValueError("use the two-lane responder")
        return sampled(host_only(p2))

    responder.source = source
    responder.CPP += '\npybind11::bytes answer_stamps();\nstd::vector<int64_t> answer_ids();\nstd::vector<int64_t> answer_resources();\n'
    responder.CPP += '\nvoid answer_stall(int64_t microseconds);\n'
    responder.FUNCTIONS.extend(["answer_stamps", "answer_ids", "answer_resources", "answer_stall"])
    return original


def read(blocks):
    e = responder.ext(p2=True)
    records = np.frombuffer(e.answer_stamps(), np.uint64).reshape(-1, blocks, 4)
    ids = np.asarray(e.answer_ids(), np.int64).reshape(-1, 4)
    return records, ids, np.asarray(e.answer_resources(), np.int64)


def intervals(records):
    """Check that the measured warp stayed on the same SM and return cycles, ns and SM ids."""
    start, c0, end, c1 = np.moveaxis(records, -1, 0)
    sm = c0 >> 32
    assert (sm == c1 >> 32).all()
    assert ((start > 0) & (start < end)).all()
    cycles = ((c1 - c0) & 0xffffffff).astype(np.int64)
    dt = (end - start).astype(np.int64)
    assert (dt < 1_000_000_000).all() and (cycles > 0).all()
    return cycles, dt, sm


def save(worker, out):
    records, ids, attrs = read(worker.image.ch.nlanes // 16)
    stages = np.load(out / "reply_stages.npy")
    assert len(stages) == len(ids) and np.array_equal(ids[:, 0], stages[:, 0])
    seq = ids[:, 1]
    assert np.all(np.diff(seq) > 0) and seq[0] > 0 and seq[-1] <= len(records)
    selected = records[seq-1]
    cycles, dt, sm = intervals(selected)
    assert (selected[:, :, 0] >= ids[:, 2, None]).all() and (selected[:, :, 2] <= ids[:, 3, None]).all()
    assert np.array_equal(ids[:, 3] - ids[:, 2], stages[:, 9])
    listener = instrument.read()
    with (out / "clocks.npz").open("xb") as f:
        np.savez(f, clocks=selected, ids=ids, attrs=attrs, listener=listener)
    print("Sampled", len(records), "graphs,", len(ids), "answers", attrs.tolist(), flush=True)
