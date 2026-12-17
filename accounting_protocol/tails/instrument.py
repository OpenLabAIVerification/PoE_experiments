"""Insert host timestamps in the local responder. Check every GPU source byte against the parent build."""
from pathlib import Path
import hashlib

import numpy as np

import responder

HERE = Path(__file__).resolve().parent
HEADER = HERE / "listener.h"
NAMES = ("", "gap_begin", "gap_end", "nonce", "launch", "launched", "armed", "park", "unstarted", "release",
         "drain", "running", "passed", "skip_done", "commit_wait", "handoff", "go", "done", "sent", "idle",
         "end", "start", "armed_end", "reuse")
COLUMNS = ("cid", "phase", "value", "wall", "cpu", "system", "involuntary", "voluntary", "faults", "core")
MARKER = "// ------------------------------------------------------------------------- host side"


def traced(src):
    device, host = src.split(MARKER)
    def insert(old, new):
        nonlocal host
        if host.count(old) != 1:
            raise RuntimeError(f"unmatched host trace point {old!r}")
        host = host.replace(old, new)

    insert("struct RspState {", HEADER.read_text() + "\nstruct RspState {")
    insert("  const cudaError_t e = cudaGraphLaunch", "  tail.mark(4, k);\n  const cudaError_t e = cudaGraphLaunch")
    insert("  s.launch_ns = rsp_now();", "  tail.mark(5, k);\n  s.launch_ns = rsp_now();")
    insert("  bool pending = false,", "  tail.cid = cid; tail.mark(3);\n  bool pending = false,")
    insert("s.want_idle = true; s.handoff.store(false);", "tail.mark(12, have); s.want_idle = true; s.handoff.store(false);")
    insert("      const u64 w0 = rsp_now();\n      while (!s.handoff", """      tail.mark(13); tail.mark(14);
      const u64 w0 = rsp_now();
      while (!s.handoff""")
    insert("      commit_wait += rsp_now() - w0;", "      commit_wait += rsp_now() - w0; tail.mark(15);")
    insert("    s.g[0] = 1; s.unresolved.store(true);", "    s.g[0] = 1; s.unresolved.store(true); tail.mark(6, step);")
    insert("    if (w) {\n      const u64 p0", "    tail.mark(22, w);\n    if (w) {\n      const u64 p0")
    insert("      bool run = rsp_started(s);", "      bool run = rsp_started(s); tail.mark(7, run);")
    insert("        s.released_unstarted.fetch_add(1);", "        tail.mark(8); s.released_unstarted.fetch_add(1);")
    insert("        gate = w == RSP_COMMIT_PARK", "        tail.mark(16); gate = w == RSP_COMMIT_PARK")
    insert("    if (!rsp_release(s)) return;\n    if (w &&", "    tail.mark(9); if (!rsp_release(s)) return;\n    if (w &&")
    insert("      const u64 r0 = rsp_now();", "      tail.mark(10); const u64 r0 = rsp_now();")
    insert("      rsp_note(s);\n    }\n    lk.lock();", "      rsp_note(s); tail.mark(11);\n    }\n    lk.lock();")
    insert("    t3 = rsp_now();\n    rsp_effective", "    t3 = rsp_now(); tail.mark(19);\n    rsp_effective")
    insert("  u32 resp[8];\n  volatile RspCtl", "  tail.mark(17); u32 resp[8];\n  volatile RspCtl")
    insert("  const u64 t5 = rsp_now();", "  const u64 t5 = rsp_now(); tail.mark(18);")
    insert("  unsigned char buf[64];", """  tail.enabled = true; tail.mark(21);
  tail.last = tail_snapshot(rsp_now());
  unsigned char buf[64];""")
    insert("    const ssize_t k = recv(", "    tail.poll();\n    const ssize_t k = recv(")
    insert("      rsp_nonce(s, cid,", "      tail.poll(); rsp_nonce(s, cid,")
    insert("    have = 0; need = 1;", "    tail.mark(20); tail.last = tail_snapshot(rsp_now());\n    have = 0; need = 1;")
    insert("  s.running.store(false);", "  tail.enabled = false; s.running.store(false);")
    insert("  s.th = std::thread(rsp_loop,", """  tail.n = 0; memset(tail.rows, 0, sizeof(tail.rows));
  s.th = std::thread(rsp_loop,""")
    assert "__global__" not in host and "__device__" not in host
    return device + MARKER + host


def install():
    old = responder.source
    def source(p2=False):
        return traced(old(p2))
    responder.source = source
    responder.CPP += "\nstd::vector<int64_t> rsp_tail_rows();\n"
    responder.FUNCTIONS.append("rsp_tail_rows")
    original, instrumented = [f(p2=True).split(MARKER)[0] for f in (old, source)]
    if original != instrumented:
        raise ValueError("device sources changed")
    return hashlib.sha256(original.encode()).hexdigest()


def read():
    return np.asarray(responder.ext(p2=True).rsp_tail_rows(), np.int64).reshape(-1, len(COLUMNS))


if __name__ == "__main__":
    print(install())
