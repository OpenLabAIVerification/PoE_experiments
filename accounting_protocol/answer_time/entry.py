"""Time and optionally cover the interval before the first prefill projection.

This experiment runs only on the synchronous, large-prefill coverage worker.
The prior commit has completed. Open the existing gate 804 on the host after
all resets, only on steps without incoming KV. Close and drain the claim
before the first QKV projection. No changes to the witness or device code.
"""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
import os
import sys
import time
from time import monotonic_ns as now
from unittest.mock import patch

import numpy as np
import torch

import balance
import b3k
import combined
import cycles
import engine
import relay
import responder
import rowmeta

OPEN = r"""
// The model stream is past its last reset. A nonce can already be
// waiting for a GPU gate. Its flag and this test share the claim mutex.
bool rsp_open_prefill(int64_t t) {
  RspState& s = rsp_state();
  std::unique_lock<std::mutex> lk(s.mu);
  TORCH_CHECK(s.announced && s.step == (u64)t && !s.entry_open &&
              !s.stable_busy.load() && !s.failed.load(), "invalid prefill entry");
  s.entry_open = true;
  return s.unresolved.load();
}
"""


@contextmanager
def host_method():
    if responder._ext:
        raise RuntimeError("install before loading the native responder")
    key = "bool rsp_close_entry(int64_t t) {"
    src = cycles.once(responder.SRC, key, OPEN+key)
    cpp = responder.CPP+"\nbool rsp_open_prefill(int64_t t);\n"
    before = responder.source(True).split(cycles.instrument.MARKER)[0]
    with (patch.object(responder, "SRC", src), patch.object(responder, "CPP", cpp),
          patch.object(responder, "FUNCTIONS", responder.FUNCTIONS+["rsp_open_prefill"])):
        assert before == responder.source(True).split(cycles.instrument.MARKER)[0]
        yield


def eligible(step, so):
    if step.ni or len(step.rs) > combined.RESET_CHUNK:
        return False
    # Dispatch.preflight checks for unannounced copy/zero and speculative work.
    meta = getattr(so, "kv_connector_metadata", None)
    if (len(step.inject) or getattr(so, "has_sync_kv_loads", None) is not False
            or getattr(meta, "reqs_to_fill", None) != {} or getattr(meta, "sources", None) != {}
            or len(step.rows) != so.total_num_scheduled_tokens or len(step.rows) <= engine.BATCH):
        raise RuntimeError("unexpected path to prefill entry")
    return True


def open_entry(rsp, ptr, step):
    armed = rsp.x.rsp_open_prefill(step)
    # A nonce which already raised the flag is waiting for a real park.
    # An arrival still launching its graph rechecks the state under the mutex.
    if armed:
        b3k.ext().gate(ptr, 804)
    return armed


@contextmanager
def timing(use_entry, hold_us):
    import online
    from gemm_stop import Projections

    class Timed(online.Online):
        def _announce(self, step, sched, so):
            if (self.dispatch is None or self.entry is not None or not self.combined
                    or self.record is not None or torch.cuda.is_current_stream_capturing()):
                raise RuntimeError("expected synchronous prefill dispatch")
            use = eligible(step, so)
            start = now()
            super()._announce(step, sched, so)
            after = now()
            opened = bridge = 0
            if use and use_entry:
                # The last commit synchronized the model stream. The reset,
                # if any, is the only subsequent write to a challenged region.
                if len(step.rs):
                    self._rev[1].synchronize()
                bridge = open_entry(self.responder, self.gates._ptr, step.t)
                opened = now()
            self.record = [step.t, len(step.rs), step.ni, start, after, opened, int(bridge),
                           time.thread_time_ns()]
            if use and hold_us:
                time.sleep(hold_us/1e6)

        def finish(self):
            if self.record is not None or len(self.log) != self.pending.t:
                raise RuntimeError("missed the first projection")
            super().finish()

        @contextmanager
        def installed(self):
            self.record, self.log = None, []
            project = Projections.project

            def call(obj, out, a, b, sa, sb, gid):
                if self.record is None:
                    if gid == 804:
                        raise RuntimeError("unexpected first QKV")
                    return project(obj, out, a, b, sa, sb, gid)
                first, cpu = now(), time.thread_time_ns()
                rec = self.record
                if (gid != 804 or self.pending.t != rec[0] or self.dispatch.stream != torch.cuda.current_stream()
                        or obj.ptr != self.gates._ptr or a.shape[0] <= engine.BATCH):
                    raise RuntimeError("unexpected prefill projection")
                busy = self.responder.close_entry(rec[0]) if rec[5] else False
                closed = now()
                result = project(obj, out, a, b, sa, sb, gid)
                self.log.append(rec+[first, cpu, closed, now(), int(busy)])
                self.record = None
                return result

            with patch.object(Projections, "project", call), super().installed() as live:
                yield live
            np.save(self.out/"entry.npy", np.asarray(self.log, np.int64))

    with patch.object(online, "Online", Timed):
        yield


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--hold-us", type=int, choices=[0, 18000], default=0)
    args, rest = parser.parse_known_args()
    check = "--check-graph" in rest
    if check and (not args.open or args.hold_us) or not check and "prefill" not in rest:
        raise ValueError("use --open --check-graph or prefill only")
    if "--sampled" in rest:
        raise ValueError("no per-block probes in this comparison")
    sys.argv[1:] = rest
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    original = responder.digest(True)
    files, recheck = rowmeta.src_files, rowmeta.recheck

    def done(meta, *a, **kw):
        name = "answer_time/balance.py"
        entry = "answer_time/entry.py"+(" --open" if args.open else "")
        if args.hold_us:
            entry += f" --hold-us {args.hold_us}"
        assert name in meta["command"]
        meta["command"] = meta["command"].replace(name, entry)
        meta.update(original=original, prefill_entry=args.open, hold_us=args.hold_us)
        if not check:
            meta["admission_relay"] = "first"
        return recheck(meta, *a, **kw)

    if not check:
        relay.install("first")
    with (host_method() if args.open else nullcontext(),
          nullcontext() if check else timing(args.open, args.hold_us),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", done)):
        balance.main()


if __name__ == "__main__":
    main()
