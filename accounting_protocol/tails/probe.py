"""Observe host and GPU handoffs during a combined live run. Keep all raw timestamps private."""
import argparse
import contextlib
import os
import subprocess
import sys
import time

import numpy as np
import torch

import instrument
import rowmeta
import serve

HERE = instrument.HERE
PHASES = ("announce", "gated_reset", "commit_gate", "commit_image", "meta_reset", "records",
          "submit_records", "submit_root", "commit_wire")


def prime(worker, choice):
    """Exercise existing entry points with no witness and no pending work. Restore slot zero."""
    img, flags = worker.image, worker.gates._words
    torch.cuda.current_stream().synchronize()
    if flags.any():
        raise ValueError("unexpected gate state")
    if choice in ("gate", "both"):
        worker.responder.commit_gate(0)
    if choice in ("records", "both"):
        saved = [x[0].cpu() for x in (img.led, img.hid)]
        img.records(np.zeros((1, 4), dtype=np.int32), 0, img.zero)
        for data, backup in zip((img.led, img.hid), saved):
            data[0].copy_(backup)
        if any(not torch.equal(x[0].cpu(), y) for x, y in zip((img.led, img.hid), saved)):
            raise ValueError("slot restore failed")
    torch.cuda.current_stream().synchronize()
    if flags.any():
        raise ValueError("gate state changed")


def observe(base, choice):
    class Observed(base):
        @contextlib.contextmanager
        def installed(self):
            if choice != "none":
                prime(self, choice)
            calls, restore = [], []
            def trace(obj, name, label=None):
                f = getattr(obj, name)
                phase = PHASES.index(label or name)
                def measured(*args, **kwargs):
                    start, cpu = time.monotonic_ns(), time.thread_time_ns()
                    value = f(*args, **kwargs)
                    end = time.monotonic_ns()
                    calls.append((self.t + 1, phase, start, end, time.thread_time_ns() - cpu))
                    return value
                restore.append((obj, name, f))
                setattr(obj, name, measured)
            trace(self.responder, "announce")
            trace(self.image.seeds, "gated_reset")
            trace(self.responder, "commit_gate")
            trace(self.image, "commit", "commit_image")
            trace(self.image, "meta_reset")
            trace(self.image, "records")
            trace(self.image.ext, "records", "submit_records")
            trace(self.image.ext, "root", "submit_root")
            trace(self.responder, "commit", "commit_wire")
            child = subprocess.Popen([sys.executable, "-S", str(HERE / "watch.py"), str(os.getpid()),
                                      str(self.out / "scans.json")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            try:
                if child.stdout.readline() != b"ready\n":
                    raise RuntimeError("no NUMA scan counter")
                with super().installed() as live:
                    yield live
            finally:
                child.stdin.close()
                for obj, name, previous in restore:
                    setattr(obj, name, previous)
                if child.wait():
                    raise RuntimeError("scan observer failed")
            np.save(self.out / "calls.npy", np.array(calls, np.int64))
            np.save(self.out / "listener.npy", instrument.read())
    return Observed


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("--prime", choices=["none", "gate", "records", "both"], required=True)
    opt, sys.argv[1:] = p.parse_known_args()
    args = serve.args()
    if not args.combined or args.eager_modules or args.peers != 1:
        raise ValueError("requires standalone combined live serving with default CUDA loading")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    device = instrument.install()
    online.Online = observe(online.Online, opt.prime)
    orig_files, orig_meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: orig_files() + [__file__, HERE / "watch.py", instrument.HEADER]
    def metadata(script, argv, extra_files):
        m = orig_meta(__file__, ["--prime", opt.prime] + argv, extra_files + [script])
        m.update(unchanged_device_sha256=device, prime=opt.prime)
        return m
    rowmeta.meta = metadata
    serve.run(args)


if __name__ == "__main__":
    main()
