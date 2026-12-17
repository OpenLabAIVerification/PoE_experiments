"""New prefill rows, synthetic KV and nonzero BF16 hidden states. No new GPU code."""
import argparse
from pathlib import Path
import random
import sys
import time

import blake3
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "records"))
from bench import placement, Case, SEED, Staged, metadata, store
from fixture import PRESERVED

PAIRS = (("stock", "staged"), ("staged", "pieces"), ("pieces", "gated"),
         ("staged", "gated"), ("stock", "gated"))
SIZES = (4831, 8192)


def independent_check(case, headers):
    """Use CPU keyed BLAKE3 on the actual inputs. All GPU readbacks are outside timing."""
    def host(x):
        return x.view(torch.uint8).cpu().numpy()

    key = bytes(range(32))
    hidden = host(case.hidden)
    kvd, hiddig, rec = map(host, (case.kvd, case.scratch, case.rec))
    assert case.hidden.stride(0) == 5120 and headers[:, 3].min() >= 0
    assert (hidden != 0).any(axis=1).all()
    for lo in range(0, case.n, 256):
        block = host(case.kv.index_select(1, case.slots[lo:lo+256]))
        for local in range(block.shape[1]):
            i = lo + local
            k = blake3.blake3(block[:, local].tobytes(), key=key).digest()
            h = blake3.blake3(hidden[i].tobytes(), key=key).digest()
            header = headers[i].astype("<i4", copy=False).tobytes()
            d = blake3.blake3(k + h + header, key=key).digest()
            assert k == kvd[i].tobytes() and h == hiddig[i].tobytes() and d == rec[i].tobytes()
    return case.n


def run_case(kv, step, headers, op, args):
    case = Case(kv, headers, imported=False)
    ctl = case.ctl.data_ptr()
    config = {"staged": (case.n, 0), "pieces": (args.chunk, 0), "gated": (args.chunk, ctl)}

    def issue(name, check=False):
        if name == "stock":
            case.stock()
        else:
            width, ptr = config[name]
            op.stage(*case.prefix, *case.args, case.rec, case.scratch, case.kvd, ptr, width)
            if check:
                assert all(torch.equal(x, y) for x, y in zip((case.ledger, case.hid), case.original))
            case.publish(op)
        if check:
            outputs = case.rec, case.ledger, case.hid, case.kvd
            assert all(torch.equal(x, y) for x, y in zip(outputs, case.reference))
            assert case.ctl.tolist() == [0, 0, PRESERVED, 0]

    for name in config:
        case.reset()
        issue(name, check=True)
    verified = independent_check(case, headers)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()

    def timed(name):
        start.record()
        issue(name)
        stop.record()
        stop.synchronize()
        return round(start.elapsed_time(stop)*1e6)

    rng = random.Random(SEED+case.n)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        for name in ("stock", *config):
            timed(name)

    samples = []
    for _ in range(args.rounds):
        batch = []
        for a,b in rng.sample(PAIRS, len(PAIRS)):
            batch.append(dict(base=a, test=b, ns=[timed(a), timed(b), timed(b), timed(a)]))
        samples.append(batch)
    case.reset()
    issue("gated", check=True)
    print(case.n, "new rows checked against stock and CPU BLAKE3", flush=True)
    return dict(rows=case.n, step=step, gates=-(-case.n//args.chunk), verified=verified,
                stock_exact=True, premature_writes=False, abba=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=2112)
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    if args.out.exists() or args.rounds < 1 or not 1 <= args.chunk < min(SIZES):
        parser.error("need fresh output, positive rounds and multiple pieces")
    m = metadata(args.out, args.run)
    receipt, capacity, headers = placement(args.run, "prefill_new", SIZES)
    torch.manual_seed(SEED)
    op = Staged(False)
    kv = torch.randint(0, 256, (64, capacity, 2048), device="cuda", dtype=torch.uint8)
    cases = [run_case(kv, *headers[n], op, args) for n in SIZES]
    store(args.out, m, source_receipt=receipt, cases=cases, rounds=args.rounds, chunk=args.chunk,
          capacity=capacity, build=op.digest, warm_s=1, kind="prefill_new")


if __name__ == "__main__":
    main()
