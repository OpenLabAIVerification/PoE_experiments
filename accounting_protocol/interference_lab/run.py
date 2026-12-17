"""Start the steady victim, run balanced aggressor blocks, then release the victim."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from protocol import SOURCES, finish, guard, plan, save, stamp


def check_node():
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
    ).strip()
    print("Preflight GPU processes:", listing or "none", flush=True)
    if listing:
        raise SystemExit("busy node, do not start an interference run")
    guard()


def launch(device, worker, *args):
    def forward(stdout):
        for line in stdout:
            print(line, end="", flush=True)

    guard()
    start = stamp()
    p = subprocess.Popen(["live/job.sh", device, "python", f"interference_lab/{worker}.py", *args],
                         start_new_session=True, stdout=subprocess.PIPE, text=True)
    first = p.stdout.readline().strip()
    event = finish(start)
    print(first, flush=True)
    if not first.startswith("job "):
        p.wait()
        raise RuntimeError("job launcher failed, see its output")
    threading.Thread(target=forward, args=(p.stdout,), daemon=True).start()
    return p, dict(event, job_id=first.split()[1])


def abort(p):
    # Only the process group created by this driver.
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=10)


def run(out, blocks, gap):
    victim, start = launch(os.environ["GPU_A"], "victim")
    jobs = []
    try:
        until = time.monotonic() + 180
        while not (out / "ready").exists():
            if victim.poll() is not None or time.monotonic() > until:
                raise RuntimeError("victim startup failed or hung")
            time.sleep(.1)
        time.sleep(gap)
        for r in range(1, len(blocks) + 1):
            p, event = launch(os.environ["GPU_C"], "aggressor", str(r))
            try:
                while p.poll() is None:
                    if victim.poll() is not None or time.time() - (out / "heartbeat").stat().st_mtime > 120:
                        raise RuntimeError("victim stopped or hung")
                    progress = out / "aggressor.jsonl"
                    last = progress.stat().st_mtime if progress.exists() else event["wall_ns"] / 1e9
                    if time.time() - last > 600:
                        raise RuntimeError("aggressor made no progress")
                    time.sleep(.5)
                if p.returncode:
                    raise RuntimeError(f"aggressor failed, exit {p.returncode}")
            finally:
                abort(p)
            meta = json.loads((out / f"board-c-{r}.json").read_text())
            if meta["job_id"] != event["job_id"]:
                raise RuntimeError("job id mismatch")
            jobs.append(dict(meta=meta, start=event))
            time.sleep(gap)
    finally:
        (out / "stop").touch()
        try:
            victim.wait(timeout=120)
        finally:
            abort(victim)
    if victim.returncode:
        raise RuntimeError(f"victim failed, exit {victim.returncode}")
    return dict(victim_start=start, jobs=jobs)


def hashes():
    return {path: sha256(Path(path).read_bytes()).hexdigest() for path in SOURCES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--gap", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=19507)
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument("--repeat-tail", action="store_true",
                       help="remeasure the trials with potential overlap in the grid's last block")
    focus.add_argument("--commit-calls", action="store_true",
                       help="also time pinned D2H and end-of-commit memory queries on the focused subset")
    focus.add_argument("--remaining", action="store_true",
                       help="time the commit calls in cases omitted by the focused subset")
    focus.add_argument("--allocations", action="store_true",
                       help="probe uncached torch allocation, release and pinned-pointer checks")
    args = parser.parse_args()
    commit_calls = args.commit_calls or args.remaining
    if args.rounds < 1 or args.gap <= 0:
        parser.error("use positive rounds and idle gaps")
    a, c = os.environ["GPU_A"], os.environ["GPU_C"]
    if not (a.isdecimal() and c.isdecimal() and int(a) != int(c)):
        parser.error("set GPU_A and GPU_C to different board indices")
    os.umask(0o077)
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        parser.error("use at least two CPUs")
    os.environ["VICTIM_CPU"] = str(allowed[3 * len(allowed) // 4])
    out = args.out.resolve()
    if not out.is_relative_to(Path(os.environ["POE_SCRATCH"]).resolve()) or out.exists():
        parser.error("use a new run directory under POE_SCRATCH")
    os.environ["INTERFERENCE_RUN"] = str(out)
    check_node()
    out.mkdir(parents=True)
    blocks = plan(args.seed, args.rounds, commit_calls, args.repeat_tail, args.remaining, args.allocations)
    command = (f'python interference_lab/run.py "$RUN" --seed {args.seed} '
               f'--rounds {args.rounds} --gap {args.gap}')
    if args.commit_calls:
        command += " --commit-calls"
    if args.repeat_tail:
        command += " --repeat-tail"
    if args.remaining:
        command += " --remaining"
    if args.allocations:
        command += " --allocations"
    row = dict(command=command, script_sha256=hashes(), seed=args.seed, gap_s=args.gap,
               commit_calls=commit_calls, repeat_tail=args.repeat_tail, remaining=args.remaining,
               allocations=args.allocations, blocks=blocks, preflight_processes=0)
    save(out / "plan.json", row)
    jobs = run(out, blocks, args.gap)
    save(out / "run.json", dict(row, **jobs, script_sha256_end=hashes()))


if __name__ == "__main__":
    main()
