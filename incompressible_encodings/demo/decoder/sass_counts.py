"""Static SASS counts of the decode, copy and read-only main loops, with their provenance: writes results/sass_counts.json.

The counting is sass.py's own (main loop = the backward branch with the most global loads and stores, rare-path blocks
excluded, opcode families, words per trip); this script only feeds it a SASS listing and adds what a row needs once the
build is gone: the per-trip count of every opcode family and of every full opcode, the sha256 of the listing and of the
cubin, and whether the listing is cuobjdump -sass of that cubin. CPU only; cuobjdump (CUDA 13.4) on PATH.

  python sass_counts.py                                   # cuobjdump -sass build/s2w.cubin
  python sass_counts.py --listing build/s2w.sass          # a saved listing (build.sh writes it next to the cubin)
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sass  # noqa: E402

KERNELS = ["s2w_decode_v2", "s2w_copy_v2", "s2w_read_v2"]
CET = datetime.timezone(datetime.timedelta(hours=1))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cuobjdump(cubin):
    return subprocess.run(["cuobjdump", "-sass", cubin], capture_output=True, text=True, check=True).stdout


def count(listing_text):
    """sass.main() and sass.functions() on the given listing instead of a fresh cuobjdump call."""
    real, argv = subprocess.run, sys.argv

    def fake(cmd, **kw):
        if list(cmd[:2]) == ["cuobjdump", "-sass"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=listing_text, stderr="")
        return real(cmd, **kw)

    subprocess.run, sys.argv = fake, [argv[0]]
    try:
        res = sass.main()
        fns = sass.functions()
    finally:
        subprocess.run, sys.argv = real, argv
    return res, fns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listing", help="a saved SASS listing (default: cuobjdump -sass of --cubin)")
    ap.add_argument("--cubin", default=os.path.join("build", "s2w.cubin"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "sass_counts.json"))
    a = ap.parse_args()

    have_cubin = os.path.exists(a.cubin)
    fresh = cuobjdump(a.cubin) if have_cubin else None
    if a.listing:
        with open(a.listing) as f:
            text = f.read()
    elif fresh is not None:
        text = fresh
    else:
        sys.exit(f"no listing given and no cubin at {a.cubin}: run build.sh first")
    res, fns = count(text)
    plain = json.loads(json.dumps(res))           # sass.py's own result, as sass.py --json writes it
    for name in KERNELS:
        body, _ = sass.loop_counts(fns[name])
        fam = collections.Counter(sass.family(sass.opcode(x)) for x in body)
        full = collections.Counter(sass.opcode(x) for x in body)
        res[name]["per_trip_by_type"] = dict(sorted(fam.items(), key=lambda kv: (-kv[1], kv[0])))
        res[name]["per_trip_by_opcode"] = dict(sorted(full.items(), key=lambda kv: (-kv[1], kv[0])))

    version = subprocess.run(["cuobjdump", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    listing_sha = hashlib.sha256(text.encode()).hexdigest()
    src = {}
    if a.listing:
        src["listing"] = dict(file=os.path.relpath(a.listing), bytes=os.path.getsize(a.listing), sha256=sha(a.listing))
    if have_cubin:
        cub = dict(file=os.path.relpath(a.cubin), bytes=os.path.getsize(a.cubin), sha256=sha(a.cubin),
                   modified_cet=datetime.datetime.fromtimestamp(os.path.getmtime(a.cubin), CET).strftime(
                       "%Y-%m-%d %H:%M:%S CET"),
                   cuobjdump_sass_sha256=hashlib.sha256(fresh.encode()).hexdigest())
        cub["listing_equals_cuobjdump_of_cubin"] = (cub["cuobjdump_sass_sha256"] == listing_sha)
        rec = os.path.join(os.path.dirname(os.path.abspath(a.cubin)), "sha256.txt")
        if os.path.exists(rec):
            with open(rec) as f:                    # "<sha256>  <path>/kernels/s2w.cu", ".../build/s2w.cubin"
                recorded = {"/".join(p.split("/")[-2:]): h for h, p in (ln.split() for ln in f if ln.strip())}
            cub["sha256_txt_of_the_build"] = recorded.get("build/s2w.cubin")
            cub["matches_sha256_txt"] = (recorded.get("build/s2w.cubin") == cub["sha256"])
            cub["kernel_source_sha256_in_sha256_txt"] = recorded.get("kernels/s2w.cu")
        src["cubin"] = cub
    prev = os.path.join(HERE, "results", "sass.json")
    if os.path.exists(prev):
        with open(prev) as f:
            src["equals_results_sass_json"] = (plain == json.load(f))
    cmd = ["python", "sass_counts.py"] + (["--listing", os.path.relpath(a.listing)] if a.listing else []) + \
          ["--cubin", os.path.relpath(a.cubin), "--out", os.path.relpath(os.path.abspath(a.out), HERE)]
    meta = dict(date_cet=datetime.datetime.now(CET).strftime("%Y-%m-%d %H:%M:%S CET"), command=" ".join(cmd),
                what="static SASS count of the main loops of s2w_decode_v2, s2w_copy_v2 and s2w_read_v2 (rare-path "
                     "blocks excluded) by sass.py; per word = per trip / words per trip; issue slots count IMAD.WIDE "
                     "and IMAD.HI twice",
                derived="from the SASS of the built cubin (cuobjdump -sass); no GPU used",
                cuobjdump=version[-2:] if version else None,
                script_sha256={"sass_counts.py": sha(os.path.abspath(__file__)),
                               "sass.py": sha(os.path.join(HERE, "sass.py"))},
                source=src)
    row = dict(meta=meta)
    row.update({k: res[k] for k in KERNELS})
    row["s2w_words_total_static"] = res["s2w_words_total_static"]
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(row, f, indent=1)
    os.replace(tmp, a.out)
    print("wrote", os.path.relpath(os.path.abspath(a.out), HERE))


if __name__ == "__main__":
    main()
