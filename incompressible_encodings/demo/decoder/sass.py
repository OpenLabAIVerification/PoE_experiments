"""Static SASS count of the decode path (build/s2w.cubin, cuobjdump): instructions per word by type.

The main loop of s2w_{decode,copy,read}_v2 may be unrolled by the compiler; words per trip = 2 per 16-byte load in the loop body.
The rare-path blocks (exact recomputation, taken with probability ~1e-6 per word) are excluded: they are the regions
skipped by forward conditional branches of more than MIN_SKIP instructions inside the loop. The word kernel s2w_words
(mode 0 = one word, fast path + fallback) gives a second, loop-free count of the per-word decode work.
Usage: python sass.py [--json results/sass.json]"""
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CUBIN = os.path.join(HERE, "build", "s2w.cubin")
MIN_SKIP = 120


def functions():
    out = subprocess.run(["cuobjdump", "-sass", CUBIN], capture_output=True, text=True,
                         check=True).stdout
    fns, cur = {}, None
    for line in out.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1)
            fns[cur] = []
            continue
        m = re.match(r"\s+/\*([0-9a-f]+)\*/\s+(.*?)\s*;?\s*(/\*.*)?$", line)
        if m and cur:
            ins = m.group(2).strip().rstrip(";").strip()
            fns[cur].append((int(m.group(1), 16), ins))
    return fns


def opcode(ins):
    s = re.sub(r"^@!?U?P\w+\s+", "", ins)
    op = s.split()[0]
    return op


def family(op):
    """Group opcodes: keep the base and the modifiers that change cost (WIDE, HI, X)."""
    parts = op.split(".")
    base = parts[0]
    keep = [p for p in parts[1:] if p in ("WIDE", "HI", "X", "MOV", "IADD", "SHL", "W")]
    return ".".join([base] + keep)


def branch_target(ins):
    m = re.search(r"BRA\s+(?:[!]?P\d+,\s*)?(?:`?\(?\.?L?_?x?_?\d*\)?)?\s*(0x[0-9a-f]+)", ins)
    return int(m.group(1), 16) if m else None


def loop_counts(code):
    addr = {a: i for i, (a, _) in enumerate(code)}
    # main loop: backward branch whose body contains the most STG/LDG
    best = None
    for i, (a, ins) in enumerate(code):
        if "BRA" in ins:
            t = branch_target(ins)
            if t is not None and t < a and t in addr:
                j = addr[t]
                mem = sum(1 for _, x in code[j:i + 1] if "LDG" in x or "STG" in x)
                if best is None or mem > best[2]:
                    best = (j, i, mem)
    j0, j1, _ = best
    skip = set()
    for i in range(j0, j1 + 1):
        a, ins = code[i]
        if "BRA" in ins and ins.startswith("@"):
            t = branch_target(ins)
            if t is not None and t > a and t in addr and addr[t] - i > MIN_SKIP and addr[t] <= j1:
                skip.update(range(i + 1, addr[t]))
    body = [code[i][1] for i in range(j0, j1 + 1) if i not in skip]
    words = sum(2 if ".128" in x else 1 for x in body if "LDG" in x)      # each 16-byte load = 2 words
    return body, (j0, j1, len(skip), words)


def hist(body, per):
    c = collections.Counter(family(opcode(x)) for x in body)
    return {k: v / per for k, v in sorted(c.items(), key=lambda kv: -kv[1])}, len(body) / per


def main():
    fns = functions()
    res = {}
    for name in ["s2w_decode_v2", "s2w_copy_v2", "s2w_read_v2"]:
        body, (j0, j1, nskip, words) = loop_counts(fns[name])
        h, tot = hist(body, words)
        slots = sum(v * (2 if (k.startswith("IMAD.WIDE") or k.startswith("IMAD.HI")) else 1) for k, v in h.items())
        res[name] = dict(loop_instr=len(body), loop_lines=[j0, j1], rare_path_instr_excluded=nskip, words_per_trip=words,
                         issue_slots_per_word=slots,
                         per_word_total=tot, per_byte_total=tot / 8, per_word_by_type=h)
    # loop-free count: s2w_words, region between the input loads and the output store on the fast path
    code = fns["s2w_words"]
    res["s2w_words_total_static"] = len(code)
    dec = res["s2w_decode_v2"]
    cp = res["s2w_copy_v2"]
    dec["per_word_minus_copy_loop"] = dec["per_word_total"] - cp["per_word_total"]
    alu_like = ("LOP3", "IADD3", "SHF", "SEL", "ISETP", "PRMT", "PLOP3", "LEA", "VIADD", "IADD3.X", "SHF.W")
    print(f"{'kernel':18s} instr/word  instr/byte  (main loop, rare path excluded)")
    for k in ["s2w_decode_v2", "s2w_copy_v2", "s2w_read_v2"]:
        r = res[k]
        print(f"{k:18s} {r['per_word_total']:9.2f}  {r['per_byte_total']:9.3f}   loop {r['loop_instr']} instr / "
              f"{r['words_per_trip']} words, {r['rare_path_instr_excluded']} rare-path instr excluded; "
              f"slots/word (IMAD.WIDE, IMAD.HI = 2) {r['issue_slots_per_word']:.2f}")
    print("decode per word by type:")
    for k, v in dec["per_word_by_type"].items():
        print(f"   {k:22s} {v:6.2f}")
    if len(sys.argv) > 2 and sys.argv[1] == "--json":
        with open(sys.argv[2], "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", sys.argv[2])
    return res


if __name__ == "__main__":
    main()
