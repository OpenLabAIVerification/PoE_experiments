"""Instruction mix of the built kernels (cuobjdump -sass of build/k_<tag>/*.so), no GPU needed.

For every kernel: registers, stack and spill bytes (cuobjdump -res-usage), and every loop (a backward branch) with its
instruction count by mnemonic. For k_tput<OP>: SASS instructions per operation in the main loop. For k_rand<128, OPK>:
the work loop (per 4 or 8 operations) and the per-iteration body outside it (loads, addresses, fold).
Writes results/sass.json and prints a summary.

  python sass.py
"""
import collections
import glob
import json
import os
import re
import subprocess
import sys

import nvc

UNR = {"OpIMAD": 8, "OpIMADW": 8, "OpMUL64LO": 8, "OpMUL64HI": 8, "OpMUL64FULL": 4, "OpLOP3": 8, "OpIADD3": 8,
       "OpSHF": 8, "OpPRMT": 8, "OpMONT": 2, "OpGOLD": 2, "OpM61": 2, "OpMIX": 8}
NAME = dict(zip(["OpIMAD", "OpIMADW", "OpMUL64LO", "OpMUL64HI", "OpMUL64FULL", "OpLOP3", "OpIADD3", "OpSHF", "OpPRMT",
                 "OpMONT", "OpGOLD", "OpM61", "OpMIX"], nvc.OPS))
INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")


def demangle(names):
    p = subprocess.run(["cu++filt"], input="\n".join(names), capture_output=True, text=True)
    return p.stdout.strip().split("\n")


def parse(so):
    txt = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True, check=True).stdout
    funcs, cur = {}, None
    for line in txt.split("\n"):
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is None:
            continue
        m = INS.search(line)
        if m:
            addr = int(m.group(1), 16)
            ins = m.group(2).strip()
            ins = re.sub(r"^@!?U?P[T0-9]+\s+", "", ins)
            funcs[cur].append((addr, ins))
    return funcs


def mnem(ins):
    return ins.split()[0]


def loops(code):
    """Backward branches: (start address, end address) of each loop."""
    out = []
    for addr, ins in code:
        if mnem(ins).startswith("BRA"):
            t = re.search(r"0x([0-9a-f]+)", ins)
            if t:
                tgt = int(t.group(1), 16)
                if tgt <= addr:
                    out.append((tgt, addr))
    return out


def count(code, a0, a1, exclude=()):
    c = collections.Counter()
    for addr, ins in code:
        if a0 <= addr <= a1 and not any(e0 <= addr <= e1 for e0, e1 in exclude):
            c[mnem(ins)] += 1
    return c


def res_usage(so):
    txt = subprocess.run(["cuobjdump", "-res-usage", so], capture_output=True, text=True, check=True).stdout
    out, cur = {}, None
    for line in txt.split("\n"):
        m = re.search(r"Function (\S+):", line)
        if m:
            cur = m.group(1)
            continue
        if cur and "REG:" in line:
            d = dict(re.findall(r"(\w+):(\d+)", line))
            out[cur] = {k: int(v) for k, v in d.items()}
    return out


def main():
    bdir = nvc.build_dir()
    so = sorted(glob.glob(os.path.join(bdir, "*.so")))
    if not so:
        sys.exit(f"no built extension in {bdir}")
    so = so[0]
    funcs = parse(so)
    res = res_usage(so)
    names = list(funcs)
    dem = dict(zip(names, demangle(names)))
    import hashlib
    report = dict(so=nvc.rel(so), kernels_cu_sha256=hashlib.sha256(open(nvc.KSRC, "rb").read()).hexdigest(), kernels={})
    print(f"{'kernel':48s} {'regs':>4s} {'stack':>5s}  loops (instructions)")
    for f in names:
        code = funcs[f]
        lp = [(a, b) for a, b in loops(code) if b > a]          # drop the BRA-to-self after EXIT
        entry = dict(demangled=dem[f], resources=res.get(f), n_instr=len(code),
                     loops=[dict(start=a, end=b, n=len([1 for x, _ in code if a <= x <= b]),
                                 mnemonics=dict(count(code, a, b).most_common())) for a, b in lp])
        d = dem[f]
        m = re.match(r"void k_tput<(\w+), \(int\)4, \(int\)(\d+)>", d)
        if m:
            op = m.group(1)
            big = max(entry["loops"], key=lambda L: L["n"])
            ops_per_iter = 4 * int(m.group(2)) * 2
            entry["op"] = NAME[op]
            entry["ops_per_loop_iteration"] = ops_per_iter
            entry["instr_per_op"] = big["n"] / ops_per_iter
            entry["mnemonics_per_op"] = {k: round(v / ops_per_iter, 3) for k, v in big["mnemonics"].items()}
        m = re.match(r"void k_rand<\(int\)(\d+), \(int\)(\d+), \(bool\)(\d)>", d)
        if m and entry["loops"]:
            # outer loop = the largest; inner loops inside it = the work loops
            outer = max(entry["loops"], key=lambda L: L["end"] - L["start"])
            inner = [L for L in entry["loops"] if L is not outer and outer["start"] <= L["start"] and L["end"] <= outer["end"]]
            body = count(code, outer["start"], outer["end"], exclude=[(L["start"], L["end"]) for L in inner])
            entry["outer_body_excl_work_loops"] = dict(n=sum(body.values()), mnemonics=dict(body.most_common()))
            entry["work_loops"] = inner
        r = res.get(f) or {}
        print(f"{d[:48]:48s} {r.get('REG', '?'):>4} {r.get('STACK', '?'):>5}  " +
              ", ".join(f"{L['n']}" for L in entry["loops"]))
        if "instr_per_op" in entry:
            top = ", ".join(f"{k} {v:g}" for k, v in sorted(entry["mnemonics_per_op"].items(), key=lambda kv: -kv[1])[:8])
            print(f"    {entry['op']}: {entry['instr_per_op']:.3f} SASS instructions per op in the main loop: {top}")
        if "outer_body_excl_work_loops" in entry:
            ob = entry["outer_body_excl_work_loops"]
            print(f"    per-iteration body outside the work loops: {ob['n']} instructions: " +
                  ", ".join(f"{k} {v}" for k, v in list(ob["mnemonics"].items())[:10]))
            for L in entry["work_loops"]:
                print(f"    work loop: {L['n']} instructions: " + ", ".join(f"{k} {v}" for k, v in list(L["mnemonics"].items())[:10]))
        report["kernels"][d] = entry
    nvc.write("sass.json", report)


if __name__ == "__main__":
    main()
