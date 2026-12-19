"""CPU checks for the recurring synthetic FP8 packing and normalization measurements."""
import argparse
import re

from tables import COMPILE, check_pair, literal, metric, partition


def validate(row):
    m,p = row["meta"],row["plan"]
    selected = literal("packing.py","SELECTED")
    assert set(m["kernels"]) == set(selected)
    assert p["alignment"] == (4 if p["check"] else p["sms"])
    assert len({k["stock"]["artifact_sha256"] for k in m["kernels"].values()})==1
    for op,(suffix,directory,digest) in selected.items():
        stock,special = (m["kernels"][op][k] for k in ("stock","special"))
        assert stock["original"] and not special["original"]
        assert stock["op"]==special["op"]==op and stock["symbol"].endswith(suffix)
        assert (stock["worker_compile"],stock["triton_cache_hash"],stock["cubin_sha256"])==(COMPILE,directory,digest)
        print(op,"stock",digest,"special",special["cubin_sha256"])
    jobs = {("stock",1):1, **{("special",g):g for g in p["groups"]}}
    choices = [("stock",name,g,True) for name,g in jobs] + [("stock","special",1,False)]
    for case in row["cases"]:
        n = case["rows"]
        assert sorted(c["op"] for c in case["ops"]) == sorted(selected)
        for c in case["ops"]:
            op = c["op"]
            assert c["width"]==(8192 if op=="pack" else 5120)
            assert c["input_exact"] and c["outputs_exact"] and c["prefixes_exact"]
            outputs = {"q","scale"}
            if op=="residual":
                outputs.update(("residual","normalized"))
            assert set(c["outputs_sha256"])==outputs
            assert all(re.fullmatch("[0-9a-f]{64}",digest)
                       for digest in [c["input_sha256"],*c["outputs_sha256"].values()])
            assert c["ends"] == {str(g):[b for _,b in partition(n,g,p["alignment"])] for g in p["groups"]}
            print("Rows",n,op,"width",c["width"],"exact outputs",sorted(outputs),"through",c["ends"])
            metric(c,p,jobs,choices)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",default="ncheck02")
    parser.add_argument("--timed",default="norm01")
    args = parser.parse_args()
    for data in check_pair(args.check,args.timed,"norm.py",()):
        validate(data)
