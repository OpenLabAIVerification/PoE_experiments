"""Reduced memcheck for both staging builds, strides, uneven chunks, padding and publication."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fixture import Case, SEED, metadata, store
from staged import Staged


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    out = p.parse_args().out
    m = metadata(out, check=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    kv = torch.randint(0,256,(64,128,2048),dtype=torch.uint8,device="cuda")
    headers = rng.integers(1<<16,size=(39,4),dtype=np.int32)
    headers[:,3] = rng.permutation(128)[:39]
    headers[3,3] = -1
    checks = []
    for imported in (True,False):
        case = Case(kv,headers,imported)
        for db in (False,True):
            op = Staged(db)
            case.validate(op,16,numbered=False,final_gate=False)
            case.validate(op,16,numbered=False)
            park = case.validate(op,16,delay_us=0)
            assert park["gate"] > 0
            checks.append(dict(imported=imported,db=db,build=op.digest,park=park))
    store(out,m,nrows=len(headers),checks=checks,match=True)
    print("Both builds matched stock on imported and new records, before and after a park")
