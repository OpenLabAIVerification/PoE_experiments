"""Repeat the decode test with two extra host observations for each park.

The largest gap between host polls and the sender's thread CPU time are
diagnostics. Neither quantity is subtracted from the request-to-park wait.
"""
from unittest.mock import patch

import numpy as np

from common import require
import replay
import row_loop


def sender_source(src):
    def replace(src, old, new):
        require(src.count(old)==1, "unexpected host sender source")
        return src.replace(old,new)

    src = replace(src, "events + 6*i;", "events + 8*i;")
    src = replace(src, 'extern "C" int series(', """static int64_t cpu_ns() {
    timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return int64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}

extern "C" int series(""")
    src = replace(src, "int64_t request = now_ns();", """int64_t cpu = cpu_ns();
            int64_t request = now_ns();
            int64_t last = request, largest = 0;""")
    src = replace(src, "if (done.load()) break;", """int64_t sample = now_ns();
                if (sample-last > largest) largest = sample-last;
                last = sample;
                if (done.load()) break;""")
    return replace(src, "row[1] = parked-request;", """row[1] = parked-request;
                row[6] = largest > parked-last ? largest : parked-last;
                row[7] = cpu_ns()-cpu;""")


def observed(self, delays, hold):
    delays = np.ascontiguousarray(delays,dtype=np.int64)
    require(delays.ndim==1 and min(delays)>=0 and hold>0,"invalid request sequence")
    events = np.full((len(delays),8),-1,dtype=np.int64)
    self.ctl[2:] = 0
    row_loop.call(self.lib.series,self.graph,delays.ctypes.data,len(delays),hold,events.ctypes.data)
    require(not self.ctl[0] and not self.ctl[1],"uncleared request")
    return events.tolist()


if __name__=="__main__":
    src = sender_source(row_loop.source())
    with patch.object(row_loop,"source",lambda:src), patch.object(row_loop.Projection,"series",observed), \
            patch.object(row_loop,"FILES",[*row_loop.FILES,replay.HERE/"replay.py"]):
        # Record the wrapper as the entry point so its invocation and hash
        # are included alongside the original replay harness.
        with patch.object(replay,"__file__",__file__):
            replay.main()
