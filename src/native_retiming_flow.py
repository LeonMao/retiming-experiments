"""Build and call the in-process Boost successive-shortest-path retiming baseline."""
import argparse
import ctypes as ct
from hashlib import sha256
from itertools import chain
from pathlib import Path
import shutil
import subprocess
from time import perf_counter_ns as clock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"src/retiming_flow.cpp"
LIB = ROOT/"output/solver_comparison/retiming_flow.dll"
BOOST = ROOT/"output/independent48_source/tmp/repair_gap_v1/boost_1_85_0"


def load_backend():
    lib=ct.CDLL(str(LIB))
    solve=lib.solve_retiming_flow
    vector=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags="C_CONTIGUOUS")
    solve.argtypes=[ct.c_int,ct.c_int,vector,vector,vector,vector,vector,vector,ct.c_char_p,ct.c_int]
    solve.restype=ct.c_int

    def flow(domain,x):
        begin=clock()
        nodes,lo,hi,edges,c=domain
        lower,upper,cost=(np.asarray(a,dtype=np.int64) for a in (lo,hi,c))
        packed=np.fromiter(chain.from_iterable((u,v,slack) for (u,v),slack in edges.items()),
                           dtype=np.int64,count=3*len(edges))
        z=np.empty(len(nodes),dtype=np.int64)
        stages=np.empty(3,dtype=np.int64)
        error=ct.create_string_buffer(256)
        converted=clock()
        if solve(len(nodes),len(edges),lower,upper,cost,packed,z,stages,error,len(error)):
            raise ValueError(error.value.decode())
        y=x.copy()
        for i,u in enumerate(nodes):
            y[u]+=int(z[i])
        lifted=clock()
        return y,dict(convert_ns=converted-begin,network_ns=int(stages[0]),flow_ns=int(stages[1]),
                      flow_recovery_ns=int(stages[2]),interface_lift_ns=lifted-converted-int(stages.sum()))
    return flow,dict(library_sha256=sha256(LIB.read_bytes()).hexdigest(),source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                     adapter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),algorithm="Boost 1.85 successive shortest path",
                     compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boost",type=Path,default=BOOST)
    args=ap.parse_args()
    LIB.parent.mkdir(parents=True,exist_ok=True)
    # Apply the folder explicitly; the compiler may also see a different system Boost.
    if not (args.boost/"boost/graph/successive_shortest_path_nonnegative_weights.hpp").is_file():
        raise SystemExit("Supply the Boost 1.85 include root with --boost")
    subprocess.run([shutil.which("g++") or "g++","-O3","-std=gnu++17","-shared","-static",
                    "-I"+str(args.boost),str(SOURCE),"-o",str(LIB)],check=True)
