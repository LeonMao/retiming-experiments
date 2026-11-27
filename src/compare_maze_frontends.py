"""Time four front-end/arm combinations on the two Suite A Maze domains.

Compile with g++ -O3 -std=gnu++17 -shared -static src/retiming_frontend.cpp
-o output/solver_comparison/retiming_frontend.dll. Set numerical thread counts
to one and run with --output NEW.json. All methods use HiGHS presolve on.
"""
import argparse
import ctypes as ct
from functools import partial
import gc
from itertools import permutations
import json
import os
from pathlib import Path
from time import perf_counter_ns as clock
from unittest.mock import patch

import numpy as np

from compare_retiming_solvers import ROOT, THREADS, Capacities, digest, load_cases, ref, require, solve, suffix_sol


def loader(dll):
    fn=ct.CDLL(str(dll)).reduce_retiming
    arr=np.ctypeslib.ndpointer(dtype=np.int64,ndim=1,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_int]*4+[arr]*10
    fn.restype=ct.c_int

    def build(m,arm):
        start=clock()
        x,lo,hi,c=(np.asarray(m[k],dtype=np.int64) for k in ("x","lo","hi","c"))
        allowed=np.asarray(sorted(m["A"]),dtype=np.int64)
        arcs=np.asarray(m["arcs"],dtype=np.int64).reshape(-1)
        nrows=len(m["arcs"])
        variables=np.empty(4*len(allowed),dtype=np.int64)
        edges=np.empty(3*nrows,dtype=np.int64)
        counts=np.zeros(2,dtype=np.int64)
        times=np.empty(3,dtype=np.int64)
        packed=clock()
        status=fn(len(x),len(allowed),nrows,arm=="ULB",x,lo,hi,c,allowed,arcs,variables,edges,counts,times)
        require(status==0,"native reducer")
        vv=variables[:counts[0]*4].reshape(-1,4)
        nodes,lower,upper,cost=(v.tolist() for v in vv.T)
        rows={(u,v):s for u,v,s in edges[:counts[1]*3].reshape(-1,3).tolist()}
        domain=nodes,lower,upper,rows,cost
        end=clock()
        return domain,dict(pack_ns=packed-start,compact_ns=int(times[0]),capacities_ns=int(times[1]),
                           selection_ns=int(times[2]),interface_ns=end-packed-int(times.sum()),build_ns=end-start)
    return build


def measured(case,arm,build):
    m,routes,delayed,_=case
    start=clock()
    domain,stages=build(m,arm)
    y,_=ref.solve_lp(domain,m["x"])
    valid=clock()
    sol=suffix_sol(m,y,routes,delayed)
    end=clock()
    return dict(arm=arm,sol=sol,cols=len(domain[0]),rows=len(domain[3]),total_ns=end-start,
                lp_ns=valid-start-stages["build_ns"],validate_ns=end-valid,**stages)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    require(not args.output.exists() and all(os.getenv(k)=="1" for k in THREADS),"fresh output and one thread")
    inputs,gold,hashes=load_cases()
    lib=ROOT/"output/solver_comparison/retiming_frontend.dll"
    build=loader(lib)
    keys=[("A","maze_11"),("A","maze_12")]
    for key in keys:
        model=inputs[key][0]
        caps=Capacities(ref.compact(model))
        for arm in ("B-sign","ULB"):
            domain,_=build(model,arm)
            reference=caps.domain(arm)
            require(domain==reference and list(domain[3])==list(reference[3]),"LP and row order")
    configs=[(engine,arm) for engine in ("Python","C++") for arm in ("B-sign","ULB")]
    orders=list(permutations(configs))
    records=[]
    with patch.object(ref,"linprog",partial(ref.linprog,options={"presolve":True})):
        enabled=gc.isenabled()
        try:
            gc.disable()
            for block in range(-2,24):
                gc.collect()
                for key in keys[::1 if block%2 else -1]:
                    runs=[]
                    for engine,arm in orders[(block+keys.index(key))%24]:
                        r=solve(inputs[key],arm) if engine=="Python" else measured(inputs[key],arm,build)
                        require(r["sol"]==gold[key]["arms"]["F"]["sol"],"physical optimum")
                        runs.append(dict(engine=engine,**r))
                    if block>=0:
                        records.append(dict(case=key[1],block=block+1,runs=runs))
        finally:
            if enabled:
                gc.enable()
    for p in (ROOT/"src/retiming_frontend.cpp",Path(__file__),lib):
        hashes[p.relative_to(ROOT).as_posix()]=digest(p)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(dict(hashes=hashes,blocks=records),stream,separators=(",",":"))


if __name__=="__main__":
    main()
