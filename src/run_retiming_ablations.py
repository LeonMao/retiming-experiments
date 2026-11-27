"""Run cut, box, or chain ablations separately with one numerical thread."""
import argparse
from collections import defaultdict
import ctypes as ct
from datetime import datetime, timezone
from functools import partial
import gc
from itertools import chain, permutations
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import compare_retiming_solvers as bench
from compare_maze_frontends import loader, measured
from native_retiming_flow import BOOST

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT/"output/solver_comparison"
ref = bench.ref


def cut_adapter():
    fn = ct.CDLL(str(LIB/"retiming_cut.dll")).tight_cut
    vec = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int, ct.c_int] + [vec]*5
    fn.restype = ct.c_int

    def run(graph, y, x, stages):
        start = perf_counter_ns()
        nodes, _, upper, edges, cost = graph
        z = np.array([y[u]-x[u] for u in nodes], dtype=np.int64)
        rows = np.fromiter(chain.from_iterable((u,v,s) for (u,v),s in edges.items()),
                           dtype=np.int64, count=3*len(edges))
        answer = np.empty(2, dtype=np.int64)
        status = fn(len(nodes), len(edges), np.asarray(cost,dtype=np.int64),
                    np.asarray(upper,dtype=np.int64), z, rows, answer)
        ref.require(status==0, "native flow/cut certificate")
        stages["native_cut_ns"] = perf_counter_ns()-start
        return tuple(map(int,answer))
    return run


def cut_experiment(cases, gold):
    native = cut_adapter()
    controls = []
    def checked(graph,y,x,stages):
        result = native(graph,y,x,stages)
        ref.require(result == ref.certify(graph,y,x), "cut mismatch")
        controls.append(result)
        return result
    comparisons = []
    with patch.object(bench,"cut_at",checked):
        for key, case in cases.items():
            if gold[key]["arms"]["ULB"]["cols"]:
                bench.solve(case,"Two-stage")
                comparisons.append([*key,*controls[-1]])
        ref.require(len(comparisons)==18,"cut coverage")
        bench.check_dispatch()
    with patch.object(bench,"cut_at",native):
        blocks = bench.timed_batch(cases,gold,"lp",None)
    return dict(comparisons=comparisons, controls=controls, blocks=blocks)


def paired(keys, arms, trial):
    orders = list(permutations(arms))
    blocks = []
    enabled = gc.isenabled()
    try:
        gc.disable()
        for i in range(-2,24):
            gc.collect()
            for j in range(len(keys)):
                key = keys[(i+j)%len(keys)]
                order = orders[(i+keys.index(key))%len(orders)]
                runs = [trial(key,arm) for arm in order]
                if i>=0:
                    blocks.append(dict(suite=key[0], case=key[1], block=i+1, runs=runs))
    finally:
        if enabled:
            gc.enable()
    return dict(blocks=blocks)


def box_experiment(cases,gold):
    domains = {}
    for key,(m,*_) in cases.items():
        if not gold[key]["arms"]["ULB"]["cols"]:
            continue
        graph = ref.compact(m)
        cap = bench.Capacities(graph)
        nodes,lo,hi,edges,c = wide = cap.domain("ULB")
        minus = ref.distances([-a for a in cap.advance],cap.reverse)
        plus = ref.distances([-a for a in cap.delay],cap.forward)
        ix = {v:i for i,v in enumerate(graph[0])}
        tight = (nodes,[max(v,minus[ix[u]]) for u,v in zip(nodes,lo)],
                 [min(v,-plus[ix[u]]) for u,v in zip(nodes,hi)],edges,c)
        domains[key] = {"H":wide,"L":tight}
    solver = ref.linprog
    def trial(key,arm):
        m,routes,delayed,_ = cases[key]
        stats = {}
        def timed(*args,**kwargs):
            start = perf_counter_ns()
            result = solver(*args,options={"presolve":True},**kwargs)
            stats.update(solver_ns=perf_counter_ns()-start, iterations=result.nit)
            return result
        with patch.object(ref,"linprog",timed):
            y,_ = ref.solve_lp(domains[key][arm],m["x"])
        sol = bench.suffix_sol(m,y,routes,delayed)
        ref.require(sol==gold[key]["arms"]["F"]["sol"],"box optimum")
        return dict(arm=arm,sol=sol,**stats)
    return paired(list(domains),("H","L"),trial)


def consecutive(case):
    m,routes,*tail = case
    visits = defaultdict(list)
    owners = {}
    for agent,(start,cells) in enumerate(routes):
        for i,cell in enumerate(cells,start):
            visits[cell].append((m["x"][i],i))
            owners[i] = agent
    retained = set()
    for group in visits.values():
        group.sort()
        for (_,u),(_,v) in zip(group,group[1:]):
            if owners[u]!=owners[v]:
                retained.add((u+1,v))
    arcs = [(u,v,w) for u,v,w in m["arcs"] if w or owners[u]==owners[v] or (u,v) in retained]
    ref.require(len(retained)==sum(not w and owners[u]!=owners[v] for u,v,w in arcs),"cell chains")
    return (dict(m,arcs=arcs),routes,*tail)


def chain_experiment(cases,gold):
    build = loader(LIB/"retiming_frontend.dll")
    keys = [("A","maze_11"),("A","maze_12")]
    variants = {}
    sizes = []
    for key in keys:
        orig = cases[key]
        reduced = consecutive(orig)
        for arm in ("B-sign","ULB"):
            first,_ = build(orig[0],arm)
            second,_ = build(reduced[0],arm)
            ref.require(first[0]==second[0],"retained visits")
        sizes.append([*key,len(orig[0]["arcs"]),len(reduced[0]["arcs"]),len(second[0])])
        variants[key] = {"all":orig,"chain":reduced}
    def trial(key,arm):
        encoding,method = arm.split("/")
        case = variants[key][encoding]
        result = measured(case,method,build)
        ref.require(result["sol"]==gold[key]["arms"]["F"]["sol"],"encoding optimum")
        return dict(result,arm=arm)
    with patch.object(ref,"linprog",partial(ref.linprog,options={"presolve":True})):
        result = paired(keys,("all/B-sign","all/ULB","chain/B-sign","chain/ULB"),trial)
    return dict(result,sizes=sizes)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    methods = {"cut":cut_experiment,"box":box_experiment,"chain":chain_experiment}
    parser.add_argument("mode",choices=methods)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    ref.require(not args.output.exists() and all(os.getenv(k)=="1" for k in bench.THREADS),"fresh output and one thread")
    cases,gold,hashes = bench.load_cases()
    for p in (Path(__file__), ROOT/"src/retiming_cut.cpp", LIB/"retiming_cut.dll",
              ROOT/"src/compare_maze_frontends.py", LIB/"retiming_frontend.dll", BOOST/"boost/version.hpp"):
        hashes[p.resolve().relative_to(ROOT).as_posix()] = bench.digest(p)
    data = methods[args.mode](cases,gold)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(dict(metadata=dict(host=platform.node(),python=platform.python_version(),
                     scipy=ref.scipy.__version__,hashes=hashes,threads={k:os.getenv(k) for k in bench.THREADS},
                     finished=datetime.now(timezone.utc).isoformat()),**data),out,separators=(",",":"))
