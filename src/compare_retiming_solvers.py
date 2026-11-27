"""Compare LP dispatch and compiled min-cost flow on fixed, physically checked models.

Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Run
python -B src/compare_retiming_solvers.py {lp,flow,weighted} --output NEW.json
For flow, first run python -B src/native_retiming_flow.py to build the library.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import partial
import gc
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns as clock
from unittest.mock import patch
import zipfile

import replay_frozen as ref
from replay_frozen import require
from run_retiming_scaling import load_inputs, suffix_sol, THREADS
from run_suite_timings import build as baseline_build

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
PROTOCOL = ROOT/"experiments/protocols/solver_comparison/PROTOCOL.md"
EMPTY = ([], [], [], {}, [])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_cases():
    scaling, _, _, hashes = load_inputs()
    ledger = DATA/"retiming_scaling.json"
    quality = {("B", q["case"]): q for q in json.loads(ledger.read_bytes())["quality"] if q["radius"] == "full"}
    cases = {("B", n): case for (n, radius), case in scaling.items() if radius == "full"}
    archive = DATA/"independent48_v1.zip"
    with zipfile.ZipFile(archive) as z:
        for row in json.loads(z.read("results.json"))["cases"]:
            if row["status"] != "eligible":
                continue
            key = "A", row["case"]
            entry = json.loads(z.read(row["case"]+"/model.json"))
            m, plan = entry["model"], entry["plan"]
            x, routes, pos = m["x"], [], 0
            for agent, times in enumerate(plan["arrivals"]):
                require(x[pos:pos+len(times)] == times, "route times")
                routes.append((pos, [tuple(plan["frames"][t][agent]) for t in times]))
                pos += len(times)
            require(pos == len(x), "visit coverage")
            m["fixed"] = sorted(set(range(pos))-set(m["A"]))
            m["offset"] = plan["objective"] - sum(t*c for t,c in zip(x,m["c"]))
            cases[key] = m, routes, routes[row["event"]["a"]][0], row["prefix_and_join_sol"]
            quality[key] = row["quality"]
    require(len(cases) == 41 and cases.keys() == quality.keys(), "suite coverage")
    for p in (ledger, archive, PROTOCOL, Path(__file__), ROOT/"src/replay_frozen.py",
              ROOT/"src/run_suite_timings.py", ROOT/"src/run_retiming_scaling.py"):
        hashes[p.relative_to(ROOT).as_posix()] = digest(p)
    return cases, quality, hashes


class Capacities:
    """Share both capacity passes and the sign gate across the three arms."""
    def __init__(self, graph):
        nodes, lower, upper, edges, cost = self.graph = graph
        self.forward, self.reverse = ([[] for _ in nodes] for _ in range(2))
        for (u, v), slack in edges.items():
            self.forward[u].append((v, slack))
            self.reverse[v].append((u, slack))
        self.hm = ref.distances([-v for v in lower], self.forward)
        self.hp = ref.distances(upper, self.reverse)
        self.advance = [v if c > 0 else 0 for v,c in zip(self.hm,cost)]
        self.delay = [v if c < 0 else 0 for v,c in zip(self.hp,cost)]
        self.empty = not (any(self.advance) or any(self.delay))

    def domain(self, arm):
        if self.empty:
            return EMPTY
        nodes, _, _, edges, cost = self.graph
        n = len(nodes)
        if arm == "B-sign":
            keep = [i for i in range(n) if self.hm[i] or self.hp[i]]
        else:
            minus = ref.distances([-v for v in self.advance], self.reverse) if any(self.advance) else self.advance
            plus = ref.distances([-v for v in self.delay], self.forward) if arm == "ULB" and any(self.delay) else [0]*n
            keep = [i for i in range(n) if minus[i] < 0 or plus[i] < 0]
        remap = {u:j for j,u in enumerate(keep)}
        lb = [-self.hm[i] for i in keep]
        ub = [0]*len(keep) if arm == "PL" else [self.hp[i] for i in keep]
        rows = {}
        for (u,v), slack in edges.items():
            a,b = remap.get(u),remap.get(v)
            if a is None and b is not None:
                lb[b] = max(lb[b], -slack)
            elif b is None and a is not None:
                ub[a] = min(ub[a], slack)
            elif a is not None and b is not None:
                rows[a,b] = slack
        return [nodes[i] for i in keep], lb, ub, rows, [cost[i] for i in keep]


def cut_at(graph, y, x, stages):
    flow = ref.nx.maximum_flow
    ticks = []
    def timed_flow(*args, **kwargs):
        ticks.append(clock())
        result = flow(*args, **kwargs)
        ticks.append(clock())
        return result
    with patch.object(ref.nx, "maximum_flow", timed_flow):
        begin = clock()
        value,target = ref.certify(graph, y, x)
        end = clock()
    stages.update(cut_build_ns=ticks[0]-begin, maxflow_ns=ticks[1]-ticks[0], cut_verify_ns=end-ticks[1])
    return value,target


def solve(case, arm, backend=None):
    m,routes,delayed,_ = case
    x = m["x"]
    stages = {}
    begin = clock()
    g = ref.compact(m)
    t1 = clock()
    cap = None if arm == "F" else Capacities(g)
    t2 = clock()
    domain = g if arm == "F" else cap.domain("PL" if arm == "Two-stage" else arm)
    t3 = clock()
    stages.update(compact_ns=t1-begin, capacities_ns=t2-t1, selection_ns=t3-t2)
    branch = "direct"
    if arm != "F" and cap.empty:
        y = x.copy()
        branch = "empty"
    elif backend is not None:
        y, times = backend(domain, x)
        stages.update(times)
    elif arm == "Two-stage":
        reference = m["offset"] + sum(c*v for c,v in zip(m["c"],x))
        y,bound = ref.solve_lp(domain,x,reference)
        require(all(a<=b for a,b in zip(y,x)) and m["offset"]+sum(c*v for c,v in zip(m["c"],y))==bound,
                "advance optimality on delivered lift")
        stages["advance_lp_ns"] = clock()-t3
        value,target = cut_at(g,y,x,stages)
        branch = "accept"
        if value < target:
            branch = "fallback"
            fallback_start = clock()
            y,bound = ref.solve_lp(cap.domain("ULB"),x,reference)
            require(m["offset"]+sum(c*v for c,v in zip(m["c"],y))==bound, "fallback bound")
            stages["fallback_ns"] = clock()-fallback_start
    else:
        y,_ = ref.solve_lp(domain,x)
        stages["lp_ns"] = clock()-t3
    validate_start = clock()
    if delayed is None:
        sol = ref.validate(m,y,routes)+m["offset"]
    else:
        sol = suffix_sol(m,y,routes,delayed)
    end = clock()
    stages["validate_ns"] = end-validate_start
    return dict(arm=arm,branch=branch,cols=len(domain[0]),rows=len(domain[3]),sol=sol,total_ns=end-begin,**stages)


def check_dispatch():
    from check_dispatch_cases import crossing
    rec = crossing()
    m = rec["model"]
    # Figure 3 uses horizon five. The annex also enumerates the horizon-six extension.
    m["hi"] = [min(5,u) for u in m["hi"]]
    routes, pos = [], 0
    for cells in rec["routes"]:
        routes.append((pos,cells))
        pos += len(cells)
    witness = solve((m,routes,None,0),"Two-stage")
    require(witness["branch"]=="fallback" and witness["sol"]==8, "Figure 3 fallback")
    rows = []
    small = ref.RESULTS/"advance_domain_v1/small.json"
    for r in json.loads(small.read_bytes()):
        n = len(r["x"])
        m = dict(r,lo=[0]*n,hi=[3]*n,fixed=sorted(set(range(n))-set(r["A"])),offset=0)
        got = solve((m,None,None,0),"Two-stage")
        require(got["sol"]==r["full_cost"], "enumerated objective")
        rows.append({"seed":r["seed"],"branch":got["branch"],"optimum":got["sol"]})
    require(len(rows)==64 and sum(r["branch"]=="fallback" for r in rows)==35, "enumeration coverage")
    return {"crossing":witness,"enumerated":rows}


def timed_batch(cases,quality,mode,backend):
    arms = ("F","B-sign","ULB") if mode=="flow" else ("B-sign","ULB","Two-stage")
    orders = list(permutations(arms))
    keys = [k for k in cases if mode=="lp" or k[0]=="B" or quality[k]["arms"]["ULB"]["cols"]]
    records=[]
    for k in keys:
        g=ref.compact(cases[k][0])
        cap=Capacities(g)
        for arm in ("B-sign","ULB","PL"):
            expected=ref.reduced(g,"PL") if arm=="PL" else baseline_build(g,arm)
            require(cap.domain(arm)==expected, (k,arm,"domain mismatch"))
    original_solver = ref.linprog
    was_enabled = gc.isenabled()
    try:
        gc.disable()
        for block in range(-2,24):
            gc.collect()
            for pos in range(len(keys)):
                i=(pos+block)%len(keys)
                key=keys[i]
                first=(block//6+i)%2==0
                settings=(first,not first) if mode=="lp" else (None,)
                for setting in settings:
                    order=orders[(block+i+int(setting or False))%6]
                    with patch.object(ref,"linprog",partial(original_solver,options={"presolve":setting})):
                        runs=[solve(cases[key],arm,backend) for arm in order]
                    expected=quality[key]["arms"]
                    for run in runs:
                        arm=run["arm"]
                        size=expected["PL" if arm=="Two-stage" else arm]
                        require(run["sol"]==expected["F"]["sol"] and all(run[k]==size[k] for k in ("cols","rows")),
                                (key,arm,"timed result"))
                    if block>=0:
                        records.append(dict(suite=key[0],case=key[1],block=block+1,presolve=setting,
                                            presolve_first=first if mode=="lp" else None,runs=runs))
            print(mode,"block",block+1,flush=True)
    finally:
        if was_enabled:
            gc.enable()
    return records


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("lp","flow","weighted"))
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    require(not args.output.exists() and all(os.getenv(k)=="1" for k in THREADS),"fresh output and one thread required")
    cases,quality,hashes=load_cases()
    meta=dict(protocol=digest(PROTOCOL),hashes=hashes,python=platform.python_version(),host=platform.node(),
              scipy=ref.scipy.__version__,networkx=ref.nx.__version__,threads={k:os.getenv(k) for k in THREADS})
    result=dict(metadata=meta)
    if args.mode=="weighted":
        from weighted_retiming_check import evaluate
        hashes["src/weighted_retiming_check.py"]=digest(ROOT/"src/weighted_retiming_check.py")
        result["cases"]=evaluate(cases)
    else:
        backend=None
        if args.mode=="lp":
            result["controls"]=check_dispatch()
        else:
            from native_retiming_flow import load_backend
            backend,meta["flow_backend"]=load_backend()
        result["blocks"]=timed_batch(cases,quality,args.mode,backend)
    meta["finished"]=datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,separators=(",",":"))
        f.write("\n")


if __name__=="__main__":
    main()
