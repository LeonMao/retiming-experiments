"""Map prespecified positive robot weights to the same 41 temporal domains."""
from hashlib import sha256
import json
import replay_frozen as ref
from run_retiming_scaling import suffix_sol
from run_suite_timings import build


def frame_cost(routes,y,weights):
    total=0
    for weight,(start,cells) in zip(weights,routes):
        ts=y[start:start+len(cells)]
        goal=cells[-1]
        # Reconstruct each robot until arrival at its final goal; subsequent goal waits are free.
        path=[cell for cell,a,b in zip(cells,ts,ts[1:]) for _ in range(b-a)]+[goal]
        total+=weight*sum(a!=goal or b!=goal for a,b in zip(path,path[1:]))
    return total


def evaluate(cases):
    rows=[]
    for (suite,name),(m,routes,delayed,_) in cases.items():
        graph=ref.compact(m)
        n,lo,hi,edges,c=graph
        support=build(graph,"ULB")
        x=m["x"]
        owners=[a for a,(_,cells) in enumerate(routes) for _ in cells]
        ref.require(len(owners)==len(x) and len(routes)==100,"robot indexing")
        for seed in range(10):
            weights=[]
            for agent in range(len(routes)):
                token=f"{suite}/{name}/{seed}/{agent}".encode("ascii")
                weights.append(1+int.from_bytes(sha256(token).digest()[:8],"big")%10)
            cost=[v*weights[owners[i]] for v,i in zip(c,n)]
            g=n,lo,hi,edges,cost
            ulb=build(g,"ULB")
            ref.require(ulb[:4]==support[:4],"sign-family support and bounds")
            models={"F":g,"ULB":ulb,"advance":(n,lo,[0]*len(n),edges,cost),
                    "delay":(n,[0]*len(n),hi,edges,cost)}
            reference=frame_cost(routes,x,weights)
            values={}
            for arm,domain in models.items():
                y,bound=ref.solve_lp(domain,x,reference)
                suffix_sol(m,y,routes,delayed)
                sol=frame_cost(routes,y,weights)
                ref.require(sol==bound and sol==reference+sum(v*(y[i]-x[i]) for v,i in zip(cost,n)),
                            (suite,name,seed,arm,"weighted objective"))
                values[arm]=dict(sol=sol,dual=int(bound),cols=len(domain[0]),
                                 lift_sha256=sha256(json.dumps(y).encode()).hexdigest())
            full=values["F"]["sol"]
            ref.require(values["ULB"]["sol"]==full<=min(values[a]["sol"] for a in ("advance","delay")),
                        "weighted optimum")
            rows.append(dict(suite=suite,case=name,seed=seed,weights=weights,reference=reference,arms=values))
        print("Weighted",suite,name,flush=True)
    return rows
