"""Objective-specific movement certificates on the registered first repairs."""
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from certificates import compact, distances, optimality_certificate

ROOT = Path(__file__).resolve().parents[1]


def certify(model, y, support, moved):
    nodes, edges = compact(model)
    z = [y[u] - model["x"][u] for u in nodes] + [0]
    cost = [model["c"][u] for u in nodes]
    cost.append(-sum(cost))
    face = dict(edges)
    for u, v in optimality_certificate(edges, cost, z):
        face[v, u] = max(-edges[u, v], face.get((v, u), -edges[u, v]))
    f, r = ([[] for _ in z] for _ in range(2))
    for (u, v), w in face.items():
        slack = z[v] - z[u] - w
        assert slack >= 0
        f[u].append((v, slack))
        r[v].append((u, slack))
    seed = [float("inf")] * len(nodes) + [0]
    left, right = distances(seed, f), distances(seed, r)
    forced = sum(t - a > 0 or t + b < 0 for t, a, b in zip(z, left, right))
    if forced == moved:
        return forced, moved
    # Clipping maps any optimum to the support without introducing movement.
    active = [i for i, u in enumerate(nodes) if u in support]
    ix = {u: j for j, u in enumerate(active)}
    n = len(active)
    rows, cols, vals, rhs = [], [], [], []
    def add(terms, bound):
        for col, value in terms:
            rows.append(len(rhs))
            cols.append(col)
            vals.append(value)
        rhs.append(bound)
    for (u,v), w in face.items():
        if u in ix or v in ix:
            add([(ix[i],sign) for i,sign in ((u,-1),(v,1)) if i in ix],w)
    lower = [model["lo"][nodes[i]] - model["x"][nodes[i]] for i in active]
    upper = [model["hi"][nodes[i]] - model["x"][nodes[i]] for i in active]
    for j in range(n):
        add([(j,1),(j+n,-lower[j])],0)
        add([(j,-1),(j+n,upper[j])],0)
    matrix = coo_matrix((vals,(rows,cols)),shape=(len(rhs),2*n)).tocsc()
    result = milp([0]*n+[1]*n, integrality=[0]*n+[1]*n,
                  bounds=Bounds(lower+[0]*n,upper+[1]*n),
                  constraints=LinearConstraint(matrix,rhs,np.inf),
                  options={"time_limit":15,"mip_rel_gap":0})
    if result.x is not None:
        witness = [0]*len(z)
        for i,v in zip(active,result.x[:n]):
            witness[i] = round(v)
        if all(witness[v]-witness[u]>=w for (u,v),w in face.items()):
            moved = min(moved,sum(v!=0 for v in witness))
    bound = getattr(result,"mip_dual_bound",None)
    if bound is not None and math.isfinite(bound):
        forced = max(forced,math.ceil(bound-1e-6))
    assert forced <= moved
    return forced,moved


def main():
    out = []
    with ZipFile(ROOT/"experiments/results/native_retiming_v1/formal-main-quality-v1/evidence.zip") as z:
        audit = z.open("measurement/audit.jsonl")
        next(audit)
        for line in z.open("measurement/inputs.jsonl"):
            m, a = json.loads(line), json.loads(next(audit))
            assert m["id"]==a["id"]
            s = set(a["support"]["minus"]) | set(a["support"]["plus"])
            sol = next(r for r in a["runs"] if r["arm"]=="ULB")
            y = a["schedules"][sol["schedule"]]
            changed = {i for i,(v,w) in enumerate(zip(y,m["x"])) if v!=w}
            assert changed <= s
            optimum = m["offset"] + sum(c*t for c,t in zip(m["c"],y))
            assert all(r["sol"] == optimum for r in a["runs"])
            assert len(y) == len(m["x"]) == len(m["c"])
            gain = sum(c*(x-t) for c,x,t in zip(m["c"],m["x"],y))
            assert gain >= 0
            m["arcs"] = a["rows"]
            bounds = certify(m,y,s,len(changed)) if gain else (0,0)
            out.append(dict(id=m["id"],support=len(s),moved=len(changed),gain=gain,bounds=bounds))
    assert len(out) == len({r["id"] for r in out}) == 240
    (ROOT/"data/registered_movement.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
