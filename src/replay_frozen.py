"""Replay the final physical models and enumerated graphs. Write one JSON ledger.

Run with python -B src/replay_frozen.py --output PATH. A fresh output is required.
Only model inputs and reference routes are cached across timed calls.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from heapq import heapify, heappop, heappush
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import networkx as nx
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from validate_solution import load_map, check_cell

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
FINAL = RESULTS / "final_prospective12_v1"
ARMS = ["B", "B-sign", "ULB", "MCF", "Alg2", "Alg2-withheld"]


class VerificationFailure(ValueError):
    """A checked condition failed during reconstruction or verification."""


def require(test, message):
    if not test:
        raise VerificationFailure(message)


def compact(m):
    """Fold fixed endpoints into displacement bounds and keep strongest parallel rows."""
    nodes = sorted(m["A"])
    index = {u: i for i, u in enumerate(nodes)}
    x = m["x"]
    lower = [m["lo"][u] - x[u] for u in nodes]
    upper = [m["hi"][u] - x[u] for u in nodes]
    edges = {}
    for u, v, w in m["arcs"]:
        s = x[v] - x[u] - w
        require(s >= 0, "reference violates row")
        a, b = index.get(u), index.get(v)
        if a is None and b is not None:
            lower[b] = max(lower[b], -s)
        elif a is not None and b is None:
            upper[a] = min(upper[a], s)
        elif a is not None and b is not None:
            edges[a, b] = min(edges.get((a, b), s), s)
    return nodes, lower, upper, edges, [m["c"][u] for u in nodes]


def distances(initial, adj):
    d = list(initial)
    heap = [(v, i) for i, v in enumerate(d)]
    heapify(heap)
    while heap:
        val, u = heappop(heap)
        if val != d[u]:
            continue
        for v, slack in adj[u]:
            alt = val + slack
            if alt < d[v]:
                d[v] = alt
                heappush(heap, (alt, v))
    return d


def reduced(g, arm):
    nodes, lower, upper, edges, cost = g
    n = len(nodes)
    forward, reverse = ([[] for _ in nodes] for _ in range(2))
    for (u, v), s in edges.items():
        forward[u].append((v, s))
        reverse[v].append((u, s))
    hm = distances([-v for v in lower], forward)
    hp = [0] * n if arm == "PL" else distances(upper, reverse)
    roots_m = [hm[i] if cost[i] > 0 else 0 for i in range(n)]
    roots_p = [hp[i] if cost[i] < 0 else 0 for i in range(n)]
    if arm == "B-sign" and not any(roots_m) and not any(roots_p):
        return [], [], [], {}, []
    if arm in ("B", "B-sign"):
        keep = [i for i in range(n) if hm[i] or hp[i]]
    else:
        # Negated strongest labels propagate with nonnegative edge lengths.
        minus = distances([-t for t in roots_m], reverse)
        plus = [0] * n if arm == "PL" else distances([-t for t in roots_p], forward)
        keep = [i for i in range(n) if minus[i] < 0 or plus[i] < 0]
    remap = {u: i for i, u in enumerate(keep)}
    lb, ub = [-hm[i] for i in keep], [hp[i] for i in keep]
    rows = {}
    for (u, v), s in edges.items():
        a, b = remap.get(u), remap.get(v)
        if a is None and b is not None:
            lb[b] = max(lb[b], -s)
        elif a is not None and b is None:
            ub[a] = min(ub[a], s)
        elif a is not None and b is not None:
            rows[a, b] = s
    return [nodes[i] for i in keep], lb, ub, rows, [cost[i] for i in keep]


def integral(values):
    out = np.rint(values).astype(np.int64)
    require(np.all(np.abs(values - out) < 1e-7), "nonintegral solver output")
    return out


def exact(value):
    """Preserve the supplied number, including a float's exact binary value."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        numerator, denominator = value.as_integer_ratio()
    except (OverflowError, ValueError) as error:
        raise VerificationFailure("nonfinite certificate data") from error
    return numerator if denominator == 1 else Fraction(numerator, denominator)


def json_rational(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else str(value)
    raise TypeError(f"unexpected ledger value: {type(value).__name__}")


def solve_lp(g, x, reference_objective=None):
    """Return the lifted schedule and, if requested, its independently verified bound.

    reference_objective is f(x) on the full model, including its affine constant.
    The reduced LP optimizes only the displacement cost relative to this reference.
    """
    nodes, lb, ub, edges, cost = g
    y = x.copy()
    if not nodes:
        # The support theorem certifies zero optimal displacement cost.
        return y, reference_objective
    row, col, val = [], [], []
    for k, (u, v) in enumerate(edges):
        row.extend((k, k))
        col.extend((u, v))
        val.extend((1, -1))
    mat = coo_matrix((val, (row, col)), shape=(len(edges), len(nodes))).tocsr()
    rhs = list(edges.values())
    res = linprog(cost, A_ub=mat, b_ub=rhs, bounds=list(zip(lb, ub)), method="highs-ds")
    require(res.success, res.message)
    z = integral(res.x)
    require(np.all(mat @ z <= rhs) and np.all(z >= lb) and np.all(z <= ub), "LP primal")
    bound = None
    if reference_objective is not None:
        marginals = [getattr(getattr(res, group, None), "marginals", None)
                     for group in ("ineqlin", "lower", "upper")]
        require(all(values is not None for values in marginals), "dual unavailable")
        r, l, h = ([exact(v) for v in values] for values in marginals)
        require(len(r) == len(edges) and len(l) == len(h) == len(nodes), "dual dimensions")
        require(all(v <= 0 for v in r) and all(v >= 0 for v in l)
                and all(v <= 0 for v in h), "dual signs")
        balance = [a + b for a, b in zip(l, h)]
        for (u, v), multiplier in zip(edges, r):
            balance[u] += multiplier
            balance[v] -= multiplier
        require(balance == cost, "dual balance")
        dual_change = sum(multiplier * endpoint
                          for multipliers, endpoints in ((r, rhs), (l, lb), (h, ub))
                          for multiplier, endpoint in zip(multipliers, endpoints))
        primal_change = sum(weight * int(delta) for weight, delta in zip(cost, z))
        require(primal_change == dual_change, "primal-dual gap")
        bound = reference_objective + dual_change
    for i, u in enumerate(nodes):
        y[u] += int(z[i])
    return y, bound


def mincost(g, x):
    nodes, lo, hi, edges, c = g
    anchor = len(nodes)
    graph = nx.DiGraph()
    graph.add_node(anchor, demand=-sum(c))
    for i, cost in enumerate(c):
        graph.add_node(i, demand=cost)
        graph.add_edge(anchor, i, weight=-lo[i])
        graph.add_edge(i, anchor, weight=hi[i])
    for (u, v), s in edges.items():
        graph.add_edge(u, v, weight=s)
    value, flow = nx.network_simplex(graph)
    # A used arc enforces equality. Shortest residual distances recover a primal.
    residual = graph.copy()
    for u, items in flow.items():
        for v, f in items.items():
            if f:
                w = -graph[u][v]["weight"]
                old = residual.get_edge_data(v, u, {}).get("weight", w)
                residual.add_edge(v, u, weight=min(old, w))
    d = nx.single_source_bellman_ford_path_length(residual, anchor)
    y = x.copy()
    for i, u in enumerate(nodes):
        y[u] -= d[i]
    require(sum(c[i] * (x[u] - y[u]) for i, u in enumerate(nodes)) == value, "flow gap")
    return y


def certify(g, p, x):
    nodes, _, upper, edges, c = g
    c = [exact(cost) for cost in c]
    z = [p[u] - x[u] for u in nodes]
    source, sink = len(c), len(c) + 1
    target = sum(-v for v in c if v < 0)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(sink + 1))

    def arc(u, v, cap):
        prev = graph.get_edge_data(u, v, {}).get("capacity", 0)
        graph.add_edge(u, v, capacity=prev + cap)

    for i, cost in enumerate(c):
        if cost < 0:
            arc(source, i, -cost)
        if cost > 0:
            arc(i, sink, cost)
        if z[i] == upper[i]:
            arc(i, sink, target + 1)
    for (u, v), s in edges.items():
        if z[u] - z[v] == s:
            arc(u, v, target + 1)
    value, flow = nx.maximum_flow(graph, source, sink)
    value = exact(value)
    balance = [0] * (sink + 1)
    for u, items in flow.items():
        for v, f in items.items():
            f = exact(f)
            require(graph.has_edge(u, v) and 0 <= f <= graph[u][v]["capacity"], "flow capacity")
            balance[v] += f
            balance[u] -= f
    require(balance == [0] * len(c) + [-value, value], "flow imbalance")
    require(0 <= value <= target, "flow value outside source capacity")
    if value < target:
        cut, (side, _) = nx.minimum_cut(graph, source, sink)
        require(source in side and sink not in side and side <= set(graph), "cut terminals")
        capacity = sum(data["capacity"] for u in side for v, data in graph[u].items()
                       if v not in side)
        require(capacity == exact(cut) == value, "cut/flow gap")
        choice = [i in side for i in range(len(c))]
        require(sum(cost for cost, move in zip(c, choice) if move) < 0, "cut cost")
        require(all(z[i] + choice[i] <= upper[i] for i in range(len(c))), "cut bound")
        require(all(z[u]+choice[u]-z[v]-choice[v] <= s for (u,v),s in edges.items()), "cut row")
    return value, target


def validate(m, y, routes):
    x = m["x"]
    require(len(y) == len(x), "schedule length")
    require(all(a <= v <= b for a,v,b in zip(m["lo"], y, m["hi"])), "bounds")
    require(all(y[i] == x[i] for i in m["fixed"]), "fixed visit")
    require(all(y[v] - y[u] >= w for u,v,w in m["arcs"]), "original rows")
    objective = sum(a*b for a,b in zip(m["c"], y))
    if routes:
        horizon = max(y)
        paths = []
        for start, cells in routes:
            times = y[start:start+len(cells)] + [horizon+1]
            require(times[0] == 0 and all(a < b for a,b in zip(times,times[1:])), "arrivals")
            paths.append([cell for cell,a,b in zip(cells,times,times[1:]) for _ in range(b-a)])
        previous = None
        loss = 0
        goals = [path[-1] for path in paths]
        for frame in zip(*paths):
            require(len(set(frame)) == len(paths), "vertex conflict")
            if previous is not None:
                transitions = set(zip(previous, frame))
                require(not any(a != b and (b,a) in transitions for a,b in transitions), "swap")
                loss += sum(a != goal or b != goal for a,b,goal in zip(previous,frame,goals))
            previous = frame
        require(loss == objective + m["offset"], "physical SOL")
    return objective


def validate_delivered_lift(m, y, routes):
    require(all(isinstance(v, (int, np.integer)) for v in y), "noninteger delivered lift")
    return validate(m, [int(v) for v in y], routes)


def run(m, routes, arm):
    if arm.startswith("Alg2"):
        # Evaluate the reference, delivered lift, dual and cut in the same units.
        m = dict(m, c=[exact(c) for c in m["c"]], offset=exact(m.get("offset", 0)))
    g = compact(m)
    info = {}
    def lp(method, reference_objective=None):
        model = reduced(g, method)
        info[method] = len(model[0])
        return solve_lp(model, m["x"], reference_objective)
    if arm.startswith("Alg2"):
        offset = m["offset"]
        reference_objective = offset + sum(c*t for c, t in zip(m["c"], m["x"]))
        stage = "candidate"
        try:
            y, bound = lp("PL", reference_objective)
            info["advance_bound"] = bound
            info["candidate"] = validate_delivered_lift(m, y, routes)
            require(all(a <= b for a,b in zip(y,m["x"])), "advance domain")
            # Recompute f on the delivered lift; the dual bound came from the LP.
            info["candidate_total"] = offset + info["candidate"]
            require(info["candidate_total"] == bound, "advance objective mismatch")
            stage = "flow"
            value, target = certify(g, y, m["x"])
            info.update(flow=value, target=target)
            if value < target:
                # certify returned only after verifying the cut and improving move.
                info["branch"] = "low-cut"
            elif arm == "Alg2-withheld":
                info["branch"] = "withheld"
            else:
                return info["candidate"], dict(info, branch="accept", status="certified-optimal")
        except (VerificationFailure, nx.NetworkXException) as error:
            info.update(branch=stage + "-rejected", reason=str(error))
        # The bidirectional support preserves the optimum on the full allowed domain.
        try:
            y, full_bound = lp("ULB", reference_objective)
            require(full_bound is not None, "full bound unavailable")
            info["full_bound"] = full_bound
            objective = validate_delivered_lift(m, y, routes)
            info["fallback_total"] = offset + objective
            require(info["fallback_total"] == full_bound, "full objective mismatch")
        except VerificationFailure as error:
            return None, dict(info, status="uncertified", fallback_reason=str(error))
        return objective, dict(info, status="certified-optimal")
    elif arm == "MCF":
        y = mincost(g, m["x"])
    else:
        y, _ = lp(arm)
    return validate(m, y, routes), info


def load_physical_batch(read, hashes):
    physical = read(FINAL / "models.json")
    answers = read(FINAL / "answers.json")
    shape = read(FINAL / "structures.json")
    cases = {}
    for key, m in sorted(physical.items()):
        first = read(FINAL / (key + "_first_plan.json"))
        routes = []
        pos = 0
        mapfile = next((ROOT/"experiments/protocols/final_prospective12_v1/inputs").glob(key.split("_")[0]+"-*.map"))
        hashes[str(mapfile.relative_to(ROOT).as_posix())] = sha256(mapfile.read_bytes()).hexdigest()
        grid = load_map(mapfile)
        for agent, times in enumerate(first["arrivals"]):
            cells = [tuple(first["frames"][t][agent]) for t in times]
            require(times == m["x"][pos:pos+len(times)], "route index")
            for cell in cells:
                check_cell(grid, cell, "frozen route")
            require(all(abs(a[0]-b[0])+abs(a[1]-b[1]) == 1 for a,b in zip(cells,cells[1:])), "route step")
            routes.append((pos,cells))
            pos += len(times)
        require(pos == len(m["x"]), "visit count")
        m["offset"] = first["objective"] - sum(a*b for a,b in zip(m["c"],m["x"]))
        gold = sum(a*b for a,b in zip(m["c"],answers[key+"/F"]))
        cases[key] = (m, routes, gold)
    return cases, shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "choose an unused output path")
    hashes = {}
    def read(path):
        data = path.read_bytes()
        hashes[str(path.relative_to(ROOT).as_posix())] = sha256(data).hexdigest()
        return json.loads(data)
    cases, shape = load_physical_batch(read, hashes)
    for rec in read(RESULTS/"advance_domain_v1/small.json"):
        m = dict(rec, lo=[0]*len(rec["x"]), hi=[3]*len(rec["x"]))
        cases[str(rec["seed"])] = (m, None, rec["full_cost"])
    rows = []
    for case, (m, routes, gold) in cases.items():
        m["fixed"] = sorted(set(range(len(m["x"]))) - set(m["A"]))
        arms = ARMS if routes else ARMS[:-1]
        for block in range(-1,len(arms)):
            start = block % len(arms)
            for arm in arms[start:]+arms[:start]:
                begin = perf_counter_ns()
                obj, info = run(m, routes, arm)
                ns = perf_counter_ns() - begin
                if arm.startswith("Alg2"):
                    require(info["status"] == "certified-optimal", (case, arm, info))
                require(obj == gold, (case, arm, obj, gold))
                if routes:
                    for method in ("B","ULB","PL"):
                        if method in info:
                            st = shape[case+"/"+method]
                            require(info[method] == len(st["members" if method=="PL" else "nodes"]), "archived size")
                elif arm == "Alg2":
                    require(info["candidate"] == m["advance_cost"], "enumerated candidate")
                    require((info["branch"]=="accept") == (gold==m["advance_cost"]), "enumerated branch")
                if block >= 0:
                    rows.append(dict(case=case, arm=arm, block=block, ns=ns, objective=obj, **info))
    metadata = dict(python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
                    scipy=scipy.__version__, networkx=nx.__version__, numpy=np.__version__, hashes=hashes)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(metadata=metadata, rows=rows), f, separators=(",",":"), default=json_rational)
        f.write("\n")
    print(len(rows), "verified timed calls")


if __name__ == "__main__":
    main()

