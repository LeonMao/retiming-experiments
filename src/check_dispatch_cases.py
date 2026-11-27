"""Separate Algorithm 2 diagnostics for solver faults, fractional costs and a SOL witness.

Run with python -B src/check_dispatch_cases.py --output NEW_PATH.
The fault trials exercise the normal validators and retain their rejection reasons.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, groupby
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import replay_frozen as replay


def perturb_candidate(m, substitute_reference=False):
    original = replay.solve_lp
    delivered = False

    def solve(g, x, reference_objective=None):
        nonlocal delivered
        y, bound = original(g, x, reference_objective)
        if reference_objective is not None and not delivered:
            delivered = True
            if substitute_reference:
                y = x.copy()
            else:
                y[0] = m["hi"][0] + 1
        return y, bound

    return patch.object(replay, "solve_lp", solve)


def perturb_flow():
    original = replay.nx.maximum_flow

    def maximum_flow(*args, **kwargs):
        value, flow = original(*args, **kwargs)
        return value + 1, flow

    return patch.object(replay.nx, "maximum_flow", maximum_flow)


def perturb_dual(delta=1):
    original = replay.linprog
    first_call = True

    def linprog(*args, **kwargs):
        nonlocal first_call
        result = original(*args, **kwargs)
        if first_call:
            result.lower.marginals[0] += delta
            first_call = False
        return result

    return patch.object(replay, "linprog", linprog)


def trial(case, m, routes, gold, fault, block):
    if fault == "candidate":
        probe, expected = perturb_candidate(m), ("candidate-rejected", "bounds")
    elif fault == "flow":
        probe, expected = perturb_flow(), ("flow-rejected", "flow imbalance")
    else:
        probe, expected = perturb_dual(), ("candidate-rejected", "dual balance")
    with probe:
        start = perf_counter_ns()
        obj, info = replay.run(m, routes, "Alg2")
        elapsed = perf_counter_ns() - start
    replay.require((info["branch"], info["reason"]) == expected, info)
    replay.require(info["status"] == "certified-optimal" and obj == gold
                   and info["full_bound"] == info["fallback_total"] == gold + m["offset"],
                   "fallback certificate")
    return dict(case=case, block=block, fault=fault, ns=elapsed, sol=obj+m["offset"], **info)


def reference_substitution(m, routes, gold):
    """Replace only the delivered lift after a genuine certified advance solve."""
    reference = m["x"]
    full_flow, target = replay.certify(replay.compact(m), reference, reference)
    replay.require(full_flow == target == 4, "reference must pass the delay test alone")
    with perturb_candidate(m, substitute_reference=True), patch.object(
        replay, "certify", side_effect=AssertionError("cut reached with a mismatched bound")
    ):
        obj, info = replay.run(m, routes, "Alg2")
    sol = obj + m["offset"]
    replay.require((info["branch"], info["reason"]) ==
                   ("candidate-rejected", "advance objective mismatch"), info)
    replay.require(info["candidate_total"] == 2832 and info["advance_bound"] == 2828,
                   "reference cost and verified bound")
    replay.require(info["ULB"] > 0 and obj == gold and sol == 2828, "validated fallback SOL")
    return dict(case="room_2", reference_flow=full_flow, target=target, sol=sol, **info)


def frames_at(times, route, horizon):
    return [route[sum(t <= tick for t in times)-1] for tick in range(horizon+1)]


def fractional_certificates():
    """Exercise the normal dispatcher on a tight arc with half-unit capacity."""
    m = dict(x=[0, 0], lo=[0, 0], hi=[1, 1], A=[0, 1], fixed=[],
             arcs=[(0, 1, 0)], c=[-0.5, 0.5])
    obj, full = replay.run(m, None, "Alg2")
    replay.require(full["branch"] == "accept" and "ULB" not in full and obj == 0
                   and full["flow"] == full["target"] == 0.5, full)

    # The zero flow is feasible, but the minimum cut has capacity 1/2.
    # Feasibility of an unsaturated flow alone cannot prove a low cut.
    def zero_flow(graph, source, sink):
        return 0, {u: {v: 0 for v in graph[u]} for u in graph}

    with patch.object(replay.nx, "maximum_flow", zero_flow):
        obj, inconclusive = replay.run(m, None, "Alg2")
    replay.require(inconclusive["branch"] == "flow-rejected"
                   and inconclusive["reason"] == "cut/flow gap"
                   and "ULB" in inconclusive and obj == 0, inconclusive)

    low_cost, low = replay.run(dict(m, c=[-0.75, 0.5]), None, "Alg2")
    replay.require(low["branch"] == "low-cut" and low["flow"] == 0.5
                   and low["target"] == 0.75 and "ULB" in low and low_cost == -0.25, low)

    # A nonempty advance LP has a nonintegral dual displacement bound (-1/2).
    nonempty = dict(m, x=[1, 2], hi=[2, 3], offset=0.25)
    obj, dual = replay.run(nonempty, None, "Alg2")
    replay.require(dual["PL"] == 2 and dual["branch"] == "accept" and obj == 0
                   and dual["advance_bound"] == dual["candidate_total"] == 0.25, dual)
    with perturb_dual(2.0**-30):
        obj, bad_dual = replay.run(nonempty, None, "Alg2")
    replay.require(bad_dual["branch"] == "candidate-rejected"
                   and bad_dual["reason"] == "dual balance"
                   and "ULB" in bad_dual and obj == 0, bad_dual)
    return dict(full_flow=full, inconclusive=inconclusive, verified_low_cut=low,
                low_cut_optimum=low_cost, fractional_dual=dual, perturbed_dual=bad_dual)


def fallback_certificates():
    """Distinguish a verified low cut from a certified full-domain solution."""
    eps = Fraction(1, 2**30)
    m = dict(x=[0, 0], lo=[0, 0], hi=[1, 1], A=[0, 1], fixed=[],
             arcs=[(0, 1, 0)], c=[-2*eps, eps])
    model = replay.reduced(replay.compact(m), "ULB")
    native_lift, _ = replay.solve_lp(model, m["x"])
    native_cost = replay.validate(m, native_lift, None)
    optimum = min(replay.validate(m, y, None) for y in ([0, 0], [0, 1], [1, 1]))
    obj, small = replay.run(m, None, "Alg2")
    replay.require(optimum == -eps and small["branch"] == "low-cut"
                   and small["flow"] == eps and small["target"] == 2*eps, small)
    if small["status"] == "certified-optimal":
        replay.require(obj == small["full_bound"] == small["fallback_total"] == optimum, small)
    else:
        replay.require(small["status"] == "uncertified" and obj is None
                       and small["fallback_reason"], small)

    # A well-scaled control gives an exact bound; substitute only its delivered lift.
    control = dict(m, c=[-2, 1], offset=7)
    cost, good = replay.run(control, None, "Alg2")
    replay.require(good["branch"] == "low-cut" and good["status"] == "certified-optimal"
                   and cost == -1 and good["full_bound"] == good["fallback_total"] == 6, good)
    original = replay.solve_lp

    def substitute(g, x, reference_objective=None):
        y, bound = original(g, x, reference_objective)
        return ([0, 1] if g[0] else y), bound  # Only ULB is nonempty.

    with patch.object(replay, "solve_lp", substitute):
        obj_bad, replaced = replay.run(control, None, "Alg2")
    replay.require(obj_bad is None and replaced["status"] == "uncertified"
                   and replaced["fallback_reason"] == "full objective mismatch"
                   and replaced["full_bound"] == 6 and replaced["fallback_total"] == 8, replaced)
    return dict(epsilon=eps, native_lift=native_lift, native_cost=native_cost,
                optimum=optimum, returned_objective=obj, dispatch=small,
                certified_control=good, substituted_lift=replaced)


def crossing():
    # Shared goal G at the centre of a four-neighbour cross.
    g = (1,1)
    routes = [(0,[(0,1),g,(1,2),g]), (4,[(2,1),g,(1,0)])]
    x = [0,1,2,5, 0,4,5]
    horizon = 6
    m = dict(x=x, A=[1,2,3,5,6], fixed=[0,4], lo=[0]*7,
             hi=[0,6,6,6,0,6,6], arcs=[(0,1,1),(1,2,1),(2,3,1),(4,5,4),
                                         (5,6,1),(2,5,0),(6,3,0)])
    # An off-goal interval contributes t_next - t; each goal departure costs one.
    c = [0]*len(x)
    constant = 0
    for start, route in routes:
        for j, (u,v) in enumerate(zip(route,route[1:])):
            replay.require(abs(u[0]-v[0])+abs(u[1]-v[1]) == 1, "unit step")
            if u == route[-1]:
                constant += 1
            else:
                c[start+j] -= 1
                c[start+j+1] += 1
    m.update(c=c, offset=constant)
    feasible = []
    attempted = 0
    for ra in combinations(range(1,horizon+1),3):
        for rb in combinations(range(1,horizon+1),2):
            attempted += 1
            y = [0,*ra,0,*rb]
            paths = [frames_at(y[:4],routes[0][1],horizon),
                     frames_at(y[4:],routes[1][1],horizon)]
            frames = list(zip(*paths))
            occupancy = [frame.index(g) for frame in frames if g in frame]
            order = [i for i,_ in groupby(occupancy)]
            physical = (rb[0]>=4 and order==[0,1,0] and
                        all(a!=b for a,b in frames) and
                        all(before!=after[::-1] for before,after in zip(frames,frames[1:])))
            algebraic = all(y[v]-y[u]>=w for u,v,w in m["arcs"])
            replay.require(physical==algebraic, ("physical/row discrepancy",y))
            if physical:
                sol = sum((a,b)!=(path[-1],path[-1]) for path in paths
                          for a,b in zip(path,path[1:]))
                replay.require(sol==constant+sum(a*b for a,b in zip(y,c)), "affine SOL")
                feasible.append((sol,y))
    advance = [(sol,y) for sol,y in feasible if all(a<=b for a,b in zip(y,x))]
    fp, ap = min(feasible), min(advance)
    replay.require(any(y==x for _,y in feasible) and ap[0]>fp[0], "strict gap")
    value, info = replay.run(m, routes, "Alg2")
    replay.require(info["branch"]=="low-cut" and value+constant==fp[0]
                   and info["candidate"]+constant==ap[0], "dispatch on crossing")
    return dict(routes=[cells for _,cells in routes], model=m, horizon=horizon,
                combinations=attempted, full_feasible=len(feasible), advance_feasible=len(advance),
                full_optimum=fp, advance_optimum=ap, dispatch=info)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    replay.require(not args.output.exists(), "choose a fresh output path")
    hashes={}
    def read(path):
        data=path.read_bytes()
        hashes[path.relative_to(replay.ROOT).as_posix()]=sha256(data).hexdigest()
        return json.loads(data)
    rows=[]
    dual=[]
    cases, _ = replay.load_physical_batch(read, hashes)
    for case,(m,routes,gold) in cases.items():
        m["fixed"]=sorted(set(range(len(m["x"])))-set(m["A"]))
        for block in range(-1,6):
            faults=("candidate","flow") if block%2==0 else ("flow","candidate")
            for fault in faults:
                result=trial(case,m,routes,gold,fault,block)
                if block>=0:
                    rows.append(result)
        if replay.reduced(replay.compact(m),"PL")[0]:
            dual.append(trial(case,m,routes,gold,"dual",0))
    substitution = reference_substitution(*cases["room_2"])
    witness=crossing()
    result=dict(input_hashes=hashes, fault_trials=rows, dual_checks=dual,
                reference_substitution=substitution, constructed=witness,
                fractional_certificates=fractional_certificates(),
                fallback_certificates=fallback_certificates())
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,separators=(",",":"),default=replay.json_rational)
        f.write("\n")
    print(Counter(row["reason"] for row in rows), "dual checks",len(dual))
    print(substitution)
    print(witness)


if __name__=="__main__":
    main()

