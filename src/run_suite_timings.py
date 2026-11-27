"""Time validated retiming calls on the two frozen benchmark suites."""

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch
import zipfile

import scipy.optimize._highs._highs_wrapper as highs_wrapper

import replay_frozen as frozen
from replay_directional_stop import ARMS, reduce_ulb
from replay_frozen import require
from run_retiming_scaling import THREADS, load_inputs, suffix_sol

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = 24


def build(graph, arm):
    """Identical work through the empty return, then one of two selection rules."""
    nodes, lower, upper, edges, cost = graph
    forward, reverse = ([[] for _ in nodes] for _ in range(2))
    for (u, v), slack in edges.items():
        forward[u].append((v, slack))
        reverse[v].append((u, slack))
    hm = frozen.distances([-v for v in lower], forward)
    hp = frozen.distances(upper, reverse)
    advance = [v if c > 0 else 0 for v, c in zip(hm, cost)]
    delay = [v if c < 0 else 0 for v, c in zip(hp, cost)]
    has_advance, has_delay = any(advance), any(delay)
    if not (has_advance or has_delay):
        return [], [], [], {}, []

    if arm == "B-sign":
        keep = [i for i in range(len(nodes)) if hm[i] or hp[i]]
    else:
        minus = frozen.distances([-v for v in advance], reverse) if has_advance else advance
        plus = frozen.distances([-v for v in delay], forward) if has_delay else delay
        keep = [i for i in range(len(nodes)) if minus[i] < 0 or plus[i] < 0]
    index = {u: j for j, u in enumerate(keep)}
    lb, ub = [-hm[i] for i in keep], [hp[i] for i in keep]
    rows = {}
    for (u, v), slack in edges.items():
        a, b = index.get(u), index.get(v)
        if a is None and b is not None:
            lb[b] = max(lb[b], -slack)
        elif a is not None and b is None:
            ub[a] = min(ub[a], slack)
        elif a is not None and b is not None:
            rows[a, b] = slack
    return [nodes[i] for i in keep], lb, ub, rows, [cost[i] for i in keep]


def suite_inputs():
    scaling, _, _, hashes = load_inputs()
    path = ROOT/"data/retiming_scaling.json"
    hashes[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    checks = {("B", q["case"], q["radius"]): q for q in json.loads(path.read_bytes())["quality"]}
    cases = {("B", n, r): case for (n, r), case in scaling.items()}
    archive = ROOT/"data/independent48_v1.zip"
    hashes[archive.relative_to(ROOT).as_posix()] = sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as z:
        for row in json.loads(z.read("results.json"))["cases"]:
            if row["status"] != "eligible" or not row["quality"]["arms"]["ULB"]["cols"]:
                continue
            key = ("A", row["case"], 3)
            inputs = json.loads(z.read(row["case"]+"/model.json"))
            model, plan = inputs["model"], inputs["plan"]
            x = model["x"]
            routes, pos = [], 0
            for agent, times in enumerate(plan["arrivals"]):
                require(x[pos:pos+len(times)] == times, "route times")
                routes.append((pos, [tuple(plan["frames"][t][agent]) for t in times]))
                pos += len(times)
            require(pos == len(x), "route coverage")
            model["fixed"] = sorted(set(range(pos)) - set(model["A"]))
            model["offset"] = plan["objective"] - sum(t*c for t, c in zip(x, model["c"]))
            cases[key] = model, routes, routes[row["event"]["a"]][0], row["prefix_and_join_sol"]
            checks[key] = row["quality"]
    require(set(cases) == set(checks) and len(scaling) == 35 and len(cases) == 49, "coverage")
    for key, (model, _, _, _) in cases.items():
        graph = frozen.compact(model)
        require(build(graph, "B-sign") == frozen.reduced(graph, "B-sign"), (key, "B-sign LP"))
        require(build(graph, "ULB") == reduce_ulb(graph), (key, "ULB LP"))
    return cases, checks, hashes


def measured(case, arm, presolve):
    model, routes, delayed, _ = case
    solver = frozen.linprog
    clock = []

    def call_solver(*args, **kwargs):
        clock.append(perf_counter_ns())
        result = solver(*args, options={"presolve": presolve}, **kwargs)
        clock.append(perf_counter_ns())
        return result

    with patch.object(frozen, "linprog", call_solver):
        t0 = perf_counter_ns()
        graph = frozen.compact(model)
        t1 = perf_counter_ns()
        reduced = build(graph, arm)
        t2 = perf_counter_ns()
        y, _ = frozen.solve_lp(reduced, model["x"])
        t3 = perf_counter_ns()
        sol = suffix_sol(model, y, routes, delayed)
        t4 = perf_counter_ns()
    require(len(clock) == (2 if reduced[0] else 0), "solver invocation")
    entry, end = clock if clock else (t2, t2)
    return dict(arm=arm, sol=sol, cols=len(reduced[0]), rows=len(reduced[3]),
                total_ns=t4-t0, graph_ns=t1-t0, reduction_ns=t2-t1, assembly_ns=entry-t2,
                solver_call_ns=end-entry, recovery_ns=t3-end, validation_ns=t4-t3)


def benchmark(cases, checks):
    pairs = []
    keys = list(cases)
    gc_enabled = gc.isenabled()
    try:
        gc.disable()
        for block in range(-2, BLOCKS):
            gc.collect()
            for pos in range(len(keys)):
                index = (pos+block) % len(keys)
                key = keys[index]
                on_first = (index + block) % 2 == 0
                for mode in (on_first, not on_first):
                    base_first = (index + block//2 + int(mode)) % 2 == 0
                    runs = [measured(cases[key], arm, mode)
                            for arm in (ARMS if base_first else ARMS[::-1])]
                    for run in runs:
                        gold = checks[key]["arms"][run["arm"]]
                        require(all(run[k] == gold[k] for k in ("sol", "cols", "rows")),
                                (key, "timed acceptance"))
                    if block >= 0:
                        pairs.append(dict(suite=key[0], case=key[1], radius=key[2], block=block+1,
                                          presolve=mode, presolve_first=on_first, runs=runs))
            print("Completed block", block+1, flush=True)
    finally:
        if gc_enabled:
            gc.enable()
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "choose a fresh output file")
    require(all(os.getenv(k) == "1" for k in THREADS), "set numerical thread counts to one")
    cases, checks, hashes = suite_inputs()
    pairs = benchmark(cases, checks)
    for path in [Path(__file__), *(ROOT/"src"/f for f in ("replay_frozen.py", "replay_directional_stop.py",
                 "run_retiming_scaling.py", "validate_solution.py"))]:
        hashes[path.resolve().relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    meta = dict(blocks=BLOCKS, warmups=2, gc="collect before each block, disabled during calls",
                threads={k: os.getenv(k) for k in THREADS}, host=platform.node(), cpu=platform.processor(),
                platform=platform.platform(), python=platform.python_version(), scipy=frozen.scipy.__version__,
                numpy=frozen.np.__version__, highs_wrapper_sha256=sha256(Path(highs_wrapper.__file__).read_bytes()).hexdigest(),
                finished=datetime.now(timezone.utc).isoformat(), input_sha256=hashes)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(metadata=meta, pairs=pairs), f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
