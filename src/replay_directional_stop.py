"""Check directional early stopping, then time B-sign and ULB on frozen inputs.

Run with --output PATH to create a fresh JSON ledger. replay_frozen remains the
hash-pinned reference implementation and supplies the shared solver and validator.
"""

import argparse
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch

import scipy.optimize._highs._highs_wrapper as highs_wrapper

import replay_frozen as frozen
from replay_frozen import require


ROOT = Path(__file__).resolve().parents[1]
BLOCKS = 6
ARMS = ("B-sign", "ULB")


def reduce_ulb(graph, labels=None):
    """Construct the ULB displacement LP. Optional diagnostics are untimed."""
    nodes, lower, upper, edges, cost = graph
    n = len(nodes)
    forward, reverse = ([[] for _ in nodes] for _ in range(2))
    for (u, v), slack in edges.items():
        forward[u].append((v, slack))
        reverse[v].append((u, slack))
    hm = frozen.distances([-v for v in lower], forward)
    hp = frozen.distances(upper, reverse)
    advance = [hm[i] if cost[i] > 0 else 0 for i in range(n)]
    delay = [hp[i] if cost[i] < 0 else 0 for i in range(n)]
    has_advance, has_delay = any(advance), any(delay)
    if not (has_advance or has_delay):
        if labels is not None:
            labels.update(advance=[0] * n, delay=[0] * n)
        return [], [], [], {}, []

    # Distances are the negatives of the strongest remaining labels.
    minus = frozen.distances([-v for v in advance], reverse) if has_advance else [0] * n
    plus = frozen.distances([-v for v in delay], forward) if has_delay else [0] * n
    if labels is not None:
        labels.update(advance=[-v for v in minus], delay=[-v for v in plus])
    kept = [i for i in range(n) if minus[i] < 0 or plus[i] < 0]
    index = {u: j for j, u in enumerate(kept)}
    lb, ub = [-hm[i] for i in kept], [hp[i] for i in kept]
    rows = {}
    for (u, v), slack in edges.items():
        a, b = index.get(u), index.get(v)
        if a is None and b is not None:
            lb[b] = max(lb[b], -slack)
        elif a is not None and b is None:
            ub[a] = min(ub[a], slack)
        elif a is not None and b is not None:
            rows[a, b] = slack
    return [nodes[i] for i in kept], lb, ub, rows, [cost[i] for i in kept]


def capture_passes(build, *args):
    """Capture the actual Dijkstra calls in one verification build."""
    results = []
    distances = frozen.distances

    def capture(initial, adjacency):
        result = distances(initial, adjacency)
        results.append(result.copy())
        return result

    with patch.object(frozen, "distances", capture):
        model = build(*args)
    return model, results


def verify_case(name, case):
    model, routes, gold = case
    graph = frozen.compact(model)
    old, passes = capture_passes(frozen.reduced, graph, "ULB")
    labels = {}
    new, actual = capture_passes(reduce_ulb, graph, labels)
    require(len(passes) == 4 and passes[:2] == actual[:2], (name, "capacities"))
    old_labels = [[-v for v in values] for values in passes[2:]]
    require(old_labels == [labels["advance"], labels["delay"]], (name, "labels"))
    active = [any(values) for values in old_labels]
    require(actual[2:] == [v for v, used in zip(passes[2:], active) if used],
            (name, "unexpected label traversal"))
    require(old == new, (name, "nodes, bounds, rows or objective"))

    feasible_count = None
    if routes is None:
        feasible = [y for y in product(range(4), repeat=len(model["x"]))
                    if all(y[i] == model["x"][i] for i in model["fixed"])
                    and all(y[v] - y[u] >= w for u, v, w in model["arcs"])]
        require(gold == min(sum(c*t for c, t in zip(model["c"], y)) for y in feasible),
                (name, "exhaustive full optimum"))
        feasible_count = len(feasible)
    scores = {}
    fixed_outside = set(range(len(model["x"]))) - set(new[0])
    for version, reduced in (("old", old), ("new", new)):
        y, _ = frozen.solve_lp(reduced, model["x"])
        require(all(y[i] == model["x"][i] for i in fixed_outside), (name, "lift"))
        if not reduced[0]:
            require(y == model["x"], (name, "empty return"))
        scores[version] = frozen.validate_delivered_lift(model, y, routes)
        require(scores[version] == gold, (name, version, "full optimum"))
    return dict(case=name, nodes=graph[0], advance=labels["advance"], delay=labels["delay"],
                support=new[0], old_passes=len(passes), new_passes=len(actual),
                old_value=scores["old"], new_value=scores["new"], full_value=gold,
                offset=model.get("offset", 0), feasible_count=feasible_count)


def observed_run(case, arm):
    model, routes, _ = case
    begin = perf_counter_ns()
    graph = frozen.compact(model)
    reduced = frozen.reduced(graph, "B-sign") if arm == "B-sign" else reduce_ulb(graph)
    built = perf_counter_ns()
    y, _ = frozen.solve_lp(reduced, model["x"])
    recovered = perf_counter_ns()
    score = frozen.validate(model, y, routes)
    end = perf_counter_ns()
    return dict(arm=arm, ns=end-begin, build_ns=built-begin,
                solve_recover_ns=recovered-built, validate_ns=end-recovered,
                cols=len(reduced[0]), rows=len(reduced[3]), value=score)


def benchmark(physical, shape, presolve):
    names = sorted(physical)
    blocks = []
    # Use the frozen LP adapter unchanged; bind the identical solver option
    # for both arms before warmup and outside all measured intervals.
    with patch.object(frozen, "linprog", partial(frozen.linprog, options={"presolve": presolve})):
        for name in names:
            for arm in ARMS + ARMS[::-1]:
                warm = observed_run(physical[name], arm)
                require(warm["value"] == physical[name][2], (name, arm, "warmup"))
        for block in range(BLOCKS):
            for position, name in enumerate(names[block:] + names[:block]):
                order = ARMS if (names.index(name) + block) % 2 == 0 else ARMS[::-1]
                runs = [observed_run(physical[name], arm) for arm in order]
                ulb_cols = len(shape[name + "/ULB"]["nodes"])
                base_cols = len(shape[name + "/B"]["nodes"]) if ulb_cols else 0
                for row in runs:
                    expected = base_cols if row["arm"] == "B-sign" else ulb_cols
                    require(row["cols"] == expected and row["value"] == physical[name][2],
                            (name, row["arm"], "timed result"))
                by_arm = {row["arm"]: row["ns"] for row in runs}
                blocks.append(dict(case=name, block=block+1, position=position+1, runs=runs,
                                   difference_ns=by_arm["B-sign"] - by_arm["ULB"]))
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen input and source digests")
    args = parser.parse_args()
    require(not args.output.exists(), "choose an unused output path")
    manifest = json.loads(args.manifest.read_bytes())
    hashes = {}

    def read(path):
        data = path.read_bytes()
        hashes[path.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
        return json.loads(data)

    physical, shape = frozen.load_physical_batch(read, hashes)
    cases = physical.copy()
    for rec in read(frozen.RESULTS / "advance_domain_v1/small.json"):
        n = len(rec["x"])
        cases[str(rec["seed"])] = (dict(rec, lo=[0]*n, hi=[3]*n), None, rec["full_cost"])
    require(len(physical) == 7 and len(cases) == 71, "frozen cohort")
    for source in (Path(frozen.__file__), ROOT / "src/validate_solution.py"):
        hashes[source.relative_to(ROOT).as_posix()] = sha256(source.read_bytes()).hexdigest()
    for path, digest in hashes.items():
        require(digest == manifest["sources"][path]["sha256"], ("frozen hash", path))
    for model, _, _ in cases.values():
        model["fixed"] = sorted(set(range(len(model["x"]))) - set(model["A"]))
    started = datetime.now(timezone.utc).isoformat()
    checks = [verify_case(name, case) for name, case in cases.items()]
    runs = {key: benchmark(physical, shape, option)
            for key, option in (("presolve_on", True), ("presolve_off", False))}
    metadata = dict(started=started, finished=datetime.now(timezone.utc).isoformat(),
                    host=platform.node(), platform=platform.platform(), cpu=platform.processor(),
                    logical_cpus=os.cpu_count(), python=platform.python_version(),
                    scipy=frozen.scipy.__version__, numpy=frozen.np.__version__,
                    networkx=frozen.nx.__version__, method="highs-ds",
                    highs_wrapper_sha256=sha256(Path(highs_wrapper.__file__).read_bytes()).hexdigest(),
                    thread_env={k: os.getenv(k) for k in
                                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                    driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    input_sha256=hashes, paired_blocks_per_case=BLOCKS,
                    warmup_order=list(ARMS + ARMS[::-1]))
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(dict(metadata=metadata, checks=checks, timings=runs), handle,
                  ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    print(f"{len(checks)} verified inputs; {sum(map(len, runs.values()))} paired blocks.")


if __name__ == "__main__":
    main()
