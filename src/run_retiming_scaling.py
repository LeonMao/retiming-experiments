"""Verify and time nested adjustable domains on the seven frozen trajectories."""

import argparse
from collections import deque
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch

import replay_frozen as frozen
from replay_directional_stop import ARMS, BLOCKS, reduce_ulb
from replay_frozen import require
from validate_solution import parse_result


ROOT = Path(__file__).resolve().parents[1]
RADII = (3, 6, 10, 20, "full")
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def domains(model, seeds):
    x = model["x"]
    adjacent = [set() for _ in x]
    for u, v, lag in model["arcs"]:
        if x[v] - x[u] == lag:
            adjacent[u].add(v)
            adjacent[v].add(u)
    distance = dict.fromkeys(seeds, 0)
    queue = deque(distance)
    while queue:
        u = queue.popleft()
        if distance[u] < 20:
            for v in adjacent[u]:
                if v not in distance:
                    distance[v] = distance[u] + 1
                    queue.append(v)
    original = set(model["A"])
    all_visits = set(range(len(x)))
    previous = set()
    for radius in RADII:
        allowed = all_visits if radius == "full" else set(model["S"]).union(
            i for i, d in distance.items() if d <= radius and model["lo"][i] < model["hi"][i])
        require(previous <= allowed and (radius != 3 or allowed == original), "domain membership")
        yield radius, dict(model, A=sorted(allowed), fixed=sorted(all_visits - allowed))
        previous = allowed


def load_inputs():
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[path.relative_to(ROOT).as_posix()] = sha256(raw).hexdigest()
        return json.loads(raw)

    physical, shape = frozen.load_physical_batch(read, hashes)
    cases = read(frozen.FINAL / "cases.json")
    archive = read(ROOT / "data/directional_stop_replay.json")
    experiments = {}
    for name, (model, routes, gold) in physical.items():
        file = frozen.FINAL / (name + ".txt")
        raw = file.read_bytes()
        digest = sha256(raw).hexdigest()
        require(digest == cases[name]["sha"], "original trajectory fingerprint")
        hashes[file.relative_to(ROOT).as_posix()] = digest
        _, frames = parse_result(raw.decode())
        event = cases[name]["event"]
        tick, agent = event["t"], event["a"]
        initial = [cells[0] for _, cells in routes]
        require(initial == frames[tick], "prefix and suffix endpoints")
        require(frames[tick + 1][agent] != initial[agent], "event departure")
        require(frames[tick + 1][event["b"]] == initial[agent], "event successor")
        goals = [cells[-1] for _, cells in routes]
        require(goals == frames[-1], "suffix goals")
        # The original event frame is retained; suffix frame zero repeats it.
        prefix = frames[:tick + 1] + [initial]
        prefix_loss = 0
        for before, after in zip(prefix, prefix[1:]):
            require(len(set(before)) == len(before) and len(set(after)) == len(after), "prefix vertex")
            transitions = set(zip(before, after))
            require(all(abs(a[0]-b[0])+abs(a[1]-b[1]) <= 1 and
                        (a == b or (b, a) not in transitions) for a, b in transitions), "prefix step")
            prefix_loss += sum(a != goal or b != goal for a, b, goal in zip(before, after, goals))
        start, cells = routes[agent]
        require(len(cells) > 1 and (start, start+1, 10) in map(tuple, model["arcs"]), "event row")
        for radius, domain in domains(model, cases[name]["audit"]["seeds"]):
            experiments[name, radius] = domain, routes, start, prefix_loss
    for path, digest in archive["metadata"]["input_sha256"].items():
        if path in hashes:
            require(hashes[path] == digest, "archived input " + path)
    return experiments, shape, archive, hashes


def suffix_sol(model, schedule, routes, delayed):
    require(schedule[delayed] == 0 and schedule[delayed+1] >= 10, "event delay at join")
    return frozen.validate(model, schedule, routes) + model["offset"]


def quality(case):
    model, routes, delayed, prefix_loss = case
    x = model["x"]
    reference = suffix_sol(model, x, routes, delayed)
    graph = frozen.compact(model)
    nodes, lo, hi, edges, cost = graph
    earlier = nodes, lo, [min(0, upper) for upper in hi], edges, cost
    labels = {}
    representations = {"F": graph, "F-advance": earlier, "PL": frozen.reduced(graph, "PL"),
                       "B-sign": frozen.reduced(graph, "B-sign"), "ULB": reduce_ulb(graph, labels)}
    record = {}
    for arm, representation in representations.items():
        y, dual = frozen.solve_lp(representation, x, reference)
        sol = suffix_sol(model, y, routes, delayed)
        require(sol == dual, (arm, "dual bound"))
        if arm in ("PL", "F-advance"):
            require(all(a <= b for a, b in zip(y, x)), "advance-only lift")
        if arm == "PL":
            cut, target = frozen.certify(graph, y, x)
        record[arm] = dict(sol=sol, full_trajectory_sol=prefix_loss + sol, dual=int(dual),
                           cols=len(representation[0]), rows=len(representation[3]),
                           lift_sha256=sha256(json.dumps(y).encode()).hexdigest())
    full, advance = record["F"]["sol"], record["PL"]["sol"]
    require(full == record["ULB"]["sol"] == record["B-sign"]["sol"], "full-domain equality")
    require(full <= advance == record["F-advance"]["sol"] <= reference, "ordered optima")
    require((cut == target) == (full == advance), "independent directional certificate")
    return dict(reference=reference, prefix_and_join_sol=prefix_loss, arms=record,
                bounds_cols=len(frozen.reduced(graph, "B")[0]),
                advance_support=sum(v > 0 for v in labels["advance"]),
                delay_support=sum(v > 0 for v in labels["delay"]),
                extra=reference-full, delay_gain=advance-full, cut=int(cut), cut_target=int(target))


def measured(case, arm, presolve):
    model, routes, delayed, _ = case
    solver = frozen.linprog
    clock = {}

    def call_solver(*args, **kwargs):
        clock["entry"] = perf_counter_ns()
        result = solver(*args, options={"presolve": presolve}, **kwargs)
        clock["exit"] = perf_counter_ns()
        return result

    with patch.object(frozen, "linprog", call_solver):
        t0 = perf_counter_ns()
        graph = frozen.compact(model)
        t1 = perf_counter_ns()
        reduced = frozen.reduced(graph, arm) if arm == "B-sign" else reduce_ulb(graph)
        t2 = perf_counter_ns()
        y, _ = frozen.solve_lp(reduced, model["x"])
        t3 = perf_counter_ns()
        sol = suffix_sol(model, y, routes, delayed)
        t4 = perf_counter_ns()
    entry, end = clock.get("entry", t2), clock.get("exit", t2)
    return dict(arm=arm, sol=sol, cols=len(reduced[0]), rows=len(reduced[3]), total_ns=t4-t0,
                graph_ns=t1-t0, reduction_ns=t2-t1, assembly_ns=entry-t2,
                solver_call_ns=end-entry, recovery_ns=t3-end, validation_ns=t4-t3)


def benchmark(experiments, checks):
    names = sorted({name for name, _ in experiments})
    records = []
    for block in range(-2, BLOCKS):
        for i in range(len(names)):
            name = names[(i+block) % len(names)]
            for j in range(len(RADII)):
                radius = RADII[(j+block+i) % len(RADII)]
                index = names.index(name) + RADII.index(radius)
                settings = (True, False) if (index+block) % 2 == 0 else (False, True)
                for presolve in settings:
                    order = ARMS if (index+block+int(presolve)) % 2 == 0 else ARMS[::-1]
                    pair = [measured(experiments[name, radius], arm, presolve) for arm in order]
                    for row in pair:
                        expected = checks[name, radius]["arms"][row["arm"]]
                        require(all(row[k] == expected[k] for k in ("sol", "cols", "rows")),
                                (name, radius, row["arm"], "timed acceptance"))
                    if block >= 0:
                        records.append(dict(case=name, radius=radius, block=block+1,
                                            presolve=presolve, runs=pair))
        print("Completed block", block+1, flush=True)
    return records


def native_log(experiments):
    solver = partial(frozen.linprog, options={"presolve": True, "disp": True})
    with patch.object(frozen, "linprog", solver):
        for (name, radius), (model, _, _, _) in experiments.items():
            graph = frozen.compact(model)
            for arm in ARMS:
                reduced = frozen.reduced(graph, arm) if arm == "B-sign" else reduce_ulb(graph)
                print("MODEL", name, radius, arm, len(reduced[0]), len(reduced[3]), flush=True)
                frozen.solve_lp(reduced, model["x"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--native-log", action="store_true")
    args = parser.parse_args()
    require(all(os.getenv(key) == "1" for key in THREADS), "set numeric thread counts to one")
    experiments, shape, archive, hashes = load_inputs()
    if args.native_log:
        native_log(experiments)
        return
    require(not args.output.exists(), "choose a fresh output path")
    checks = {}
    for (name, radius), case in experiments.items():
        record = quality(case)
        score = record["arms"]["F"]["sol"]
        if radius == 3:
            previous = next(r for r in archive["checks"] if r["case"] == name)
            require(score == previous["full_value"] + previous["offset"] and
                    record["arms"]["ULB"]["cols"] == len(previous["support"]) and
                    record["bounds_cols"] == len(shape[name+"/B"]["nodes"]), "3-hop archive")
        else:
            prior = checks[name, RADII[RADII.index(radius)-1]]["arms"]["F"]["sol"]
            require(score <= prior, "nested optima")
        checks[name, radius] = record
        print(name, radius, "full", score, "extra", record["extra"], "delay", record["delay_gain"],
              flush=True)
    timings = benchmark(experiments, checks)
    import scipy.optimize._highs._highs_wrapper as wrapper
    metadata = dict(host=platform.node(), cpu=platform.processor(), platform=platform.platform(),
                    python=platform.python_version(), scipy=frozen.scipy.__version__,
                    numpy=frozen.np.__version__, networkx=frozen.nx.__version__,
                    highs_wrapper_sha256=sha256(Path(wrapper.__file__).read_bytes()).hexdigest(),
                    threads={k: os.environ[k] for k in THREADS}, blocks=BLOCKS,
                    finished=datetime.now(timezone.utc).isoformat(), input_sha256=hashes)
    for path in (Path(__file__), Path(frozen.__file__), ROOT/"src/replay_directional_stop.py",
                 ROOT/"experiments/protocols/retiming_scaling_v1/PROTOCOL.md"):
        hashes[path.resolve().relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    rows = [dict(case=n, radius=r, **rec) for (n, r), rec in checks.items()]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(metadata=metadata, quality=rows, pairs=timings), stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
