"""Build the two native retiming domains of each feasible first candidate."""

from collections import defaultdict
from contextlib import ExitStack, nullcontext
from itertools import chain
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from formal_inputs import PROTOCOL, ROOT, WORK, digest, freeze, frozen_bytes, load
from restore_independent_driver import STAGE
from run_independent_tasks import load_driver
from validate_solution import load_map, parse_result


class InvalidOrder(ValueError):
    pass


class RouteOrders:
    def __init__(self, routes):
        self.routes = routes
        self.cells = sorted({tuple(p) for p in chain.from_iterable(routes)})
        index = {p: i for i, p in enumerate(self.cells)}
        self.encoded = [[index[tuple(p)] for p in route] for route in routes]
        self.by_cell = [[] for _ in self.cells]
        self.cell = []
        self.owner = []
        self.terminal = set()
        for agent, route in enumerate(self.encoded):
            for cell in route:
                self.by_cell[cell].append(len(self.cell))
                self.cell.append(cell)
                self.owner.append(agent)
            self.terminal.add(len(self.cell) - 1)

    def orders(self, rows):
        # Occupancy u-1 before v is encoded by arrival(v) >= departure(u-1).
        # Ranks come from the candidate relations while its times are unknown.
        rank = [0] * len(self.cell)
        cross_pairs = [0] * len(self.by_cell)
        present = set()
        for u, v, lag in rows:
            if lag:
                continue
            i = u - 1
            if i < 0 or self.cell[i] != self.cell[v] or self.owner[i] != self.owner[u]:
                raise ValueError(f"Unexpected occupancy row: {(u, v, lag)}")
            if (v, i) in present:
                raise InvalidOrder("conflicting candidate cell precedences")
            if (i, v) not in present:
                present.add((i, v))
                rank[v] += 1
                cross_pairs[self.cell[v]] += 1
        order = []
        for cell, visits in enumerate(self.by_cell):
            earlier_by_agent = defaultdict(int)
            same_robot_pairs = 0
            for i in visits:
                rank[i] += earlier_by_agent[self.owner[i]]
                same_robot_pairs += earlier_by_agent[self.owner[i]]
                earlier_by_agent[self.owner[i]] += 1
            ordered = sorted(visits, key=rank.__getitem__)
            if (cross_pairs[cell] + same_robot_pairs != len(visits) * (len(visits) - 1) // 2
                    or [rank[i] for i in ordered] != list(range(len(ordered)))):
                raise InvalidOrder("cyclic or incomplete candidate cell precedence")
            if any(i in self.terminal for i in ordered[:-1]):
                raise InvalidOrder("a terminal visit precedes another visit")
            order.append(ordered)
        return order

    def chain_rows(self, rows, orders):
        result = {(u, v, w) for u, v, w in rows if w > 0}
        for visits in orders:
            for i, j in zip(visits, visits[1:]):
                if self.owner[i] != self.owner[j]:
                    result.add((i + 1, j, 0))
        return result


def expand(x, compact_rows, seeds, local):
    adjacent = [[] for _ in x]
    for u, v, w in compact_rows:
        if x[v] - x[u] == w:
            adjacent[u].append(v)
            adjacent[v].append(u)
    frontier = set(seeds)
    reached = set(frontier)
    for _ in range(3):
        frontier = {v for u in frontier for v in adjacent[u]} - reached
        reached.update(frontier)
    return sorted(reached | set(local))


def prepare_event(driver, trace, grid, emit=lambda *_: None, event=None, reuse_geometry=False):
    if event is None:
        event = driver.auto.event(trace)
    if event is None:
        return None, None, None
    args = trace, grid, event, 10
    table = driver.Table(grid, trace[-1])
    begin = perf_counter_ns()
    with ExitStack() as scopes:
        scopes.enter_context(patch.dict(driver.joint, resolver=table.resolver))
        if not reuse_geometry:
            scopes.enter_context(driver.live.ref.enabled(args))
        scopes.enter_context(patch.object(driver.H, "analyze", driver.auto.lean))
        ctx = driver.H.prepare(args, emit)
        ranking = driver.live.rule.selection(ctx, "new")
    return event, ctx, dict(candidate_ranking=list(ranking), ranking_with_reference_ns=perf_counter_ns() - begin)


def build_first(driver, local_solver, trace, grid, team):
    event, ctx, ranking = prepare_event(driver, trace, grid)
    if event is None:
        return {"status": "no_event"}, []
    descriptor = dict(event=event, **ranking)
    if not ranking["candidate_ranking"]:
        return dict(descriptor, status="no_candidate"), []
    gid = ranking["candidate_ranking"][0]
    result, domains = build_ranked(driver, local_solver, trace, grid, team, event, ctx, gid,
                                   candidate_topology(ctx))
    return dict(descriptor, **result), domains


def candidate_topology(ctx):
    _, model, _, idx, *_ = ctx
    old_rows = [idx.arc(e) for e in idx.base]
    topology = RouteOrders(model["routes"])
    before = topology.chain_rows(old_rows, topology.orders(old_rows))
    return topology, before


def build_ranked(driver, local_solver, trace, grid, team, event, ctx, gid, topology_data,
                 validate_stage=None, radius=None, reuse_geometry=False):
    job, model, groups, idx, incumbent, joined, check_join, _ = ctx
    descriptor = dict(candidate=gid)
    candidate, _ = driver.H.order_edges(model, set(groups[gid]["members"]))
    new_rows = [idx.arc(e) for e in candidate]
    topology, before = topology_data
    try:
        order = topology.orders(new_rows)
    except InvalidOrder as exc:
        return dict(descriptor, status="infeasible_candidate_order", reason=str(exc)), []
    compact = topology.chain_rows(new_rows, order)
    changed = before ^ compact
    seeds = sorted({node for u, v, _ in changed for node in (u, v)})
    baseline = list(chain.from_iterable(job["incumbent_arrivals"]))
    witness = driver.WitnessFilter(idx)
    witness.earliest = baseline
    feasible, _ = witness.feasible(candidate)
    if not feasible:
        return dict(descriptor, status="infeasible_first_repair", changed_rows=len(changed)), []
    local = sorted(witness.patch)
    coeff = list(chain.from_iterable(model["coefficients"]))
    x, _ = local_solver(witness, candidate, baseline, coeff, local)
    t, agent = event["t"], event["a"]

    def checked_reference():
        plan = driver.live.witness(model, driver.live.split(idx, x))
        geometry = nullcontext() if reuse_geometry else driver.live.ref.enabled((trace, grid, event, 10))
        with geometry:
            driver.H.validate(job, plan, grid)
            sol = plan["objective"]
            if check_join(plan["frames"]) != joined + sol - incumbent:
                raise ValueError("Candidate repair failed prefix or objective check")
        if list(map(tuple, plan["frames"][0])) != list(map(tuple, trace[t])):
            raise ValueError("Candidate repair starts at a different disturbance frame")
        onset = idx.offset[agent]
        if x[onset] != 0 or x[onset + 1] < 10:
            raise ValueError("Candidate repair lost hard delay")
        return sol, onset

    sol, onset = checked_reference() if validate_stage is None else validate_stage(checked_reference)
    a3 = expand(x, compact, seeds, local) if radius != "full" else None
    row = dict(suite="Formal", case=team["id"], x=x, lo=idx.lo, hi=idx.hi, c=coeff,
               cells=topology.cells, routes=topology.encoded, orders=order,
               weights=[1] * len(model["routes"]), delayed=onset,
               extra=[e for e in new_rows if e[2] > 1], old_rows=new_rows, expected=None,
               offset=sol - sum(t * c for t, c in zip(x, coeff)))
    result = []
    for scale in (3, "full") if radius is None else (radius,):
        adjustable = a3 if scale == 3 else list(range(len(x)))
        result.append(dict(row, id=f"Formal/{team['id']}/{scale}", radius=scale, A=adjustable))
    descriptor.update(status="feasible", local_visits=local, expansion_seeds=seeds,
                      reference_sol=sol, incumbent_sol=incumbent, first_gain=incumbent - sol,
                      original_joined_sol=joined, a3_size=None if a3 is None else len(a3), full_size=len(x),
                      order_sha256=digest(str(order).encode()),
                      reference_sha256=digest(str(x).encode()))
    return descriptor, result


def main():
    manifest_path = PROTOCOL / "formal_manifest.json"
    manifest = load(manifest_path)
    planning = load(WORK / "generation.json")
    if planning["manifest_sha256"] != digest(manifest_path.read_bytes()):
        raise ValueError("Planning records differ from the formal manifest")
    generation = {r["context"]["team"]: r for r in planning["records"]}
    restore = STAGE / "restore.json"
    for name, checksum in load(restore)["native_sha256"].items():
        if digest((STAGE / name).read_bytes()) != checksum:
            raise ValueError(f"Restored ranker or repair binary changed: {name}")
    driver_signature = dict(repair_source_sha256=digest(Path(__file__).read_bytes()),
                            adapter_source_sha256=digest((ROOT / "src/run_independent_tasks.py").read_bytes()),
                            restoration_sha256=digest(restore.read_bytes()))
    driver, local_solver = load_driver()
    for team in manifest["teams"]:
        directory = WORK / "plans" / team["id"]
        repair = directory / "repair.json"
        src = generation[team["id"]]
        signature = dict(manifest_sha256=planning["manifest_sha256"],
                         trace_sha256=src.get("trace_sha256"), **driver_signature)
        if repair.exists():
            if load(repair)["signature"] != signature:
                raise ValueError(f"Repair output has a different signature: {team['id']}")
            continue
        if src["status"] != "generated":
            row, domains = {"status": src["status"]}, []
        else:
            trace_file = directory / "trace.txt"
            if digest(trace_file.read_bytes()) != src["trace_sha256"]:
                raise ValueError(f"Scenario trace changed: {team['id']}")
            _, trace = parse_result(trace_file.read_text())
            grid = load_map(WORK / "maps" / team["map"])
            row, domains = build_first(driver, local_solver, trace, grid, team)
        if domains:
            frozen_bytes(directory / "domains.json", (json.dumps(domains, separators=(",", ":")) + "\n").encode())
        freeze(repair, dict(signature=signature, **row))
        print("Repair", team["id"], row["status"], row.get("first_gain", ""), flush=True)


if __name__ == "__main__":
    main()
