"""Cross-check native pilot outputs against the frozen Python implementation."""

from collections import Counter
from itertools import permutations
import json

from prepare_inputs import historical, frame_cost

ref = historical.ref
ARMS = ("Full", "B-sign", "ULB", "Two-stage")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def model_for(row):
    model = {k: row[k] for k in ("x", "lo", "hi", "c", "A", "offset")}
    model.update(arcs=row["old_rows"], fixed=sorted(set(range(len(row["x"]))) - set(row["A"])))
    return model


def routes_for(row):
    start = 0
    routes = []
    for path in row["routes"]:
        routes.append((start, [tuple(row["cells"][i]) for i in path]))
        start += len(path)
    return routes


def validate_schedules(row, schedules):
    routes = routes_for(row)
    model = model_for(row)
    costs = []
    for y in schedules:
        ref.require(all(isinstance(t, int) for t in y), "noninteger schedule")
        ref.require(y[row["delayed"]] == 0 and y[row["delayed"] + 1] >= 10, "event delay at join")
        # The historical validator independently checks the full old row set
        # and expands robot trajectories independently of the native checker.
        if all(w == 1 for w in row["weights"]):
            actual = ref.validate(model, y, routes) + row["offset"]
        else:
            physical = dict(model, c=model["c"].copy())
            for weight, (start, cells) in zip(row["weights"], routes):
                ids = range(start, start + len(cells))
                ref.require(all(physical["c"][i] % weight == 0 for i in ids), "weight divisibility")
                for i in ids:
                    physical["c"][i] //= weight
            physical["offset"] = frame_cost(routes, row["x"], [1] * len(routes)) - sum(
                c * t for c, t in zip(physical["c"], row["x"]))
            ref.validate(physical, y, routes)
            actual = frame_cost(routes, y, row["weights"])
            ref.require(actual == row["offset"] + sum(c * t for c, t in zip(row["c"], y)),
                        "weighted physical objective")
        costs.append(actual)
    return costs


def slow_earliest(row):
    y = row["lo"].copy()
    for _ in y:
        changed = False
        for u, v, w in row["old_rows"]:
            t = y[u] + w
            if t > y[v]:
                y[v] = t
                changed = True
        ref.require(all(t <= h for t, h in zip(y, row["hi"])), "old rows violate windows")
        if not changed:
            return y
    raise ValueError("positive cycle in archive")


def verify_audit(inputs, entries):
    ref.require(len(entries) == len(inputs), "audit coverage")
    gold = {}
    differences = []
    for entry in entries:
        key = entry["id"]
        row = inputs[key]
        costs = validate_schedules(row, entry["schedules"])
        old, chain = (set(map(tuple, r)) for r in (row["old_rows"], entry["rows"]))
        x = row["x"]
        omitted = old - chain
        ref.require(all(w == 0 and x[v] - x[u] > 0 for u, v, w in omitted),
                    (key, "omitted non-precedence or tight rows"))
        ref.require(all(w == 1 and (u, v, 10) in old for u, v, w in chain - old),
                    (key, "unexpected new row"))
        ref.require(entry["earliest"] == slow_earliest(row), (key, "earliest times"))
        model = model_for(row)
        graph = ref.compact(model)
        advance = ref.reduced(graph, "PL")[0]
        ulb = ref.reduced(graph, "ULB")[0]
        have = entry["support"]
        ref.require(have["minus"] == advance and sorted(set(have["minus"]) | set(have["plus"])) == ulb,
                    (key, "support IDs"))
        optimum = entry["old_full"]["sol"]
        ref.require(row["expected"] in (None, optimum), (key, "archive objective"))
        runs = entry["runs"]
        ref.require(tuple(r["arm"] for r in runs) == ARMS, (key, "audit arms"))
        for r in [*runs, entry["old_full"]]:
            ref.require(r["sol"] == costs[r["schedule"]] == optimum, (key, r["arm"], "audit objective"))
        if "both_required" in row:
            ref.require(runs[-1]["branch"] == "fallback", (key, "expected fallback"))
        gold[key] = optimum
        differences.append({"id": key, "old_rows": len(row["old_rows"]), "chain_rows": len(entry["rows"]),
                            "support": len(ulb), "objective": optimum, "archived_optimum": row["expected"],
                            "two_stage_branch": runs[-1]["branch"]})
    return gold, differences


def verify_timing(inputs, records, gold):
    by_id = {key: [] for key in inputs}
    schedules = {}
    for row in records:
        if "schedules" in row:
            ref.require(row["id"] not in schedules, "duplicate schedule record")
            schedules[row["id"]] = validate_schedules(inputs[row["id"]], row["schedules"])
        else:
            by_id[row["id"]].append(row)
    ref.require(set(schedules) == set(inputs) == set(gold), "timing coverage")
    for key, blocks in by_id.items():
        ref.require([b["block"] for b in blocks] == list(range(-1, 25)), (key, "block sequence"))
        orders = Counter(tuple(r["arm"] for r in b["runs"]) for b in blocks if b["block"] > 0)
        ref.require(orders == Counter(permutations(ARMS)), (key, "unbalanced orders"))
        for b in blocks:
            for r in b["runs"]:
                ref.require(r["sol"] == schedules[key][r["schedule"]] == gold[key],
                            (key, r["arm"], "timed objective"))
                ref.require(0 < sum(r["stages"].values()) <= r["total_ns"], (key, "stage timing"))
                if "both_required" in inputs[key] and r["arm"] == "Two-stage":
                    ref.require(r["branch"] == "fallback", (key, "timed fallback"))
    return by_id
