"""Verify the formal 2 by 2 deadline and priority objective experiment."""

from argparse import ArgumentParser
import json
from pathlib import Path

from formal_inputs import PROTOCOL, digest, freeze, load
from verify import frame_cost, model_for, read_jsonl, ref, routes_for, validate_schedules


def weighted_and_relaxed(row, routes, team, priority, delta):
    result = dict(row, hi=row["hi"].copy(), c=row["c"].copy())
    chosen = set(team["priority_robots"]) if priority else set()
    weights = [10 if agent in chosen else 1 for agent in range(len(routes))]
    allowed = set(row["A"])
    terminal_bounds = {row["hi"][start + len(cells) - 1] for start, cells in routes if len(cells) > 1}
    if len(terminal_bounds) != 1:
        raise ValueError("Expected one shared original deadline")
    horizon = terminal_bounds.pop()
    for agent, (start, cells) in enumerate(routes):
        if row["lo"][start] != 0 or row["hi"][start] != 0:
            raise ValueError(f"First visit is not fixed at zero: {row['id']}")
        for k in range(len(cells)):
            i = start + k
            result["c"][i] *= weights[agent]
            if k > 0:
                original_deadline = horizon - (len(cells)-1-k)
                if row["hi"][i] != original_deadline:
                    raise ValueError(f"Non-deadline visit bound: {row['id']} {i}")
                if i in allowed:
                    result["hi"][i] += delta
    result["weights"] = weights
    objective = frame_cost(routes, result["x"], weights)
    result["offset"] = objective - sum(c * x for c, x in zip(result["c"], result["x"]))
    return result, objective


def quantities(domain):
    nodes, lower, upper, rows, cost = domain
    forward, reverse = ([[] for _ in nodes] for _ in range(2))
    for (u, v), slack in rows.items():
        forward[u].append((v, slack))
        reverse[v].append((u, slack))
    hm = ref.distances([-v for v in lower], forward)
    hp = ref.distances(upper, reverse)
    lm = [-r for r in ref.distances([-h if c > 0 else 0 for h,c in zip(hm,cost)], reverse)]
    lp = [-r for r in ref.distances([-h if c < 0 else 0 for h,c in zip(hp,cost)], forward)]
    um = [n for n, l in zip(nodes, lm) if l > 0]
    up = [n for n, l in zip(nodes, lp) if l > 0]
    return dict(hm=hm, hp=hp, lm=lm, lp=lp, um=um, up=up)


def solve(row, team, routes, priority, delta):
    case, reference = weighted_and_relaxed(row, routes, team, priority, delta)
    graph = ref.compact(model_for(case))
    nodes, lb, ub, edges, c = graph
    support = quantities(graph)
    arms = dict(full=graph, advance=(nodes, lb, [0]*len(nodes), edges, c),
                delay=(nodes, [0]*len(nodes), ub, edges, c), ulb=ref.reduced(graph, "ULB"))
    if set(arms["ulb"][0]) != set(support["um"]) | set(support["up"]):
        raise ValueError("Inconsistent support set")
    schedules, objectives = [], {}
    for name, model in arms.items():
        y, bound = ref.solve_lp(model, case["x"], reference)
        schedules.append(y)
        objectives[name] = int(bound)
    checked = validate_schedules(case, schedules)
    if list(objectives.values()) != checked:
        raise ValueError("Certified and physical objectives differ")
    f, a, d, u = (objectives[n] for n in ("full", "advance", "delay", "ulb"))
    if not f == u <= min(a, d) or max(a, d) > reference:
        raise ValueError("Objective nesting violation")
    record = dict(priority=priority, deadline_extension=delta, reference=reference,
                  objectives=objectives, advance_gap=a-f, delay_gap=d-f,
                  both_required=a>f and d>f, support_sizes={n: len(support[n]) for n in ("um","up")},
                  support_hashes={n: digest(json.dumps(value).encode()) for n, value in support.items()})
    return record, support


def test_extension(base, wide):
    a, a_support = base
    b, b_support = wide
    if (a["objectives"]["advance"] != b["objectives"]["advance"]
            or a["objectives"]["full"] < b["objectives"]["full"]
            or a["advance_gap"] > b["advance_gap"]):
        raise ValueError("Deadline objective invariance/monotonicity failed")
    if any(a_support[k] != b_support[k] for k in ("hm","lm","um")):
        raise ValueError("Deadline changed advance capacities, labels or support")
    if any(after < before for key in ("hp","lp") for before, after in zip(a_support[key], b_support[key])):
        raise ValueError("Delay capacity or label decreased")
    if not set(a_support["up"]) <= set(b_support["up"]):
        raise ValueError("Delay support contracted")


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = load(PROTOCOL / "formal_manifest.json")
    verified = load(source.parent / "verification.json")
    if digest(source.read_bytes()) != verified["input_sha256"]:
        raise ValueError("Expected the independently verified formal domains")
    teams = {r["id"]: r for r in manifest["teams"]}
    # A negative-cost visit blocked only by the unrelaxed deadline.
    base = quantities(([0], [0], [0], {}, [-1]))
    wide = quantities(([0], [0], [10], {}, [-1]))
    assert not base["up"] and wide["up"] == [0]
    results = []
    for row in read_jsonl(source):
        file = output / (row["case"] + "-" + str(row["radius"]) + ".json")
        identity = dict(input_sha256=verified["input_sha256"],
                        source_sha256=digest(Path(__file__).read_bytes()), domain=row["id"])
        if file.exists():
            entry = load(file)
            if entry["identity"] != identity:
                raise ValueError("Changed deadline audit input")
        else:
            team = teams[row["case"]]
            routes = routes_for(row)
            cases = [solve(row, team, routes, priority, delta) for priority in (False, True) for delta in (0,10)]
            test_extension(*cases[:2])
            test_extension(*cases[2:])
            if cases[0][0]["objectives"]["full"] != verified["gold"][row["id"]]:
                raise ValueError("Ordinary original-deadline result differs from independent native optimum")
            for i, j in ((0,2),(1,3)):
                if cases[i][1] != cases[j][1]:
                    raise ValueError("Positive robot weights changed a signed support")
            entry = dict(identity=identity, team=row["case"], radius=row["radius"],
                         arms=[r for r, _ in cases])
            freeze(file, entry)
        results.append(entry)
        print(row["id"], [(r["advance_gap"],r["delay_gap"]) for r in entry["arms"]], flush=True)
    grouped = []
    for radius in (3,"full"):
        group = [r for r in results if r["radius"] == radius]
        for i, (priority, delta) in enumerate((p,d) for p in (False, True) for d in (0,10)):
            advances = [r["team"] for r in group if r["arms"][i]["advance_gap"] > 0]
            both = [r["team"] for r in group if r["arms"][i]["both_required"]]
            grouped.append(dict(radius=radius, priority=priority, deadline_extension=delta,
                teams=len(group), advance_insufficient=len(advances), both_necessary=len(both),
                advance_insufficient_teams=advances, both_necessary_teams=both))
    freeze(output / "summary.json", dict(groups=grouped, positive_control="strict support expansion"))
    print("DEADLINE AND PRIORITY",json.dumps(grouped),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.out)
