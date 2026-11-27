"""Freeze Moving AI inputs for precheck and the disjoint formal cohort."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_independent_tasks import ARCHIVE, INPUTS, MANIFEST
from validate_solution import check_cell, load_map, load_scenario

PROTOCOL = ROOT / "experiments/protocols/native_retiming_v1"
WORK = ROOT / "output/native_retiming_v1/formal"
ASSETS = ROOT / "output/native_retiming_v1/formal-assets"
LAYOUTS = (
    ("room", "room-32-32-4", "room-64-64-8", "room-64-64-16"),
    ("random", "random-32-32-10", "random-32-32-20", "random-64-64-10"),
    ("warehouse", "warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2", "warehouse-20-40-10-2-1"),
    ("maze", "maze-32-32-2", "maze-32-32-4", "maze-128-128-2"),
)


def digest(raw):
    return sha256(raw).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def freeze(path, record):
    payload = (json.dumps(record, indent=2) + "\n").encode()
    frozen_bytes(path, payload)


def frozen_bytes(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)


def pairs_of(lines):
    for row in lines:
        fields = row.split()
        if fields:
            yield tuple(map(int, fields[4:8]))


def old_pairs():
    history = load(ARCHIVE / "historical_inventory.json")
    used = {name: set(map(tuple, pairs)) for name, pairs in history["used_pairs"].items()}
    original = {family: layout for family, layout, *_ in LAYOUTS}
    for old in load(ARCHIVE / "freeze.json")["specs"]:
        key = original[old["mapkey"]] + ".map"
        used.setdefault(key, set()).update(tuple(e["pair"]) for e in old["chosen"])
    for team in load(MANIFEST)["teams"]:
        layout = Path(team["map"]).stem
        for number, line in team["source_rows"]:
            path = INPUTS / f"{layout}-random-{number}.scen"
            used.setdefault(team["map"], set()).update(pairs_of([path.read_text().splitlines()[line - 1]]))
    return used


def materialize_layout(layout, maps, scenarios, used, layout_index, family, needs_precheck):
    map_data = maps.read(layout + ".map").replace(b"\r\n", b"\n")
    path = WORK / "maps" / (layout + ".map")
    frozen_bytes(path, map_data)
    historical = INPUTS / path.name
    if historical.exists() and historical.read_bytes().splitlines() != map_data.splitlines():
        raise ValueError(f"Original map bytes differ: {layout}")
    grid = load_map(path)
    pool = {}
    input_sha = {}
    for i in range(1, 26):
        entry = f"scen-random/{layout}-random-{i}.scen"
        raw = scenarios.read(entry)
        input_sha[entry] = digest(raw)
        head, *source = raw.decode().splitlines()
        if head != "version 1":
            raise ValueError(f"Unsupported scenario header: {entry}")
        for j, row in enumerate(source, 2):
            fields = row.split()
            if not fields:
                continue
            if len(fields) != 9 or fields[1] != path.name or list(map(int, fields[2:4])) != [len(grid[0]), len(grid)]:
                raise ValueError(f"Malformed scenario: {entry}:{j}")
            pair = tuple(map(int, fields[4:8]))
            check_cell(grid, pair[:2], entry)
            check_cell(grid, pair[2:], entry)
            if pair[:2] != pair[2:] and pair not in used:
                pool.setdefault(pair, (i, j, row))
    eligible_pairs = len(pool)
    teams = []
    purposes = (["precheck"] * 3 if needs_precheck else []) + ["formal"] * 16
    for number, purpose in enumerate(purposes, 1):
        seed = 128_500_000 + 100 * layout_index + number
        candidates = sorted(pool)
        Random(seed).shuffle(candidates)
        starts, goals = set(), set()
        selected, rows, tasks = [], [], []
        for pair in candidates:
            start, goal = pair[:2], pair[2:]
            if start in starts or goal in goals:
                continue
            starts.add(start)
            goals.add(goal)
            file_number, line, row = pool.pop(pair)
            selected.append([file_number, line])
            rows.append(row)
            tasks.append(pair)
            if len(rows) == 100:
                break
        if len(rows) != 100:
            raise ValueError(f"Insufficient disjoint pairs for {layout}, slot {number}, only {len(rows)}")
        ordinal = number if purpose == "precheck" or not needs_precheck else number - 3
        team = f"{layout}-{purpose}-{ordinal:02}"
        scenario = WORK / "scenarios" / f"{team}.scen"
        raw = ("version 1\n" + "\n".join(rows) + "\n").encode()
        frozen_bytes(scenario, raw)
        load_scenario(scenario, grid, path.name, 100)
        teams.append(dict(id=team, family=family, map=path.name, purpose=purpose, ordinal=ordinal,
                          planner_seed=seed + 500_000_000, selection_seed=seed,
                          priority_robots=sorted(Random(seed + 1_000_000_000).sample(range(100), 10)),
                          sources=selected, tasks=tasks, scenario_sha256=digest(raw)))
    return dict(layout=layout, map_sha256=digest(map_data), scenario_sources=input_sha,
                unused_candidate_pairs=eligible_pairs, teams=teams)


def reserve():
    old = old_pairs()
    data = {}
    map_archive, scene_archive = (ASSETS / n for n in ("mapf-map.zip", "mapf-scen-random.zip"))
    with ZipFile(map_archive) as maps, ZipFile(scene_archive) as scenarios:
        for i, (family, *maps_for_family) in enumerate(LAYOUTS):
            for j, layout in enumerate(maps_for_family):
                data[layout] = materialize_layout(layout, maps, scenarios,
                    old.get(layout + ".map", set()), 3 * i + j, family, j != 0)
                print(layout, data[layout]["unused_candidate_pairs"], "unused pairs",
                      len(data[layout]["teams"]), "reserved teams", flush=True)
    plan = dict(
        protocol_sha256=digest((PROTOCOL / "FORMAL_COHORT.md").read_bytes()),
        source_archives={p.name: digest(p.read_bytes()) for p in (map_archive, scene_archive)},
        maps=data, families=LAYOUTS, planner_seconds=3, outer_seconds=30, memory_bytes=2 * 1024**3,
        window_policy="target-core-v2.1",
    )
    freeze(WORK / "reserved.json", plan)


def finalize(plan, decisions):
    teams, subset, layouts = [], [], []
    if decisions["plan_sha256"] != digest((WORK / "reserved.json").read_bytes()):
        raise ValueError("Precheck must match the reserved inputs")
    for i, (family, original, primary, backup) in enumerate(LAYOUTS):
        selected = decisions["chosen"][family]
        if selected not in (primary, backup):
            raise ValueError(f"Unexpected selection: {family}, {selected}")
        for j, layout in enumerate((original, selected)):
            record = plan["maps"][layout]
            group = [r for r in record["teams"] if r["purpose"] == "formal"]
            if len(group) != 16:
                raise ValueError(f"Expected 16 teams on {layout}")
            teams.extend(group)
            seed = 728_710_000 + 2 * i + j
            subset.extend(sorted(Random(seed).sample([r["id"] for r in group], 4)))
            layouts.append(dict(family=family, layout=layout, subset_seed=seed,
                                map_sha256=record["map_sha256"],
                                scenario_sources=record["scenario_sources"]))
    assert len({r["id"] for r in teams}) == 128 and len(set(subset)) == 32
    return dict(policy=plan["window_policy"], source_archives=plan["source_archives"],
                reserved_sha256=decisions["plan_sha256"], protocol_sha256=plan["protocol_sha256"],
                precheck=decisions, layouts=layouts, subset=subset, teams=teams)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reserve", "freeze"))
    if parser.parse_args().phase == "reserve":
        reserve()
    else:
        manifest = finalize(load(WORK / "reserved.json"), load(WORK / "layout_decisions.json"))
        freeze(PROTOCOL / "formal_manifest.json", manifest)
        print("Frozen 128 formal teams and 32 shared subset slots.")
