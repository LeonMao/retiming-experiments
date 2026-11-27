"""Freeze or reproduce 48 independent 100-robot inputs from bundled scenarios."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/results/final_prospective12_v1"
INPUTS = ROOT / "experiments/protocols/final_prospective12_v1/inputs"
MANIFEST = ROOT / "experiments/protocols/independent48_v1/inputs.json"


def build():
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[path.relative_to(ROOT).as_posix()] = sha256(raw).hexdigest()
        return raw

    history = json.loads(read(ARCHIVE/"historical_inventory.json"))
    previous = json.loads(read(ARCHIVE/"freeze.json"))["specs"]
    old_seeds = set(history["seeds"]).union(s["seed"] for s in previous)
    teams, scenarios = [], {}
    for map_index, family in enumerate(("room", "random", "warehouse", "maze")):
        map_path, = INPUTS.glob(family + "-*.map")
        read(map_path)
        used = {tuple(pair) for pair in history["used_pairs"][map_path.name]}
        for spec in previous:
            if spec["mapkey"] == family:
                used.update(tuple(entry["pair"]) for entry in spec["chosen"])
        pool = {}
        for number in range(15, 26):
            path = INPUTS / f"{map_path.stem}-random-{number}.scen"
            for line, row in enumerate(read(path).decode().splitlines()[1:], start=2):
                fields = row.split()
                if not fields:
                    continue
                assert fields[1] == map_path.name
                pair = tuple(map(int, fields[4:8]))
                if pair not in used:
                    pool.setdefault(pair, (number, line, row))
        for team in range(12):
            selection_seed = 900101 + 1000*map_index + team
            planner_seed = 212101 + 100*map_index + team
            assert planner_seed not in old_seeds
            old_seeds.add(planner_seed)
            candidates = sorted(pool)
            Random(selection_seed).shuffle(candidates)
            starts, goals, selected, rows = set(), set(), [], []
            for pair in candidates:
                start, goal = pair[:2], pair[2:]
                if start in starts or goal in goals:
                    continue
                starts.add(start)
                goals.add(goal)
                number, line, row = pool.pop(pair)
                rows.append(row)
                selected.append([number, line])
                if len(selected) == 100:
                    break
            assert len(selected) == len(starts) == len(goals) == 100
            name = f"{family}_{team+1:02d}"
            raw = ("version 1\n" + "\n".join(rows) + "\n").encode()
            scenarios[name] = raw
            teams.append(dict(case=name, map=map_path.name, planner_seed=planner_seed,
                              selection_seed=selection_seed, source_rows=selected,
                              scenario_sha256=sha256(raw).hexdigest()))
    return dict(input_sha256=hashes, teams=teams), scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="create the frozen manifest once")
    parser.add_argument("--materialize", type=Path, help="create a fresh directory of .scen files")
    args = parser.parse_args()
    manifest, scenarios = build()
    if args.freeze:
        with MANIFEST.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, separators=(",", ":"))
            stream.write("\n")
    if json.loads(MANIFEST.read_bytes()) != manifest:
        raise ValueError("Selected rows or input digests differ from the freeze")
    if args.materialize:
        args.materialize.mkdir(parents=True, exist_ok=False)
        for name, raw in scenarios.items():
            (args.materialize / (name + ".scen")).write_bytes(raw)
    print("Verified 48 teams, 4,800 selected task pairs, and scenario digests.")


if __name__ == "__main__":
    main()
