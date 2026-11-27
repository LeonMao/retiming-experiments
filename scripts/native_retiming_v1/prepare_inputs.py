"""Export the archived tracks to the native runner's canonical input."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import compare_retiming_solvers as historical
from run_retiming_scaling import load_inputs
from weighted_retiming_check import frame_cost


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def record(suite, name, radius, case, gold, weight_case=None):
    model, routes, delayed, _ = case
    visits = defaultdict(list)
    cells = sorted({cell for _, route in routes for cell in route})
    index = {cell: i for i, cell in enumerate(cells)}
    owners = {}
    for agent, (start, route) in enumerate(routes):
        for visit, cell in enumerate(route, start):
            visits[cell].append((model["x"][visit], visit))
            owners[visit] = agent
    # The archive stores feasible references and emitted rows. Recover its explicit
    # order once here. The native generator accepts orders as independent inputs.
    orders = [[visit for _, visit in sorted(visits[cell])] for cell in cells]
    weights = weight_case["weights"] if weight_case else [1] * len(routes)
    cost = [c * weights[owners[i]] for i, c in enumerate(model["c"])]
    extra = [row for row in model["arcs"] if row[2] > 1]
    out = {k: model[k] for k in ("x", "lo", "hi", "A")}
    out.update(id=f"{suite}/{name}/{radius}", c=cost, cells=cells, orders=orders,
               routes=[[index[cell] for cell in route] for _, route in routes],
               delayed=delayed, extra=extra, old_rows=model["arcs"], suite=suite,
               case=name, radius=radius, weights=weights, expected=gold)
    out["offset"] = frame_cost(routes, model["x"], weights) - sum(c * x for c, x in zip(cost, model["x"]))
    if weight_case:
        out["id"] += f"/weight-{weight_case['seed']}"
        out["both_required"] = weight_case["arms"]["delay"]["sol"] > gold
    return out


def build():
    cases, quality, hashes = historical.load_cases()
    scaling, _, _, _ = load_inputs()
    archive = ROOT / "data/solver_comparison/weighted.json"
    weights = json.loads(archive.read_bytes())["cases"]
    hashes[archive.relative_to(ROOT).as_posix()] = digest(archive)
    scale_file = ROOT / "data/retiming_scaling.json"
    scale_quality = {(r["case"], r["radius"]): r for r in json.loads(scale_file.read_bytes())["quality"]}
    records = []
    for (suite, name), case in sorted(cases.items()):
        model, *tail = case
        if suite == "A":
            gold = quality[suite, name]["arms"]["F"]["sol"]
            records.append(record(suite, name, 3, case, gold))
            nodes = list(range(len(model["x"])))
            records.append(record(suite, name, "full", (dict(model, A=nodes, fixed=[]), *tail), None))
        else:
            for radius in (3, 6, 10, 20, "full"):
                gold = scale_quality[name, radius]["arms"]["F"]["sol"]
                records.append(record(suite, name, radius, scaling[name, radius], gold))
    for w in weights:
        if w["arms"]["advance"]["sol"] <= w["arms"]["F"]["sol"]:
            continue
        suite, name = w["suite"], w["case"]
        records.append(record(suite, name, 3 if suite == "A" else "full",
                              cases[suite, name], w["arms"]["F"]["sol"], w))
    assert len(records) == 41 * 2 + 7 * 3 + 38
    assert sum(r.get("both_required", False) for r in records) == 15
    return records, hashes


def write_inputs(destination):
    records, hashes = build()
    destination.mkdir(parents=True, exist_ok=True)
    input_file = destination / "inputs.jsonl"
    with input_file.open("x", encoding="utf-8", newline="\n") as out:
        for row in records:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    dimensions = ("id", "suite", "case", "radius", "expected", "both_required")
    manifest = {"sources": hashes, "input_sha256": digest(input_file),
                "domains": [{k: row[k] for k in dimensions if k in row} for row in records]}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return input_file


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(write_inputs(parser.parse_args().destination))
