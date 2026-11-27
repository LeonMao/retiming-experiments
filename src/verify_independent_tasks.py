"""Package or recheck the independent batch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import zipfile

from freeze_independent_tasks import INPUTS, MANIFEST, build
from run_independent_tasks import FINAL, STAGE, WORK, physical_quality, read, require, sha
from validate_solution import load_map, parse_result, validate_path, verify_files

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/"data/independent48_v1.zip"


def package():
    ledger = read(WORK/"results.json")
    require(len(ledger["cases"]) == 48, "incomplete ledger")
    require(not BUNDLE.exists(), "prospective results already packaged")
    temporary = BUNDLE.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("results.json", "replay.json"):
            z.write(WORK/name, name)
        z.write(STAGE/"restore.json", "restore.json")
        source_paths = [Path(__file__), ROOT/"src/run_independent_tasks.py",
                        ROOT/"src/restore_independent_driver.py", ROOT/"src/freeze_independent_tasks.py",
                        ROOT/"src/run_retiming_scaling.py", ROOT/"src/replay_directional_stop.py",
                        ROOT/"src/replay_frozen.py", ROOT/"src/validate_solution.py",
                        MANIFEST, MANIFEST.with_name("PROTOCOL.md")]
        z.writestr("evidence_sources.json", json.dumps({p.resolve().relative_to(ROOT).as_posix(): sha(p)
                                                       for p in source_paths}, indent=2))
        for case in ledger["cases"]:
            folder = WORK/case["case"]
            for item in sorted(folder.iterdir()):
                if item.name in ("input.scen", "started.json", "planner.log", "trace.txt",
                                 "generation.json", "repair.json", "model.json", "quality.json"):
                    z.write(item, case["case"]+"/"+item.name)
    temporary.rename(BUNDLE)


def earliest_event(trace):
    first_goal = [next(k for k, frame in enumerate(trace) if frame[i] == goal)
                  for i, goal in enumerate(trace[-1])]
    for t in range(1, (len(trace)-1)//2+1):
        next_occupant = {cell: i for i, cell in enumerate(trace[t+1])}
        for a, cell in enumerate(trace[t]):
            b = next_occupant.get(cell)
            if b is not None and a != b and t < min(first_goal[a], first_goal[b]):
                return dict(t=t, a=a, b=b)
    return None


def verify_quality(inputs, row, trace, grid):
    plan = inputs["plan"]
    frames = [[tuple(p) for p in frame] for frame in plan["frames"]]
    tick, delayed = row["event"]["t"], row["event"]["a"]
    require(frames[0] == trace[tick], "prefix join")
    joined = trace[:tick+1] + frames
    require(all(joined[t][delayed] == trace[tick][delayed] for t in range(tick, tick+11)),
            "joined event delay")
    full_sol = validate_path(grid, trace[0], trace[-1], joined)["sum_of_loss"]
    require(full_sol == row["prefix_and_join_sol"] + row["reference_sol"], "joined first-repair SOL")
    c = []
    for i, times in enumerate(plan["arrivals"]):
        route = [frames[t][i] for t in times]
        original = [f[i] for t, f in enumerate(trace[tick:]) if t == 0 or f[i] != trace[tick+t-1][i]]
        require(route == original, "fixed route")
        coeff = [0]*len(route)
        for k, cell in enumerate(route[:-1]):
            if cell != route[-1]:
                coeff[k] -= 1
                coeff[k+1] += 1
        c.extend(coeff)
    require(c == inputs["model"]["c"], "reconstructed SOL coefficients")
    rerun = physical_quality(inputs, row)
    expected = row["quality"]
    # Alternative optimal lifts and alternative maximal flows are admissible.
    for key in ("reference", "prefix_and_join_sol", "bounds_cols", "advance_support", "delay_support",
                "extra", "delay_gain", "cut", "cut_target"):
        require(rerun[key] == expected[key], (row["case"], key))
    for arm, values in rerun["arms"].items():
        require(all(values[k] == expected["arms"][arm][k] for k in ("sol", "dual", "full_trajectory_sol", "cols", "rows")),
                (row["case"], arm))


def verify():
    manifest, scenarios = build()
    require(manifest == read(MANIFEST), "frozen task manifest")
    with zipfile.ZipFile(BUNDLE) as z, tempfile.TemporaryDirectory() as scratch:
        require(z.testzip() is None, "evidence ZIP integrity")
        ledger = json.loads(z.read("results.json"))
        replay = json.loads(z.read("replay.json"))
        restore = json.loads(z.read("restore.json"))
        require(ledger["environment"] == replay["environment"] and
                ledger["environment"]["archive_sha256"] == restore["archive_sha256"] and
                ledger["environment"]["tasks_sha256"] == sha(MANIFEST), "batch provenance")
        old = read(FINAL/"cases.json")
        require({r["case"] for r in replay["cases"]} == set(old) and len(replay["cases"]) == 12, "historical coverage")
        for r in replay["cases"]:
            for key in ("status", "event", "gid", "first_gain", "first_fingerprint"):
                require(r.get(key) == old[r["case"]].get(key), "historical replay")
        cases = ledger["cases"]
        require([r["case"] for r in cases] == [t["case"] for t in manifest["teams"]], "48 slots and order")
        for team, row in zip(manifest["teams"], cases):
            prefix = team["case"]+"/"
            require(row["map"] == team["map"] and z.read(prefix+"input.scen") == scenarios[team["case"]], "scenario")
            gen = json.loads(z.read(prefix+"generation.json"))
            if gen["status"] != "generated":
                require(row["status"] == gen["status"], "generation failure accounting")
                continue
            data = z.read(prefix+"trace.txt")
            require(sha256(data).hexdigest() == row["trace_sha256"] == gen["trace_sha256"], "trace checksum")
            folder = Path(scratch)
            tracefile, scen = folder/"trace.txt", folder/"input.scen"
            tracefile.write_bytes(data)
            scen.write_bytes(scenarios[team["case"]])
            mapfile = INPUTS/team["map"]
            metrics = verify_files(mapfile, scen, tracefile, 100, team["planner_seed"])["metrics"]
            require(metrics["sum_of_loss"] == row["original_sol"], "original SOL")
            _, trace = parse_result(data.decode())
            require(earliest_event(trace) == row["event"], "first eligible event")
            if row["status"] == "eligible":
                verify_quality(json.loads(z.read(prefix+"model.json")), row, trace, load_map(mapfile))
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="first create a fresh ZIP from the original run")
    args = parser.parse_args()
    if args.package:
        package()
    print(f"Verified {len(verify())} independent cases.")
