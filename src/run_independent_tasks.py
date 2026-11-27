"""Replay the upstream first repair, then run the frozen 48-task protocol."""
import argparse
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

from freeze_independent_tasks import INPUTS, MANIFEST, build as select_tasks
from restore_independent_driver import CBC, FINAL, STAGE, sha
from run_retiming_scaling import quality
from validate_solution import ValidationError, load_map, parse_result, verify_files

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "output/independent48_run"


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def require(test, message):
    if not test:
        raise ValueError(message)


def load_driver():
    sys.path.insert(0, str(ROOT/"scripts/repair/single_group_certificate_v1"))
    cbc = STAGE/CBC
    load = ctypes.CDLL

    def windows_library(name, *args, **kwargs):
        path = Path(name)
        if path.name == "cbc-c-darwin-x86-64.dylib":
            path = cbc/"cbc-c-windows-x86-64.dll"
        elif path.suffix == ".dylib":
            path = STAGE/"native"/(path.parent.name + ".dll")
        return load(str(path), *args, **kwargs)

    with os.add_dll_directory(str(cbc)), patch.object(ctypes, "CDLL", windows_library):
        import solver
    return solver.original, solver.solve


class ExpandedDomainReady(Exception):
    pass


def first_repair(driver, solve, trace, grid):
    event = driver.auto.event(trace)
    result = {"event": event}
    if event is None:
        return dict(result, status="no_event"), None
    args = trace, grid, event, 10
    table = driver.Table(grid, trace[-1])
    captured, region, audit = [], [], {}

    def capture(index, edges, baseline, coeff, nodes):
        if captured:
            region.extend(sorted(nodes))
            raise ExpandedDomainReady
        y, nr = solve(index, edges, baseline, coeff, nodes)
        captured.append((edges, coeff, sorted(nodes), y))
        return y, nr

    with ExitStack() as scopes:
        scopes.enter_context(patch.dict(driver.joint, resolver=table.resolver))
        scopes.enter_context(driver.live.ref.enabled(args))
        scopes.enter_context(patch.object(driver.H, "analyze", driver.auto.lean))
        context = driver.H.prepare(args, lambda *_: None)
        ranking = driver.live.rule.selection(context, "new")
        if not ranking:
            return dict(result, status="no_group"), None
        result["gid"] = ranking[0]
        with patch.object(driver, "solve", capture):
            try:
                driver.strict(context, ranking[0], lambda *_: None, audit)
            except ExpandedDomainReady:
                pass
        if not captured:
            return dict(result, status="first_infeasible", first_gain=None), None
        job, source_model, _, index, incumbent, joined, check_join, _ = context
        edges, coeff, first_set, x = captured[0]
        plan = driver.live.witness(source_model, driver.live.split(index, x))
        driver.H.validate(job, plan, grid)
        gain = incumbent - plan["objective"]
        require(check_join(plan["frames"]) == joined - gain, "first repair failed join/SOL")
        result.update(first_gain=gain, first_fingerprint=driver.fp(plan["frames"]),
                      reference_sol=plan["objective"], prefix_and_join_sol=joined-incumbent)
        if gain <= 0:
            return dict(result, status="first_nonpositive"), None
        if not region:
            return dict(result, status="no_expansion_domain"), None
        model = dict(x=x, lo=index.lo, hi=index.hi, c=coeff, arcs=[index.arc(e) for e in edges],
                     A=region, S=first_set, E=sorted(set(region)-set(first_set)))
        require(set(first_set) < set(region) and set(model["E"]) == set(audit["extra"]), "3-hop expansion")
        return dict(result, status="eligible", allowed=len(region)), dict(model=model, plan=plan)


def replay(driver, solve):
    archived = read(FINAL/"cases.json")
    models = read(FINAL/"models.json")
    results = []
    for spec in read(FINAL/"freeze.json")["specs"]:
        name = spec["label"]
        path = FINAL/(name+".txt")
        require(sha(path) == archived[name]["sha"], "archived trace hash: " + name)
        _, trace = parse_result(path.read_text())
        result, inputs = first_repair(driver, solve, trace, load_map(INPUTS/Path(spec["mapfile"]).name))
        for key in ("status", "event", "gid", "first_gain", "first_fingerprint"):
            require(result.get(key) == archived[name].get(key), f"{name} {key}: {result.get(key)} vs {archived[name].get(key)}")
        if inputs:
            require(json.loads(json.dumps(inputs["model"])) == models[name], name + " model reproduction")
        print("Historical replay", name, result["status"], flush=True)
        results.append(dict(case=name, **result))
    return results


def generate(team, scenario, template, directory):
    name = team["case"]
    mapfile = INPUTS/team["map"]
    trace = directory/"trace.txt"
    argv = template.copy()
    argv[0] = (STAGE/"native/lacam.exe").relative_to(ROOT).as_posix()
    for option, value in (("-m", mapfile.relative_to(ROOT).as_posix()),
                          ("-i", scenario.relative_to(ROOT).as_posix()),
                          ("-s", str(team["planner_seed"])), ("-o", trace.relative_to(ROOT).as_posix())):
        argv[argv.index(option)+1] = value
    # Exclusive claim keeps concurrent launches from consuming the same slot.
    with (directory/"started.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(case=name, argv=argv), stream)
    try:
        run = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        (directory/"planner.log").write_bytes((exc.stdout or b"") + (exc.stderr or b""))
        return dict(status="generation_timeout")
    (directory/"planner.log").write_bytes(run.stdout + run.stderr)
    if run.returncode or not trace.is_file() or "solved=1" not in trace.read_text().splitlines():
        return dict(status="generation_failed", returncode=run.returncode)
    try:
        valid = verify_files(mapfile, scenario, trace, 100, team["planner_seed"])
    except (ValidationError, ValueError, AssertionError) as exc:
        return dict(status="validation_failed", reason=str(exc))
    require(valid["valid"], name + " trace validation")
    return dict(status="generated", trace_sha256=sha(trace), original_sol=valid["metrics"]["sum_of_loss"])


def physical_quality(inputs, result):
    model, plan = inputs["model"].copy(), inputs["plan"]
    x = model["x"]
    routes, pos = [], 0
    for agent, times in enumerate(plan["arrivals"]):
        require(x[pos:pos+len(times)] == times, "route indexing")
        routes.append((pos, [tuple(plan["frames"][t][agent]) for t in times]))
        pos += len(times)
    require(pos == len(x), "visit count")
    model["fixed"] = sorted(set(range(pos)) - set(model["A"]))
    model["offset"] = plan["objective"] - sum(t*c for t, c in zip(x, model["c"]))
    return quality((model, routes, routes[result["event"]["a"]][0], result["prefix_and_join_sol"]))


def run_batch(driver, solve, scenarios):
    manifest = read(MANIFEST)
    restore = read(STAGE/"restore.json")
    signature = dict(tasks_sha256=sha(MANIFEST), archive_sha256=restore["archive_sha256"],
                     binaries=restore["native_sha256"], host=platform.node(), python=platform.python_version())
    for path, expected in signature["binaries"].items():
        require(sha(STAGE/path) == expected, "native binary mismatch")
    require(read(WORK/"replay.json")["environment"] == signature, "historical replay required")
    template = read(FINAL/"freeze.json")["specs"][0]["argv"]
    run_meta = WORK/"batch.json"
    if run_meta.exists():
        require(read(run_meta) == signature, "batch signature changed")
    else:
        save(run_meta, signature)
    # Complete all generation slots before consulting any expanded objective.
    for team in manifest["teams"]:
        name = team["case"]
        directory = WORK/name
        directory.mkdir(exist_ok=True)
        scenario = directory/"input.scen"
        stage = directory/"generation.json"
        if not stage.exists():
            require(not (directory/"started.json").exists(), "unresolved launch: " + name)
            scenario.write_bytes(scenarios[name])
            require(sha(scenario) == team["scenario_sha256"], "scenario hash")
            save(stage, generate(team, scenario, template, directory))
        print("Generated", name, read(stage)["status"], flush=True)
    rows = []
    for team in manifest["teams"]:
        name = team["case"]
        directory = WORK/name
        row = dict(case=name, map=team["map"], **read(directory/"generation.json"))
        if row["status"] == "generated":
            path = directory/"trace.txt"
            require(sha(path) == row["trace_sha256"], "generated trace changed")
            if not (directory/"repair.json").exists():
                _, trace = parse_result(path.read_text())
                try:
                    repair, inputs = first_repair(driver, solve, trace, load_map(INPUTS/team["map"]))
                except (ValidationError, ValueError, AssertionError) as exc:
                    repair, inputs = dict(status="repair_check_failed", reason=repr(exc)), None
                if inputs:
                    save(directory/"model.json", inputs)
                save(directory/"repair.json", repair)
            row.update(read(directory/"repair.json"))
        rows.append(row)
        print("First repair", name, row["status"], flush=True)
    for row in rows:
        if row["status"] == "eligible":
            directory = WORK/row["case"]
            try:
                record = physical_quality(read(directory/"model.json"), row)
            except (ValidationError, ValueError, AssertionError) as exc:
                row.update(status="quality_check_failed", reason=repr(exc))
                continue
            save(directory/"quality.json", record)
            row.update(quality=record)
            print("Verified", row["case"], record["extra"], record["delay_gain"], flush=True)
    save(WORK/"results.json", dict(environment=signature, cases=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("replay", "batch"))
    args = parser.parse_args()
    manifest, scenarios = select_tasks()
    require(manifest == read(MANIFEST), "frozen inputs changed")
    driver, solve = load_driver()
    if args.phase == "replay":
        restore = read(STAGE/"restore.json")
        rows = replay(driver, solve)
        env = dict(tasks_sha256=sha(MANIFEST), archive_sha256=restore["archive_sha256"],
                   binaries=restore["native_sha256"], host=platform.node(), python=platform.python_version())
        save(WORK/"replay.json", dict(environment=env, cases=rows))
    else:
        run_batch(driver, solve, scenarios)
