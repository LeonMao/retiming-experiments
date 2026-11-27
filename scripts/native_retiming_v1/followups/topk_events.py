"""Online fixed-budget search and the untimed replay of the frozen event cohort."""

from argparse import ArgumentParser
from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_inputs import PROTOCOL, WORK, digest, freeze, load
from formal_repair import build_ranked, candidate_topology, load_driver, load_map, parse_result, prepare_event
from verify import ARMS, model_for, ref, validate_schedules


SETTINGS = ((1, 3), (1, "full"), (10, 3), (10, "full"))
PHASES = ("candidates", "conversion", "retiming", "validation", "dispatch")


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def sha(value):
    return digest(encode(value))


class Online:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path.resolve()))
        self.library.retiming_start.argtypes = ctypes.c_int, ctypes.c_int
        self.library.retiming_start.restype = ctypes.c_char_p
        self.library.retiming_once.argtypes = ctypes.c_int, ctypes.c_char_p
        self.library.retiming_once.restype = ctypes.c_char_p
        self.library.retiming_tick.argtypes = ()
        self.library.retiming_tick.restype = ctypes.c_int64
        self.library.retiming_stop.argtypes = ()
        self.library.retiming_stop.restype = None
        self.header = self.decode(self.library.retiming_start(-1, 0))

    @staticmethod
    def decode(raw):
        result = json.loads(raw)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def solve(self, arm, row):
        start = perf_counter_ns()
        encoded = encode({key: row[key] for key in
                          ("id", "x", "lo", "hi", "c", "A", "cells", "routes", "orders",
                           "weights", "offset", "delayed", "extra")})
        result = self.decode(self.library.retiming_once(ARMS.index(arm), encoded))
        wall = perf_counter_ns() - start
        conversion = wall - result["total_ns"]
        if conversion < 0:
            raise ValueError("Inconsistent native clock")
        return result, conversion

    def tick(self):
        return self.library.retiming_tick()

    def close(self):
        self.library.retiming_stop()


def configure_threads():
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def inputs():
    path = PROTOCOL / "formal_manifest.json"
    cohort = load(path)
    generation = load(WORK / "generation.json")
    checksum = digest(path.read_bytes())
    if generation["manifest_sha256"] != checksum or len(set(cohort["subset"])) != 32:
        raise ValueError("Expected the frozen 32-slot manifest")
    generated = {r["context"]["team"]: r for r in generation["records"]}
    teams = {}
    for team in cohort["teams"]:
        key = team["id"]
        if key not in cohort["subset"]:
            continue
        home = WORK / "plans" / key
        repair = load(home / "repair.json")
        plan = generated[key]
        trace, grid = None, None
        if plan["status"] == "generated":
            file = home / "trace.txt"
            if digest(file.read_bytes()) != plan["trace_sha256"]:
                raise ValueError(f"Changed trace: {key}")
            _, trace = parse_result(file.read_text())
            grid = load_map(WORK / "maps" / team["map"])
        teams[key] = team, trace, grid, repair, plan
    return path, {key: teams[key] for key in cohort["subset"]}


def choose(baseline, candidates, key):
    ranked = [(0, baseline)] if baseline is not None else []
    ranked.extend((item["rank"], item[key]) for item in candidates if item["status"] == "feasible")
    return min(ranked, key=lambda item: item[1]) if ranked else (None, None)


def event_run(driver, solver, online, source, k, radius, arm):
    team, trace, grid, frozen, plan = source
    phases = dict.fromkeys(PHASES, 0)
    baseline, trials, evidence = [], [], []
    event = frozen.get("event")
    start = perf_counter_ns()

    def measured(phase, fn, *args, **kwargs):
        begin = perf_counter_ns()
        value = fn(*args, **kwargs)
        phases[phase] += perf_counter_ns() - begin
        return value

    def validate(fn):
        return measured("validation", fn)

    def emit(tag, *args):
        if tag == "fallback":
            baseline.extend(args)

    ranking = []
    if event is not None and plan["status"] == "generated":
        with driver.live.ref.enabled((trace, grid, event, 10)):
            original = driver.H.flow.certificate
            joined_validator = driver.H.v.validate_path

            def timed_certificate(*args, **kwargs):
                # The certificate includes suffix geometry validation.
                with patch.object(driver.H.v, "validate_path", joined_validator):
                    return measured("validation", original, *args, **kwargs)

            with ExitStack() as scopes:
                scopes.enter_context(patch.object(driver.H.flow, "certificate", timed_certificate))
                scopes.enter_context(patch.object(driver.H.v, "validate_path",
                                                  lambda *a, **kw: measured("validation", joined_validator, *a, **kw)))
                wire = driver.H.json
                scopes.enter_context(patch.object(driver.H, "json", SimpleNamespace(
                    dumps=lambda *a, **kw: measured("conversion", wire.dumps, *a, **kw),
                    loads=lambda *a, **kw: measured("conversion", wire.loads, *a, **kw))))
                _, context, order = prepare_event(driver, trace, grid, emit, event, reuse_geometry=True)
            ranking = order["candidate_ranking"]
            if len(baseline) != 2 or baseline[0] != context[5]:
                raise ValueError("Original-order fallback was not validated")
            if ranking:
                topology = candidate_topology(context)
                for rank, gid in enumerate(ranking[:k], 1):
                    model, domains = build_ranked(driver, solver, trace, grid, team, event, context, gid,
                                                  topology, validate, radius, reuse_geometry=True)
                    item = dict(rank=rank, gid=gid, status=model["status"])
                    trials.append(item)
                    if not domains:
                        continue
                    row, = domains
                    row["id"] = f"TopK/{team['id']}/{rank}/{radius}"
                    result, conversion = online.solve(arm, row)
                    verify_ns = result["stages"]["validate_ns"]
                    phases["conversion"] += conversion
                    phases["retiming"] += result["total_ns"] - verify_ns
                    phases["validation"] += verify_ns
                    joined = baseline[0] - model["incumbent_sol"]
                    item.update(local=model["reference_sol"] + joined, retimed=result["sol"] + joined,
                                inner_ns=result["total_ns"], branch=result["branch"])
                    evidence.append((row, result))

    elapsed_candidate = perf_counter_ns() - start
    phases["candidates"] = elapsed_candidate - sum(phases.values())

    def dispatch():
        rank, cost = choose(baseline[0] if baseline else None, trials, "retimed")
        if rank is None:
            return rank, cost, None
        if rank == 0:
            suffix = baseline[1]
        else:
            row, answer = next((r, a) for r, a in evidence if int(r["id"].split("/")[-2]) == rank)
            suffix = dict(routes=row["routes"], cells=row["cells"], arrivals=answer["y"])
        return rank, cost, (trace[:event["t"] + 1], suffix)

    chosen, cost, delivery = measured("dispatch", dispatch)
    total = perf_counter_ns() - start
    local_rank, local_sol = choose(baseline[0] if baseline else None, trials, "local")
    if min(phases.values()) < 0 or sum(phases.values()) > total:
        raise ValueError("Event stage accounting failed")
    return dict(team=team["id"], k=k, radius=radius, arm=arm, status="delivered" if delivery is not None else "failed",
                chosen=chosen, sol=cost, local_choice=local_rank, local_sol=local_sol,
                baseline_sol=baseline[0] if baseline else None, trials=trials, ranking=ranking[:k],
                total_ns=total, stages=phases, residual_ns=total - sum(phases.values())), evidence


def certify(record, evidence, alternate_arms, online):
    by_rank = {item["rank"]: item for item in record["trials"]}
    for row, answer in evidence:
        rank = int(row["id"].split("/")[-2])
        item = by_rank[rank]
        solutions = {record["arm"]: answer}
        for arm in alternate_arms:
            solutions[arm], _ = online.solve(arm, row)
        optimum = answer["sol"]
        verified = validate_schedules(row, [row["x"], *(v["y"] for v in solutions.values())])
        _, independent = ref.solve_lp(ref.compact(model_for(row)), row["x"], verified[0])
        if (independent != optimum or any(v["sol"] != optimum for v in solutions.values())
                or verified[1:] != [optimum] * len(solutions)):
            raise ValueError(f"Physical or optimum mismatch: {row['id']}")
        item.update(input_sha256=sha(row), schedule_sha256={arm: sha(v["y"]) for arm, v in solutions.items()})
    for key in ("total_ns", "stages", "residual_ns", "arm"):
        record.pop(key)
    for item in record["trials"]:
        for key in ("inner_ns", "branch"):
            item.pop(key, None)
    return record


def verify(out, online, teams):
    driver, solver = load_driver()
    for source in teams.values():
        key = source[0]["id"]
        dst = out / (key + ".json")
        if dst.is_file():
            continue
        records = []
        for k, radius in SETTINGS:
            record, evidence = event_run(driver, solver, online, source, k, radius, "Full")
            first = source[3]
            if record["ranking"] != first.get("candidate_ranking", [])[:k]:
                raise ValueError(f"Candidate rank differs from frozen first-candidate replay: {key}")
            if record["trials"] and record["trials"][0]["status"] != first["status"]:
                raise ValueError(f"First-candidate feasibility differs: {key}")
            if first["status"] == "feasible":
                want = load(WORK / "plans" / key / "domains.json")
                want = next(r for r in want if r["radius"] == radius)
                row = evidence[0][0]
                if want != dict(json.loads(encode(row)), id=want["id"]):
                    raise ValueError(f"First-candidate model differs: {key}")
            record = certify(record, evidence, ARMS[1:], online)
            records.append(record)
        for a, b in ((records[0], records[2]), (records[1], records[3])):
            if a["ranking"] != b["ranking"][:1] or a["trials"] != b["trials"][:len(a["trials"])]:
                raise ValueError(f"K=1 is not the K=10 prefix: {key}")
            if a["sol"] is not None and (b["sol"] is None or b["sol"] > a["sol"]):
                raise ValueError(f"Candidate budget worsens best available plan: {key}")
        freeze(dst, records)
        print("Verified", key, [(r["k"], r["radius"], r["sol"], r["local_sol"]) for r in records], flush=True)


def quality(records):
    groups = {}
    for k, radius in SETTINGS:
        rows = [r for team in records.values() for r in team if (r["k"], r["radius"]) == (k, radius)]
        if len(rows) != len(records):
            raise ValueError("Incomplete verified event quality")
        delivered = [r for r in rows if r["status"] == "delivered"]
        differences = [r["local_sol"] - r["sol"] for r in delivered if r["local_sol"] is not None]
        if any(d < 0 for d in differences):
            raise ValueError("Exact retiming worsened a validated local repair")
        groups[f"{k}/{radius}"] = dict(
            slots=len(rows), delivered=len(delivered),
            fallback=sum(r["chosen"] == 0 for r in delivered),
            attempted=sum(len(r["trials"]) for r in rows),
            feasible=sum(a["status"] == "feasible" for r in rows for a in r["trials"]),
            gain_over_local_count=sum(d > 0 for d in differences),
            gain_over_local_median=median(differences) if differences else None,
            gain_over_local_max=max(differences, default=None),
            gain_over_local_teams=[r["team"] for r in delivered if r["local_sol"] > r["sol"]],
            gain_over_candidate_zero=sum(r["baseline_sol"] is not None and r["sol"] < r["baseline_sol"]
                                         for r in delivered))
    for radius in (3, "full"):
        i = SETTINGS.index((1, radius))
        j = SETTINGS.index((10, radius))
        groups[f"10/{radius}"]["gain_over_k1"] = [
            team for team, r in records.items() if r[j]["sol"] is not None and
            (r[i]["sol"] is None or r[j]["sol"] < r[i]["sol"])]
    return groups


if __name__ == "__main__":
    configure_threads()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", type=int)
    arguments = parser.parse_args()
    _, data = inputs()
    if arguments.smoke:
        data = dict(list(data.items())[:arguments.smoke])
    online = Online(arguments.library)
    try:
        verify(arguments.out, online, data)
        records = {team: load(arguments.out / (team + ".json")) for team in data}
        freeze(arguments.out / "quality.json", dict(cohort_slots=len(data), conditions=quality(records)))
    finally:
        online.close()
