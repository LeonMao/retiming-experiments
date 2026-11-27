"""Run 24 order-balanced blocks of genuinely independent online event calls."""

from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import sys

from topk_events import (ARMS, PHASES, SETTINGS, Online, event_run, freeze, inputs,
                         load_driver, sha, validate_schedules)
from formal_measure import stratified_interval
from run import read_jsonl


ORDERS = tuple(permutations(ARMS))


def case_key(team, k, radius):
    return f"{team}/{k}/{radius}"


def check_call(observed, evidence, expected, alternates):
    stable = ("team", "k", "radius", "status", "chosen", "sol", "local_choice",
              "local_sol", "baseline_sol", "ranking")
    if any(observed[n] != expected[n] for n in stable):
        raise ValueError(f"Online delivery differs from verified replay: {observed['team']}")
    if len(observed["trials"]) != len(expected["trials"]):
        raise ValueError("Candidate count differs")
    for actual, gold in zip(observed["trials"], expected["trials"]):
        if any(actual.get(n) != gold.get(n) for n in ("rank", "gid", "status", "local", "retimed")):
            raise ValueError("Candidate outcome differs")
    checked = {r["rank"]: r for r in expected["trials"]}
    for row, result in evidence:
        rank = int(row["id"].split("/")[-2])
        gold = checked[rank]
        fingerprint = sha(result["y"])
        if gold["input_sha256"] != sha(row):
            raise ValueError(f"Changed candidate domain: {row['id']}")
        actual = observed["trials"][rank - 1]
        actual["schedule_sha256"] = fingerprint
        if fingerprint != gold["schedule_sha256"][observed["arm"]]:
            alternates.setdefault((row["id"], fingerprint), (row, result["y"], result["sol"]))


def worker(args):
    online = Online(args.library)
    try:
        print(json.dumps(online.header), flush=True)
        _, sources = inputs()
        selected = read_jsonl(args.output)
        # The restored ranker imports its own unqualified run.py. The
        # supervisor has already imported the timing module of the same name.
        timing_module = sys.modules.pop("run")
        try:
            driver, solver = load_driver()
        finally:
            sys.modules["run"] = timing_module
        alternates = {}
        for block in range(26):
            # All four arms start from the disturbance and independently
            # build candidate 0 and retry all candidates of this K budget.
            for index in range(len(selected)):
                slot = (index + block) % len(selected)
                item = selected[slot]
                key, k, radius = (item[n] for n in ("team", "k", "radius"))
                records = []
                start = online.tick()
                for arm in ORDERS[(block + slot) % len(ORDERS)]:
                    record, evidence = event_run(driver, solver, online, sources[key], k, radius, arm)
                    records.append((record, evidence))
                stop = online.tick()
                for record, evidence in records:
                    check_call(record, evidence, item["verified"], alternates)
                print(json.dumps(dict(id=case_key(key, k, radius), block=block - 1,
                                      qpc_start=start, qpc_stop=stop,
                                      runs=[record for record, _ in records]), separators=(",", ":")), flush=True)
        for (domain, fingerprint), (row, schedule, objective) in alternates.items():
            if validate_schedules(row, [schedule]) != [objective]:
                raise ValueError(f"Alternate optimum failed physical verification: {domain}")
            print(json.dumps(dict(alternate=domain, schedule_sha256=fingerprint, y=schedule)), flush=True)
    finally:
        online.close()


def read_batch(path, entries, probe):
    header, *lines = read_jsonl(path / "timing.jsonl")
    if header != probe:
        raise ValueError("Online runtime differs from the Release probe")
    gold = {case_key(r["team"], r["k"], r["radius"]): r["verified"] for r in entries}
    groups = {key: [] for key in gold}
    for record in lines:
        if "alternate" in record:
            continue
        for run in record["runs"]:
            checked = gold[record["id"]]
            if (run["sol"], run["chosen"], run["local_sol"]) != (
                    checked["sol"], checked["chosen"], checked["local_sol"]):
                raise ValueError("Recorded delivery does not match verification")
            if sum(run["stages"].values()) + run["residual_ns"] != run["total_ns"]:
                raise ValueError("Recorded event stages do not sum to the event total")
        groups[record["id"]].append(record)
    for key, blocks in groups.items():
        if [r["block"] for r in blocks] != list(range(-1, 25)):
            raise ValueError(f"Incomplete event timing: {key}")
        if Counter(tuple(r["arm"] for r in b["runs"]) for b in blocks if b["block"] > 0) != Counter(ORDERS):
            raise ValueError(f"Unbalanced event timing: {key}")
    return groups


def summarize(out, selected, sources):
    groups = defaultdict(dict)
    for path in selected:
        _, *records = read_jsonl(path / "timing.jsonl")
        for block in (r for r in records if r.get("block", 0) > 0):
            for record in block["runs"]:
                group = groups[record["k"], record["radius"]]
                group.setdefault(record["team"], defaultdict(dict))[block["block"]][record["arm"]] = record
    layouts = {key: r[0]["map"] for key, r in sources.items()}
    analysis = []
    for index, (k, radius) in enumerate(SETTINGS):
        teams = groups[k, radius]
        if set(teams) != set(sources) or any(len(calls) != 24 for calls in teams.values()):
            raise ValueError("Formal timing has incomplete coverage")
        per_team, measures = {}, {}
        for team, calls in teams.items():
            values = list(calls.values())
            per_team[team] = values[0]["ULB"]
            measures[team] = {
                arm: dict(ms=median(b[arm]["total_ns"] for b in values) / 1e6,
                          paired_ms=median(b[arm]["total_ns"] - b["ULB"]["total_ns"] for b in values) / 1e6,
                          faster_than_ulb=sum(b[arm]["total_ns"] < b["ULB"]["total_ns"] for b in values),
                          paired_fraction=median((b[arm]["total_ns"] - b["ULB"]["total_ns"]) /
                                                 b[arm]["total_ns"] for b in values),
                          stages_ms={p: median(b[arm]["stages"][p] for b in values) / 1e6 for p in PHASES})
                for arm in ARMS}
        stats = {}
        for j, arm in enumerate(ARMS):
            paired = {team: data[arm]["paired_ms"] for team, data in measures.items()}
            stats[arm] = dict(ms=median(m[arm]["ms"] for m in measures.values()),
                              paired_ms=median(paired.values()),
                              paired_fraction=median(m[arm]["paired_fraction"] for m in measures.values()),
                              interval_ms=stratified_interval(paired, layouts, 93712 + 10 * index + j),
                              ulb_faster=sum(x > 0 for x in paired.values()),
                              stages_ms={p: median(m[arm]["stages_ms"][p] for m in measures.values()) for p in PHASES})
        quality = {key: {field: r[field] for field in ("sol", "baseline_sol", "local_sol",
                                                       "chosen", "local_choice", "status")}
                   for key, r in per_team.items()}
        analysis.append(dict(k=k, radius=radius, arms=stats, quality=quality, per_team=measures))
    freeze(out / "formal_report.json", dict(status="accepted", slots=len(sources),
           batches=[p.relative_to(out).as_posix() for p in selected], results=analysis))
