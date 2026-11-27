"""Time the preregistered deadline and weight subset with the same four native arms."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_inputs import PROTOCOL, digest, freeze, frozen_bytes, load
from formal_measure import stratified_interval
from formal_objectives import weighted_and_relaxed
from run import native, read_jsonl, run_lock, source_hashes, verify_audit
from verify import ARMS, routes_for


CONDITIONS = ("ordinary-T", "ordinary-T+10", "priority-T", "priority-T+10")


def materialize(primary, objectives, out):
    cohort_file = PROTOCOL / "formal_manifest.json"
    cohort = load(cohort_file)
    teams = {r["id"]: r for r in cohort["teams"]}
    subset = set(cohort["subset"])
    if len(subset) != 32:
        raise ValueError("Expected the frozen 32-slot subset")
    quality = load(primary / "quality.json")
    feasible = {r["team"] for r in quality["teams"] if r["status"] == "feasible"}
    main_source = primary / "inputs.jsonl"
    primary_digest = digest(main_source.read_bytes())
    verified = load(primary / "verification.json")
    if primary_digest != verified["input_sha256"]:
        raise ValueError("Primary inputs differ from their independent verification")
    domains, reused = {}, {}
    objective_hashes = {}
    for row in read_jsonl(main_source):
        team, radius = row["case"], row["radius"]
        if team not in subset:
            continue
        path = objectives / f"{team}-{radius}.json"
        exact = load(path)
        if exact["identity"]["input_sha256"] != primary_digest or exact["identity"]["domain"] != row["id"]:
            raise ValueError(f"Objective evidence identity differs for {row['id']}")
        objective_hashes[path.name] = digest(path.read_bytes())
        arms = exact["arms"]
        if [(r["priority"], r["deadline_extension"]) for r in arms] != [
                (False, 0), (False, 10), (True, 0), (True, 10)]:
            raise ValueError(f"Unexpected experimental conditions for {row['id']}")
        if arms[0]["objectives"]["full"] != verified["gold"][row["id"]]:
            raise ValueError(f"Main objective differs for {row['id']}")
        reused[row["id"]] = dict(case=team, radius=radius, condition=CONDITIONS[0])
        routes = routes_for(row)
        for condition, result in zip(CONDITIONS[1:], arms[1:]):
            variant, _ = weighted_and_relaxed(row, routes, teams[team], result["priority"],
                                              result["deadline_extension"])
            key = row["id"] + "/" + condition
            variant.update(id=key, expected=result["objectives"]["full"])
            if result["both_required"]:
                variant["both_required"] = True
            domains[key] = variant
    if len(reused) != 2 * len(subset & feasible) or len(domains) != 3 * len(reused):
        raise ValueError("Incomplete timing subset")
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in domains.values()).encode()
    frozen_bytes(out / "inputs.jsonl", payload)
    freeze(out / "manifest.json", dict(
        formal_manifest_sha256=digest(cohort_file.read_bytes()),
        primary_input_sha256=primary_digest, objective_sha256=objective_hashes,
        stage_source_sha256=digest(Path(__file__).read_bytes()), input_sha256=digest(payload),
        subset=cohort["subset"], reused=reused,
        domains=[dict(id=key, case=row["case"], radius=row["radius"], condition=key.split("/")[-1])
                 for key, row in domains.items()]))
    return domains


def verify(exe, primary, objectives, out):
    domains = materialize(primary, objectives, out)
    if (out / "verification.json").is_file():
        raise ValueError("Verification exists. Resume with --mode benchmark.")
    audit = out / "audit.jsonl"
    seconds = native(exe, "verify", out / "inputs.jsonl", audit)
    header, *rows = read_jsonl(audit)
    gold, differences = verify_audit(domains, rows)
    freeze(out / "verification.json", dict(
        executable_sha256=digest(exe.read_bytes()), input_sha256=digest((out / "inputs.jsonl").read_bytes()),
        audit_sha256=digest(audit.read_bytes()), source_sha256=source_hashes(), native=header,
        verify_wall_seconds=seconds, gold=gold, audit=differences))
    print(f"{len(gold)} deadline/priority domains independently verified.", flush=True)


def report(primary, out):
    sub = load(out / "summary.json")
    main = load(primary / "summary.json")
    if sub["status"] != main["status"] or sub["status"] != "accepted":
        raise ValueError("Expected accepted primary and subset timing")
    manifest = load(out / "manifest.json")
    meta = {d["id"]: d for d in manifest["domains"]}
    reused = manifest["reused"]
    rows = [(meta[r["id"]], r["arms"]) for r in sub["timing"]]
    rows.extend((reused[r["id"]], r["arms"]) for r in main["timing"] if r["id"] in reused)
    by_group = defaultdict(dict)
    for entry, arms in rows:
        by_group[(entry["radius"], entry["condition"])][entry["case"]] = arms
    layouts = {r["id"]: r["map"] for r in load(PROTOCOL / "formal_manifest.json")["teams"]}
    result = []
    for i, radius in enumerate((3, "full")):
        for j, condition in enumerate(CONDITIONS):
            group = by_group[radius, condition]
            if len(group) * 2 != len(reused):
                raise ValueError(f"Missing timings for {radius} {condition}")
            effects = {}
            for k, arm in enumerate(ARMS):
                paired = {team: entry[arm]["minus_ulb_ms"][1] for team, entry in group.items()}
                effects[arm] = dict(absolute_ms=median(e[arm]["total_ms"] for e in group.values()),
                    minus_ulb_ms=median(paired.values()),
                    interval_ms=stratified_interval(paired, layouts, 83712 + 100*i + 10*j + k))
            result.append(dict(radius=radius, condition=condition, feasible=len(group), arms=effects))
    freeze(out / "formal_report.json", dict(
        subset_slots=len(manifest["subset"]), reused_domains=len(reused), new_domains=sub["verified_domains"],
        primary_manifest_sha256=main["benchmark_manifest_sha256"],
        benchmark_manifest_sha256=sub["benchmark_manifest_sha256"], results=result))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("executable", "primary", "objectives", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", choices=("verify",), default="verify")
    args = parser.parse_args()
    exe, out = args.executable.resolve(strict=True), args.output.resolve()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with run_lock(out):
        verify(exe, args.primary, args.objectives, out)


if __name__ == "__main__":
    main()
