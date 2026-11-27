"""Independently verify and time the formal cohort's first-candidate domains."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from random import Random
from statistics import median, quantiles

from formal_inputs import PROTOCOL, WORK, digest, freeze, frozen_bytes, load
from run import native, read_jsonl, run_lock, source_hashes, verify_audit

MANIFEST = PROTOCOL / "formal_manifest.json"


def materialize(out):
    manifest = load(MANIFEST)
    teams = {team["id"]: team for team in manifest["teams"]}
    expected = digest(MANIFEST.read_bytes())
    repairs = {}
    for team in teams:
        directory = WORK / "plans" / team
        repair = load(directory / "repair.json")
        if repair["signature"]["manifest_sha256"] != expected:
            raise ValueError(f"Repair matches a different manifest: {team}")
        repairs[team] = repair
    domains = []
    # Cycle through layouts in ordinal order, with paired scales interleaved.
    for ordinal in range(1, 17):
        for key, team in teams.items():
            if team["ordinal"] == ordinal and repairs[key]["status"] == "feasible":
                pair = load(WORK / "plans" / key / "domains.json")
                if [r["radius"] for r in pair] != [3, "full"] or any(r["case"] != key for r in pair):
                    raise ValueError(f"Domain coverage: {key}")
                domains.extend(pair)
    if len(domains) != 2 * sum(r["status"] == "feasible" for r in repairs.values()):
        raise ValueError("Formal domain coverage")
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in domains).encode()
    source = out / "inputs.jsonl"
    frozen_bytes(source, payload)
    freeze(out / "manifest.json", dict(
        formal_manifest_sha256=expected, input_sha256=digest(payload),
        domains=[dict(id=r["id"], case=r["case"], radius=r["radius"]) for r in domains],
    ))
    return source, domains, teams, repairs


def verify_formal(exe, out):
    source, domains, teams, repairs = materialize(out)
    inputs = {r["id"]: r for r in domains}
    audit_file = out / "audit.jsonl"
    seconds = native(exe, "verify", source, audit_file)
    header, *entries = read_jsonl(audit_file)
    gold, audit = verify_audit(inputs, entries)
    by_id = {row["id"]: row for row in audit}
    quality = []
    for key, team in teams.items():
        repair = repairs[key]
        row = dict(team=key, family=team["family"], layout=team["map"], status=repair["status"])
        if repair["status"] == "feasible":
            three, full = (by_id[f"Formal/{key}/{radius}"] for radius in (3, "full"))
            ref, start = repair["reference_sol"], repair["incumbent_sol"]
            if not full["objective"] <= three["objective"] <= ref:
                raise ValueError(f"Nested domain objective violation: {key}")
            row.update(first_gain=start-ref, three_gain=ref-three["objective"],
                       full_gain=ref-full["objective"], full_total_gain=start-full["objective"],
                       three_support=three["support"], full_support=full["support"],
                       three_dispatch=three["two_stage_branch"], full_dispatch=full["two_stage_branch"])
        quality.append(row)
    counts = Counter(row["status"] for row in quality)
    outcome = {f"{radius}_improved": sum(r.get(f"{radius}_gain", 0) > 0 for r in quality)
               for radius in ("three", "full")}
    freeze(out / "quality.json", dict(slots=len(quality), status_counts=dict(counts), **outcome, teams=quality))
    freeze(out / "verification.json", dict(
        executable_sha256=digest(exe.read_bytes()), audit_sha256=digest(audit_file.read_bytes()),
        source_sha256=source_hashes(), input_sha256=digest(source.read_bytes()), native=header,
        verify_wall_seconds=seconds, gold=gold, audit=audit))
    print(f"QUALITY {len(quality)} slots {dict(counts)} {outcome}", flush=True)


def stratified_interval(values, layouts, seed):
    samples = defaultdict(list)
    for key, value in values.items():
        samples[layouts[key]].append(value)
    rng = Random(seed)
    medians = [median(x for group in samples.values() for x in rng.choices(group, k=len(group)))
               for _ in range(2000)]
    q = quantiles(medians, n=40, method="inclusive")
    return [q[0], q[-1]]


def report(out):
    quality = load(out / "quality.json")
    summary = load(out / "summary.json")
    if summary["status"] != "accepted":
        raise ValueError("Diagnostic timings cannot supply the formal report")
    layouts = {r["team"]: r["layout"] for r in quality["teams"]}
    stats = {}
    for i, radius in enumerate(("3", "full")):
        rows = {r["id"].split("/")[1]: r for r in summary["timing"] if r["id"].endswith("/" + radius)}
        if len(rows) != quality["status_counts"].get("feasible"):
            raise ValueError("Formal timing has missing teams")
        stats[radius] = {}
        for j, arm in enumerate(("B-sign", "Two-stage", "Full")):
            paired = {team: row["arms"][arm]["minus_ulb_ms"][1] for team, row in rows.items()}
            stats[radius][arm] = dict(
                median_ms=median(paired.values()), interval_ms=stratified_interval(paired, layouts, 72712+i*10+j),
                favorable=sum(x > 0 for x in paired.values()), unfavorable=sum(x < 0 for x in paired.values()),
                ties=sum(x == 0 for x in paired.values()), teams=len(paired))
    freeze(out / "formal_report.json", dict(quality=quality, timing=stats))
    print(json.dumps(stats, indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("verify",), default="verify")
    args = parser.parse_args()
    exe, out = args.executable.resolve(strict=True), args.output.resolve()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with run_lock(out):
        verify_formal(exe, out)


if __name__ == "__main__":
    main()
