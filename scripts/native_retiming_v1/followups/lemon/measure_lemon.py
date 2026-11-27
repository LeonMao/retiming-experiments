"""Verify and time NetworkSimplex on the preregistered first-candidate subset."""

from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_inputs import ROOT, PROTOCOL, digest, freeze, frozen_bytes, load
from formal_measure import stratified_interval
from measure_plain_topk import PROTOCOL as TIMING_PROTOCOL, completed, publish_batch
from run import cpu_name, native, read_jsonl, run_lock, source_hashes
from verify import validate_schedules


ARMS = ("Full", "B-sign", "ULB")
ORDERS = Counter({order: 4 for order in permutations(ARMS)})


def verify(exe, main, out):
    cohort = load(PROTOCOL / "formal_manifest.json")
    subset = set(cohort["subset"])
    primary = load(main / "verification.json")
    source = (main / "inputs.jsonl").read_bytes()
    if digest(source) != primary["input_sha256"] or len(subset) != 32:
        raise ValueError("Incorrect formal input or subset")
    payload = b"".join(line for line in source.splitlines(keepends=True) if json.loads(line)["case"] in subset)
    frozen_bytes(out / "inputs.jsonl", payload)
    rows = {r["id"]: r for r in read_jsonl(out / "inputs.jsonl")}
    audit = out / "audit.jsonl"
    native(exe, "verify", out / "inputs.jsonl", audit)
    header, *entries = read_jsonl(audit)
    gold = {key: primary["gold"][key] for key in rows}
    if [r["id"] for r in entries] != list(rows):
        raise ValueError("Incorrect flow verification coverage")
    for entry in entries:
        row = rows[entry["id"]]
        checked = validate_schedules(row, entry["schedules"])
        if (tuple(r["arm"] for r in entry["runs"]) != ARMS or
                any(r["sol"] != checked[r["schedule"]] or r["sol"] != gold[entry["id"]]
                    for r in entry["runs"])):
            raise ValueError(f"Flow does not match the independently verified optimum: {entry['id']}")
    supports = {r["id"]: r["support"] for r in primary["audit"] if r["id"] in rows}
    freeze(out / "verification.json", dict(input_sha256=digest(payload), executable_sha256=digest(exe.read_bytes()),
           audit_sha256=digest(audit.read_bytes()), gold=gold, supports=supports, native=header,
           subset=cohort["subset"]))
    print(f"Flow: {len(rows)} domains passed independent optimum and schedule checks.", flush=True)


def check_timing(attempt, rows, gold, probe):
    header, *records = read_jsonl(attempt / "timing.jsonl")
    expected = dict(probe, mode="benchmark")
    if header != expected:
        raise ValueError("NetworkSimplex runtime differs from probe")
    groups = {key: [] for key in rows}
    trajectories = {}
    for record in records:
        key = record["id"]
        if "schedules" in record:
            trajectories[key] = validate_schedules(rows[key], record["schedules"])
        else:
            groups[key].append(record)
    for key, blocks in groups.items():
        if ([r["block"] for r in blocks] != list(range(-1, 25)) or
                Counter(tuple(r["arm"] for r in b["runs"]) for b in blocks if b["block"] > 0) != ORDERS):
            raise ValueError(f"Invalid three-arm timing design: {key}")
        for block in blocks:
            if any(r["sol"] != gold[key] or trajectories[key][r["schedule"]] != gold[key]
                   or not 0 < sum(r["stages"].values()) <= r["total_ns"] for r in block["runs"]):
                raise ValueError(f"Invalid verified timing: {key}")
    return groups


def benchmark(exe, out):
    verification = load(out / "verification.json")
    source = out / "inputs.jsonl"
    if (digest(source.read_bytes()) != verification["input_sha256"]
            or digest(exe.read_bytes()) != verification["executable_sha256"]
            or digest((out / "audit.jsonl").read_bytes()) != verification["audit_sha256"]):
        raise ValueError("Inputs or executable differ from independent flow verification")
    raw = {json.loads(line)["id"]: line for line in source.read_bytes().splitlines(keepends=True)}
    rows = {r["id"]: r for r in read_jsonl(source)}
    keys = list(rows)
    chunks = [keys[i:i+20] for i in range(0, len(keys), 20)]
    probe = json.loads(subprocess.check_output([exe, "--mode", "probe"]))
    manifest = out / "benchmark_manifest.json"
    freeze(manifest, dict(
        timing_protocol=TIMING_PROTOCOL,
        verification_sha256=digest((out / "verification.json").read_bytes()), native=probe,
        chunks=chunks, cpu=cpu_name(), sources=source_hashes(),
        flow_sources={p.name: digest(p.read_bytes()) for directory in (Path(__file__).parent, ROOT / "src/native/followups/lemon")
                      for p in sorted(directory.iterdir())
                      if p.is_file()}))
    manifest_id = digest(manifest.read_bytes())
    selected, groups = [], {}
    for i, chunk in enumerate(chunks, 1):
        batch = out / f"batch-{i:02}"
        batch.mkdir(exist_ok=True)
        attempt = completed(batch, chunk, manifest_id)
        if attempt is None:
            attempt = batch / f"attempt-{len(list(batch.glob('attempt-*'))) + 1:03}"
            attempt.mkdir()
            inputs = attempt / "input.jsonl"
            inputs.write_bytes(b"".join(raw[k] for k in chunk))
            with inputs.open("rb") as stream, (attempt / "timing.jsonl").open("xb") as result, \
                    (attempt / "stderr.txt").open("xb") as errors:
                subprocess.run([exe, "--mode", "benchmark"], stdin=stream, stdout=result, stderr=errors, check=True)
            checked = check_timing(attempt, {k: rows[k] for k in chunk}, verification["gold"], probe)
            publish_batch(attempt, chunk, manifest_id)
        else:
            checked = check_timing(attempt, {k: rows[k] for k in chunk}, verification["gold"], probe)
        selected.append(attempt.relative_to(out).as_posix())
        groups.update(checked)
        print(f"NetworkSimplex batch {i}: {len(chunk)} domains verified.", flush=True)
    layouts = {r["id"]: r["map"] for r in load(PROTOCOL / "formal_manifest.json")["teams"]}
    statistics = []
    for i, radius in enumerate((3, "full")):
        for j, support in enumerate(("all", "empty", "nonempty")):
            domains = {row["case"]: [{arm["arm"]: arm["total_ns"] for arm in b["runs"]}
                       for b in groups[key] if b["block"] > 0] for key, row in rows.items()
                       if row["radius"] == radius and (support == "all" or
                       (support == "empty") == (verification["supports"][key] == 0))}
            arms = {}
            for k, arm in enumerate(ARMS):
                if domains:
                    contrasts = {team: median(b[arm] - b["ULB"] for b in calls) / 1e6
                                 for team, calls in domains.items()}
                    arms[arm] = dict(
                        absolute_ms=median(median(b[arm] for b in calls) for calls in domains.values()) / 1e6,
                        minus_ulb_ms=median(contrasts.values()),
                        ulb_faster=sum(v > 0 for v in contrasts.values()),
                        interval_ms=stratified_interval(contrasts, layouts, 94712 + 100*i + 10*j + k))
            statistics.append(dict(radius=radius, support=support, domains=len(domains), arms=arms))
    freeze(out / "formal_report.json", dict(status="accepted", domains=len(rows), batches=selected, results=statistics))


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = ArgumentParser(description=__doc__)
    for arg in ("executable", "primary", "topk_report", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--mode", choices=("verify", "benchmark"), required=True)
    args = parser.parse_args()
    topk = load(args.topk_report)
    if topk["status"] != "accepted" or topk["slots"] != 32 or len(topk["results"]) != 4:
        raise ValueError("Top-K must finish formal timing before the NetworkSimplex comparison")
    exe = args.executable.resolve(strict=True)
    with run_lock(args.output):
        if args.mode == "verify":
            verify(exe, args.primary, args.output)
        else:
            benchmark(exe, args.output)
