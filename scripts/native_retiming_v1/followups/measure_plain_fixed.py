"""Remeasure the frozen fixed-domain cohorts with default OS scheduling."""

from argparse import ArgumentParser
import json
from pathlib import Path
import platform
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formal_inputs import digest, freeze, frozen_bytes, load
from formal_measure import report as main_report
from measure_objectives import report as objective_report
from measure_plain_topk import PROTOCOL, completed, publish_batch
from run import cpu_name, native, read_jsonl, run_lock, source_hashes, summary
from topk_events import configure_threads
from verify import verify_audit, verify_timing


def verify(exe, source, out):
    reference = load(source / "verification.json")
    payload = (source / "inputs.jsonl").read_bytes()
    if digest(payload) != reference["input_sha256"]:
        raise ValueError("Frozen inputs differ from their independent proof")
    frozen_bytes(out / "inputs.jsonl", payload)
    frozen_bytes(out / "manifest.json", (source / "manifest.json").read_bytes())
    if (out / "verification.json").exists():
        proof = load(out / "verification.json")
        if (proof["executable_sha256"] != digest(exe.read_bytes())
                or proof["input_sha256"] != reference["input_sha256"]
                or proof["gold"] != reference["gold"]
                or proof["audit_sha256"] != digest((out / "audit.jsonl").read_bytes())):
            raise ValueError("The resumed correctness proof does not match this run")
        return proof
    audit = out / "audit.jsonl"
    native(exe, "verify", out / "inputs.jsonl", audit)
    header, *records = read_jsonl(audit)
    rows = {r["id"]: r for r in read_jsonl(out / "inputs.jsonl")}
    gold, checked = verify_audit(rows, records)
    if gold != reference["gold"]:
        raise ValueError("The new native replay disagrees with the frozen optima")
    proof = dict(executable_sha256=digest(exe.read_bytes()), input_sha256=reference["input_sha256"],
                 audit_sha256=digest(audit.read_bytes()), native=header, gold=gold, audit=checked,
                 source_sha256=source_hashes())
    freeze(out / "verification.json", proof)
    print(f"{len(gold)} fixed domains independently reverified.", flush=True)
    return proof


def benchmark(exe, source, out, kind, primary):
    proof = verify(exe, source, out)
    raw = {json.loads(line)["id"]: line for line in (out / "inputs.jsonl").read_bytes().splitlines(keepends=True)}
    rows = {r["id"]: r for r in read_jsonl(out / "inputs.jsonl")}
    ids = list(rows)
    schedule = [ids[i:i + 24] for i in range(0, len(ids), 24)]
    header = json.loads(subprocess.check_output([exe, "--mode", "probe"]))
    if "windows_timing" in header or header["build"]["configuration"] != "Release":
        raise ValueError("Expected an optimized native timer with default OS scheduling")
    manifest = out / "benchmark_manifest.json"
    freeze(manifest, dict(
        timing_protocol=PROTOCOL, build=header, proof_sha256=digest((out / "verification.json").read_bytes()),
        host=platform.node(), os=platform.platform(), cpu=cpu_name(), batches=schedule,
        scripts={p.name: digest(p.read_bytes()) for p in
                 (Path(__file__), Path(__file__).with_name("measure_plain_topk.py"))}))
    protocol = digest(manifest.read_bytes())
    paths, calls = [], {}
    for i, keys in enumerate(schedule, 1):
        folder = out / f"batch-{i:02}"
        folder.mkdir(exist_ok=True)
        prior = completed(folder, keys, protocol)
        attempt = prior or folder / f"attempt-{len(list(folder.glob('attempt-*'))) + 1:03}"
        if prior is None:
            attempt.mkdir()
            inputs = attempt / "input.jsonl"
            inputs.write_bytes(b"".join(raw[key] for key in keys))
            with inputs.open("rb") as stdin, (attempt / "timing.jsonl").open("xb") as stdout, \
                    (attempt / "stderr.txt").open("xb") as stderr:
                subprocess.run([exe, "--mode", "benchmark"], stdin=stdin, stdout=stdout, stderr=stderr, check=True)
        observed, *records = read_jsonl(attempt / "timing.jsonl")
        if observed != dict(header, mode="benchmark"):
            raise ValueError("Unexpected native timing header")
        calls.update(verify_timing({key: rows[key] for key in keys}, records,
                                   {key: proof["gold"][key] for key in keys}))
        if prior is None:
            publish_batch(attempt, keys, protocol)
        paths.append(attempt.relative_to(out).as_posix())
        print(f"{kind}: verified batch {i}/{len(schedule)}", flush=True)
    freeze(out / "summary.json", dict(status="accepted", benchmark_manifest_sha256=protocol,
                                    batches=paths, verified_domains=len(rows), audit=proof["audit"],
                                    timing=summary(rows, calls)))
    if kind == "main":
        frozen_bytes(out / "quality.json", (source / "quality.json").read_bytes())
        main_report(out)
    if kind == "objectives":
        objective_report(primary, out)


if __name__ == "__main__":
    configure_threads()
    parser = ArgumentParser(description=__doc__)
    for name in ("executable", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--kind", choices=("main", "objectives", "pilot"), required=True)
    parser.add_argument("--primary", type=Path)
    args = parser.parse_args()
    if args.kind == "objectives" and args.primary is None:
        parser.error("the objective subcohort needs the newly measured main result")
    with run_lock(args.output):
        benchmark(args.executable.resolve(strict=True), args.source, args.output, args.kind, args.primary)
