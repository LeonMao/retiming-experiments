"""Run the frozen Top-K comparisons with default OS scheduling."""

from argparse import ArgumentParser, Namespace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

from topk_events import SETTINGS, Online, configure_threads, digest, freeze, inputs, load
from measure_topk import case_key, read_batch, summarize, worker
from prepare_inputs import ROOT
from run import cpu_name, publish, run_lock, source_hashes


FILES = ("input.jsonl", "timing.jsonl", "stderr.txt")
PROTOCOL = "default-scheduling-v1"


def completed(batch, keys, protocol):
    for directory in sorted(batch.glob("attempt-*")):
        file = directory / "complete.json"
        if not file.is_file():
            continue
        marker = load(file)
        if (marker["status"] == "accepted" and marker["protocol_sha256"] == protocol and
                marker["domains"] == keys and set(marker["files"]) == set(FILES) and
                all((directory / name).is_file() and digest((directory / name).read_bytes()) == expected
                    for name, expected in marker["files"].items())):
            return directory
    return None


def publish_batch(attempt, domains, protocol):
    publish(attempt / "complete.json", dict(
        status="accepted", protocol_sha256=protocol, domains=domains,
        files={name: digest((attempt / name).read_bytes()) for name in FILES}))


def benchmark(library, gold_dir, out):
    manifest, sources = inputs()
    proof = {team: gold_dir / (team + ".json") for team in sources}
    schedule = []
    for i, team in enumerate(sources):
        records = load(proof[team])
        if [(r["k"], r["radius"]) for r in records] != list(SETTINGS):
            raise ValueError(f"Incomplete verified settings for {team}")
        shift = i % len(SETTINGS)
        schedule.append([dict(team=team, k=r["k"], radius=r["radius"], verified=r)
                         for r in records[shift:] + records[:shift]])
    online = Online(library)
    header = online.header
    online.close()
    if header["build"]["configuration"] != "Release" or not header["build"]["optimized"]:
        raise ValueError("Expected the optimized Release build")
    manifest_file = out / "benchmark_manifest.json"
    stage = Path(__file__).resolve().parent
    frozen = dict(
        timing_protocol=PROTOCOL, cohort=digest(manifest.read_bytes()), sources=source_hashes(),
        stage_sources={name: digest(((ROOT / "src/native/followups" if name.endswith(".cpp") else stage) / name).read_bytes()) for name in (
            "online.cpp", "measure_plain_topk.py", "measure_topk.py", "topk_events.py")},
        library_sha256=digest(library.read_bytes()), build=header,
        host=platform.node(), os=platform.platform(), cpu=cpu_name(),
        verified={team: digest(path.read_bytes()) for team, path in proof.items()},
        batches=[[case_key(r["team"], r["k"], r["radius"]) for r in group] for group in schedule])
    if manifest_file.exists():
        if load(manifest_file)["locked"] != frozen:
            raise ValueError("Frozen default-scheduling run differs from this build or these inputs")
    else:
        freeze(manifest_file, dict(locked=frozen, utc=datetime.now(timezone.utc).isoformat()))
    protocol = digest(manifest_file.read_bytes())
    chosen = []
    for number, entries in enumerate(schedule, 1):
        keys = frozen["batches"][number - 1]
        batch = out / f"batch-{number:03}"
        batch.mkdir(exist_ok=True)
        attempt = completed(batch, keys, protocol)
        if attempt is None:
            attempt = batch / f"attempt-{len(list(batch.glob('attempt-*'))) + 1:03}"
            attempt.mkdir()
            source = attempt / "input.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in entries), encoding="utf-8")
            with (attempt / "timing.jsonl").open("xb") as stdout, (attempt / "stderr.txt").open("xb") as errors:
                subprocess.run([sys.executable, "-B", __file__, str(library), str(source), "--worker"],
                               stdout=stdout, stderr=errors, check=True)
            read_batch(attempt, entries, header)
            publish_batch(attempt, keys, protocol)
        chosen.append(attempt)
        print(f"Team {number}/{len(schedule)}: {', '.join(keys)}", flush=True)
    summarize(out, chosen, sources)


if __name__ == "__main__":
    configure_threads()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--worker", action="store_true", help="internal batch worker")
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    if args.worker:
        worker(Namespace(library=library, output=args.output))
    else:
        if args.gold is None:
            parser.error("--gold is required")
        out = args.output.resolve()
        with run_lock(out):
            benchmark(library, args.gold.resolve(strict=True), out)
