"""Independent native replay and timing data utilities."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
from time import perf_counter

from prepare_inputs import ROOT, digest, write_inputs
from verify import ARMS, read_jsonl, verify_audit


def native(exe, mode, source, target):
    started = perf_counter()
    with source.open("rb") as inputs, target.open("xb") as out:
        subprocess.run([exe, "--mode", mode], stdin=inputs, stdout=out, check=True)
    return perf_counter() - started


def summary(inputs, timings):
    rows = []
    stages = ("build_ns", "capacity_ns", "selection_ns", "assembly_ns", "solve_ns",
              "recover_ns", "cut_ns", "validate_ns")
    for key, by_domain in timings.items():
        blocks = [{r["arm"]: r for r in b["runs"]} for b in by_domain if b["block"] > 0]
        arms = {}
        for arm in ARMS:
            calls = [b[arm] for b in blocks]
            delta = [(b[arm]["total_ns"] - b["ULB"]["total_ns"]) / 1e6 for b in blocks]
            lo, mid, hi = quantiles(delta, n=4, method="inclusive")
            times = [r["total_ns"] / 1e6 for r in calls]
            time_lo, time_mid, time_hi = quantiles(times, n=4, method="inclusive")
            arms[arm] = {"total_ms": time_mid, "total_iqr_ms": [time_lo, time_hi],
                         "minus_ulb_ms": [lo, mid, hi],
                         "stage_ms": {s: median(r["stages"].get(s, 0) for r in calls) / 1e6 for s in stages},
                         "branch_counts": dict(Counter(r["branch"] for r in calls)),
                         "lp_dimensions": calls[0]["dimensions"]}
        rows.append({"id": key, "visits": len(inputs[key]["A"]), "arms": arms})
    return rows


def json_file(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def run_lock(output):
    import msvcrt

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def source_hashes():
    here = Path(__file__).resolve().parent
    files = [*here.glob("*.py"), ROOT / "CMakeLists.txt", ROOT / "src/retiming_cut.cpp",
             *(p for p in (ROOT / "src/native").rglob("*") if p.is_file()),
             *sorted((ROOT / "experiments/protocols/native_retiming_v1").glob("*.md"))]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def cpu_name():
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()


def verify_only(exe, out):
    subprocess.run([exe, "self-test"], check=True)
    source = write_inputs(out)
    inputs = {r["id"]: r for r in read_jsonl(source)}
    audit_file = out / "audit.jsonl"
    seconds = native(exe, "verify", source, audit_file)
    header, *entries = read_jsonl(audit_file)
    gold, differences = verify_audit(inputs, entries)
    publish(out / "verification.json", dict(
        executable_sha256=digest(exe), audit_sha256=digest(audit_file),
        source_sha256=source_hashes(), input_sha256=digest(source),
        native=header, verify_wall_seconds=seconds, gold=gold, audit=differences))
    print(f"{len(gold)} domains passed native and independent Python verification.", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("verify",), default="verify")
    args = parser.parse_args()
    exe, out = args.executable.resolve(strict=True), args.output.resolve()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with run_lock(out):
        verify_only(exe, out)


if __name__ == "__main__":
    main()
