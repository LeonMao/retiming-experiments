"""Run the preregistered planner prechecks and generate the frozen cohort."""

from argparse import ArgumentParser
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import subprocess
from time import perf_counter

from formal_inputs import ARCHIVE, LAYOUTS, PROTOCOL, ROOT, WORK, digest, freeze, load
from validate_solution import ValidationError, verify_files

PLANNER = ROOT / "output/independent48_source/native/lacam.exe"
RESTORE = PLANNER.parent.parent / "restore.json"


class BasicLimits(ct.Structure):
    _fields_ = [
        ("process_cpu_limit", ct.c_longlong), ("job_cpu_limit", ct.c_longlong),
        ("flags", wt.DWORD), ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
        ("active_processes", wt.DWORD), ("affinity", ct.c_size_t),
        ("priority_class", wt.DWORD), ("scheduling_class", wt.DWORD),
    ]


class ExtendedLimits(ct.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io_counters", ct.c_ulonglong * 6),
        ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
        ("peak_process_memory", ct.c_size_t), ("peak_job_memory", ct.c_size_t),
    ]


class PlannerJob:
    def __init__(self, memory):
        self.memory = memory
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.create = kernel.CreateJobObjectW
        self.create.argtypes, self.create.restype = [ct.c_void_p, wt.LPCWSTR], wt.HANDLE
        self.limit = kernel.SetInformationJobObject
        self.limit.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
        self.query = kernel.QueryInformationJobObject
        self.query.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p]
        self.assign = kernel.AssignProcessToJobObject
        self.assign.argtypes = [wt.HANDLE, wt.HANDLE]
        self.open_process = kernel.OpenProcess
        self.open_process.argtypes, self.open_process.restype = [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE
        self.close = kernel.CloseHandle
        self.close.argtypes = [wt.HANDLE]

    def __enter__(self):
        self.job = self.create(None, None)
        if not self.job:
            raise ct.WinError(ct.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x100 | 0x2000  # Process memory cap and kill on close.
        limits.process_memory = self.memory
        if not self.limit(self.job, 9, ct.byref(limits), ct.sizeof(limits)):
            error = ct.get_last_error()
            self.close(self.job)
            raise ct.WinError(error)
        return self

    def __exit__(self, *_):
        self.close(self.job)

    def attach(self, pid):
        handle = self.open_process(0x101, False, pid)
        if not handle:
            raise ct.WinError(ct.get_last_error())
        try:
            if not self.assign(self.job, handle):
                raise ct.WinError(ct.get_last_error())
        finally:
            self.close(handle)

    def peak(self):
        observed = ExtendedLimits()
        if not self.query(self.job, 9, ct.byref(observed), ct.sizeof(observed), None):
            raise ct.WinError(ct.get_last_error())
        return observed.peak_process_memory


def planner_identity(plan):
    binary = digest(PLANNER.read_bytes())
    if binary != load(RESTORE)["native_sha256"]["native/lacam.exe"]:
        raise ValueError("LaCAM binary differs from the historical toolchain")
    return dict(
        planner_sha256=binary,
        template_sha256=digest((ARCHIVE / "freeze.json").read_bytes()),
        outer_seconds=plan["outer_seconds"], memory_bytes=plan["memory_bytes"],
    )


def argv_for(team, trace, plan):
    template = load(ARCHIVE / "freeze.json")["specs"][0]["argv"]
    args = [PLANNER.relative_to(ROOT).as_posix(), *template[1:]]
    for key, value in (
        ("-m", (WORK / "maps" / team["map"]).relative_to(ROOT).as_posix()),
        ("-i", (WORK / "scenarios" / (team["id"] + ".scen")).relative_to(ROOT).as_posix()),
        ("-s", str(team["planner_seed"])),
        ("-t", str(plan["planner_seconds"])),
        ("-o", trace.relative_to(ROOT).as_posix()),
    ):
        args[args.index(key) + 1] = value
    return args


def generate(team, plan, identity):
    directory = WORK / "plans" / team["id"]
    directory.mkdir(parents=True, exist_ok=True)
    scenario = WORK / "scenarios" / (team["id"] + ".scen")
    mapfile = WORK / "maps" / team["map"]
    trace = directory / "trace.txt"
    done, started = directory / "generation.json", directory / "started.json"
    layout = Path(team["map"]).stem
    if (digest(scenario.read_bytes()) != team["scenario_sha256"]
            or digest(mapfile.read_bytes()) != plan["maps"][layout]["map_sha256"]):
        raise ValueError(f"Frozen map or scenario changed: {team['id']}")
    args = argv_for(team, trace, plan)
    context = dict(team=team["id"], planner=identity, args=args,
                   scenario_sha256=team["scenario_sha256"])
    if done.exists():
        record = load(done)
        if record["context"] != context or (
                record["status"] == "generated" and record["trace_sha256"] != digest(trace.read_bytes())):
            raise ValueError(f"Existing output failed verification: {team['id']}")
        return record
    if started.exists():
        raise ValueError(f"Unresolved previous launch: {team['id']}")
    freeze(started, context)
    begin = perf_counter()
    with (directory / "planner.log").open("xb") as logs, PlannerJob(plan["memory_bytes"]) as job:
        process = subprocess.Popen(args, cwd=ROOT, stdout=logs, stderr=subprocess.STDOUT)
        try:
            job.attach(process.pid)
            try:
                code = process.wait(timeout=plan["outer_seconds"])
                status = "completed"
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
                status = "planning_timeout"
            peak = job.peak()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    record = dict(context=context, status=status, returncode=code,
                  wall_seconds=perf_counter() - begin, peak_process_memory=peak)
    if status == "completed":
        if code or not trace.exists():
            record["status"] = "planner_error"
        elif "solved=0" in trace.read_text().splitlines():
            record["status"] = "unsolved"
        else:
            try:
                metrics = verify_files(mapfile, scenario, trace, 100, team["planner_seed"])["metrics"]
            except (ValidationError, ValueError, AssertionError) as error:
                record.update(status="invalid_trace", message=str(error))
            else:
                record.update(status="generated", metrics=metrics, trace_sha256=digest(trace.read_bytes()))
    freeze(done, record)
    return record


def prechecks(plan, identity):
    chosen, readings = {}, {}
    for family, _, primary, backup in LAYOUTS:
        for layout in (primary, backup):
            results = []
            for team in plan["maps"][layout]["teams"]:
                if team["purpose"] != "precheck":
                    continue
                row = generate(team, plan, identity)
                print(team["id"], row["status"], round(row["wall_seconds"], 3),
                      row["peak_process_memory"], flush=True)
                results.append(row)
            readings[layout] = results
            bad = [r["status"] for r in results]
            if "invalid_trace" not in bad and sum(s in ("planner_error", "planning_timeout") for s in bad) < 2:
                chosen[family] = layout
                break
        else:
            raise ValueError(f"Both reserved layouts failed the engineering precheck: {family}")
    freeze(WORK / "layout_decisions.json", dict(
        plan_sha256=digest((WORK / "reserved.json").read_bytes()), chosen=chosen, checks=readings,
    ))


def formal(plan, identity):
    manifest_path = PROTOCOL / "formal_manifest.json"
    manifest = load(manifest_path)
    if digest((WORK / "reserved.json").read_bytes()) != manifest["reserved_sha256"]:
        raise ValueError("Formal inputs differ from the preregistered reservation")
    if manifest["precheck"] != load(WORK / "layout_decisions.json"):
        raise ValueError("Formal layout decisions changed")
    records = []
    for team in manifest["teams"]:
        record = generate(team, plan, identity)
        records.append(record)
        print("Planner", team["id"], record["status"], round(record["wall_seconds"], 3), flush=True)
    freeze(WORK / "generation.json", dict(manifest_sha256=digest(manifest_path.read_bytes()), records=records))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("precheck", "generate"))
    args = parser.parse_args()
    plan = load(WORK / "reserved.json")
    if plan["protocol_sha256"] != digest((PROTOCOL / "FORMAL_COHORT.md").read_bytes()):
        raise ValueError("Preregistered protocol changed")
    identity = planner_identity(plan)
    (prechecks if args.phase == "precheck" else formal)(plan, identity)
