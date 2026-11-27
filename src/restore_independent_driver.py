"""Restore the hashed upstream inputs and compile the Windows research driver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "output/independent48_source"
FINAL = ROOT / "experiments/results/final_prospective12_v1"
SCRIPTS = PurePosixPath("research", "experiments")
CBC = PurePosixPath("tmp/order_milp_v1/deps/mip/libraries/win64")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def restore(path):
    expected = json.loads((FINAL/"freeze.json").read_bytes())["hashes"]
    inputs = {}
    with zipfile.ZipFile(path) as archive:
        suffix = "/" + str(SCRIPTS/"final_prospective12_v1/run.py")
        entry, = [n for n in archive.namelist() if n.endswith(suffix) and not n.startswith("__MACOSX/")]
        prefix = entry[:-len(suffix)] + "/"
        for key, digest in expected.items():
            if sha256(archive.read(prefix + key)).hexdigest() != digest:
                raise ValueError("Archive fingerprint mismatch: " + key)
        for info in archive.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            name = PurePosixPath(info.filename[len(prefix):])
            sources = (SCRIPTS in name.parents and name.suffix in (".py", ".c", ".cpp", ".hpp", ".h"))
            planner = (str(name).startswith(("lacam3/lacam3/", "lacam3/third_party/argparse/include/"))
                       or str(name) == "lacam3/main.cpp") and name.suffix in (".cpp", ".hpp", ".h", ".ipp")
            boost = str(name).startswith("tmp/repair_gap_v1/boost_1_85_0/boost/")
            json_header = str(name) == "tmp/repair_gap_v1/include/nlohmann/json.hpp"
            if not (sources or planner or boost or json_header or CBC in name.parents or name.name == "validate_solution.py"):
                continue
            target = (STAGE/Path(*name.parts)).resolve()
            if STAGE.resolve() not in target.parents:
                raise ValueError("Archive member outside staging root")
            raw = archive.read(info)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            if not boost:
                inputs[str(name)] = sha256(raw).hexdigest()
    return inputs, len(expected)


def build():
    native = STAGE/"native"
    native.mkdir(exist_ok=True)
    (native/"compat.hpp").write_text("using uint = unsigned int;\n", encoding="ascii")
    flags = ["-O3", "-DNDEBUG", "-std=gnu++17", "-pthread", "-include", "native/compat.hpp",
             "-Ilacam3/lacam3/include", "-Ilacam3/third_party/argparse/include"]
    sources = [STAGE/"lacam3/main.cpp", *sorted((STAGE/"lacam3/lacam3/src").glob("*.cpp"))]

    def compile_unit(path):
        target = "native/" + path.stem + ".o"
        subprocess.run(["g++", *flags, "-c", path.relative_to(STAGE).as_posix(), "-o", target],
                       cwd=STAGE, check=True)
        return target

    with ThreadPoolExecutor(max_workers=4) as executor:
        objects = list(executor.map(compile_unit, sources))
    subprocess.run(["g++", "-static", "-pthread", *objects, "-o", "native/lacam.exe"],
                   cwd=STAGE, check=True)
    repair = ROOT / "scripts/repair"
    for family, filename, compiler in (("single_group_net_rank_v1", "probe.cpp", "g++"),
                                       ("single_group_csc_v1", "assemble.c", "gcc"),
                                       ("single_group_promotion_guard_v1", "probe.cpp", "g++")):
        subprocess.run([compiler, "-O3", "-static", "-shared", "-Wl,--export-all-symbols",
                        str(repair/family/filename), "-o", f"native/{family}.dll"], cwd=STAGE, check=True)
    adapter = STAGE/"tmp/sol_flow_v1/adapter.exe"
    adapter.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++", "-std=gnu++17", "-O3", "-static", "-Itmp/repair_gap_v1/include",
                    "-Itmp/repair_gap_v1/boost_1_85_0", str(repair/"sol_flow_v1/adapter.cpp"),
                    "-o", adapter.relative_to(STAGE).as_posix()], cwd=STAGE, check=True)
    products = [p for p in native.iterdir() if p.suffix in (".exe", ".dll")] + [adapter]
    return {p.relative_to(STAGE).as_posix(): sha(p) for p in products}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    inputs, count = restore(args.archive)
    binaries = build()
    metadata = dict(archive_sha256=sha(args.archive), verified_frozen_files=count,
                    compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                    source_sha256=inputs, native_sha256=binaries)
    (STAGE/"restore.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified {count} frozen files and built {len(binaries)} Windows binaries.")
