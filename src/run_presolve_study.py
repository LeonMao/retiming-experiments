"""Post hoc presolve study. Pass the registered dependency installation directory."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/results/native_retiming_v1"
WORK = ROOT / "output/presolve-study"
CPP = ROOT / "src/native/cpp"


def main(deps):
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "presolve-study.exe"
    sources = [CPP.parent / "followups/presolve_study.cpp",
               *(CPP / (s + ".cpp") for s in ("highs_solver", "retiming", "temporal_model", "validate", "windows_timing")),
               ROOT / "src/retiming_cut.cpp"]
    subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=gnu++17", "-Wno-invalid-offsetof",
                    "-DRETIMING_PRESOLVE_STUDY", '-DRETIMING_BUILD_CONFIG="Release"',
                    '-DRETIMING_COMPILER="GNU"', '-DRETIMING_RELEASE_FLAGS="-O3 -DNDEBUG"',
                    *("-I" + str(deps / p) for p in ("boost_1_85_0", "include", "highs/include/highs")),
                    *(s.relative_to(ROOT) for s in sources), deps / "highs/lib/libhighs.a",
                    "-static-libgcc", "-static-libstdc++", "-o", exe.relative_to(ROOT)], cwd=ROOT, check=True)

    # The LEMON summary lists the registered feasible subset verbatim in the accepted inputs.
    with ZipFile(ARCHIVE / "formal-lemon-timing-v1/evidence.zip") as z:
        subset = {json.loads(line)["id"] for line in z.open("inputs.jsonl")}
    assert len(subset) == 60
    src = WORK / "input.jsonl"
    with ZipFile(ARCHIVE / "formal-main-quality-v1/evidence.zip") as z, src.open("wb") as stream:
        audit = z.open("measurement/audit.jsonl")
        next(audit)
        for line in z.open("measurement/inputs.jsonl"):
            row, gold = json.loads(line), json.loads(next(audit))
            assert row["id"] == gold["id"]
            row.update(gold=gold["runs"][0]["sol"], timed=row["id"] in subset,
                       submitted={r["arm"]: r["dimensions"] for r in gold["runs"]})
            stream.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
    raw = WORK / "results.jsonl"
    with src.open("rb") as stream, raw.open("wb") as dest:
        subprocess.run([exe], stdin=stream, stdout=dest, check=True)
    records = [json.loads(line) for line in raw.read_bytes().splitlines()]
    assert len({r["id"] for r in records}) == 240
    assert {r["id"] for r in records if len(r["blocks"]) == 26} == subset
    manifest = dict(highs="1.12.0", protocol="two warmups, 24 blocks; six arm orders repeated four times; alternating on/off order",
                    input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                    exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                    compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0])
    with ZipFile(WORK / "verified.zip", "w", ZIP_DEFLATED) as out:
        out.write(raw, raw.name)
        out.writestr("manifest.json", json.dumps(manifest, indent=2))
    print("Verified 240 sizing domains and 60 paired timing domains.")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

