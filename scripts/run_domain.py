"""Run a fixed-domain experiment on JSON Lines input or on a generated example."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def example():
    # One robot reaches its goal at step 3. The allowed goal visit can move to 1.
    return dict(id="one-robot", x=[0, 3], lo=[0, 1], hi=[0, 5], c=[0, 1], A=[1],
                cells=[[0, 0], [1, 0]], routes=[[0, 1]], orders=[[0], [1]],
                weights=[1], offset=0, delayed=-1, extra=[], old_rows=[[0, 1, 1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--input", type=Path, help="one physical domain per line")
    parser.add_argument("--mode", choices=("verify", "benchmark"), default="verify")
    args = parser.parse_args()
    cmd = [str(args.executable.resolve()), "--mode", args.mode]
    if args.input:
        with args.input.open("rb") as stream:
            subprocess.run(cmd, stdin=stream, check=True)
    else:
        result = subprocess.run(cmd, input=json.dumps(example()).encode() + b"\n",
                                stdout=subprocess.PIPE, check=True)
        if args.mode == "verify":
            header, audit = map(json.loads, result.stdout.splitlines())
            arms = {"Full", "B-sign", "ULB"}
            if "highs" in header:
                arms.add("Two-stage")
            if {r["arm"] for r in audit["runs"]} != arms or any(
                r["sol"] != 1 or audit["schedules"][r["schedule"]] != [0, 1]
                for r in audit["runs"]
            ):
                raise RuntimeError("Unexpected objective or schedule on the generated domain")
        sys.stdout.buffer.write(result.stdout)


if __name__ == "__main__":
    main()
