"""Complete the Suite A empty-support stratum of the archived flow comparison."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
from itertools import permutations
import json
import os
from pathlib import Path
import platform

from compare_retiming_solvers import (
    Capacities, DATA, PROTOCOL, ROOT, THREADS, baseline_build, digest, load_cases,
    ref, require, solve,
)
from native_retiming_flow import load_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    require(not path.exists() and all(os.getenv(k) == "1" for k in THREADS),
            "fresh output and one numerical thread required")
    cases, quality, hashes = load_cases()
    keys = [k for k in cases if k[0] == "A" and quality[k]["arms"]["ULB"]["cols"] == 0]
    require(len(keys) == 20, "expected all 20 Suite A empty supports")
    backend, engine = load_backend()
    original = DATA / "solver_comparison/flow.json"
    old = json.loads(original.read_bytes())["metadata"]
    require(engine == old["flow_backend"] and hashes == old["hashes"], "archive or flow backend mismatch")
    require((platform.node(), platform.python_version(), ref.scipy.__version__, ref.nx.__version__)
            == tuple(old[k] for k in ("host", "python", "scipy", "networkx")), "environment mismatch")

    arms = ("F", "B-sign", "ULB")
    orders = list(permutations(arms))
    for key in keys:
        graph = ref.compact(cases[key][0])
        cap = Capacities(graph)
        require(cap.empty and all(cap.domain(a) == baseline_build(graph, a) for a in arms[1:]),
                (key, "empty gate"))
    blocks = []
    started = datetime.now(timezone.utc).isoformat()
    enabled = gc.isenabled()
    try:
        gc.disable()
        for block in range(-2, 24):
            gc.collect()
            for pos in range(len(keys)):
                i = (pos + block) % len(keys)
                key = keys[i]
                order = orders[(block + i) % len(orders)]
                runs = [solve(cases[key], a, backend) for a in order]
                for row in runs:
                    arm = row["arm"]
                    gold = quality[key]["arms"][arm]
                    require(all(row[k] == gold[k] for k in ("sol", "cols", "rows")) and
                            row["branch"] == ("direct" if arm == "F" else "empty"),
                            (key, arm, "physical optimum, size or branch mismatch"))
                if block >= 0:
                    blocks.append(dict(suite=key[0], case=key[1], block=block+1,
                                       presolve=None, presolve_first=None, runs=runs))
    finally:
        if enabled:
            gc.enable()
    counts = Counter((b["case"], tuple(r["arm"] for r in b["runs"])) for b in blocks)
    require(len(blocks) == 480 and all(counts[name, order] == 4 for _, name in keys for order in orders),
            "incomplete order balance")
    hashes[Path(__file__).resolve().relative_to(ROOT).as_posix()] = digest(Path(__file__))
    meta = dict(old, hashes=hashes, protocol=digest(PROTOCOL), extension="Suite A empty supports",
                parent_flow_sha256=digest(original), platform=platform.platform(),
                started=started, finished=datetime.now(timezone.utc).isoformat())
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(metadata=meta, blocks=blocks), stream, separators=(",", ":"))
        stream.write("\n")
    print(f"Saved {len(blocks)} validated triplets to {path}")


if __name__ == "__main__":
    main()
