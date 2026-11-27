"""Export the three-hop and full-suffix domains for the first ranked repair."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "native_retiming_v1"))
from formal_repair import build_first, load_driver, load_map, parse_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="Moving AI grid map")
    parser.add_argument("trace", type=Path, help="LaCAM planner output with solution frames")
    parser.add_argument("output", type=Path, help="new JSON Lines file")
    args = parser.parse_args()
    grid = load_map(args.map)
    _, frames = parse_result(args.trace.read_text(encoding="utf-8"))
    driver, solve = load_driver()
    result, domains = build_first(driver, solve, frames, grid, {"id": args.trace.stem})
    print(result["status"], file=sys.stderr)
    if domains:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            for domain in domains:
                print(json.dumps(domain, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
