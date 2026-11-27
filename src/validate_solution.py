#!/usr/bin/env python3
"""Independently check a full LaCAM text log on a four-neighbor grid.

Uses only Python's standard library, not the author's code or validator.
Rules: AAMAS 2024 paper, section 2.1 (p1502). Supported map symbols are
'.' and 'G' (free), '@' and 'T' (blocked); other symbols are rejected.
Coordinates are zero-based (x, y). Scenario distance columns are ignored:
four-neighbor distance lower bounds are recomputed by BFS.
"""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import re


class ValidationError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise ValidationError(code, message)


def load_map(path):
    lines = Path(path).read_text().splitlines()
    require(len(lines) >= 5 and lines[0] == "type octile" and lines[3] == "map",
            "map_format", "Expected MovingAI map header")
    require(re.fullmatch(r"height [1-9]\d*", lines[1]) is not None
            and re.fullmatch(r"width [1-9]\d*", lines[2]) is not None,
            "map_format", "Invalid map dimensions")
    height, width = int(lines[1].split()[1]), int(lines[2].split()[1])
    grid = lines[4:]
    require(len(grid) == height and all(len(row) == width for row in grid),
            "map_format", "Map rows do not match declared dimensions")
    require(set("".join(grid)) <= set(".G@T"), "map_format", "Unsupported map symbol")
    return grid


def check_cell(grid, point, context):
    x, y = point
    require(0 <= y < len(grid) and 0 <= x < len(grid[0]),
            "bounds", f"Out-of-bounds position {point}: {context}")
    require(grid[y][x] in ".G", "blocked", f"Blocked cell {point}: {context}")


def load_scenario(path, grid, map_name, agents):
    lines = Path(path).read_text().splitlines()
    require(lines and lines[0] == "version 1", "scenario_format", "Expected scenario version 1")
    records = [line.split() for line in lines[1:] if line.strip()][:agents]
    require(agents > 0 and len(records) == agents, "scenario_format", "Insufficient scenario records")
    starts, goals = [], []
    for index, fields in enumerate(records):
        require(len(fields) == 9, "scenario_format", f"Expected 9 fields in record {index}")
        require(fields[1] == map_name and int(fields[2]) == len(grid[0])
                and int(fields[3]) == len(grid), "scenario_format", "Scenario map/dimensions mismatch")
        start, goal = tuple(map(int, fields[4:6])), tuple(map(int, fields[6:8]))
        check_cell(grid, start, f"scenario start {index}")
        check_cell(grid, goal, f"scenario goal {index}")
        starts.append(start)
        goals.append(goal)
    return starts, goals


def parse_positions(value):
    require(re.fullmatch(r"(?:\(-?\d+,-?\d+\),)+", value) is not None,
            "result_format", "Malformed coordinate list")
    return [tuple(map(int, pair)) for pair in re.findall(r"\((-?\d+),(-?\d+)\)", value)]


def parse_result(text):
    headers, frames = {}, []
    in_solution = False
    for line in text.splitlines():
        if not line:
            continue
        if not in_solution:
            require("=" in line, "result_format", "Malformed result header")
            key, value = line.split("=", 1)
            require(key not in headers, "result_format", f"Duplicate header {key}")
            headers[key] = value
            if key == "solution":
                require(value == "", "result_format", "Unexpected solution marker value")
                in_solution = True
        else:
            match = re.fullmatch(r"(\d+):(.*)", line)
            require(match is not None, "result_format", "Malformed solution row")
            require(int(match[1]) == len(frames), "timestamps", "Timesteps must be consecutive from zero")
            frames.append(parse_positions(match[2]))
    required = {"agents", "map_file", "solved", "seed", "starts", "goals", "solution",
                "makespan", "soc", "sum_of_loss", "makespan_lb", "soc_lb", "sum_of_loss_lb"}
    require(required <= headers.keys(), "result_format", "Missing required result fields")
    require(headers["solved"] == "1", "unsolved", "Result does not claim solved=1")
    require(bool(frames), "empty", "Empty solution is not a successful solve")
    return headers, frames


def shortest_distance(grid, start, goal):
    queue, distances = deque([goal]), {goal: 0}
    while queue:
        point = queue.popleft()
        if point == start:
            return distances[point]
        x, y = point
        for nxt in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            nx, ny = nxt
            if (0 <= ny < len(grid) and 0 <= nx < len(grid[0])
                    and grid[ny][nx] in ".G" and nxt not in distances):
                distances[nxt] = distances[point] + 1
                queue.append(nxt)
    raise ValidationError("disconnected", "Start and goal are disconnected")


def validate_path(grid, starts, goals, frames):
    agents = len(starts)
    require(agents > 0 and len(goals) == agents, "arity", "Invalid number of endpoints")
    require(len(set(starts)) == agents and len(set(goals)) == agents,
            "instance", "Starts/goals must each be distinct")
    for i, (start, goal) in enumerate(zip(starts, goals)):
        check_cell(grid, start, f"start {i}")
        check_cell(grid, goal, f"goal {i}")
    require(bool(frames), "empty", "Empty solution")
    require(all(len(frame) == agents for frame in frames), "arity", "Wrong agents per timestep")
    require(frames[0] == starts, "start", "First configuration differs from scenario starts")
    require(frames[-1] == goals, "goal", "Last configuration differs from scenario goals")
    for t, frame in enumerate(frames):
        for i, point in enumerate(frame):
            check_cell(grid, point, f"time {t}, agent {i}")
        require(len(set(frame)) == agents, "vertex", f"Vertex conflict at time {t}")
    for t, (before, after) in enumerate(zip(frames, frames[1:])):
        transitions = {}
        for i, (a, b) in enumerate(zip(before, after)):
            require(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1,
                    "move", f"Illegal move at time {t}, agent {i}: {a} -> {b}")
            require((b, a) not in transitions, "swap", f"Edge swap at time {t}, agent {i}")
            transitions[a, b] = i
    # Sum-of-loss counts non-goal-stay transitions. SOC is final arrival time.
    loss = sum(a != goal or b != goal
               for before, after in zip(frames, frames[1:])
               for a, b, goal in zip(before, after, goals))
    soc = sum(max((t + 1 for t, frame in enumerate(frames) if frame[i] != goal), default=0)
              for i, goal in enumerate(goals))
    distances = [shortest_distance(grid, start, goal) for start, goal in zip(starts, goals)]
    return {"makespan": len(frames) - 1, "soc": soc, "sum_of_loss": loss,
            "makespan_lb": max(distances), "soc_lb": sum(distances), "sum_of_loss_lb": sum(distances)}


def verify_files(map_file, scenario_file, result_file, agents, seed=None):
    grid = load_map(map_file)
    starts, goals = load_scenario(scenario_file, grid, Path(map_file).name, agents)
    headers, frames = parse_result(Path(result_file).read_text())
    require(int(headers["agents"]) == agents, "metadata", "Wrong agent count in result header")
    require(headers["map_file"] == Path(map_file).name, "metadata", "Wrong map in result header")
    if seed is not None:
        require(int(headers["seed"]) == seed, "metadata", "Wrong seed in result header")
    require(parse_positions(headers["starts"]) == starts and parse_positions(headers["goals"]) == goals,
            "metadata", "Result endpoints do not match independently read scenario")
    metrics = validate_path(grid, starts, goals, frames)
    require(all(int(headers[name]) == value for name, value in metrics.items()),
            "metrics", "Reported metrics/lower bounds differ from independent recomputation")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return {"valid": True, "agents": agents, "timesteps": len(frames), "metrics": metrics,
            "checked_rules": ["solved flag and nonempty path", "scenario endpoints", "all cells in bounds and free",
                              "wait or four-neighbor move", "vertex conflicts at every timestep", "edge swaps",
                              "reported costs and independent BFS lower bounds"],
            "starts": starts, "goals": goals,
            "file_sha256": {"map": sha(map_file), "scenario": sha(scenario_file), "result": sha(result_file),
                            "validator": sha(__file__)},
            "limitations": "Single finite trace validation; not a proof of solver correctness, completeness or optimality."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--scen", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--agents", required=True, type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = verify_files(args.map, args.scen, args.result, args.agents, args.seed)
    except (ValidationError, OSError, ValueError) as error:
        report = {"valid": False, "error_code": getattr(error, "code", "input_format"), "error": str(error)}
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(text)
    print(text, end="")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
