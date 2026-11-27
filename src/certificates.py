"""Certificates and exhaustive checks for small retiming domains."""
from collections import deque
from heapq import heapify, heappop, heappush
from itertools import product


def require(condition, message):
    if not condition:
        raise ValueError(message)


def objective(cost, vector):
    return sum(a * b for a, b in zip(cost, vector))


def distances(initial, adjacency):
    result = list(initial)
    queue = [(value, i) for i, value in enumerate(result)]
    heapify(queue)
    while queue:
        value, u = heappop(queue)
        if value != result[u]:
            continue
        for v, weight in adjacency[u]:
            candidate = value + weight
            if candidate < result[v]:
                result[v] = candidate
                heappush(queue, (candidate, v))
    return result


def compact(model):
    nodes = sorted(model["A"])
    index = {u: i for i, u in enumerate(nodes)}
    anchor = len(nodes)
    x = model["x"]
    edges = {}

    def add(u, v, weight):
        require(type(weight) is int, "noninteger physical model row")
        edges[u, v] = max(weight, edges.get((u, v), weight))

    for u in nodes:
        add(anchor, index[u], model["lo"][u] - x[u])
        add(index[u], anchor, x[u] - model["hi"][u])
    for u, v, weight in model["arcs"]:
        require(x[v] - x[u] >= weight, "reference violates an original row")
        add(index.get(u, anchor), index.get(v, anchor), weight + x[u] - x[v])
    return nodes, edges


def support_data(model):
    nodes, edges = compact(model)
    anchor = len(nodes)
    forward, reverse = ([[] for _ in nodes] for _ in range(2))
    lower = [edges[anchor, i] for i in range(anchor)]
    upper = [-edges[i, anchor] for i in range(anchor)]
    for (u, v), weight in edges.items():
        if u != anchor and v != anchor:
            forward[u].append((v, -weight))
            reverse[v].append((u, -weight))
    hm = distances([-a for a in lower], forward)
    hp = distances(upper, reverse)
    minus = distances([-hm[i] if model["c"][u] > 0 else 0
                       for i, u in enumerate(nodes)], reverse)
    plus = distances([-hp[i] if model["c"][u] < 0 else 0
                      for i, u in enumerate(nodes)], forward)
    return nodes, hm, hp, [-a for a in minus], [-a for a in plus]


def optimality_certificate(edges, cost, displacement):
    """Find an integral dual using a flow on rows tight at the supplied primal."""
    n = len(cost)
    graph = [[] for _ in range(n + 2)]
    source, sink = n, n + 1
    target = sum(value for value in cost if value > 0)

    def add(u, v, capacity):
        edge = [v, capacity, len(graph[v])]
        graph[u].append(edge)
        graph[v].append([u, 0, len(graph[u]) - 1])
        return edge

    pointers = {(u, v): add(u, v, target) for (u, v), weight in edges.items()
                if u != v and displacement[v] - displacement[u] == weight}
    for u, value in enumerate(cost):
        if value < 0:
            add(source, u, -value)
        if value > 0:
            add(u, sink, value)
    sent = 0
    while sent < target:
        parent = {source: None}
        queue = deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            for edge in graph[u]:
                v, capacity, _ = edge
                if capacity and v not in parent:
                    parent[v] = (u, edge)
                    queue.append(v)
        require(sink in parent, "supplied physical solution lacks this exact dual certificate")
        path = []
        v = sink
        while v != source:
            u, edge = parent[v]
            path.append(edge)
            v = u
        step = min(edge[1] for edge in path)
        for edge in path:
            edge[1] -= step
            graph[edge[0]][edge[2]][1] += step
        sent += step
    dual = {uv: target - edge[1] for uv, edge in pointers.items() if edge[1] < target}
    balance = [0] * n
    for (u, v), value in dual.items():
        balance[u] -= value
        balance[v] += value
    require(balance == cost, "dual balance mismatch")
    require(sum(value * edges[uv] for uv, value in dual.items())
            == objective(cost, displacement), "primal-dual gap")
    return dual


def check_small_graphs(records, projections):
    total = improved = different = 0
    classes = {"advance_suffices": 0, "delay_suffices_of_remainder": 0, "both_required": 0}
    for model in records:
        x, cost = model["x"], model["c"]
        n = len(x)
        allowed = set(model["A"])
        feasible = {y for y in product(range(4), repeat=n)
                    if all(y[i] == x[i] for i in range(n) if i not in allowed)
                    and all(y[v] - y[u] >= w for u, v, w in model["arcs"])}
        model = dict(model, lo=[0] * n, hi=[3] * n)
        nodes, hm, hp, lm, lp = support_data(model)
        support = {u for i, u in enumerate(nodes) if lm[i] > 0 or lp[i] > 0}
        indexed = dict(zip(nodes, range(len(nodes))))
        archived = projections[str(model["seed"])]
        require(len(archived) == len(feasible)
                and {tuple(row["y"]) for row in archived} == feasible,
                "saved vectors do not equal exhaustive enumeration")
        for row in archived:
            y = row["y"]
            clipped = list(x)
            for u, i in indexed.items():
                clipped[u] = min(x[u] + lp[i], max(x[u] - lm[i], y[u]))
            for representative in (row["projected"], clipped):
                require(tuple(representative) in feasible, "infeasible representative")
                require(all(representative[u] == x[u] for u in range(n) if u not in support),
                        "movement outside support")
                require(all(min(x[u], y[u]) <= representative[u] <= max(x[u], y[u])
                            and cost[u] * (representative[u] - y[u]) <= 0 for u in range(n)),
                        "representative fails contraction or termwise cost check")
            require(objective(cost, y) == row["cost"]
                    and objective(cost, row["projected"]) == row["projected_cost"],
                    "saved objective mismatch")
            improved += row["projected_cost"] < row["cost"]
            different += clipped != row["projected"]
        full = min(objective(cost, y) for y in feasible)
        advance = min(objective(cost, y) for y in feasible if all(a <= b for a, b in zip(y, x)))
        delay = min(objective(cost, y) for y in feasible if all(a >= b for a, b in zip(y, x)))
        reduced = min(objective(cost, y) for y in feasible
                      if all(y[u] == x[u] for u in range(n) if u not in support))
        require(full == reduced == model["full_cost"]
                and advance == model["advance_cost"] and delay == model["delay_cost"],
                "enumerated optimum mismatch")
        if advance == full:
            classes["advance_suffices"] += 1
        elif delay == full:
            classes["delay_suffices_of_remainder"] += 1
        else:
            classes["both_required"] += 1
        total += len(feasible)
    return dict(graphs=len(records), feasible_vectors=total,
                archived_strict_improvements=improved,
                clipping_differs_from_archived_representative=different, **classes)
