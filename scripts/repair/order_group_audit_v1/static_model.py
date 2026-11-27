"""Pure model reconstruction and literal author grouping; imports no optimizer."""
from collections import defaultdict


def model(j):
    n = len(j['frames'][0])
    routes, times, cells, moves = [], [], defaultdict(list), defaultdict(list)
    for i in range(n):
        r, ts = [], []
        for t, frame in enumerate(j['frames']):
            p = tuple(frame[i])
            if not r or p != r[-1]:
                cells[p].append((t, i, len(r)))
                r.append(p)
                ts.append(t)
        for k in range(1, len(r)):
            assert sum(abs(x-y) for x, y in zip(r[k-1], r[k])) == 1
            moves[r[k-1], r[k]].append((i, k))
        routes.append(r)
        times.append(ts)
    fixed, choices = [], []
    coefficients = [[0] * len(r) for r in routes]
    constant = 0
    for i, r in enumerate(routes):
        for k in range(len(r)-1):
            fixed.append((i, k, i, k+1, 1))
            if r[k] != r[-1]:
                coefficients[i][k] -= 1
                coefficients[i][k+1] += 1
            else:
                constant += 1
    a = j['delayed_agent']
    if len(routes[a]) > 1:
        fixed.append((a, 0, a, 1, j['delay']+1))
    cell_fixed = 0
    for xy in sorted(cells):
        visits = sorted(cells[xy])
        for q, (_, i, k) in enumerate(visits):
            for _, h, l in visits[q+1:]:
                if i == h:
                    continue
                assert k+1 < len(routes[i])
                forward = (i, k+1, h, l, 0)
                if k == 0 or l+1 == len(routes[h]):
                    fixed.append(forward)
                    cell_fixed += 1
                else:
                    choices.append({'id': len(choices), 'kind': 'cell',
                                    'forward': forward, 'reverse': (h, l+1, i, k, 0), 'xy': xy})
    for (u, v), left in sorted(moves.items()):
        if u >= v:
            continue
        for i, k in left:
            for h, l in moves.get((v, u), []):
                if i != h:
                    choices.append({'id': len(choices), 'kind': 'swap_guard',
                                    'forward': (i, k, h, l, 1), 'reverse': (h, l, i, k, 1)})
    nv = sum(map(len, routes))
    return {'routes': routes, 'times': times, 'fixed': fixed, 'choices': choices,
            'coefficients': coefficients, 'constant': constant,
            'time_variables': nv, 'cell_fixed': cell_fixed,
            'variables': nv+len(choices), 'binaries': len(choices),
            'constraints': n+len(fixed)+2*len(choices)}


def reverse(edge):
    return edge[1]+1, edge[0]-1


def propagate(edges, seed):
    # inc/group/group.h build_each2, forward/backward propagation blocks.
    remaining = set(edges) - {seed}
    group = {seed}
    reversed_edges = {reverse(seed)}
    while True:
        forced = {f for f in remaining for r in reversed_edges
                  if f[0] >= r[1] and f[1] <= r[0]}
        if not forced:
            return group
        remaining -= forced
        group |= forced
        reversed_edges = {reverse(f) for f in forced}


def author_all_groups(edges):
    # Literal build_each2 ALL rule, min seed instead of unordered seed;
    # partition checked independently by implication SCCs below.
    remaining = set(edges)
    groups = []
    while remaining:
        seed = min(remaining)
        forward = propagate(remaining, seed)
        backward = propagate({reverse(e) for e in remaining}, reverse(seed))
        group = {e for e in forward if reverse(e) in backward}
        assert seed in group
        groups.append(sorted(group))
        remaining -= group
    return sorted(groups)


def implication_scc(edges):
    # Independent Kosaraju computation of mutual direction implications.
    nodes = sorted(edges)
    adj = {e: [] for e in nodes}
    back = {e: [] for e in nodes}
    for e in nodes:
        for f in nodes:
            if e != f and f[0] >= e[0]-1 and f[1] <= e[1]+1:
                adj[e].append(f)
                back[f].append(e)
    visited, order = set(), []
    for seed in nodes:
        if seed in visited:
            continue
        visited.add(seed)
        stack = [(seed, 0)]
        while stack:
            node, index = stack[-1]
            if index == len(adj[node]):
                order.append(node)
                stack.pop()
            else:
                nxt = adj[node][index]
                stack[-1] = node, index+1
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, 0))
    assigned, groups = set(), []
    for seed in reversed(order):
        if seed in assigned:
            continue
        todo, component = [seed], set()
        assigned.add(seed)
        while todo:
            node = todo.pop()
            component.add(node)
            for nxt in back[node]:
                if nxt not in assigned:
                    assigned.add(nxt)
                    todo.append(nxt)
        groups.append(sorted(component))
    return sorted(groups), adj


def analyze(j):
    m = model(j)
    cell = [c for c in m['choices'] if c['kind'] == 'cell']
    swap = [c for c in m['choices'] if c['kind'] == 'swap_guard']
    swap_lookup = {frozenset(((c['forward'][0], c['forward'][1]),
                              (c['forward'][2], c['forward'][3]))): c['id'] for c in swap}
    buckets = defaultdict(dict)
    for c in cell:
        i, s, h, t, _ = c['forward']
        assert (s, t) not in buckets[i, h]
        buckets[i, h][s, t] = c['id']
    groups, certificates = [], []
    for (i, h), edges in sorted(buckets.items()):
        original = author_all_groups(edges)
        independent, implications = implication_scc(edges)
        assert original == independent, 'Literal author grouping and SCC partition disagree'
        for e, successors in implications.items():
            for f in successors:
                da, db = f[0]-(e[0]-1), e[1]+1-f[1]
                assert da >= 0 and db >= 0
                guard = None
                if da+db == 0:
                    # Reverse(e)+forward(f) is a zero-lag 2-cycle.
                    # Its two events are arrivals along opposite unit edges.
                    p, q = f[0], f[1]
                    assert m['routes'][i][p-1] == m['routes'][h][q]
                    assert m['routes'][i][p] == m['routes'][h][q-1]
                    guard = swap_lookup[frozenset(((i, p), (h, q)))]
                certificates.append([edges[e], edges[f], da, db, guard])
        for component in original:
            groups.append({'agents': [i, h], 'members': [edges[e] for e in component],
                           'local_edges': component})
    groups.sort(key=lambda x: min(x['members']))
    assert sorted(b for g in groups for b in g['members']) == [c['id'] for c in cell]
    bits = {}
    for c in m['choices']:
        def holds(edge):
            i, k, h, l, cost = edge
            return j['incumbent_arrivals'][h][l]-j['incumbent_arrivals'][i][k] >= cost
        f, r = holds(c['forward']), holds(c['reverse'])
        assert f != r, 'Incumbent must have a unique physical order'
        bits[c['id']] = int(not f)
    assert all(len({bits[b] for b in g['members']}) == 1 for g in groups)
    after = len(groups)+len(swap)
    stats = {'time_variables': m['time_variables'], 'before_variables': m['variables'],
             'before_binaries': m['binaries'], 'constraints': m['constraints'],
             'fixed_cell_orders': m['cell_fixed'], 'cell_choice_binaries': len(cell),
             'author_forward_groups': len(groups), 'author_storage_including_reverse_groups': 2*len(groups),
             'swap_guard_binaries_retained': len(swap), 'after_binaries': after,
             'after_variables': m['time_variables']+after, 'after_constraints': m['constraints'],
             'binary_reduction': m['binaries']-after,
             'binary_reduction_fraction': (m['binaries']-after)/m['binaries'] if m['binaries'] else 0,
             'positive_cycle_implications': sum(a+b>0 for _, _, a, b, _ in certificates),
             'zero_cycle_swap_certified_implications': sum(a+b==0 for _, _, a, b, _ in certificates),
             'ordered_agent_pairs': len(buckets), 'largest_group': max(map(lambda x: len(x['members']), groups), default=0),
             'incumbent_respects_all_groups': True, 'literal_author_equals_independent_SCC': True}
    return m, groups, certificates, stats
