from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_upgrade_blind12_v1'))
from blind12 import worker, ref, prior, live, H, auto, patch, Table, joint, ROOT, INPUT, read, save, digest, fp, v
from live import compact, solve, WitnessFilter, split, agent_costs, witness

def strict(ctx, gid, emit, audit=None):
    cached = []
    def capture(index, edges, baseline, coeff, nodes):
        flat, rows = solve(index, edges, baseline, coeff, nodes)
        cached.append((edges, baseline, coeff, nodes, flat))
        return flat, rows

    with patch.dict(compact.__globals__, solve_inside=capture):
        gain = compact(ctx, gid, emit)
    if gain is None or gain <= 0:
        return gain
    initial = gain
    emit('local_tie')
    edges, baseline, coeff, nodes, flat = cached[0]
    job, model, _, index, orig, base, checked, grid = ctx
    old = split(index, index.earliest)
    pred = WitnessFilter(index).schedule(edges)
    if pred is None:
        return gain
    seeds = set()
    for i, (before, after) in enumerate(zip(agent_costs(model, old), agent_costs(model, pred))):
        if before > after:
            seeds.update(index.offset[i]+k for k,(a,b) in enumerate(zip(old[i],pred[i])) if a!=b)
    if not seeds:
        return gain
    emit('seeds')
    adj = [[] for _ in flat]
    for edge in edges:
        a,b,lag = index.arc(edge)
        if flat[b] == flat[a]+lag:
            adj[a].append(b)
            adj[b].append(a)
    seen = seeds.copy()
    front = seeds
    for _ in range(3):
        front = {b for a in front for b in adj[a]} - seen
        seen.update(front)
    extra = sorted(k for k in seen.difference(nodes) if index.lo[k]<index.hi[k])
    if audit is not None:
        audit.update(seeds=sorted(seeds),extra=extra)
    emit('region')
    if not extra:
        return gain
    x,_ = solve(index, edges, baseline, coeff, sorted(nodes+extra))
    emit('resolved')
    arr = split(index,x)
    assert all(arr[h][b]>=arr[i][a]+w for i,a,h,b,w in edges)
    plan = witness(model,arr)
    gain = orig-plan['objective']
    if gain>initial:
        emit('candidate',plan['frames'])
        H.validate(job,plan,grid)
        assert checked(plan['frames'])==base-gain
        emit('verified',base-gain)
    return gain

