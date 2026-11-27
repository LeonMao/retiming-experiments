from itertools import permutations
from pathlib import Path
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'single_group_promotion_guard_v1'))
from diagnose import (OLD, ROOT, INPUT, MAP, H, WitnessFilter, agent_costs, auto,
                      context, digest, fp, patch, read, rule, save, split, v, witness)
from blind import ref

OUT = OLD.parent / HERE.name
compact = ref.METHODS['compact']
solve = compact.__globals__['solve_inside']


def expanded(ctx, gid, emit, audit=None):
    cached = []
    def capture(index, edges, baseline, coeff, nodes):
        flat, rows = solve(index, edges, baseline, coeff, nodes)
        cached.append((edges, baseline, coeff, nodes, flat))
        return flat, rows

    with patch.dict(compact.__globals__, solve_inside=capture):
        gain = compact(ctx, gid, emit)
    if gain != 0:
        return gain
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
    if gain>0:
        emit('candidate',plan['frames'])
        H.validate(job,plan,grid)
        assert checked(plan['frames'])==base-gain
        emit('verified',base-gain)
    return gain


def worker(args,arm,conn):
    if arm!='expand':
        return ref.worker(args,arm,conn)
    attempts = 0
    def attempt(*args):
        nonlocal attempts
        attempts += 1
        return (expanded if attempts==2 else compact)(*args)
    with patch.dict(ref.METHODS, compact=attempt):
        return ref.worker(args,'promote',conn)


def main():
    order = list(permutations(['fixed','promote','expand']))
    protocol = ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md'
    prior = OLD.parent/'single_group_boundary_walk_v1/walk.json'
    source = OLD/'s4_b2.txt'
    files = [Path(__file__), protocol, prior, source, OLD/'cases.json', Path(ref.__file__),
             Path(compact.__code__.co_filename), Path(ref.trial.__code__.co_filename), rule.LIB]
    hashes = {str(f.relative_to(ROOT)):digest(f) for f in files}
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json', dict(order=order,hashes=hashes))
    case = read(OLD/'cases.json')['s4_b2']
    ctx = context('s4_b2',case)
    ranked = rule.selection(ctx,'new')
    gid,_ = ref.choose(ctx,ranked[1:8])
    audit = {}
    gain = expanded(ctx,gid,lambda *args:None,audit)
    refdata = read(prior)
    assert audit['seeds']==sorted(v['node'] for v in refdata['seeds'])
    assert audit['extra']==sorted(k for layer in refdata['layers'] for k in layer.get('added',[]))
    assert gain==6
    save(OUT/'preflight.json',dict(gid=gid,gain=gain,**audit))
    _,tr = v.parse_result(source.read_text())
    assert fp(tr)==case['trace'] and auto.event(tr)==case['event']
    args = (tr,v.load_map(INPUT/(MAP+'.map')),case['event'],10)
    rows = []
    for rep,arms in enumerate(order,1):
        for arm in arms:
            with patch.object(H,'worker',worker):
                start = perf_counter()
                r,plan = ref.trial(args,arm,0,'compact')
                elapsed = perf_counter()-start
            if plan is not None:
                assert r['base']==case['base']
                auto.verify(args,plan,r['base']-r['saved'])
            tries = [int(k.split('/')[2]) for k in r['received'] if k.startswith('try/')]
            assert tries==[ranked[0],ranked[1] if arm=='fixed' else gid][:len(tries)]
            if r['saved']:
                assert r['saved']=={'fixed':2,'expand':6}[arm]
                assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
            rows.append(dict(rep=rep,arm=arm,tries=tries,return_s=elapsed,**r))
            save(OUT/'delivery.json',rows)
            print(rep,arm,r['saved'],list(r['received'])[-1],flush=True)
    assert all(digest(ROOT/f)==h for f,h in hashes.items())


if __name__=='__main__':
    main()
