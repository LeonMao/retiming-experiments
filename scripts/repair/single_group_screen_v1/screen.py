"""Offline single-group timing optimization, with per-order physical DP on small maps."""
import ctypes as ct
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts/repair/order_group_audit_v1'))
sys.path.insert(0, str(ROOT/'scripts/repair/order_milp_v1'))
from static_model import analyze
from check import flow, validate, v

OUT = ROOT/'experiments/results/single_group_screen_v1'
REAL = ROOT/'experiments/results/order_grouped_real_v1'
read = lambda p: json.loads(p.read_text())
def save(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'))+'\n')

lib = ct.CDLL(str(ROOT/'output/independent48_source/tmp/order_milp_v1/deps/mip/libraries/cbc-c-darwin-x86-64.dylib'))
I, D, P = ct.c_int, ct.c_double, ct.c_void_p
IP, DP = ct.POINTER(I), ct.POINTER(D)
def bind(name, result, *args):
    fn = getattr(lib, 'Cbc_'+name)
    fn.restype, fn.argtypes = result, list(args)
    return fn
new = bind('newModel', P)
destroy = bind('deleteModel', None, P)
load = bind('loadProblem', None, P,I,I,IP,IP,DP,DP,DP,DP,DP,DP)
log = bind('setLogLevel', None,P,I)
solve = bind('solve',I,P)
optimal = bind('isProvenOptimal',I,P)
infeasible = bind('isProvenInfeasible',I,P)
solution = bind('getColSolution',DP,P)
objective = bind('getObjValue',D,P)

def order_edges(m, reversed_ids):
    edges = list(m['fixed'])
    cells = []
    for c in m['choices']:
        if c['kind']=='cell':
            edge = c['reverse'] if c['id'] in reversed_ids else c['forward']
            edges.append(edge)
            cells.append(edge)
    # For opposite traversals A:u->v and B:v->u, the order of visits
    # A[k-1],B[l] at u fixes which move must happen first.
    before = {(i,k-1,h,l) for i,k,h,l,w in edges if i!=h and w==0}
    for c in m['choices']:
        if c['kind']=='swap_guard':
            i,k,h,l,_ = c['forward']
            forward = (i,k-1,h,l) in before
            assert forward != ((h,l,i,k-1) in before)
            edges.append(c['forward'] if forward else c['reverse'])
    return edges,cells

def optimize(m,edges,H):
    coeff = list(itertools.chain.from_iterable(m['coefficients']))
    cols = [[] for _ in coeff]
    offsets = list(itertools.accumulate([0]+[len(r) for r in m['routes']]))
    for row,(i,k,h,l,w) in enumerate(edges):
        cols[offsets[i]+k].append((row,-1))
        cols[offsets[h]+l].append((row,1))
    starts = list(itertools.accumulate([0]+list(map(len,cols))))
    indices,values = zip(*itertools.chain.from_iterable(cols))
    nc,nr=len(cols),len(edges)
    ub=[H]*nc
    for i in offsets[:-1]: ub[i]=0
    model=new()
    try:
        log(model,0)
        load(model,nc,nr,(I*(nc+1))(*starts),(I*len(indices))(*indices),
             (D*len(values))(*values),(D*nc)(),(D*nc)(*ub),(D*nc)(*coeff),
             (D*nr)(*(e[-1] for e in edges)),(D*nr)(*([1e20]*nr)))
        solve(model)
        if infeasible(model):return None
        assert optimal(model)
        x=solution(model)
        times=[round(x[k]) for k in range(nc)]
        assert all(abs(times[k]-x[k])<1e-6 and 0<=times[k]<=ub[k] for k in range(nc))
        arr=[times[a:b] for a,b in zip(offsets,offsets[1:])]
        assert all(arr[h][l]-arr[i][k]>=w for i,k,h,l,w in edges)
        sol=m['constant']+sum(c*t for c,t in zip(coeff,times))
        assert abs(sol-m['constant']-objective(model))<1e-6
        return arr,sol
    finally:destroy(model)

def reference(j,m,cells):
    routes=m['routes']
    goal=tuple(len(r)-1 for r in routes)
    states={(0,)*len(routes):0}
    for t in range(j['horizon']):
        new_states={}
        for now,cost in states.items():
            before=[r[k] for r,k in zip(routes,now)]
            opts=[(k,) if k==end or (i==j['delayed_agent'] and t<j['delay']) else (k,k+1)
                  for i,(k,end) in enumerate(zip(now,goal))]
            for nxt in itertools.product(*opts):
                after=[r[k] for r,k in zip(routes,nxt)]
                if len(set(after))<len(routes):continue
                if any(before[i]==after[h] and before[h]==after[i]
                       for i in range(len(routes)) for h in range(i)):continue
                if any(nxt[h]>=l and nxt[i]<s for i,s,h,l,_ in cells):continue
                val=cost+sum(a!=r[-1] or b!=r[-1] for a,b,r in zip(before,after,routes))
                new_states[nxt]=min(val,new_states.get(nxt,float('inf')))
        states=new_states
    return states.get(goal)

def screen(j,grid,ids,small=False,prefix=None,baseline=None):
    m,groups,_,_=analyze(j)
    rows=[];best=None
    from bisect import bisect_right
    for gid in ids(len(groups)):
        start=time.perf_counter()
        members=set() if gid<0 else set(groups[gid]['members'])
        edges,cells=order_edges(m,members)
        answer=optimize(m,edges,j['horizon'])
        solved=time.perf_counter()
        row={'group':gid,'suffix_SOL':None,'retime_s':solved-start}
        if small:
            ref=reference(j,m,cells+[e for e in m['fixed'] if e[0]!=e[2]])
            assert ref==(answer[1] if answer else None),(gid,ref,answer)
        if answer:
            arr,sol=answer
            val_start=time.perf_counter()
            frames=[[r[bisect_right(a,t)-1] for r,a in zip(m['routes'],arr)]
                    for t in range(1+max(a[-1] for a in arr))]
            witness=dict(frames=frames,arrivals=arr,objective=sol)
            validate(j,witness,grid)
            full=prefix+frames if prefix else frames
            metric=v.validate_path(grid,full[0],full[-1],full)
            row.update(suffix_SOL=sol,full_SOL=metric['sum_of_loss'],validation_s=time.perf_counter()-val_start)
            if (baseline is None or row['full_SOL']<baseline) and (best is None or row['full_SOL']<best['full_SOL']):
                best=dict(group=gid,full_SOL=row['full_SOL'],suffix=witness,
                          members=[m['choices'][c] for c in sorted(members)])
        rows.append(row)
    return dict(groups=len(groups),rows=rows),best

def main():
    small=[]
    for x in read(ROOT/'experiments/results/order_milp_v1/oracles.json'):
        case=x['case']; j=dict(frames=case['frames'], delayed_agent=0,delay=x['delay'],
                               horizon=x['H'],incumbent_arrivals=x['seed']['arrivals'])
        r,b=screen(j,flow.geometry.grid_of(case['free_vertices']),lambda n:range(-1,n),True)
        assert r['rows'][0]['suffix_SOL']==x['seed']['objective_SOL']
        assert b['full_SOL']>=x['oracle']['SOL']
        r.update(case=case['id'],delay=x['delay'],oracle=x['oracle']['SOL'],best=b['full_SOL'])
        small.append(r)
    save(OUT/'small.json',small)
    print('small references passed',flush=True)
    for old in read(REAL/'real.json'):
        label=old['name']
        j=read(REAL/'calls'/label/'input.json')
        name=old['map']
        base=ROOT/'experiments/protocols/g3_baseline_exclusion_v1/inputs'
        grid=v.load_map(base/(name+'.map'))
        path=ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s12_n100_seed9_m10/result.txt'
        _,trace=v.parse_result(path.read_text())
        t=old['event']['t']
        assert j['frames']==json.loads(json.dumps(trace[t:])) and j['delay']==max(old['delay']-1,0)
        incumbent=read(REAL/'incumbents'/label.removeprefix('real_')/'stdout.json')
        assert j['incumbent_arrivals']==incumbent['arrivals']
        baseline=old['incumbent_metrics']['sum_of_loss']
        r,b=screen(j,grid,lambda n:[i*(n-1)//63 for i in range(64)],prefix=trace[:t+1],baseline=baseline)
        r.update(label=label,baseline=baseline,input_sha256=hashlib.sha256((REAL/'calls'/label/'input.json').read_bytes()).hexdigest())
        save(OUT/(label+'.json'),r)
        if b:save(OUT/(label+'.best.json'),b)
        print(label,baseline,b and b['full_SOL'],flush=True)

if __name__=='__main__':main()
