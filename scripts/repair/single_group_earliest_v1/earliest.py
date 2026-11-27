from bisect import bisect_right
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_coverage_v1'))
import coverage as prior
from coverage import LocalFilter, analyze, digest, flow, order_edges, read, save, v, validate

OUT=ROOT/'experiments/results/single_group_earliest_v1'
OLD=prior.OUT
PROTO=ROOT/'experiments/protocols/single_group_earliest_v1/PROTOCOL.md'

class WitnessFilter(LocalFilter):
    def __init__(self,index):
        # The graph and baseline times are read-only across candidate checks.
        self.__dict__.update(vars(index))
        self.patch=None

    def propagate(self,times,seeds,deleted,added):
        ok=super().propagate(times,seeds,deleted,added)
        if ok:self.patch=times
        return ok

    def schedule(self,edges):
        self.patch=None
        ok,_=self.feasible(edges)
        if not ok:return None
        flat=self.earliest.copy()
        for node,t in self.patch.items():flat[node]=t
        assert all(lo<=t<=hi for lo,t,hi in zip(self.lo,flat,self.hi))
        arr=[flat[a:b] for a,b in zip(self.offset,self.offset[1:])]
        assert all(arr[h][l]>=arr[i][k]+w for i,k,h,l,w in edges)
        return arr

def witness(m,arr):
    sol=m['constant']+sum(t*c for ar,cr in zip(arr,m['coefficients']) for t,c in zip(ar,cr))
    frames=[[r[bisect_right(ar,t)-1] for r,ar in zip(m['routes'],arr)]
            for t in range(1+max(ar[-1] for ar in arr))]
    return dict(frames=frames,objective=sol,arrivals=arr)

def fast(ctx,gid,emit,check_all=False):
    j,m,groups,index,orig,base,checked,grid=ctx
    edges,_=order_edges(m,set(groups[gid]['members']))
    arr=WitnessFilter(index).schedule(edges)
    emit('filtered')
    if arr is None:return None
    plan=witness(m,arr)
    gain=orig-plan['objective']
    if gain>0:emit('candidate',plan['frames'])
    if check_all or gain>0:
        validate(j,plan,grid)
        assert checked(plan['frames'])==base-gain
    if gain>0:emit('verified',base-gain)
    return gain

def small():
    out=[]
    for x,ref in zip(read(ROOT/'experiments/results/order_milp_v1/oracles.json'),read(ROOT/'experiments/results/single_group_screen_v1/small.json')):
        c=x['case']
        j=dict(frames=c['frames'],delayed_agent=0,delay=x['delay'],incumbent_arrivals=x['seed']['arrivals'],horizon=x['H'])
        m,groups,_,_=analyze(j)
        idx=WitnessFilter(LocalFilter(m,x['H']))
        for row in ref['rows']:
            gid=row['group']
            edges,_=order_edges(m,set(groups[gid]['members']) if gid>=0 else set())
            arr=idx.schedule(edges)
            sol=None
            if arr is not None:
                w=witness(m,arr)
                validate(j,w,flow.geometry.grid_of(c['free_vertices']))
                sol=w['objective']
            exact=row['suffix_SOL']
            assert (sol is None)==(exact is None) and (sol is None or sol>=exact)
            out.append(dict(case=c['id'],delay=x['delay'],gid=gid,exact=exact,earliest=sol))
    assert len(out)==20
    save(OUT/'small.json',out)

def main():
    assert not (OUT/'freeze.json').exists()
    prev=read(OLD/'freeze.json')
    for p,h in prev['files'].items():assert digest(ROOT/p)==h
    winners=read(OLD/'winners.json')
    events=read(prior.OLD/'freeze.json')['events']
    source=read(ROOT/'experiments/results/delay_recovery_real_v1/events.json')['cases']
    data={};hashes={}
    for s,name,e,d in events:
        label=f'{name}_s{s}_d{d}'
        if label not in prev['events']:continue
        path=ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s{s}_n100_seed9_m10/result.txt'
        mpfile=ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map'
        case=next(c for c in source if (c['map'],c['scenario'])==(name,s))
        for p,k in [(path,'result'),(mpfile,'map')]:assert digest(p)==case['original']['file_sha256'][k]
        _,trace=v.parse_result(path.read_text())
        data[label]=trace,v.load_map(mpfile),e,d
    for p in [Path(__file__),PROTO,Path(prior.__file__),OLD/'selection.json',OLD/'winners.json']+list(OLD.glob('*.labels.json')):
        hashes[str(p.relative_to(ROOT))]=digest(p)
    save(OUT/'freeze.json',dict(files=hashes,winners=winners))
    small()
    offline={}
    for label,args in data.items():
        ctx=prior.prepare(args,lambda *x:None)
        ref=read(OLD/(label+'.labels.json'))
        assert ref['baseline']==ctx[5]
        rows=[]
        for g,exact in ref['labels'].items():
            gain=fast(ctx,int(g),lambda *x:None,True)
            assert (gain is None)==(exact is None) and (gain is None or gain<=exact)
            rows.append(dict(gid=int(g),exact=exact,fast=gain))
        offline[label]=rows
        save(OUT/(label+'.labels.json'),rows)
        print(label,'retained',sum((r['fast'] or 0)>0 for r in rows),flush=True)
    assert sum(map(len,offline.values()))==580
    if not any((r['fast'] or 0)>0 for rows in offline.values() for r in rows):return
    rows=[]
    # The frozen parent runs its configured attempt in a fresh fork; select
    # only the candidate builder, keeping its watchdog and transport identical.
    exact_attempt=prior.attempt
    for rep in range(4):
        names=list(winners)
        names=names[rep:]+names[:rep]
        for i,label in enumerate(names):
            gid=winners[label]
            ref=next(r for r in offline[label] if r['gid']==gid)
            for method in (['fast','exact'] if (list(winners).index(label)+rep)%2 else ['exact','fast']):
                prior.attempt=fast if method=='fast' else exact_attempt
                try:r,plan=prior.direct(data[label],gid,rep<3)
                finally:prior.attempt=exact_attempt
                assert r['saved'] in (0,max(0,ref[method]))
                if rep==3:assert r['saved']==max(0,ref[method])
                trace,grid,e,d=data[label]
                suffix=[[tuple(x) for x in f] for f in plan]
                tr=trace[:e['t']+1]+suffix
                assert suffix[0]==trace[e['t']]
                assert all(tr[min(e['t']+k,len(tr)-1)][e['a']]==trace[e['t']][e['a']] for k in range(d+1))
                assert all([p for p,_ in flow.geometry.visits(suffix,i)]==[p for p,_ in flow.geometry.visits(trace[e['t']:],i)] for i in range(len(suffix[0])))
                assert v.validate_path(grid,trace[0],trace[-1],tr)['sum_of_loss']==r['base']-r['saved']
                r.update(case=label,gid=gid,method=method,rep=rep+1,limited=rep<3)
                rows.append(r)
                save(OUT/f'{label}.{method}.r{rep+1}.plan.json',plan)
        save(OUT/'delivery.json',rows)
    for p,h in hashes.items():assert digest(ROOT/p)==h

if __name__=='__main__':main()
