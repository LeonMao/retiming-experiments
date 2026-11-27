from bisect import bisect_right
from collections import defaultdict, deque
from itertools import accumulate
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_screen_v1'))
from screen import analyze, flow, optimize, order_edges, read, save, v, validate, REAL
OLD = ROOT/'experiments/results/single_group_screen_v1'
OUT = ROOT/'experiments/results/single_group_filter_v1'


class LocalFilter:
    """Recompute least times downstream of changed constraints, including deletions."""
    def __init__(self, m, horizon):
        lengths = list(map(len,m['routes']))
        self.offset = list(accumulate([0]+lengths))
        self.base = order_edges(m,set())[0]
        self.lo = [k for n in lengths for k in range(n)]
        self.hi = [0 if k==0 else horizon-(n-1-k) for n in lengths for k in range(n)]
        self.out = [[] for _ in self.lo]
        self.inc = [[] for _ in self.lo]
        for idx,e in enumerate(self.base):
            a,b,w = self.arc(e)
            self.out[a].append((idx,b,w))
            self.inc[b].append((idx,a,w))
        self.earliest = self.lo.copy()
        assert self.propagate(self.earliest,range(len(self.lo)),set(),{})

    def arc(self,e):
        i,k,h,l,w=e
        return self.offset[i]+k,self.offset[h]+l,w

    def propagate(self,times,seeds,deleted,added):
        queue=deque(seeds)
        pending=set(queue)
        while queue:
            a=queue.popleft()
            pending.remove(a)
            for idx,b,w in self.out[a]+added.get(a,[]):
                if idx in deleted or times[a]+w<=times[b]:
                    continue
                times[b]=times[a]+w
                if times[b]>self.hi[b]:
                    return False
                if b not in pending:
                    pending.add(b)
                    queue.append(b)
        return True

    def feasible(self,edges):
        assert len(edges)==len(self.base)
        deleted=set()
        added=defaultdict(list)
        affected=set()
        for idx,(old,new) in enumerate(zip(self.base,edges)):
            if old!=new:
                deleted.add(idx)
                a,b,w=self.arc(new)
                added[a].append((-1,b,w))
                affected.update((b,self.arc(old)[1]))
        queue=list(affected)
        for a in queue:
            for idx,b,_ in self.out[a]+added.get(a,[]):
                if idx not in deleted and b not in affected:
                    affected.add(b)
                    queue.append(b)
        # Affected targets may become earlier when an edge disappears.
        # Only unaffected predecessors may supply cached earliest times.
        times={a:self.lo[a] for a in affected}
        for a in affected:
            for idx,b,w in self.inc[a]:
                if idx not in deleted and b not in affected:
                    times[a]=max(times[a],self.earliest[b]+w)
        for a,arcs in added.items():
            if a not in affected:
                for _,b,w in arcs:
                    times[b]=max(times[b],self.earliest[a]+w)
        ok=all(times[a]<=self.hi[a] for a in affected) and self.propagate(times,queue,deleted,added)
        return ok,len(affected)


def small():
    results=[]
    for x,ref in zip(read(ROOT/'experiments/results/order_milp_v1/oracles.json'),read(OLD/'small.json')):
        j=dict(frames=x['case']['frames'],delayed_agent=0,delay=x['delay'],incumbent_arrivals=x['seed']['arrivals'])
        m,groups,_,_=analyze(j)
        f=LocalFilter(m,x['H'])
        for row in ref['rows']:
            gid=row['group']
            edges,_=order_edges(m,set(groups[gid]['members']) if gid>=0 else set())
            ok,n=f.feasible(edges)
            assert ok==(row['suffix_SOL'] is not None)
            results.append([ref['case'],ref['delay'],gid,ok,n])
    assert len(results)==20
    save(OUT/'small.json',results)


def run(trace,grid,event,delay,enabled):
    start=clock()
    t,a=event['t'],event['a']
    j=dict(frames=trace[t:],delayed_agent=a,delay=max(0,delay-1))
    p=subprocess.run([str(ROOT/'output/independent48_source/tmp/sol_flow_v1/adapter')],input=json.dumps(j),text=True,capture_output=True,check=True)
    inc=json.loads(p.stdout)
    flow.certificate(j,inc,grid)
    prefix=trace[:t+1]
    def full(frames):
        return prefix+[[tuple(x) for x in frame] for frame in frames]
    baseline=v.validate_path(grid,trace[0],trace[-1],full(inc['frames']))['sum_of_loss']
    fallback=clock()-start
    j.update(horizon=len(inc['frames'])-1,incumbent_arrivals=inc['arrivals'])
    m,groups,_,_=analyze(j)
    idx_start=clock()
    idx=LocalFilter(m,j['horizon']) if enabled else None
    setup=clock()-idx_start
    rows=[]
    for i in range(64):
        gid=i*(len(groups)-1)//63
        edges,_=order_edges(m,set(groups[gid]['members']))
        b=clock()
        ok,n=idx.feasible(edges) if idx else (True,None)
        filter_s=clock()-b
        answer=optimize(m,edges,j['horizon']) if ok else None
        row=dict(group=gid,rejected=not ok,affected=n,filter_s=filter_s,suffix_SOL=answer[1] if answer else None)
        if answer and answer[1]<inc['objective_SOL']:
            arr,sol=answer
            frames=[[r[bisect_right(ar,k)-1] for ar,r in zip(arr,m['routes'])] for k in range(max(ar[-1] for ar in arr)+1)]
            row['candidate_s']=clock()-start
            validate(j,dict(frames=frames,arrivals=arr,objective=sol),grid)
            trajectory=full(frames)
            metrics=v.validate_path(grid,trace[0],trace[-1],trajectory)
            assert all(trajectory[min(t+k,len(trajectory)-1)][a]==trace[t][a] for k in range(delay+1))
            assert baseline-metrics['sum_of_loss']==inc['objective_SOL']-sol
            row.update(full_SOL=metrics['sum_of_loss'],verified_s=clock()-start)
        rows.append(row)
    return dict(enabled=enabled,baseline=baseline,fallback_s=fallback,shared_prepare_s=idx_start-start-fallback,
                index_s=setup,total_s=clock()-start,rows=rows)


def main():
    assert not (OUT/'small.json').exists()
    small()
    for k,old in enumerate(read(REAL/'real.json')):
        label,name=old['name'],old['map']
        grid=v.load_map(ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map')
        _,trace=v.parse_result((ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s12_n100_seed9_m10/result.txt').read_text())
        args=(trace,grid,old['event'],old['delay'])
        ref=read(OLD/(label+'.json'))
        frozen=REAL/'calls'/label/'input.json'
        assert hashlib.sha256(frozen.read_bytes()).hexdigest()==ref['input_sha256']
        assert json.loads(json.dumps(trace[old['event']['t']:]))==read(frozen)['frames']
        pair=[]
        for flag in ([False,True] if k%2==0 else [True,False]):
            r=run(*args,flag)
            assert r['baseline']==ref['baseline']
            for x,y in zip(r['rows'],ref['rows']):
                assert (x['group'],x['suffix_SOL'])==(y['group'],y['suffix_SOL'])
                assert x.get('full_SOL')==(y.get('full_SOL') if y.get('full_SOL',r['baseline'])<r['baseline'] else None)
            pair.append(r)
            print(label,flag,round(r['total_s'],3),sum(x['rejected'] for x in r['rows']),flush=True)
        save(OUT/(label+'.json'),pair)

if __name__=='__main__':main()
