import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import traceback
from bisect import bisect_right
from collections import defaultdict
from time import perf_counter as clock

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_filter_v1'))
from run import LocalFilter, analyze, flow, optimize, order_edges, read, save, v, validate

OUT=ROOT/'experiments/results/single_group_rank_v1'
PROTO=ROOT/'experiments/protocols/single_group_rank_v1/PROTOCOL.md'

def rank(ids,groups,m,j,edges):
    arr=j['incumbent_arrivals']
    def wait(edge):
        i,s,h,l,_=edge
        if (not l or arr[i][s]!=arr[h][l] or
                m['routes'][h][l-1]==m['routes'][h][-1]):
            return 0
        release=j['delay'] if h==j['delayed_agent'] and l==1 else 0
        return max(0,arr[h][l]-arr[h][l-1]-1-release)
    outgoing=defaultdict(list)
    for e in edges:
        i,s,h,l,w=e
        if i!=h and w==0:
            value=wait(e)
            if value:outgoing[i,s].append((h,l,value))
    scores={}
    for gid in ids:
        direct,down={},{}
        for member in groups[gid]['members']:
            edge=m['choices'][member]['forward']
            i,s,h,l,_=edge
            value=wait(edge)
            if not value:continue
            direct[h,l]=value
            k=l
            while True:
                for agent,visit,w in outgoing.get((h,k),()):
                    if agent not in (i,h):
                        key=(agent,visit)
                        down[key]=max(down.get(key,0),min(value,w))
                k+=1
                if k==len(arr[h]) or arr[h][k]!=arr[h][k-1]+1:break
        scores[gid]=(sum(direct.values()),sum(down.values()))
    return sorted(ids,key=lambda g:(-sum(scores[g]),-scores[g][0],g)),scores

def work(trace,grid,event,d,ranked,emit,until):
    t,a=event['t'],event['a']
    j=dict(frames=trace[t:],delayed_agent=a,delay=max(0,d-1))
    p=subprocess.run([str(ROOT/'output/independent48_source/tmp/sol_flow_v1/adapter')],input=json.dumps(j),text=True,capture_output=True,check=True)
    inc=json.loads(p.stdout)
    flow.certificate(j,inc,grid)
    prefix=trace[:t+1]
    def full(frames):return prefix+[[tuple(z) for z in f] for f in frames]
    def checked(frames):
        trajectory=full(frames)
        assert all(trajectory[min(t+k,len(trajectory)-1)][a]==trace[t][a] for k in range(d+1))
        return v.validate_path(grid,trace[0],trace[-1],trajectory)['sum_of_loss']
    base=checked(inc['frames'])
    emit(('fallback',base,inc['frames']))
    j.update(horizon=len(inc['frames'])-1,incumbent_arrivals=inc['arrivals'])
    m,groups,_,_=analyze(j)
    idx=LocalFilter(m,j['horizon'])
    assert len(groups)>=64
    ids=[i*(len(groups)-1)//63 for i in range(64)]
    b=clock()
    ordered,scores=rank(ids,groups,m,j,idx.base) if ranked else (ids,{})
    elapsed=clock()-b
    emit(('ranking',elapsed,ordered,scores))
    rows=[]
    for gid in ordered:
        if clock()>=until:break
        edges,_=order_edges(m,set(groups[gid]['members']))
        feasible,_=idx.feasible(edges)
        answer=optimize(m,edges,j['horizon']) if feasible else None
        assert not feasible or answer
        gain=None if not answer else inc['objective_SOL']-answer[1]
        rows.append([gid,gain])
        if gain is None or gain<=0:continue
        arr,sol=answer
        frames=[[r[bisect_right(ar,k)-1] for ar,r in zip(arr,m['routes'])] for k in range(max(ar[-1] for ar in arr)+1)]
        emit(('candidate',gid,frames))
        validate(j,dict(frames=frames,arrivals=arr,objective=sol),grid)
        assert checked(frames)==base-gain
        emit(('verified',gid,base-gain))
    return rows

def child(conn,args,ranked,start):
    try:
        work(*args,ranked,conn.send,start+.75)
        conn.send(('done',))
    except Exception:
        conn.send(('error',traceback.format_exc()))
    finally:conn.close()

def online(args,ranked):
    ctx=mp.get_context('fork')
    rx,tx=ctx.Pipe(False)
    start=clock()
    proc=ctx.Process(target=child,args=(tx,args,ranked,start))
    proc.start()
    tx.close()
    base=None
    plan=None
    timings={}
    pending={}
    messages=[]
    chosen=None
    try:
        while True:
            deadline=1 if pending or base is None else .75
            if not rx.poll(max(0,start+deadline-clock())):break
            msg=rx.recv()
            sec=clock()-start
            tag=msg[0]
            if tag=='error':raise RuntimeError(msg[1])
            if sec>deadline:break
            if tag=='done':break
            if tag=='fallback':
                base=best=msg[1]
                plan=msg[2]
                timings['fallback_s']=sec
            elif tag=='ranking':
                timings.update(rank_s=msg[1],order=msg[2],schedule_ready_s=sec)
            elif tag=='candidate' and sec<=.75:
                pending[msg[1]]=msg[2]
                messages.append(dict(group=msg[1],candidate_s=sec))
            elif tag=='verified' and msg[1] in pending:
                frames=pending.pop(msg[1])
                messages[-1].update(verified_s=sec,sol=msg[2])
                if msg[2]<best:chosen,best,plan=msg[1],msg[2],frames
    finally:
        if proc.is_alive():proc.terminate()
        proc.join()
        rx.close()
    assert plan and base is not None
    return dict(ranked=ranked,baseline=base,saved=base-best,chosen=chosen,events=messages,**timings),plan

def main():
    import os
    assert not (OUT/'freeze.json').exists()
    events=read(ROOT/'experiments/results/delay_recovery_real_v1/events.json')['cases']
    names=['random-32-32-10','room-32-32-4']
    inputs=[]
    for scenario in [12,11,13]:
        for name in names:
            case=next(c for c in events if c['map']==name and c['scenario']==scenario)
            path=ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s{scenario}_n100_seed9_m10/result.txt'
            mapfile=ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map'
            for p,k in [(path,'result'),(mapfile,'map')]:
                assert hashlib.sha256(p.read_bytes()).hexdigest()==case['original']['file_sha256'][k]
            for d in [0,10]:inputs.append((scenario,name,case['event'],path,mapfile,d))
    frozen=[Path(__file__),PROTO,ROOT/'scripts/repair/single_group_filter_v1/run.py',ROOT/'scripts/repair/single_group_screen_v1/screen.py',ROOT/'output/independent48_source/tmp/sol_flow_v1/adapter']
    save(OUT/'freeze.json',dict(sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen},
                                events=[[s,n,e,d] for s,n,e,_,_,d in inputs]))
    for i,(s,name,e,path,mapfile,d) in enumerate(inputs):
        label=f'{name}_s{s}_d{d}'
        _,trace=v.parse_result(path.read_text())
        args=trace,v.load_map(mapfile),e,d
        meta={}
        def collect(msg):
            if msg[0]=='fallback':meta['baseline']=msg[1]
            if msg[0]=='ranking':meta.update(order=msg[2],scores=msg[3])
        labels=dict(work(*args,True,collect,float('inf')))
        assert len(labels)==64
        if s==12:
            old=read(ROOT/f'experiments/results/single_group_screen_v1/real_{label}.json')
            assert old['baseline']==meta['baseline']
            assert labels=={r['group']:None if r['suffix_SOL'] is None else old['baseline']-r['full_SOL'] for r in old['rows']}
        arms=[]
        for rep in range(2):
            for arm in ([False,True] if (i+rep)%2==0 else [True,False]):
                r,plan=online(args,arm)
                assert r['baseline']==meta['baseline']
                if 'order' in r:assert r['order']==(meta['order'] if arm else sorted(labels))
                if r['chosen'] is not None:assert r['saved']==labels[r['chosen']]
                r['rep']=rep+1
                arms.append(r)
                save(OUT/f'{label}.{rep+1}.{int(arm)}.plan.json',dict(chosen=r['chosen'],suffix=plan))
        save(OUT/(label+'.json'),dict(scenario=s,name=name,delay=d,labels=labels,arms=arms,**meta))
        print(label,[x['saved'] for x in arms],flush=True)
if __name__=='__main__':main()
