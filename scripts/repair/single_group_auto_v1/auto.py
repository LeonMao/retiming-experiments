from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch
import multiprocessing as mp
import traceback
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_csc_v1'))
from run_csc import packed, lean, harness, read, save, digest, v, flow, LIB

OUT=ROOT/'experiments/results/single_group_auto_v1'
PROTO=ROOT/'experiments/protocols/single_group_auto_v1/PROTOCOL.md'

def selection(ctx,arm):
    j,m,groups,idx,*_=ctx
    n=len(groups)
    assert n>=64
    ids=[i*(n-1)//63 for i in range(64)] if arm=='64' else range(n)
    order,scores=harness.rank(ids,groups,m,j,idx.base)
    return order if arm=='64' else [g for g in order if sum(scores[g])>0]

def child(args,arm,start,tx):
    def send(*msg):tx.send(msg)
    try:
        with patch.object(harness,'analyze',lean),patch.object(harness,'optimize',packed):
            ctx=harness.prepare(args,send)
            b=clock()
            order=selection(ctx,arm)
            send('rank',clock()-b,order)
            for gid in order:
                if clock()>=start+.75:break
                send('try',gid)
                def emit(tag,*values):
                    send(tag,gid,*values)
                gain=harness.attempt(ctx,gid,emit)
                send('outcome',gid,gain)
            send('done')
    except Exception:send('error',traceback.format_exc())
    finally:tx.close()

def online(args,arm):
    ctx=mp.get_context('fork')
    rx,tx=ctx.Pipe(False)
    start=clock()
    proc=ctx.Process(target=child,args=(args,arm,start,tx))
    proc.start()
    tx.close()
    base=None
    pending={};log=[];rank_s=None;order=None;chosen=None
    try:
        while True:
            cutoff=1 if pending or base is None else .75
            if not rx.poll(max(0,start+cutoff-clock())):break
            msg=rx.recv()
            sec=clock()-start
            tag=msg[0]
            if tag=='error':raise RuntimeError(msg[1])
            if sec>cutoff or tag=='done':break
            if tag=='fallback':base,plan=msg[1:];best=base
            if tag=='rank':rank_s,order=msg[1:]
            if tag=='candidate' and sec<=.75:pending[msg[1]]=msg[2]
            if tag=='verified' and msg[1] in pending:
                suffix=pending.pop(msg[1])
                if msg[2]<best:chosen,best,plan=msg[1],msg[2],suffix
            log.append([sec,tag]+(list(msg[1:2]) if tag not in ('rank','fallback','ready') else []))
    finally:
        if proc.is_alive():proc.terminate()
        proc.join()
        rx.close()
    assert base is not None,'verified fallback not delivered'
    return dict(arm=arm,baseline=base,saved=base-best,chosen=chosen,rank_s=rank_s,order=order,log=log),plan

def event(trace):
    goals=trace[-1]
    first=[next(t for t,f in enumerate(trace) if f[i]==g) for i,g in enumerate(goals)]
    for t in range(1,(len(trace)-1)//2+1):
        for a in range(len(goals)):
            if t>=first[a] or trace[t+1][a]==trace[t][a]:continue
            for b in range(len(goals)):
                if a!=b and t<first[b] and trace[t+1][b]==trace[t][a]:return dict(t=t,a=a,b=b)

def verify(args,plan,sol):
    trace,grid,e,d=args
    t,a=e['t'],e['a']
    suffix=[[tuple(z) for z in f] for f in plan]
    assert suffix[0]==trace[t]
    trajectory=trace[:t+1]+suffix
    assert all(trajectory[min(t+k,len(trajectory)-1)][a]==trace[t][a] for k in range(d+1))
    assert all([p for p,_ in flow.geometry.visits(suffix,i)]==[p for p,_ in flow.geometry.visits(trace[t:],i)] for i in range(len(trace[0])))
    assert v.validate_path(grid,trace[0],trace[-1],trajectory)['sum_of_loss']==sol

def diagnose(args,runs):
    with patch.object(harness,'analyze',lean),patch.object(harness,'optimize',packed):
        ctx=harness.prepare(args,lambda *x:None)
        assert all(r['baseline']==ctx[5] for r in runs)
        orders={arm:selection(ctx,arm) for arm in ('64','positive')}
        labels={gid:harness.attempt(ctx,gid,lambda *x:None) for gid in sorted(set(orders['64'])|set(orders['positive']))}
    for r in runs:
        assert r['order'] is None or r['order']==orders[r['arm']]
        if r['chosen'] is not None:assert labels[r['chosen']]==r['saved']
    return dict(orders=orders,labels=labels)

def main():
    assert not (OUT/'freeze.json').exists()
    frozen=read(ROOT/'experiments/results/single_group_csc_v1/freeze.json')
    for name,sha in frozen['files'].items():assert digest(ROOT/name)==sha
    maps=['random-32-32-10','room-32-32-4']
    inputs={};files={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),PROTO,LIB]}
    existing=read(ROOT/'experiments/results/delay_recovery_real_v1/events.json')['cases']
    for s in [11,12,13,8,9]:
        for name in maps:
            seed=9 if s>=11 else 6
            prefix='validation_validation' if s>=11 else 'development'
            p=ROOT/f'experiments/results/g3_baseline_exclusion_v1/{prefix}_{name}_s{s}_n100_seed{seed}_m10/result.txt'
            mpfile=ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map'
            scen=mpfile.parent/f'{name}-random-{s}.scen'
            for f in [p,mpfile,scen]:files[str(f.relative_to(ROOT))]=digest(f)
            v.verify_files(mpfile,scen,p,100,seed)
            _,trace=v.parse_result(p.read_text())
            e=event(trace)
            if s>=11:
                c=next(x for x in existing if (x['map'],x['scenario'])==(name,s))
                assert e=={k:c['event'][k] for k in ('t','a','b')}
            for d in [0,10]:inputs[f'{name}_s{s}_d{d}']=(trace,v.load_map(mpfile),e,d)
    save(OUT/'freeze.json',dict(files=files,events={n:a[2] for n,a in inputs.items()}))
    for batch,names in [('known',list(inputs)[:12]),('new',list(inputs)[12:])]:
        batch_runs={}
        for i,name in enumerate(names):
            args=inputs[name]
            if args[2] is None:continue
            runs=[]
            for rep in range(2):
                for arm in (['64','positive'] if (i+rep)%2==0 else ['positive','64']):
                    r,plan=online(args,arm)
                    verify(args,plan,r['baseline']-r['saved'])
                    r['rep']=rep+1
                    runs.append(r)
                    save(OUT/f'{name}.{arm}.{rep+1}.plan.json',plan)
            batch_runs[name]=runs
            save(OUT/f'{name}.online.json',runs)
            print(batch,name,[(r['arm'],r['saved']) for r in runs],flush=True)
        for name,runs in batch_runs.items():
            diag=diagnose(inputs[name],runs)
            save(OUT/f'{name}.quality.json',diag)
            print('diagnosed',name,len(diag['labels']),flush=True)
    for name,sha in files.items():assert digest(ROOT/name)==sha
if __name__=='__main__':main()
