import hashlib
import json
import multiprocessing as mp
from bisect import bisect_right
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock
import traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_rank_v1'))
from experiment import LocalFilter, analyze, flow, optimize, order_edges, rank, read, save, v, validate

OLD=ROOT/'experiments/results/single_group_rank_v1'
OUT=ROOT/'experiments/results/single_group_coverage_v1'
PROTO=ROOT/'experiments/protocols/single_group_coverage_v1/PROTOCOL.md'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(args,emit):
    trace,grid,event,d=args
    t,a=event['t'],event['a']
    j=dict(frames=trace[t:],delayed_agent=a,delay=max(0,d-1))
    p=subprocess.run([str(ROOT/'output/independent48_source/tmp/sol_flow_v1/adapter')],input=json.dumps(j),text=True,capture_output=True,check=True)
    inc=json.loads(p.stdout)
    flow.certificate(j,inc,grid)
    def checked(frames):
        tr=trace[:t+1]+[[tuple(x) for x in f] for f in frames]
        assert all(tr[min(t+k,len(tr)-1)][a]==trace[t][a] for k in range(d+1))
        return v.validate_path(grid,trace[0],trace[-1],tr)['sum_of_loss']
    base=checked(inc['frames'])
    emit('fallback',base,inc['frames'])
    j.update(horizon=len(inc['frames'])-1,incumbent_arrivals=inc['arrivals'])
    m,groups,_,_=analyze(j)
    idx=LocalFilter(m,j['horizon'])
    emit('ready')
    return j,m,groups,idx,inc['objective_SOL'],base,checked,grid

def attempt(ctx,gid,emit):
    j,m,groups,idx,orig,base,checked,grid=ctx
    edges,_=order_edges(m,set(groups[gid]['members']))
    feasible,_=idx.feasible(edges)
    emit('filtered')
    if not feasible:return None
    answer=optimize(m,edges,j['horizon'])
    assert answer is not None
    arr,sol=answer
    emit('retimed')
    gain=orig-sol
    if gain>0:
        frames=[[r[bisect_right(ar,k)-1] for ar,r in zip(arr,m['routes'])]
                for k in range(max(ar[-1] for ar in arr)+1)]
        emit('candidate',frames)
        validate(j,dict(frames=frames,arrivals=arr,objective=sol),grid)
        assert checked(frames)==base-gain
        emit('verified',base-gain)
    return gain

def worker(args,gid,conn):
    def emit(*msg):conn.send(msg)
    try:
        attempt(prepare(args,emit),gid,emit)
        emit('done')
    except Exception:emit('error',traceback.format_exc())
    finally:conn.close()

def direct(args,gid,limited):
    ctx=mp.get_context('fork')
    rx,tx=ctx.Pipe(False)
    start=clock()
    proc=ctx.Process(target=worker,args=(args,gid,tx))
    proc.start()
    tx.close()
    stages={}
    base=candidate=None
    saved=0
    try:
        while True:
            cutoff=(1 if candidate is not None or base is None else .75) if limited else 30
            if not rx.poll(max(0,start+cutoff-clock())):break
            msg=rx.recv()
            sec=clock()-start
            tag=msg[0]
            if tag=='error':raise RuntimeError(msg[1])
            if sec>cutoff or tag=='done':break
            stages[tag]=sec
            if tag=='fallback':base,plan=msg[1:]
            if tag=='candidate' and (not limited or sec<=.75):candidate=msg[1]
            if tag=='verified' and candidate is not None:
                saved=base-msg[1]
                plan=candidate
                break
    finally:
        if proc.is_alive():proc.terminate()
        proc.join()
        rx.close()
    assert base is not None
    return dict(stages=stages,saved=saved,base=base),plan

def main():
    assert not (OUT/'freeze.json').exists()
    oldfreeze=read(OLD/'freeze.json')
    for path,sha in oldfreeze['sha256'].items():assert digest(ROOT/path)==sha
    cases=read(ROOT/'experiments/results/delay_recovery_real_v1/events.json')['cases']
    inputs={}
    refs={}
    hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),PROTO,OLD/'freeze.json']}
    for s,name,e,d in oldfreeze['events']:
        if s==12:continue
        label=f'{name}_s{s}_d{d}'
        path=ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s{s}_n100_seed9_m10/result.txt'
        mpfile=ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map'
        case=next(c for c in cases if (c['map'],c['scenario'])==(name,s))
        assert e==case['event']
        for p,k in [(path,'result'),(mpfile,'map')]:assert digest(p)==case['original']['file_sha256'][k]
        _,trace=v.parse_result(path.read_text())
        inputs[label]=trace,v.load_map(mpfile),e,d
        ref=OLD/(label+'.json')
        hashes[str(ref.relative_to(ROOT))]=digest(ref)
        refs[label]=read(ref)
    assert len(inputs)==8
    save(OUT/'freeze.json',dict(files=hashes,events=list(inputs),cap_per_stratum=48))
    manifests={};contexts={}
    for label,args in inputs.items():
        ctx=prepare(args,lambda *x:None)
        contexts[label]=ctx
        j,m,groups,idx,_,base,_,_=ctx
        ids=[i*(len(groups)-1)//63 for i in range(64)]
        ref=refs[label]
        assert base==ref['baseline'] and sorted(map(int,ref['labels']))==ids
        _,scores=rank(range(len(groups)),groups,m,j,idx.base)
        assert all(list(scores[g])==ref['scores'][str(g)] for g in ids)
        rest=sorted(set(scores)-set(ids),key=lambda g:(hashlib.sha256(f'coverage-v1|{label}|{g}'.encode()).digest(),g))
        pos=[g for g in rest if sum(scores[g])]
        zero=[g for g in rest if not sum(scores[g])]
        n=min(48,len(pos),len(zero))
        manifests[label]=dict(total=len(groups),old=ids,positive_pool=len(pos),zero_pool=len(zero),
                              positive=pos[:n],zero=zero[:n],scores={g:scores[g] for g in pos[:n]+zero[:n]})
    selection=OUT/'selection.json'
    save(selection,manifests)
    save(OUT/'selection_identity.json',dict(sha256=digest(selection)))
    winners={}
    for label,entry in manifests.items():
        ctx=contexts[label];labels={}
        for group_type in ['positive','zero']:
            for gid in entry[group_type]:
                witness={}
                def emit(tag,*data):
                    if tag=='candidate':witness['frames']=data[0]
                    if tag=='verified':witness['SOL']=data[0]
                gain=attempt(ctx,gid,emit)
                labels[gid]=gain
                if gain is not None and gain>0:
                    assert witness['SOL']==ctx[5]-gain
                    save(OUT/f'{label}.g{gid}.json',witness)
        hits=sorted(((-gain,gid) for gid,gain in labels.items() if gain is not None and gain>0))
        if hits:winners[label]=hits[0][1]
        save(OUT/f'{label}.labels.json',dict(baseline=ctx[5],labels=labels,hits=[g for _,g in hits]))
        print(label,len(labels),len(hits),hits[:1],flush=True)
    save(OUT/'winners.json',winners)
    del contexts
    rows=[]
    for rep in range(4):
        names=list(winners)
        if names:
            rot=rep%len(names)
            names=names[rot:]+names[:rot]
        for label in names:
            gid=winners[label]
            args=inputs[label]
            r,plan=direct(args,gid,rep<3)
            witness=read(OUT/f'{label}.g{gid}.json')
            assert r['saved']==0 or r['base']-r['saved']==witness['SOL']
            if rep==3:assert r['saved']>0
            trace,grid,e,d=args
            suffix=[[tuple(x) for x in f] for f in plan]
            tr=trace[:e['t']+1]+suffix
            assert suffix[0]==trace[e['t']]
            assert all(tr[min(e['t']+k,len(tr)-1)][e['a']]==trace[e['t']][e['a']] for k in range(d+1))
            assert all([p for p,_ in flow.geometry.visits(suffix,i)]==[p for p,_ in flow.geometry.visits(trace[e['t']:],i)] for i in range(len(suffix[0])))
            assert v.validate_path(grid,trace[0],trace[-1],tr)['sum_of_loss']==r['base']-r['saved']
            r.update(case=label,gid=gid,rep=rep+1,limited=rep<3)
            rows.append(r)
            save(OUT/f'{label}.r{rep+1}.plan.json',plan)
        save(OUT/'delivery.json',rows)
    assert digest(selection)==read(OUT/'selection_identity.json')['sha256']
    for path,sha in hashes.items():assert digest(ROOT/path)==sha
    print('complete',len(rows),flush=True)
if __name__=='__main__':main()
