from pathlib import Path
import runpy
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
api=runpy.run_path(str(HERE.parent/'single_group_score_clock_v1'/'replay.py'))
H,auto,read,save,args_for,OLD,prior=(api[k] for k in ('H','auto','read','save','args_for','OLD','OUT'))
sys.path.insert(0,str(HERE.parent/'single_group_earliest_v1'))
from earliest import WitnessFilter,witness

OUT=prior.parent/HERE.name

def repair(ctx,gid,emit,inspect=None):
    j,m,groups,index,orig,base,checked,grid=ctx
    anchored=WitnessFilter(index)
    baseline=j['incumbent_arrivals']
    anchored.earliest=[t for row in baseline for t in row]
    edges,_=H.order_edges(m,set(groups[gid]['members']) if gid>=0 else set())
    arr=anchored.schedule(edges)
    emit('filtered')
    if arr is None:return None
    plan=witness(m,arr)
    gain=orig-plan['objective']
    if gain>0:emit('candidate',plan['frames'])
    if gain>0 or inspect is not None:
        H.validate(j,plan,grid)
        assert checked(plan['frames'])==base-gain
    if inspect is not None:
        if gid<0:assert arr==baseline and gain==0
        changes=[sum(a!=b for a,b in zip(x,y)) for x,y in zip(arr,baseline)]
        costs=lambda ar,r:sum(b-a if p!=r[-1] else 1 for a,b,p in zip(ar,ar[1:],r))
        diffs=[costs(x,r)-costs(y,r) for x,y,r in zip(baseline,arr,m['routes'])]
        assert sum(diffs)==gain
        inspect.update(allowed=len(anchored.patch),visits=len(anchored.earliest),changed=sum(changes),vehicles=sum(bool(k) for k in changes),less=sum(max(0,k) for k in diffs),more=sum(max(0,-k) for k in diffs))
    if gain>0:emit('verified',base-gain)
    return gain

def main():
    targets=read(prior/'freeze.json')['targets']
    cases=read(OLD/'rule_freeze.json')['cases']
    data={n:args_for(cases[n]) for n in targets}
    gates=read(prior/'replay_design.json')['targets']
    digest=api['api']['digest']
    root=HERE.parents[2]
    files=[Path(__file__),root/'experiments/protocols'/HERE.name/'PROTOCOL.md',prior/'replay_design.json',prior/'freeze.json']
    save(OUT/'design.json',dict(targets=targets,gates=gates,sha256={str(p.relative_to(root)):digest(p) for p in files}))
    results={}
    for name,target in targets.items():
        with patch.object(H,'analyze',auto.lean):ctx=H.prepare(data[name],lambda *x:None)
        assert ctx[5]==target['baseline']
        result={}
        for gid in (-1,target['gid']):
            stats={}
            gain=repair(ctx,gid,lambda *x:None,stats)
            assert gain is None or gain<=target['gain']
            result[str(gid)]=dict(gain=gain,**stats)
        results[name]=result
        print(name,result,flush=True)
    save(OUT/'offline.json',results)
    if not any((results[n][str(t['gid'])]['gain'] or 0)>0 for n,t in targets.items() if '_s1_' in n or '_s10_' in n):return
    rows=[]
    for rep in range(2):
        for i,(n,t) in enumerate(targets.items()):
            for j,gate in enumerate(gates[n]):
                methods=['exact','local'] if (rep+i+j)%2==0 else ['local','exact']
                for method in methods:
                    impl=repair if method=='local' else H.attempt
                    with patch.object(H,'attempt',impl):
                        r,plan=api['trial'](data[n],t['gid'],'live',gate)
                    gain=t['gain'] if method=='exact' else results[n][str(t['gid'])]['gain']
                    assert r['saved'] in (0,max(0,gain or 0)) and r['base']==t['baseline']
                    auto.verify(data[n],plan,r['base']-r['saved'])
                    rows.append(dict(case=n,method=method,rep=rep,gate=gate,**r))
                save(OUT/'delivery.json',rows)
if __name__=='__main__':main()
