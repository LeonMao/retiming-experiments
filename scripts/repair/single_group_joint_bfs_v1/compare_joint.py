from joint import HERE,H,distances,enabled,patch
from fallback import ROOT,OLD,OLD_RUN,ANCHOR,OUT as PRIOR,api,auto,read,save,args_for,trial
from reuse_check import inspect
from contextlib import nullcontext
OUT=PRIOR.parent/HERE.name
def validate():
    grid=['..@.','G.@.']
    cells=[(0,0),(1,0),(0,1),(1,1),(3,1)]
    checks=0
    for g in cells:
        for a in cells:
            for b in cells:
                args=([[a],[b],[g]],grid,{'t':1},0)
                baseline=H.v.shortest_distance
                def outcome(fn,*args):
                    try:return fn(*args)
                    except H.v.ValidationError as e:return e.code,str(e)
                expected=[outcome(baseline,grid,p,g) for p in (a,b)]
                with enabled(args):
                    assert expected==[outcome(H.v.shortest_distance,grid,p,g) for p in (a,b)]
                checks+=2
    invalid=[]
    for frames,starts,goals in [
        ([[(0,0)],[(3,0)]],[(0,0)],[(3,0)]),
        ([[(0,0)],[(2,0)]],[(0,0)],[(2,0)]),
        ([[(0,0),(1,0)],[(1,0),(0,0)]],[(0,0),(1,0)],[(1,0),(0,0)]),
        ([[(0,0),(1,0)],[(0,0),(0,0)],[(0,1),(1,1)]],[(0,0),(1,0)],[(0,1),(1,1)])]:
        args=(frames,grid,{'t':0},0)
        a=outcome(H.v.validate_path,grid,starts,goals,frames)
        with enabled(args):b=outcome(H.v.validate_path,grid,starts,goals,frames)
        assert a==b and isinstance(a,tuple)
        invalid.append(a)
    return dict(distance_checks=checks,invalid=invalid)
def main():
    design=read(PRIOR/'freeze.json'); names=list(design['targets'])
    digest=api['api']['digest']
    for f,h in design['files'].items():assert digest(ROOT/f)==h
    files=[HERE/'joint.py',HERE/'compare_joint.py',ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',PRIOR/'freeze.json']
    order=[]
    for item in design['order']:
        odd=(item['rep']+names.index(item['case'])+item['gate_index']+(item['method']=='fast'))%2
        for policy in (['joint','original'] if odd else ['original','joint']):
            order.append(dict(**item,policy=policy))
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=order,files={str(p.relative_to(ROOT)):digest(p) for p in files}))
    gates=validate()
    cases=read(OLD/'rule_freeze.json')['cases']
    data={n:args_for(cases[n]) for n in names}
    gains={};gates['events']={}
    for n,args in data.items():
        gid=design['targets'][n]['gid']
        trace,grid,e,_=args
        for a,b,g in zip(trace[0],trace[e['t']],trace[-1]):
            vals=distances(grid,g,(a,b))
            for p in (a,b):assert vals[p]==H.v.shortest_distance(grid,p,g)
        for method in ('compact','fast'):
            oracle,_=inspect(args,gid,method,False)
            with enabled(args):got,_=inspect(args,gid,method,False)
            assert got==oracle
            gains[n,method]=got[-1]
            gates['events'][n+method]=dict(metrics=len(got[0]),plans=len(got[1]),gain=got[-1])
    save(OUT/'equivalence.json',gates)
    rows=[]
    worker=H.worker
    def joint_worker(args,gid,conn):
        with enabled(args):worker(args,gid,conn)
    for it in order:
        n=it['case'];t=design['targets'][n];m=it['method']
        with patch.object(H,'worker',joint_worker) if it['policy']=='joint' else nullcontext():
            r,plan=trial(data[n],t['gid'],it['gate'],m)
        if plan is not None:
            assert r['base']==t['baseline'] and r['saved'] in (0,max(0,gains[n,m]))
            auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(**it,**r))
        save(OUT/'delivery.json',rows)
        if len(rows)%32==0:print('finished',len(rows),flush=True)
    for f,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
