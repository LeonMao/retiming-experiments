from compact import compact,H,api,auto,HERE
from anchor import repair,prior,OLD,OUT as ANCHOR,save,read,args_for,patch
OUT=prior.parent/HERE.name
ROOT=HERE.parents[2]
METHODS=dict(compact=compact,fast=repair,full=H.attempt)

def run_three(args,name,gid,gate,offset,rep,gains):
    rows=[]
    methods=list(METHODS)
    methods=methods[offset:]+methods[:offset]
    if rep:methods.reverse()
    for method in methods:
        with patch.object(H,'attempt',METHODS[method]):
            try:r,plan=api['trial'](args,gid,'live',gate)
            except AssertionError as exc:
                import traceback
                if traceback.extract_tb(exc.__traceback__)[-1].line!='assert base is not None':raise
                r=dict(failed='fallback_deadline',saved=None,stages={})
            else:
                assert r['saved'] in (0,max(0,gains[method] or 0))
                auto.verify(args,plan,r['base']-r['saved'])
                if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(case=name,method=method,gate=gate,rep=rep+1,**r))
    return rows

def main():
    design=read(ANCHOR/'design.json')
    cases=read(OLD/'rule_freeze.json')['cases']
    digest=api['api']['digest']
    for f,sha in design['sha256'].items():assert digest(ROOT/f)==sha
    refs=read(ANCHOR/'boundary.json')
    files=[HERE/'compact.py',HERE/'compare.py',ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',ANCHOR/'boundary.json',ANCHOR/'offline.json',ANCHOR/'design.json']
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(files={str(f.relative_to(ROOT)):digest(f) for f in files},targets=design['targets'],gates=design['gates']))
    data={n:args_for(cases[n]) for n in refs}
    info={};expected={}
    for n,args in data.items():
        gid=design['targets'][n]['gid']
        with patch.object(H,'analyze',auto.lean):ctx=H.prepare(args,lambda *x:None)
        info[n]={}
        for group,ref in [(-1,0),(gid,refs[n]['pinned_gain'])]:
            stats={}
            def emit(tag,*rest):
                if tag=='candidate':auto.verify(args,rest[0],ctx[5]-ref)
            gain=compact(ctx,group,emit,stats)
            assert gain==ref
            info[n][group]=dict(**stats,gain=gain)
        expected[n]=dict(compact=gain,full=refs[n]['full_gain'],fast=read(ANCHOR/'offline.json')[n][str(gid)]['gain'])
    save(OUT/'offline.json',info)
    rows=[]
    for rep in range(2):
        for i,(n,args) in enumerate(data.items()):
            for j,gate in enumerate(design['gates'][n]):
                gid=design['targets'][n]['gid']
                rows+=run_three(args,n,gid,gate,(i+j)%3,rep,expected[n])
                save(OUT/'delivery.json',rows)
    for f,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
