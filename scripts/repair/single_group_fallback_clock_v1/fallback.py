from contextlib import ExitStack
from multiprocessing.sharedctypes import RawArray
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_prepare_clock_v1'))
import measure as prev
from measure import H,ROOT,OLD,OLD_RUN,ANCHOR,read,save,args_for,auto,api,patch

OUT=prev.OUT.parent/HERE.name
STEPS=('encode','adapter','decode','certificate','suffix_validation','suffix_bfs','full_validation','full_bfs')
def trial(args,gid,gate,method):
    slots=RawArray('d',2*len(STEPS)+2)
    def timed(name,fn):
        i=2*STEPS.index(name)
        def recorded(*a,**kw):
            slots[i]=perf_counter()
            val=fn(*a,**kw)
            slots[i+1]=perf_counter()
            return val
        return recorded
    original=H.prepare
    def prepare(args,emit):
        def decoded(s):
            result=H_json_loads(s)
            slots[-2]=result['solver_s']
            slots[-1]=result['adapter_wall_s']
            return result
        H_json_loads=H.json.loads
        validators=[H.flow.geometry.v,H.v]
        validations=['suffix','full']
        phase=None
        calls=0
        def validation(fn):
            def checked(*a,**kw):
                nonlocal phase,calls
                phase=validations.pop(0)
                calls=0
                result=timed(phase+'_validation',fn)(*a,**kw)
                assert calls==len(a[1])
                return result
            return checked
        def distance(fn):
            def bfs(*a):
                nonlocal calls
                i=2*STEPS.index(phase+'_bfs')
                if calls==0:slots[i]=perf_counter()
                result=fn(*a)
                calls+=1
                if calls==len(args[0][0]):slots[i+1]=perf_counter()
                return result
            return bfs
        with ExitStack() as stack:
            def replace(obj,k,val):stack.enter_context(patch.object(obj,k,val))
            replace(H,'json',SimpleNamespace(dumps=timed('encode',H.json.dumps),loads=timed('decode',decoded)))
            replace(H,'subprocess',SimpleNamespace(run=timed('adapter',H.subprocess.run)))
            replace(H.flow,'certificate',timed('certificate',H.flow.certificate))
            for v in set(validators):
                replace(v,'validate_path',validation(v.validate_path))
                replace(v,'shortest_distance',distance(v.shortest_distance))
            ctx=original(args,emit)
            assert not validations
            return ctx
    with patch.object(H,'prepare',prepare):
        r,plan=prev.instrument(args,gid,gate,method)
    r['detail']={k:[slots[2*i],slots[2*i+1]] for i,k in enumerate(STEPS)}
    r['native_solve_s'],r['native_wall_s']=slots[-2],slots[-1]
    return r,plan

def main():
    design=read(prev.OUT/'freeze.json')
    digest=api['api']['digest']
    for f,h in design['files'].items():assert digest(ROOT/f)==h
    files=[HERE/'fallback.py',ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',prev.OUT/'freeze.json',ROOT/'output/independent48_source/tmp/sol_flow_v1/adapter',Path(H.flow.__file__),Path(H.flow.geometry.__file__),Path(H.v.__file__)]
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=design['order'],targets=design['targets'],files={str(f.relative_to(ROOT)):digest(f) for f in files}))
    cases=read(OLD/'rule_freeze.json')['cases']
    data={n:args_for(cases[n]) for n in design['targets']}
    fast=read(ANCHOR/'offline.json');compact=read(OLD_RUN/'offline.json')
    rows=[]
    for item in design['order']:
        n=item['case'];t=design['targets'][n];m=item['method']
        r,plan=trial(data[n],t['gid'],item['gate'],m)
        if plan is not None:
            gain=(fast if m=='fast' else compact)[n][str(t['gid'])]['gain']
            assert r['base']==t['baseline'] and r['saved'] in (0,max(0,gain))
            auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(**item,**r))
        save(OUT/'delivery.json',rows)
        if len(rows)%16==0:print('complete',len(rows),flush=True)
    for f,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
