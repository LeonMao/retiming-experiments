from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_joint_bfs_v1'))
from compare_joint import H,ROOT,OUT as PREVIOUS,api,auto,read,save,trial,enabled,patch,nullcontext
from replicate import v,digest
from compare import METHODS
import runpy
summarize=runpy.run_path(str(HERE.parent/"single_group_joint_bfs_v1"/"summarize.py"))["summarize"]
OUT=PREVIOUS.parent/HERE.name
def main():
    mapname='room-32-32-4'
    folder=ROOT/'experiments/results/g2_suo_margin_v1_confirmation'
    inputs=ROOT/'experiments/protocols/g2_suo_margin_v1/inputs'
    mapfile=inputs/(mapname+'.map')
    cases={};data={};sources={}
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',mapfile,PREVIOUS/'freeze.json',Path(api['api']['rule'].__file__),Path(METHODS['compact'].__code__.co_filename)]
    for f,h in read(PREVIOUS/'freeze.json')['files'].items():assert digest(ROOT/f)==h
    for s in (4,5,6):
        path,=folder.glob(f'session1_*_{mapname}_s{s}_n100_seed3_m10/result.txt')
        scen=inputs/f'{mapname}-random-{s}.scen'
        files.extend([path,scen])
        n=f'{mapname}_s{s}_seed3_d10'
        sources[n]=path
    order=[]
    names=list(sources)
    for rep in range(4):
        for n in names[rep%3:]+names[:rep%3]:
            for p in (['original','joint'] if (rep+names.index(n))%2 else ['joint','original']):
                order.append(dict(case=n,rep=rep+1,method='compact',gate=0,policy=p))
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=order,files={str(f.relative_to(ROOT)):digest(f) for f in files}))
    for s,(n,path) in enumerate(sources.items(),4):
        v.verify_files(mapfile,inputs/f'{mapname}-random-{s}.scen',path,100,3)
        _,trace=v.parse_result(path.read_text())
        event=auto.event(trace)
        c=cases[n]=dict(event=event,source=str(path.relative_to(ROOT)),prefix=[])
        if event is None:continue
        args=data[n]=trace,v.load_map(mapfile),event,10
        with patch.object(H,'analyze',auto.lean),patch.object(H,'optimize',auto.packed):
            ctx=H.prepare(args,lambda *x:None)
            rank=api['api']['rule'].selection(ctx,'new')
            c.update(base=ctx[5],prefix=rank[:3],ranked=len(rank))
            if rank:
                stats={}
                c['gain']=METHODS['compact'](ctx,rank[0],lambda *x:None,stats)
                c['model']=stats
                c['full_gain']=METHODS['full'](ctx,rank[0],lambda *x:None)
    save(OUT/'cases.json',cases);print(cases,flush=True)
    worker=H.worker
    def joint_worker(args,gid,conn):
        with enabled(args):worker(args,gid,conn)
    rows=[]
    for it in order:
        n=it['case'];c=cases[n]
        if not c['prefix']:continue
        with patch.object(H,'worker',joint_worker) if it['policy']=='joint' else nullcontext():
            r,plan=trial(data[n],c['prefix'][0],0,'compact')
        if plan is not None:
            assert r['base']==c['base'] and r['saved'] in (0,max(0,c['gain'] or 0))
            auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(**it,**r));save(OUT/'delivery.json',rows)
    for n,c in cases.items():
        if not c['prefix']:continue
        with patch.object(H,'analyze',auto.lean):
            ctx=H.prepare(data[n],lambda *x:None)
            c['prefix_gains']=[METHODS['compact'](ctx,g,lambda *x:None,{}) for g in c['prefix']]
            assert c['prefix_gains'][0]==c['gain']
    save(OUT/'cases.json',cases)
    save(OUT/'summary.json',summarize(rows,[it for it in order if cases[it['case']]['prefix']]))
    for f,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
