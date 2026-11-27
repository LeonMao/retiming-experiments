from pathlib import Path
from time import perf_counter
from itertools import permutations
import shlex
import subprocess
import sys
import traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_full_upgrade5_v1'))
import compare_full as ref
from compare_full import OLD, ROOT, INPUT, MAP, H, Table, joint, live, prior, auto, digest, fp, patch, read, save, v

OUT=OLD.parent/HERE.name
def worker(args,arm,table,conn):
    def emit(*msg):conn.send(msg)
    try:
        with patch.dict(joint,resolver=table.resolver),live.ref.enabled(args),patch.object(H,'analyze',auto.lean):
            ctx=H.prepare(args,emit)
            emit('score_start')
            ranked=live.rule.selection(ctx,'new')
            emit('selected')
            if ranked:
                gid=ranked[0]
                emit('try/'+str(gid))
                fn={'stop':live.compact,'local':prior.positive,'full':ref.full_upgrade}[arm]
                fn(ctx,gid,emit)
            emit('done')
    except Exception:emit('error',traceback.format_exc())
    finally:conn.close()

def main():
    names=[f's{s}_r2' for s in [1,2,3,5,6,7,8,9,10,11,12,13]]
    mapfile=INPUT/(MAP+'.map');grid=v.load_map(mapfile)
    template,=live.ref.FOLDER.glob(f'session1_*_{MAP}_s5_n100_seed3_m10/command.txt')
    hashes=read(OLD.parent/'single_group_full_upgrade14_v1/freeze.json')['hashes']
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',mapfile,template,ROOT/'lacam3/build/main',OLD/'freeze.json']
    known={c['endpoint_sha'] for c in read(OLD/'freeze.json')['specs'].values()}
    known.update(c['endpoint_sha'] for c in read(live.OLD/'freeze.json')['cases'].values())
    specs={}
    assert not (OUT/'freeze.json').exists()
    for i,n in enumerate(names):
        s=int(n.split('_')[0][1:])
        source=(live.ref.INPUT if s<8 else INPUT)/f'{MAP}-random-{s}.scen'
        lines=source.read_text().splitlines()
        scenario=OUT/(n+'.scen');scenario.write_text('\n'.join([lines[0],*lines[3:301:3]])+'\n')
        a,g=v.load_scenario(scenario,grid,MAP+'.map',100)
        pts=fp(sorted(zip(a,g)))
        assert len(set(a))==len(set(g))==100 and pts not in known
        known.add(pts)
        # Same source, disjoint tasks from the earlier two thirds.
        taskrows=set(lines[3:301:3])
        assert not taskrows.intersection(lines[1:301:3]) and not taskrows.intersection(lines[2:301:3])
        cmd=shlex.split(template.read_text())
        for flag,val in [('-m',mapfile),('-i',scenario),('-s',301+i),('-o',OUT/(n+'.txt'))]:cmd[cmd.index(flag)+1]=str(val)
        specs[n]=dict(argv=cmd,seed=301+i,endpoint_sha=pts)
        files.extend([source,scenario])
    perms=list(permutations(['stop','local','full']))
    order=[(i+1,n,arm) for i in range(6) for n in names[i:]+names[:i] for arm in perms[(i+names.index(n))%6]]
    hashes=hashes|{str(f.relative_to(ROOT)):digest(f) for f in files}
    save(OUT/'freeze.json',dict(specs=specs,order=order,hashes=hashes))
    traces={c['trace'] for c in read(OLD/'cases.json').values() if 'trace' in c}
    cases={};data={};tables={};build={}
    for n,d in specs.items():
        p=subprocess.run(d['argv'],capture_output=True,text=True)
        path=OUT/(n+'.txt')
        c=cases[n]=dict(returncode=p.returncode)
        if p.returncode or not path.is_file() or 'solved=1' not in path.read_text().splitlines():
            c['skip']='generation_failed';continue
        v.verify_files(mapfile,OUT/(n+'.scen'),path,100,d['seed'])
        _,tr=v.parse_result(path.read_text())
        sig=fp(tr);event=auto.event(tr)
        c.update(trace=sig,sha=digest(path),event=event)
        if sig in traces or event is None:
            c['skip']='duplicate' if sig in traces else 'no_event';continue
        traces.add(sig)
        data[n]=tr,grid,event,10
        start=perf_counter();tables[n]=Table(grid,tr[-1]);build[n]=1000*(perf_counter()-start)
    save(OUT/'cases.json',cases);save(OUT/'build.json',build)
    print('generated',len(data),flush=True)
    rows=[]
    for rep,n,arm in order:
        if n not in data:continue
        with patch.object(prior,'worker',worker):
            r,plan,accepted=prior.trial(data[n],arm,tables[n])
        if plan is not None:auto.verify(data[n],plan,r['base']-r['saved'])
        for cost,frames in accepted:auto.verify(data[n],frames,cost)
        assert all(a['candidate_s']<=.75 and a['verified_s']<=1 for a in r['accepted'])
        rows.append(dict(rep=rep,case=n,arm=arm,**r));save(OUT/'delivery.json',rows)
        if len(rows)%(3*len(data))==0:print('round',rep,'finished',flush=True)
    oracle={}
    for n,args in data.items():
        with patch.dict(joint,resolver=tables[n].resolver),live.ref.enabled(args),patch.object(H,'analyze',auto.lean):
            ctx=H.prepare(args,lambda *x:None)
            ranking=live.rule.selection(ctx,'new')
            a=oracle[n]=dict(base=ctx[5],gid=ranking[0] if ranking else None)
            for arm,fn in [('stop',live.compact),('local',prior.positive),('full',ref.full_upgrade)]:
                emitted=[]
                gain=fn(ctx,ranking[0],lambda tag,*msg:emitted.append((tag,msg))) if ranking else None
                a[arm]=gain
                for tag,msg in emitted:
                    if tag=='candidate':
                        plan=msg[0]
                    if tag=='verified':auto.verify(args,plan,msg[0])
        for r in [x for x in rows if x['case']==n]:
            assert r['base'] is None or r['base']==a['base']
            if r['accepted']:
                assert r['base']-r['accepted'][0]['cost']==a['stop']
                assert r['saved']>=a['stop']
            if len(r['accepted'])==2:assert r['saved']==a[r['arm']]
        save(OUT/'oracle.json',oracle)
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
if __name__=='__main__':main()
