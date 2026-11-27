from pathlib import Path
from time import perf_counter
import hashlib,json,sys,traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_joint_holdout_v1'))
from holdout_joint import H,ROOT,OUT as PRIOR,read,save,api,auto,patch,enabled,trial,METHODS,v,digest
OUT=PRIOR.parent/HERE.name
MAP='room-32-32-4'
INPUT=ROOT/'experiments/protocols/g2_suo_margin_v1/inputs'
FOLDER=ROOT/'experiments/results/g2_suo_margin_v1_confirmation'
rule=api['api']['rule']
def worker(args,limit,conn):
    def emit(*msg):conn.send(msg)
    try:
        with enabled(args):
            ctx=H.prepare(args,emit)
            emit('score_start')
            order=rule.selection(ctx,'new')
            emit('selected')
            for pos,gid in enumerate(order[:limit],1):
                emit(f'try/{pos}/{gid}')
                gain=METHODS['compact'](ctx,gid,emit)
                if gain is not None and gain>0:break
                emit(f'end/{pos}/{gain}')
            emit('done')
    except Exception:emit('error',traceback.format_exc())
    finally:conn.close()

def schedule(keys):
    order=[]
    for rep in range(4):
        for key in keys[rep%len(keys):]+keys[:rep%len(keys)]:
            for limit in ((1,2) if (rep+keys.index(key))%2 else (2,1)):
                order.append(dict(case=key,rep=rep+1,limit=limit))
    return order

def stage(label,seeds,order,seen):
    info={};data={}
    for seed in seeds:
        for scene in (4,5,6):
            n=f's{scene}_seed{seed}'
            path,=FOLDER.glob(f'session1_*_{MAP}_s{scene}_n100_seed{seed}_m10/result.txt')
            v.verify_files(INPUT/(MAP+'.map'),INPUT/f'{MAP}-random-{scene}.scen',path,100,seed)
            _,trace=v.parse_result(path.read_text())
            fp=hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest()
            event=auto.event(trace)
            c=info[n]=dict(file=str(path.relative_to(ROOT)),sha256=digest(path),trace_sha=fp,event=event,duplicate_of=seen.get(fp))
            if not event or fp in seen:continue
            seen[fp]=n
            data[n]=trace,v.load_map(INPUT/(MAP+'.map')),event,10
    save(OUT/(label+'_cases.json'),info)
    rows=[]
    for item in order:
        n=item['case']
        if n not in data:continue
        with patch.object(H,'worker',worker):
            start=perf_counter()
            r,plan=trial(data[n],item['limit'],0,'compact')
            elapsed=perf_counter()-start
        tries=[int(k.split('/')[2]) for k in r['received'] if k.startswith('try/')]
        assert len(tries)<=item['limit']
        if plan is not None:auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(**item,**r,tries=tries,return_s=elapsed))
        save(OUT/(label+'_delivery.json'),rows)
    for n,args in data.items():
        with patch.object(H,'analyze',auto.lean):
            ctx=H.prepare(args,lambda *x:None)
            top=rule.selection(ctx,'new')[:2]
            gains=[METHODS['compact'](ctx,g,lambda *x:None,{}) for g in top]
        info[n].update(top=top,gains=gains,base=ctx[5])
        for r in (x for x in rows if x['case']==n):
            assert r['tries']==top[:len(r['tries'])]
            if r['base'] is not None:assert r['base']==ctx[5]
            if r['saved']:assert r['saved']==gains[len(r['tries'])-1]
            if len(r['tries'])==2:assert (gains[0] or 0)<=0
    save(OUT/(label+'_cases.json'),info)
    return rows

def main():
    keys=lambda seeds:[f's{s}_seed{k}' for k in seeds for s in (4,5,6)]
    orders={'dev':schedule(keys([3])),'new':schedule(keys([4,5]))}
    files=[HERE/'two.py',ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',PRIOR/'freeze.json',Path(rule.__file__),Path(METHODS['compact'].__code__.co_filename)]
    for f,h in read(PRIOR/'freeze.json')['files'].items():assert digest(ROOT/f)==h
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(orders=orders,files={str(f.relative_to(ROOT)):digest(f) for f in files}))
    seen={}
    rows=stage('dev',[3],orders['dev'],seen)
    goals={}
    for n,amount,attempts in [('s4_seed3',23,1),('s5_seed3',26,2),('s6_seed3',0,2)]:
        matches=[r for r in rows if r['case']==n and r['limit']==2]
        goals[n]=sum(r['saved']==amount and len(r['tries'])==attempts and (amount>0 or (r['return_s']<=1 and all(f'end/{p}/None' in r['received'] for p in [1,2]))) for r in matches)
    passed=all(count==4 for count in goals.values())
    save(OUT/'gate.json',dict(hits=goals,passed=passed))
    print(goals,passed,flush=True)
    if passed:stage('new',[4,5],orders['new'],seen)
    for f,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
