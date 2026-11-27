from pathlib import Path
import hashlib,itertools,json,shlex,subprocess,sys,traceback
from time import perf_counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_two_try_v1'))
from two import H,ROOT,OUT as PRIOR,MAP,INPUT,FOLDER,rule,read,save,auto,patch,trial,enabled,METHODS,v,digest
OUT=PRIOR.parent/HERE.name
ARMS=('first','fixed','promote')

def choose(ctx,pool):
    pred=rule.estimates(ctx,pool)
    positive=[g for g in pool if (pred[g] or 0)>0]
    return (max(positive,key=pred.get) if positive else pool[0]),pred

def worker(args,arm,conn):
    def emit(*msg):conn.send(msg)
    try:
        with enabled(args):
            ctx=H.prepare(args,emit)
            emit('score_start')
            ranked=rule.selection(ctx,'new')
            emit('selected')
            for pos in range(min(len(ranked),1 if arm=='first' else 2)):
                gid=ranked[pos]
                if pos==1 and arm=='promote':
                    emit('probe_start')
                    gid,_=choose(ctx,ranked[1:8])
                    emit('probe_end')
                emit(f'try/{pos+1}/{gid}')
                gain=METHODS['compact'](ctx,gid,emit)
                if gain is not None and gain>0:break
                emit(f'end/{pos+1}/{gain}')
            emit('done')
    except Exception:emit('error',traceback.format_exc())
    finally:conn.close()

def schedule(names):
    orders=list(itertools.permutations(ARMS))
    return [dict(case=n,rep=i+1,arm=arm) for i in range(6)
            for n in names[i%len(names):]+names[:i%len(names)]
            for arm in orders[(i+names.index(n))%6]]

def stage(label,names,order,seen):
    info={};data={}
    for n in names:
        scene,seed=(int(x) for x in n.split('_'))
        if label=='dev':
            path,=FOLDER.glob(f'session1_*_{MAP}_s{scene}_n100_seed{seed}_m10/result.txt')
        else:
            base,=FOLDER.glob(f'session1_*_{MAP}_s{scene}_n100_seed3_m10/command.txt')
            argv=shlex.split(base.read_text())
            path=OUT/f's{scene}_seed{seed}.txt'
            argv[argv.index('-s')+1]=str(seed)
            argv[argv.index('-o')+1]=str(path)
            p=subprocess.run(argv,capture_output=True,text=True)
            if p.returncode or not path.exists() or 'solved=1' not in path.read_text().splitlines():
                info[n]=dict(skipped='generation_failed',returncode=p.returncode);continue
        v.verify_files(INPUT/(MAP+'.map'),INPUT/f'{MAP}-random-{scene}.scen',path,100,seed)
        _,tr=v.parse_result(path.read_text())
        fp=hashlib.sha256(json.dumps(tr,separators=(',',':')).encode()).hexdigest()
        ev=auto.event(tr)
        info[n]=dict(path=str(path.relative_to(ROOT)),sha=digest(path),event=ev,trace=fp)
        if fp in seen or ev is None:
            info[n]['skipped']='duplicate' if fp in seen else 'no_event';continue
        seen.add(fp);data[n]=tr,v.load_map(INPUT/(MAP+'.map')),ev,10
    save(OUT/(label+'_cases.json'),info)
    rows=[]
    for it in order:
        n=it['case']
        if n not in data:continue
        with patch.object(H,'worker',worker):
            start=perf_counter()
            r,plan=trial(data[n],it['arm'],0,'compact')
            elapsed=perf_counter()-start
        if plan is not None:auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        tries=[int(k.split('/')[2]) for k in r['received'] if k.startswith('try/')]
        rows.append(dict(**it,**r,tries=tries,return_s=elapsed))
        save(OUT/(label+'_delivery.json'),rows)
    for n,args in data.items():
        with patch.object(H,'analyze',auto.lean):ctx=H.prepare(args,lambda *x:None)
        top=rule.selection(ctx,'new')[:8]
        second,pred=choose(ctx,top[1:]) if len(top)>1 else (None,{})
        gains={g:METHODS['compact'](ctx,g,lambda *x:None,{}) for g in set(top[:2]+([second] if second is not None else []))}
        info[n].update(top=top,second=second,pred=pred,gains=gains,base=ctx[5])
        for r in (r for r in rows if r['case']==n):
            expected=top[:1]
            if expected and (gains[top[0]] or 0)<=0 and len(top)>1 and r['arm']!='first':
                expected=expected+[second if r['arm']=='promote' else top[1]]
            assert r['tries']==expected[:len(r['tries'])]
            if r['base'] is not None:assert r['base']==ctx[5]
            if r['saved']:assert r['saved']==gains[r['tries'][-1]]
    save(OUT/(label+'_cases.json'),info)
    return rows

def main():
    dev=['4_4','5_3','6_4'];new=['4_14','5_14','6_14']
    design={k:schedule(vv) for k,vv in [('dev',dev),('new',new)]}
    ranked=ROOT/'experiments/results/single_group_rank38_v1/freeze.json'
    for f,h in read(ranked)['files'].items():assert digest(ROOT/f)==h
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',ranked,ROOT/'lacam3/build/main',PRIOR/'freeze.json']
    for s in (4,5,6):
        f,=FOLDER.glob(f'session1_*_{MAP}_s{s}_n100_seed3_m10/command.txt')
        files.extend([f,INPUT/f'{MAP}-random-{s}.scen'])
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=design,hashes={str(f.relative_to(ROOT)):digest(f) for f in files}))
    seen=set()
    rows=stage('dev',dev,design['dev'],seen)
    hits={n:sum((r['saved'] or 0)>=g if g else r['base'] is not None and r['saved']==0 and r['return_s']<=1 for r in rows if r['case']==n and r['arm']=='promote') for n,g in zip(dev,[2,26,0])}
    passed=all(k==6 for k in hits.values())
    save(OUT/'gate.json',dict(hits=hits,passed=passed));print(hits,passed,flush=True)
    if passed:
        for f in ('dev_cases.json','new_cases.json'):seen.update(c['trace_sha'] for c in read(PRIOR/f).values())
        stage('new',new,design['new'],seen)
    for f,h in read(OUT/'freeze.json')['hashes'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
