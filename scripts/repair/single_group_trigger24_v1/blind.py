from pathlib import Path
import hashlib,json,shlex,subprocess,sys
from time import perf_counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_promote_v1'))
import promote as ref
from promote import ROOT,H,rule,v,auto,MAP,patch,trial,read,save,digest,METHODS
OUT=ref.OUT.parent/HERE.name
INPUT=ROOT/'experiments/protocols/g3_baseline_exclusion_v1/inputs'
def fp(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def main():
    sources=[1,2,3,4,5,6,8,9,10,11,12,13]
    specs=[(s,b) for b in (1,2) for s in sources]
    names=[f's{s}_b{b}' for s,b in specs]
    m=INPUT/(MAP+'.map');grid=v.load_map(m)
    template,=ref.FOLDER.glob(f'session1_*_{MAP}_s5_n100_seed3_m10/command.txt')
    protocol=ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md'
    prior=ROOT/'experiments/results/single_group_promote_blind_v1/freeze.json'
    for f,h in read(prior)['hashes'].items():assert digest(ROOT/f)==h
    hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),protocol,prior,Path(ref.__file__),template,m,rule.LIB,ROOT/'lacam3/build/main',Path(METHODS['compact'].__code__.co_filename)]}
    assert not (OUT/'freeze.json').exists()
    seenpts=set();designs={}
    for i,(n,(s,b)) in enumerate(zip(names,specs)):
        src=(ref.INPUT if s<8 else INPUT)/f'{MAP}-random-{s}.scen'
        lines=src.read_text().splitlines()
        scen=OUT/(n+'.scen')
        scen.write_text('\n'.join([lines[0]]+lines[1+b*100:1+(b+1)*100])+'\n')
        a,g=v.load_scenario(scen,grid,MAP+'.map',100)
        pts=fp(sorted(zip(a,g)))
        assert pts not in seenpts and len(set(a))==len(set(g))==100
        seenpts.add(pts)
        argv=shlex.split(template.read_text());seed=101+i
        for flag,val in [('-m',m),('-i',scen),('-s',seed),('-o',OUT/(n+'.txt'))]:argv[argv.index(flag)+1]=str(val)
        for f in (scen,src):hashes[str(f.relative_to(ROOT))]=digest(f)
        designs[n]=dict(argv=argv,endpoint_sha=pts,seed=seed)
    order=ref.schedule(names)
    save(OUT/'freeze.json',dict(cases=designs,order=order,hashes=hashes))
    data={};info={};seen=set()
    for n,d in designs.items():
        argv=d['argv'];path=Path(argv[-1]);p=subprocess.run(argv,capture_output=True,text=True)
        c=info[n]=dict(returncode=p.returncode)
        if p.returncode or not path.exists() or 'solved=1' not in path.read_text().splitlines():
            c['skip']='generation_failed';continue
        v.verify_files(m,Path(argv[argv.index('-i')+1]),path,100,d['seed'])
        _,tr=v.parse_result(path.read_text());sig=fp(tr);ev=auto.event(tr)
        c.update(trace=sig,sha=digest(path),event=ev)
        if sig in seen or ev is None:
            c['skip']='duplicate' if sig in seen else 'no_event';continue
        seen.add(sig);args=(tr,grid,ev,10)
        with patch.object(H,'analyze',auto.lean):ctx=H.prepare(args,lambda *x:None)
        ranking=rule.selection(ctx,'new')
        if not ranking:
            c['skip']='empty_order';continue
        gid=ranking[0];gain=METHODS['compact'](ctx,gid,lambda *x:None,{})
        c.update(first=gid,first_gain=gain,base=ctx[5])
        if gain is not None and gain>0:c['skip']='positive_first'
        else:data[n]=args
        save(OUT/'first_progress.json',info)
    save(OUT/'first_stage.json',info)
    sealed=digest(OUT/'first_stage.json')
    save(OUT/'eligible.json',dict(cases=list(data),stage1_sha=sealed))
    print('sealed',len(info),list(data),flush=True)
    save(OUT/'delivery.json',[])
    rows=[]
    for item in order:
        n=item['case']
        if n not in data:continue
        with patch.object(H,'worker',ref.worker):
            start=perf_counter();r,plan=trial(data[n],item['arm'],0,'compact');elapsed=perf_counter()-start
        if plan is not None:auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        tries=[int(k.split('/')[2]) for k in r['received'] if k.startswith('try/')]
        rows.append(dict(**item,**r,tries=tries,return_s=elapsed))
        save(OUT/'delivery.json',rows)
        if len(rows)%18==0:print(len(rows),'finished',flush=True)
    for n,args in data.items():
        with patch.object(H,'analyze',auto.lean):ctx=H.prepare(args,lambda *x:None)
        top=rule.selection(ctx,'new')[:8]
        assert top[0]==info[n]['first']
        second,pred=ref.choose(ctx,top[1:]) if len(top)>1 else (None,{})
        vals={g:METHODS['compact'](ctx,g,lambda *x:None,{}) for g in set(top[:2]+([second] if second is not None else []))}
        assert vals[top[0]]==info[n]['first_gain']
        info[n].update(top=top,second=second,pred=pred,base=ctx[5],gains=vals)
        for r in (r for r in rows if r['case']==n):
            expected=top[:1]
            if len(top)>1 and (vals[top[0]] or 0)<=0 and r['arm']!='first':
                expected.append(second if r['arm']=='promote' else top[1])
            assert r['tries']==expected[:len(r['tries'])]
            if r['base'] is not None:assert r['base']==ctx[5]
            if r['saved']:assert r['saved']==vals[r['tries'][-1]]
    save(OUT/'cases.json',info)
    assert digest(OUT/'first_stage.json')==sealed
    for f,h in hashes.items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
