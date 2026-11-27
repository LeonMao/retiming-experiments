from pathlib import Path
import multiprocessing as mp
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_auto_v1'))
import auto
from auto import read,save,digest,v

OUT=ROOT/'experiments/results/single_group_replication_v1'
PROTO=ROOT/'experiments/protocols/single_group_replication_v1/PROTOCOL.md'

def diagnostic(item):
    name,args=item
    runs=read(OUT/(name+'.online.json'))
    q=auto.diagnose(args,[r for r in runs if not r.get('failed')])
    save(OUT/(name+'.quality.json'),q)
    return name,len(q['labels'])

def main():
    assert not (OUT/'freeze.json').exists()
    files={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),PROTO)}
    for exp in ['single_group_auto_v1','single_group_csc_v1','single_group_lean_v1','single_group_rank_v1']:
        f=read(ROOT/f'experiments/results/{exp}/freeze.json')
        for path,h in f.get('files',f.get('sha256',{})).items():
            assert digest(ROOT/path)==h
            files[path]=h
    base=ROOT/'experiments/protocols/g2_suo_margin_v1/inputs'
    old=ROOT/'experiments/results/g2_suo_margin_v1'
    last=read(auto.OUT/'freeze.json')
    old_traces={sha for p,sha in last['files'].items() if p.endswith('result.txt')}
    inputs={};specs={}
    for scen in [1,2,3]:
        for seed in [0,1]:
            for name in ['random-32-32-10','room-32-32-4']:
                mpfile=base/(name+'.map')
                scfile=base/f'{name}-random-{scen}.scen'
                path,=old.glob(f'run-*_{name}_s{scen}_n100_seed{seed}_m10/result.txt')
                assert digest(path) not in old_traces
                for f in [mpfile,scfile,path]:files[str(f.relative_to(ROOT))]=digest(f)
                v.verify_files(mpfile,scfile,path,100,seed)
                _,trace=v.parse_result(path.read_text())
                event=auto.event(trace)
                for delay in [0,10]:
                    label=f'{name}_s{scen}_seed{seed}_d{delay}'
                    specs[label]=dict(map=name,scene=scen,seed=seed,delay=delay,event=event,source=str(path.relative_to(ROOT)))
                    if event is not None:inputs[label]=trace,v.load_map(mpfile),event,delay
    save(OUT/'freeze.json',dict(files=files,cases=specs))
    print('frozen',len(inputs),'of',len(specs),flush=True)
    for i,name in enumerate(specs):
        if name not in inputs:continue
        args=inputs[name];runs=[]
        for rep in range(2):
            for arm in (['64','positive'] if (i+rep)%2==0 else ['positive','64']):
                try:r,plan=auto.online(args,arm)
                except AssertionError as exc:
                    if str(exc)!='verified fallback not delivered':raise
                    runs.append(dict(arm=arm,rep=rep+1,failed=str(exc)))
                    continue
                auto.verify(args,plan,r['baseline']-r['saved'])
                r['rep']=rep+1
                runs.append(r)
                save(OUT/f'{name}.{arm}.{rep+1}.plan.json',plan)
        save(OUT/(name+'.online.json'),runs)
        print(name,[(r['arm'],r.get('saved')) for r in runs],flush=True)
    print('online complete; offline diagnostics only',flush=True)
    with mp.get_context('fork').Pool(2) as pool:
        for name,n in pool.imap_unordered(diagnostic,inputs.items(),chunksize=1):
            print('diagnosed',name,n,flush=True)
    for path,h in files.items():assert digest(ROOT/path)==h
    print('complete',flush=True)
if __name__=='__main__':main()
