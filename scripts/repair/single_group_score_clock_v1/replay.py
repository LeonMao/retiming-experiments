"""Secondary diagnostic. Use each prior ready time once in each arm order."""
from pathlib import Path
import runpy
import time
from unittest.mock import patch

api=runpy.run_path(str(Path(__file__).with_name('run.py')))
H,read,save,OUT,OLD,measured,args_for,auto=(api[k] for k in ('H','read','save','OUT','OLD','measured','args_for','auto'))

def trial(args,gid,mode,target):
    origin=[]
    now=H.clock
    prepare=H.prepare
    def clock():
        t=now()
        if not origin:origin.append(t)
        return t
    def gated(args,emit):
        ctx=prepare(args,emit)
        time.sleep(max(0,origin[0]+target-now()))
        emit('release')
        return ctx
    with patch.object(H,'prepare',gated),patch.object(H,'clock',clock):
        return measured(args,gid,mode,True)

def main():
    targets=read(OUT/'freeze.json')['targets']
    cases=read(OLD/'rule_freeze.json')['cases']
    frozen={n:[next(e[0] for e in r['log'] if e[1]=='ready') for r in read(OLD/(n+'.online.json')) if r['arm']=='new'] for n in targets}
    assert all(len(x)==2 for x in frozen.values())
    save(OUT/'replay_design.json',dict(targets=frozen,orders=['live,given','given,live'],code=api['digest'](Path(__file__))))
    rows=[]
    for repeat in range(2):
        for i,(name,ds) in enumerate(frozen.items()):
            args=args_for(cases[name])
            for j,delay in enumerate(ds):
                modes=['live','given'] if (i+j+repeat)%2==0 else ['given','live']
                for mode in modes:
                    target=targets[name]
                    r,plan=trial(args,target['gid'],mode,delay)
                    assert r['base']==target['baseline'] and r['saved'] in (0,target['gain'])
                    auto.verify(args,plan,r['base']-r['saved'])
                    assert r['stages'].get('release',1)>=delay
                    rows.append(dict(case=name,old_round=j+1,repeat=repeat+1,mode=mode,gate=delay,**r))
                save(OUT/'replay.json',rows)
if __name__=='__main__':main()
