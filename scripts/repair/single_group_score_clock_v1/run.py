from pathlib import Path
from unittest.mock import patch
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_net_rank_v1'))
from diagnosis import OUT as OLD, H,auto,read,save,digest,args_for
import rule
import screen

OUT=ROOT/'experiments/results/single_group_score_clock_v1'
PROTO=ROOT/'experiments/protocols/single_group_score_clock_v1/PROTOCOL.md'

def measured(args,gid,mode,limited):
    original=H.attempt
    def attempt(ctx,fixed,emit):
        emit('score_start')
        if mode=='live':
            selected=rule.selection(ctx,'new')[0]
            assert selected==fixed
        else:selected=fixed
        emit('selected')
        solve=screen.solve
        def timed_solve(m):
            emit('solve_start')
            status=solve(m)
            emit('solve_end')
            return status
        with patch.object(screen,'solve',timed_solve):
            return original(ctx,selected,emit)
    with patch.object(H,'analyze',auto.lean),patch.object(H,'optimize',auto.packed),patch.object(H,'attempt',attempt):
        return H.direct(args,gid,limited)

def main():
    assert not (OUT/'freeze.json').exists()
    f=read(OLD/'rule_freeze.json')
    for p,h in f['files'].items():assert digest(ROOT/p)==h
    data={};targets={}
    files=[Path(__file__),PROTO,OLD/'rule_freeze.json',OLD/'equivalence.json',Path(H.__file__),auto.LIB,Path(auto.__file__)]
    gates=read(OLD/'equivalence.json')
    for name,c in f['cases'].items():
        if name in f['existing'] or not c['map'].startswith('room') or not c['event']:continue
        raw=OLD/(name+'.online.json');label=OLD/(name+'.prefix.json')
        files.extend([raw,label])
        gid=gates[name]['new'][0]
        gain=read(label)[str(gid)]
        runs=[r for r in read(raw) if r['arm']=='new']
        if (gain or 0)<=0 or all(r.get('chosen')==gid for r in runs):continue
        targets[name]=dict(gid=gid,gain=int(gain),baseline=runs[0]['baseline'])
        data[name]=args_for(c)
    save(OUT/'freeze.json',dict(targets=targets,sha256={str(p.relative_to(ROOT)):digest(p) for p in files}))
    assert len(targets)==4
    rows=[];names=list(targets)
    for rep in range(8):
        shift=rep%len(names)
        for name in names[shift:]+names[:shift]:
            target=targets[name]
            modes=['live','given'] if (rep+names.index(name))%2==0 else ['given','live']
            for mode in modes:
                try:r,plan=measured(data[name],target['gid'],mode,rep<6)
                except AssertionError as e:
                    if rep>=6 or str(e):raise
                    # The original watchdog signals missing fallback with a bare assert.
                    import traceback
                    if traceback.extract_tb(e.__traceback__)[-1].line!='assert base is not None':raise
                    r=dict(failed='fallback_deadline',saved=None,stages={})
                else:
                    assert r['base']==target['baseline'] and r['saved'] in (0,target['gain'])
                    if rep>=6:assert r['saved']==target['gain']
                    if rep<6 and r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
                    auto.verify(data[name],plan,r['base']-r['saved'])
                    save(OUT/f'{name}.{mode}.r{rep+1}.plan.json',plan)
                r.update(case=name,mode=mode,rep=rep+1,limited=rep<6)
                rows.append(r)
        save(OUT/'delivery.json',rows)
        print('round',rep+1,[(r['mode'],r['saved']) for r in rows[-8:]],flush=True)
    for p,h in read(OUT/'freeze.json')['sha256'].items():assert digest(ROOT/p)==h
if __name__=='__main__':main()
