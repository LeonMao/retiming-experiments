from pathlib import Path
from time import perf_counter
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_upgrade4_v1'))
import upgrade as prior
from upgrade import OLD, ROOT, INPUT, MAP, H, Table, joint, live, ref, auto, digest, fp, patch, read, save, v

OUT=OLD.parent/HERE.name
def full_upgrade(ctx,gid,emit):
    cached=[]
    def capture(*args):
        x,nr=live.solve(*args)
        cached.append(args[1])
        return x,nr
    with patch.dict(live.compact.__globals__,solve_inside=capture):
        initial=live.compact(ctx,gid,emit)
    if initial is None or initial<=0:return initial
    emit('local_tie')
    edges=cached[0]
    job,model,_,_,orig,base,checked,grid=ctx
    arr,obj=auto.packed(model,edges,job['horizon'])
    emit('resolved')
    plan=live.witness(model,arr)
    gain=orig-plan['objective']
    assert gain>=initial and plan['objective']==obj
    if gain>initial:
        emit('candidate',plan['frames'])
        H.validate(job,plan,grid)
        assert checked(plan['frames'])==base-gain
        emit('verified',base-gain)
    return gain

def main():
    names=['s5_r1','s3_r1','s12_r1','s11_r1','s6_r0']
    cases=read(OLD/'cases.json')
    caps=read(OLD.parent/'single_group_first_ceiling_v1/ceilings.json')
    local=read(OLD.parent/'single_group_first_ceiling_v1/expansion.json')
    hashes=read(OLD.parent/'single_group_upgrade15_v1/freeze.json')['hashes']
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',Path(auto.packed.__code__.co_filename),OLD.parent/'single_group_first_ceiling_v1/ceilings.json']
    hashes=hashes|{str(f.relative_to(ROOT)):digest(f) for f in files}
    order=[(i+1,n,a) for i in range(6) for n in names[i%5:]+names[:i%5] for a in
           (('local','full') if (i+names.index(n))%2==0 else ('full','local'))]
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=order,hashes=hashes))
    data={};tables={};build={};offline={}
    for n in names:
        p=OLD/(n+'.txt');assert digest(p)==cases[n]['sha']
        _,tr=v.parse_result(p.read_text())
        assert fp(tr)==cases[n]['trace'] and auto.event(tr)==cases[n]['event']
        grid=v.load_map(INPUT/(MAP+'.map'))
        args=data[n]=tr,grid,cases[n]['event'],10
        start=perf_counter();table=tables[n]=Table(grid,tr[-1]);build[n]=1000*(perf_counter()-start)
        with patch.dict(joint,resolver=table.resolver),ref.enabled(args),patch.object(H,'analyze',auto.lean):
            ctx=H.prepare(args,lambda *x:None)
            gid=live.rule.selection(ctx,'new')[0]
            assert gid==caps[n]['gid']
            values={}
            for arm,fn in [('local',prior.positive),('full',full_upgrade)]:
                plans=[]
                gain=fn(ctx,gid,lambda tag,*msg:plans.append(msg[0]) if tag=='candidate' else None)
                assert gain==(local[n]['gain'] if arm=='local' else caps[n]['full'])
                auto.verify(args,plans[0],ctx[5]-caps[n]['local'])
                auto.verify(args,plans[-1],ctx[5]-gain)
                values[arm]=gain
            offline[n]=values
    save(OUT/'preflight.json',dict(build_ms=build,gains=offline))
    rows=[]
    for rep,n,arm in order:
        with patch.object(prior,'positive',full_upgrade if arm=='full' else prior.positive):
            r,plan,accepted=prior.trial(data[n],'upgrade',tables[n])
        if plan is not None:
            assert r['base']==caps[n]['base']
            auto.verify(data[n],plan,r['base']-r['saved'])
        for cost,frames in accepted:auto.verify(data[n],frames,cost)
        if r['accepted']:
            assert r['base']-r['accepted'][0]['cost']==caps[n]['local']
            assert r['saved']>=caps[n]['local']
        if len(r['accepted'])==2:assert r['saved']==offline[n][arm]
        assert all(a['candidate_s']<=.75 and a['verified_s']<=1 for a in r['accepted'])
        rows.append(dict(rep=rep,case=n,arm=arm,**r));save(OUT/'delivery.json',rows)
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
if __name__=='__main__':main()
