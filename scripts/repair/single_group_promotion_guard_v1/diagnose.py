from pathlib import Path
import sys
from itertools import chain
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_trigger24_v1'))
from blind import OUT as OLD,INPUT,MAP,H,rule,v,auto,patch,read,save,digest,METHODS,ROOT,fp
from diagnosis import agent_costs
from compact import WitnessFilter,witness
OUT=OLD.parent/HERE.name
def split(index,flat):
    return [flat[a:b] for a,b in zip(index.offset,index.offset[1:])]
def changes(m,old,new):
    diff=[a-b for a,b in zip(agent_costs(m,old),agent_costs(m,new))]
    return dict(less=sum(max(0,x) for x in diff),more=sum(max(0,-x) for x in diff),net=sum(diff),vehicles={i:x for i,x in enumerate(diff) if x})
def context(n,c):
    p=OLD/(n+'.txt')
    assert digest(p)==c['sha']
    _,tr=v.parse_result(p.read_text())
    assert fp(tr)==c['trace'] and auto.event(tr)==c['event']
    args=(tr,v.load_map(INPUT/(MAP+'.map')),c['event'],10)
    with patch.object(H,'analyze',auto.lean):ctx=H.prepare(args,lambda *x:None)
    assert ctx[5]==c['base']
    return ctx
def examine(ctx,g,refpred,refexact):
    j,m,groups,idx,orig,base,checked,grid=ctx
    edges,_=H.order_edges(m,set(groups[g]['members']))
    initial=j['incumbent_arrivals']
    earliest=split(idx,idx.earliest)
    sim=WitnessFilter(idx).schedule(edges)
    anchor=WitnessFilter(idx)
    anchor.earliest=list(chain.from_iterable(initial))
    anchored=anchor.schedule(edges)
    row=dict(agents=groups[g]['agents'],pred=None,exact=None,anchored=None)
    if sim is not None:
        row['pred']=changes(m,earliest,sim)
        row['baseline_gap']=changes(m,earliest,initial)
        row['agents_detail']={}
        for i in set(groups[g]['agents'])|set(row['pred']['vehicles']):
            row['agents_detail'][i]=dict(old_pred=agent_costs(m,earliest)[i],after_pred=agent_costs(m,sim)[i],baseline=agent_costs(m,initial)[i])
    assert (None if sim is None else row['pred']['net'])==refpred
    if anchored is not None:row['anchored']=changes(m,initial,anchored)
    captured=[]
    def record_validate(j,plan,grid):
        captured.append(plan['arrivals'])
        return validate(j,plan,grid)
    validate=H.validate
    with patch.object(H,'validate',record_validate):
        gain=METHODS['compact'](ctx,g,lambda *x:None,{})
    assert gain==refexact and bool(captured)==(gain is not None)
    if captured:
        exact=captured[0]
        row['exact']=changes(m,initial,exact)
        for i,d in row['agents_detail'].items():d['after_exact']=agent_costs(m,exact)[i]
        assert row['exact']['net']==gain
    return row
def main():
    res={}
    for n,c in read(OLD/'cases.json').items():
        if c.get('skip'):continue
        ctx=context(n,c)
        top=rule.selection(ctx,'new')[:8];assert top==c['top']
        ids=list(dict.fromkeys([top[1],c['second']]))
        pred=rule.estimates(ctx,ids,True)
        res[n]={g:examine(ctx,g,pred[g],c['gains'][str(g)]) for g in ids}
    save(OUT/'decomposition.json',res)
    for n in ('s4_b2','s2_b2','s10_b2'):
        for g,r in res[n].items():print(n,g,{k:r[k] for k in ('agents','pred','anchored','exact','agents_detail') if k in r})
if __name__=='__main__':main()
