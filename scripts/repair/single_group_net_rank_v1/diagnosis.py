from pathlib import Path
import multiprocessing as mp
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_replication_v1'))
from replicate import auto,read,save,v,digest
OLD=ROOT/'experiments/results/single_group_replication_v1'
OUT=ROOT/'experiments/results/single_group_net_rank_v1'
PROTO=ROOT/'experiments/protocols/single_group_net_rank_v1'
H=auto.harness

def args_for(c):
    _,trace=v.parse_result((ROOT/c['source']).read_text())
    grid=v.load_map(ROOT/f"experiments/protocols/{c.get('inputs','g2_suo_margin_v1')}/inputs/{c['map']}.map")
    return trace,grid,c['event'],c['delay']

def agent_costs(m,arr):
    return [sum(b-a if p!=r[-1] else 1 for a,b,p in zip(ts,ts[1:],r)) for ts,r in zip(arr,m['routes'])]

def examine(item):
    name,c=item
    old=read(OLD/(name+'.quality.json'))
    with patch.object(H,'analyze',auto.lean):
        j,m,groups,idx,orig,base,_,_=H.prepare(args_for(c),lambda *x:None)
    before=agent_costs(m,j['incumbent_arrivals'])
    assert sum(before)==orig
    rows=[]
    for pos,g in enumerate(old['orders']['positive'],1):
        val=old['labels'][str(g)]
        i,h=groups[g]['agents']
        row=dict(gid=g,rank=pos,exact_gain=val,yielder=i,beneficiary=h)
        if val is not None:
            edges,_=H.order_edges(m,set(groups[g]['members']))
            arr,sol=auto.packed(m,edges,j['horizon'])
            assert orig-sol==val
            after=agent_costs(m,arr)
            changes=[a-b for a,b in zip(before,after)]
            assert sum(after)==sol and sum(changes)==val
            row.update(less=sum(max(0,x) for x in changes),more=sum(max(0,-x) for x in changes),
                       n_less=sum(x>0 for x in changes),n_more=sum(x<0 for x in changes),
                       yielder_gain=changes[i],beneficiary_gain=changes[h],
                       per_agent={k:x for k,x in enumerate(changes) if x})
        rows.append(row)
    save(OUT/(name+'.diagnosis.json'),rows)
    print(name,len(rows),flush=True)

def main():
    fp=OUT/'diagnostic_freeze.json'
    assert not fp.exists()
    cases=read(OLD/'freeze.json')['cases']
    paths=[Path(__file__),PROTO/'DIAGNOSIS.md']+[OLD/(k+'.quality.json') for k,c in cases.items() if c['map'].startswith('room')]
    save(fp,{str(p.relative_to(ROOT)):digest(p) for p in paths})
    with mp.get_context('fork').Pool(2) as pool:pool.map(examine,[(k,c) for k,c in cases.items() if c['map'].startswith('room')])
    rows=[x for p in sorted(OUT.glob('*.diagnosis.json')) for x in read(p)]
    for k in [1,3,100000]:
        sub=[x for x in rows if x['rank']<=k]; feas=[x for x in sub if x['exact_gain'] is not None]
        print(k,len(sub),len(feas),sum(x['exact_gain']>0 for x in feas),sum(x['less'] for x in feas),sum(x['more'] for x in feas))
if __name__=='__main__':main()
