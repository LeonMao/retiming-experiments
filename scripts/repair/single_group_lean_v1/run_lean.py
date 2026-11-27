from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_coverage_v1'))
import coverage as harness
from coverage import digest, read, save, v, flow, order_edges
from static_model import model, implication_scc
from screen import optimize

OUT=ROOT/'experiments/results/single_group_lean_v1'
PROTO=ROOT/'experiments/protocols/single_group_lean_v1/PROTOCOL.md'

def lean(j):
    m=model(j)
    buckets=defaultdict(dict)
    arr=j['incumbent_arrivals']
    directions={}
    for c in m['choices']:
        i,s,h,t,_=c['forward']
        def holds(edge):
            a,k,b,l,w=edge
            return arr[b][l]>=arr[a][k]+w
        forward=holds(c['forward'])
        assert forward!=holds(c['reverse'])
        if c['kind']=='cell':
            bucket=buckets[i,h]
            assert (s,t) not in bucket
            bucket[s,t]=c['id']
            directions[c['id']]=forward
    groups=[]
    for (i,h),edges in buckets.items():
        components,_=implication_scc(edges)
        for component in components:
            members=[edges[e] for e in component]
            assert len({directions[g] for g in members})==1
            groups.append(dict(agents=[i,h],members=members,local_edges=component))
    groups.sort(key=lambda g:min(g['members']))
    assert sorted(i for g in groups for i in g['members'])==sorted(directions)
    return m,groups,None,None

def gate(j,m,groups,ids,expected=None):
    new,other,_,_=lean(j)
    assert new==m and other==groups
    for gid in ids:
        def edges_for(data,gs):
            return order_edges(data,set(gs[gid]['members']) if gid>=0 else set())[0]
        edges=edges_for(new,other)
        assert edges==edges_for(m,groups)
        if expected is not None:
            answer=optimize(new,edges,j['horizon'])
            assert (answer[1] if answer else None)==expected[gid]
    return dict(groups=len(groups),cell_choices=sum(len(g['members']) for g in groups),
                swap_guards=sum(c['kind']=='swap_guard' for c in m['choices']),explicit_edge_checks=len(ids))

def main():
    assert not (OUT/'freeze.json').exists()
    old=harness.OUT
    winners=read(old/'winners.json')
    quality={name:read(old/(name+'.labels.json')) for name in winners}
    freeze=read(harness.OLD/'freeze.json')
    for path,sha in freeze['sha256'].items():assert digest(ROOT/path)==sha
    paths=[Path(__file__),PROTO,Path(harness.__file__),Path(sys.modules['static_model'].__file__),old/'winners.json']
    save(OUT/'freeze.json',dict(winners=winners,files={str(p.relative_to(ROOT)):digest(p) for p in paths}))
    checks={}
    for x,ref in zip(read(ROOT/'experiments/results/order_milp_v1/oracles.json'),read(ROOT/'experiments/results/single_group_screen_v1/small.json')):
        c=x['case']
        j=dict(frames=c['frames'],delayed_agent=0,delay=x['delay'],horizon=x['H'],incumbent_arrivals=x['seed']['arrivals'])
        m,groups,_,_=harness.analyze(j)
        expected={r['group']:r['suffix_SOL'] for r in ref['rows']}
        checks[f"small_{c['id']}_{x['delay']}"]=gate(j,m,groups,list(expected),expected)
    data={}
    cases=read(ROOT/'experiments/results/delay_recovery_real_v1/events.json')['cases']
    for s,name,e,d in freeze['events']:
        label=f'{name}_s{s}_d{d}'
        path=ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s{s}_n100_seed9_m10/result.txt'
        mpfile=ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map'
        case=next(c for c in cases if (c['map'],c['scenario'])==(name,s))
        assert e==case['event']
        for p,k in [(path,'result'),(mpfile,'map')]:assert digest(p)==case['original']['file_sha256'][k]
        _,trace=v.parse_result(path.read_text())
        args=trace,v.load_map(mpfile),e,d
        j,m,groups,*_=harness.prepare(args,lambda *x:None)
        ids=[-1]+([winners[label]] if label in winners else [])
        checks[label]=gate(j,m,groups,ids)
        if label in winners:data[label]=args
    assert len(checks)==26 and len(data)==5
    save(OUT/'equivalence.json',checks)
    print('equivalence gate passed',flush=True)
    original_prepare=harness.prepare
    original_analyze=harness.analyze
    rows=[]
    for rep in range(4):
        names=list(winners)
        for label in names[rep:]+names[:rep]:
            gid=winners[label]
            args=data[label]
            methods=['original','lean'] if (rep+names.index(label))%2==0 else ['lean','original']
            for method in methods:
                def measured_prepare(args,emit):
                    def measured_group(j):
                        emit('group_start')
                        result=(lean if method=='lean' else original_analyze)(j)
                        emit('group_end')
                        return result
                    with patch.object(harness,'analyze',measured_group):
                        return original_prepare(args,emit)
                with patch.object(harness,'prepare',measured_prepare):
                    r,plan=harness.direct(args,gid,rep<3)
                gain=quality[label]['labels'][str(gid)]
                assert r['base']==quality[label]['baseline'] and r['saved'] in (0,gain)
                stages=r['stages']
                if rep==3:assert r['saved']==gain
                if rep<3 and r['saved']:assert stages['candidate']<=.75 and stages['verified']<=1
                trace,grid,e,d=args
                suffix=[[tuple(x) for x in f] for f in plan]
                tr=trace[:e['t']+1]+suffix
                assert suffix[0]==trace[e['t']]
                assert all(tr[min(e['t']+k,len(tr)-1)][e['a']]==trace[e['t']][e['a']] for k in range(d+1))
                assert all([p for p,_ in flow.geometry.visits(suffix,i)]==[p for p,_ in flow.geometry.visits(trace[e['t']:],i)] for i in range(len(suffix[0])))
                assert v.validate_path(grid,trace[0],trace[-1],tr)['sum_of_loss']==r['base']-r['saved']
                r.update(case=label,gid=gid,method=method,rep=rep+1,limited=rep<3)
                rows.append(r)
                save(OUT/f'{label}.{method}.r{rep+1}.plan.json',plan)
        save(OUT/'delivery.json',rows)
        print('round',rep+1,'complete',flush=True)
    for name,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/name)==h

if __name__=='__main__':main()
