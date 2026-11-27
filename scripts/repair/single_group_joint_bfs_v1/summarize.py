from collections import Counter
from pathlib import Path
from statistics import median
import json
OUT=Path(__file__).resolve().parents[2]/'results'/'single_group_joint_bfs_v1'
def read(f):return json.loads((OUT/f).read_text())
def values(r):
    s=r['stages'];d=r['detail'];w=r['wall']
    vals={k:s[k] for k in ('fallback','ready','release','selected','candidate','verified') if k in s}
    if 'ready' in s and 'release' in s:vals['gate_wait']=s['release']-s['ready']
    if 'candidate' in s and 'verified' in s:vals['acceptance']=s['verified']-s['candidate']
    if all(d[k][0] and d[k][1] for k in ('suffix_bfs','full_bfs')):
        vals['baseline_BFS']=sum(d[k][1]-d[k][0] for k in ('suffix_bfs','full_bfs'))
    return vals
def group(pairs):
    counts=Counter()
    gains={p:0 for p in ('original','joint')}
    deltas={}
    for a,b in pairs:
        assert a['case']==b['case'] and a['method']==b['method'] and a['gate']==b['gate'] and a['rep']==b['rep']
        counts['both' if a['saved'] and b['saved'] else 'original_only' if a['saved'] else 'joint_only' if b['saved'] else 'neither']+=1
        for r in (a,b):gains[r['policy']]+=r['saved'] or 0
        va,vb=values(a),values(b)
        for k in va.keys()&vb.keys():deltas.setdefault(k,[]).append(1000*(va[k]-vb[k]))
    return dict(pairs=len(pairs),hits=dict(counts),SOL=gains,earlier_ms={k:dict(n=len(v),median=round(median(v),2),min=round(min(v),2),max=round(max(v),2)) for k,v in deltas.items()})
def summarize(rows,order):
    assert [{k:r[k] for k in spec} for r,spec in zip(rows,order)]==order and len(rows)==len(order)
    pairs=[]
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['policy']!=b['policy']
        pairs.append((a,b) if a['policy']=='original' else (b,a))
    groups={}
    for a,b in pairs:
        groups.setdefault((a['case'],a['method']),[]).append((a,b))
    results={n+'/'+m:group(items) for (n,m),items in groups.items()}
    hard=[(a,b) for a,b in pairs if a['method']=='compact' and ('_s10_' in a['case'] or '_s1_' in a['case'] and a.get('gate_index')==1)]
    misses=[dict(case=r['case'],policy=r['policy'],rep=r['rep'],method=r['method'],gate=r['gate'],saved=r['saved'],last=list(r['wall'])[-1]) for r in rows if not r['saved']]
    return dict(overall=group(pairs),events=results,hard=group(hard),misses=misses,valid_fallbacks=sum(r['base'] is not None for r in rows))
if __name__=='__main__':
    for src,design,out in [('delivery.json','freeze.json','summary.json'),('natural.json','natural_design.json','natural_summary.json')]:
        if (OUT/src).exists():
            result=summarize(read(src),read(design)['order'])
            (OUT/out).write_text(json.dumps(result,indent=2)+'\n')
            print(src,result['overall'],result['hard']['hits'])
            for n,r in result['events'].items():print(n,r['hits'],r['SOL'])
