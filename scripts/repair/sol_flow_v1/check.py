"""Independent model rebuild, integer primal/dual certificate, physical paths."""
import importlib.util
import json
from pathlib import Path
import subprocess
import time
from collections import Counter

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/results/sol_flow_v1'
spec=importlib.util.spec_from_file_location('geometry',ROOT/'scripts/repair/release_time_ablation_v1/check.py')
geometry=importlib.util.module_from_spec(spec);spec.loader.exec_module(geometry)
v=geometry.v


def certificate(j,result,grid):
    old=[[tuple(p) for p in f] for f in j['frames']]
    paths=[geometry.visits(old,i) for i in range(len(old[0]))]
    ids=[];resources={};count=1
    for i,p in enumerate(paths):
        rr=[]
        for k,(xy,t) in enumerate(p):
            rr.append(count);count+=1;resources.setdefault(xy,[]).append((t,i,k))
        ids.append(rr)
    coefficients=[0]*count;edges=[];constant=0
    for i,p in enumerate(paths):
        edges.extend([(0,ids[i][0],0),(ids[i][0],0,0)])
        for k in range(len(p)-1):
            u,w=ids[i][k:k+2];edges.append((u,w,1))
            if p[k][0]!=p[-1][0]:coefficients[u]-=1;coefficients[w]+=1
            else:constant+=1
    for visits in resources.values():
        visits.sort()
        for (_,i,k),(_,h,l) in zip(visits,visits[1:]):edges.append((ids[i][k+1],ids[h][l],0))
    a=j['delayed_agent']
    if len(ids[a])>1:edges.append((0,ids[a][1],j['delay']+1))
    assert Counter(edges)==Counter(map(tuple,result['constraints'])), 'constraint multiset differs'
    # A flow is indexed by the solver's edges; the independently rebuilt
    # multiset above establishes that it is exactly the required model.
    edges=[tuple(e) for e in result['constraints']]
    assert coefficients==result['coefficients'] and constant==result['constant']
    ts=result['times'];flows=result['flows']
    assert len(ts)==count and len(flows)==len(edges)
    assert all(type(t) is int and t>=0 for t in ts) and ts[0]==0
    assert all(type(f) is int and f>=0 for f in flows)
    balance=[0]*count;dual=constant
    for (u,w,l),f in zip(edges,flows):
        assert ts[w]-ts[u]>=l
        if f:assert ts[w]-ts[u]==l
        balance[w]+=f;balance[u]-=f;dual+=l*f
    assert balance==coefficients, 'dual flow balance violated'
    primal=constant+sum(c*t for c,t in zip(coefficients,ts))
    assert primal==dual==result['objective_SOL']==result['dual_SOL']
    assert result['arrivals']==[[ts[k] for k in rr] for rr in ids]
    metrics,lags=geometry.check(old,result['frames'],grid,a,j['delay'],False)
    for i,rr in enumerate(ids):
        assert [t for xy,t in geometry.visits(result['frames'],i)]==[ts[k] for k in rr]
    assert metrics['sum_of_loss']==primal
    return metrics,{'primal_SOL':primal,'dual_SOL':dual,'integer_times':True,
        'variables':count,'constraints':len(edges),'certificate_passed':True}


def run(j,name,grid,timeout=5):
    dest=OUT/'calls'/name;dest.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    data=json.dumps(j);(dest/'input.json').write_text(data+'\n')
    try:
        p=subprocess.run([str(ROOT/'output/independent48_source/tmp/sol_flow_v1/adapter')],input=data,text=True,capture_output=True,timeout=timeout)
        row={'name':name,'returncode':p.returncode,'process_wall_s':time.perf_counter()-begin,'status':'failed'}
        (dest/'stdout.json').write_text(p.stdout);(dest/'stderr.txt').write_text(p.stderr)
        if p.returncode==0:
            row['result']=json.loads(p.stdout)
            row['metrics'],row['certificate']=certificate(j,row['result'],grid)
            row['status']='valid_optimal'
    except subprocess.TimeoutExpired as e:
        row={'name':name,'status':'timeout'}
        (dest/'stdout.json').write_bytes(e.stdout or b'');(dest/'stderr.txt').write_bytes(e.stderr or b'')
    except Exception as e:row={'name':name,'status':'validation_error','error':repr(e)}
    row['verified_wall_s']=time.perf_counter()-begin
    (dest/'record.json').write_text(json.dumps(row,indent=2)+'\n');return row


def main():
    assert not (OUT/'small.json').exists()
    cases=json.loads((ROOT/'experiments/protocols/sol_timing_reference_v1/freeze.json').read_text())['cases']
    expected=json.loads((ROOT/'experiments/results/sol_timing_reference_v1/ledger.json').read_text())
    rows=[]
    for c in cases:
        for d in c['delays']:
            row=run({'frames':c['frames'],'delayed_agent':0,'delay':d},f"small_{c['id']}_d{d}",geometry.grid_of(c['free_vertices']))
            gold=next(r['exact']['SOL'] for r in expected if r['case']==c['id'] and r['delay']==d)
            row['expected_SOL']=gold;rows.append(row)
            (OUT/'small.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(row['name'],row['status'],row.get('metrics'),flush=True)
            if row['status']!='valid_optimal' or row['metrics']['sum_of_loss']!=gold:
                raise RuntimeError('Stop and diagnose without replacing input')
    assert len(rows)==12


if __name__=='__main__':main()
