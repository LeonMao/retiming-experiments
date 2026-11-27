"""Independent geometry, timing, route and passing-order validation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/results/release_time_ablation_v1'
spec=importlib.util.spec_from_file_location('v',ROOT/'scripts/repair/validate_solution.py')
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)


def visits(frames,i):
    out=[]
    for t,f in enumerate(frames):
        if not out or out[-1][0]!=f[i]: out.append((f[i],t))
    return out


def check(original,new,grid,a,d,preserve_release):
    original=[[tuple(p) for p in f] for f in original]
    new=[[tuple(p) for p in f] for f in new]
    metrics=v.validate_path(grid,original[0],original[-1],new)
    assert all(new[min(t,len(new)-1)][a]==original[0][a] for t in range(d+1))
    if d==0 and preserve_release: assert new==original, 'No-fault replay must match all frames'
    cells={}; maxlag=[]; old_visits=[]; new_visits=[]
    for i in range(len(original[0])):
        old=visits(original,i); after=visits(new,i)
        old_visits.append(old); new_visits.append(after)
        assert [p for p,t in old]==[p for p,t in after], 'Spatial route changed'
        if preserve_release:
            assert all(ta>=tb for (_,ta),(_,tb) in zip(after,old)), 'Moved before original release'
        maxlag.append(max(ta-tb for (_,ta),(_,tb) in zip(after,old)))
        for k,(p,t) in enumerate(old): cells.setdefault(p,[]).append((t,i,k))
    for entries in cells.values():
        entries.sort()
        for (_,i,k),(_,j,l) in zip(entries,entries[1:]):
            oldi=old_visits[i]; oldj=old_visits[j]
            assert k+1<len(oldi) and oldi[k+1][1]<=oldj[l][1], 'Input overlap/goal occupancy'
            left=new_visits[i]; right=new_visits[j]
            assert left[k+1][1]<=right[l][1], 'Original visit order not preserved'
    return metrics,maxlag


def grid_of(points):
    free=set(map(tuple,points));w=1+max(p[0] for p in free);h=1+max(p[1] for p in free)
    return [''.join('.' if (x,y) in free else '@' for x in range(w)) for y in range(h)]


def run(j,name,grid,timeout=1.0):
    target=OUT/'calls'/name; target.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter()
    text=json.dumps(j);(target/'input.json').write_text(text+'\n')
    try:
        p=subprocess.run([str(ROOT/'output/independent48_source/tmp/release_time_ablation_v1/adapter')],input=text,text=True,
            capture_output=True,timeout=timeout)
        row={'name':name,'process_wall_s':time.perf_counter()-begin,'returncode':p.returncode,'status':'failed'}
        (target/'stdout.json').write_text(p.stdout);(target/'stderr.txt').write_text(p.stderr)
        if p.returncode==0:
            row['result']=json.loads(p.stdout)
            assert row['result']['preserve_release']==j['preserve_release']
            row['metrics'],lags=check(j['frames'],row['result']['frames'],grid,j['delayed_agent'],j['delay'],j['preserve_release'])
            assert lags==row['result']['max_visit_lag']
            row['status']='valid';row['affected_robots']=sum(x>0 for x in lags)
            row['max_visit_lag']=max(lags)
        row['verified_wall_s']=time.perf_counter()-begin
    except subprocess.TimeoutExpired as e:
        row={'name':name,'status':'timeout','verified_wall_s':time.perf_counter()-begin}
        (target/'stdout.json').write_bytes(e.stdout or b'');(target/'stderr.txt').write_bytes(e.stderr or b'')
    except Exception as e:
        row={'name':name,'status':'validation_error','error':repr(e),'verified_wall_s':time.perf_counter()-begin}
    (target/'record.json').write_text(json.dumps(row,indent=2)+'\n')
    return row


def main():
    frozen=json.loads((ROOT/'experiments/protocols/release_time_ablation_v1/small.json').read_text())
    rows=[]
    for case in frozen['cases']:
        grid=grid_of(case['free_vertices'])
        old=[[tuple(p) for p in f] for f in case['frames']]
        v.validate_path(grid,old[0],old[-1],old)
        for d in case['delays']:
            for keep in (True,False):
                mode='keep' if keep else 'free'
                j={'frames':case['frames'],'delayed_agent':0,'delay':d,'preserve_release':keep}
                row=run(j,case['id']+'_d'+str(d)+'_'+mode,grid)
                row['expected_SOL']=case.get('expected_by_mode',{}).get(mode,{}).get(str(d))
                if row['expected_SOL'] is not None and row['status']=='valid':
                    assert row['metrics']['sum_of_loss']==row['expected_SOL'], (row['metrics'],row['expected_SOL'])
                if keep and case['id']!='redundant_waits' and row['status']=='valid':
                    prior=json.loads((ROOT/'experiments/results/delay_propagation_v1/calls'/f"{case['id']}_d{d}"/'stdout.json').read_text())
                    assert prior['frames']==row['result']['frames']
                rows.append(row);(OUT/'small.json').write_text(json.dumps(rows,indent=2)+'\n')
                print(row['name'],row['status'],row.get('metrics'),flush=True)
                if row['status']!='valid':raise RuntimeError('Stop and diagnose')


if __name__=='__main__':main()
