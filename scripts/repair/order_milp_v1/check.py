import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'experiments/results/order_milp_v1'
spec=importlib.util.spec_from_file_location('flow_check',ROOT/'scripts/repair/sol_flow_v1/check.py')
flow=importlib.util.module_from_spec(spec);spec.loader.exec_module(flow)
v=flow.v


def validate(j,result,grid):
    frames=[[tuple(p) for p in f] for f in result['frames']]
    original=[[tuple(p) for p in f] for f in j['frames']]
    metrics=v.validate_path(grid,original[0],original[-1],frames)
    assert len(frames)-1<=j['horizon']
    a=j['delayed_agent'];d=j['delay']
    assert all(frames[min(t,len(frames)-1)][a]==original[0][a] for t in range(d+1))
    for i in range(len(original[0])):
        before=flow.geometry.visits(original,i);after=flow.geometry.visits(frames,i)
        assert [p for p,t in before]==[p for p,t in after],'Spatial visits changed'
        assert result['arrivals'][i]==[t for p,t in after]
    assert abs(metrics['sum_of_loss']-result['objective'])<1e-5
    return metrics


def run(j,name,grid,timeout,engine='python'):
    pth=OUT/'calls'/name;pth.mkdir(parents=True,exist_ok=False);begin=time.perf_counter()
    data=json.dumps(j);(pth/'input.json').write_text(data+'\n')
    try:
        command=([sys.executable,str(ROOT/'scripts/repair/order_milp_v1/adapter.py')] if engine=='python' else
            [str(ROOT/'output/independent48_source/tmp/order_milp_v1/native'),str(ROOT/'output/independent48_source/tmp/order_milp_v1/deps/mip/libraries/cbc-c-darwin-x86-64.dylib')])
        p=subprocess.run(command,
            input=data,text=True,capture_output=True,timeout=timeout)
        (pth/'stdout.txt').write_text(p.stdout);(pth/'stderr.txt').write_text(p.stderr)
        row={'name':name,'returncode':p.returncode,'process_wall_s':time.perf_counter()-begin,'status':'failed'}
        found=[s[8:] for s in p.stdout.splitlines() if s.startswith('@result ')]
        if p.returncode==0 and len(found)==1:
            result=json.loads(found[0]);row['result']=result;row['status']='no_candidate'
            if result['found']:
                row['metrics']=validate(j,result,grid);row['status']='valid'
    except subprocess.TimeoutExpired as e:
        row={'name':name,'status':'hard_timeout'}
        (pth/'stdout.txt').write_bytes(e.stdout or b'');(pth/'stderr.txt').write_bytes(e.stderr or b'')
    except Exception as e:row={'name':name,'status':'validation_error','error':repr(e)}
    row['verified_wall_s']=time.perf_counter()-begin
    (pth/'record.json').write_text(json.dumps(row,indent=2)+'\n');return row
