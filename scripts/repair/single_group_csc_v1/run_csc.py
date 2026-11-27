from array import array
import ctypes as ct
import hashlib
import itertools
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts/repair/single_group_lean_v1'))
from run_lean import lean, harness, read, save, digest, order_edges, v, flow
import screen
from screen import I,D,IP,DP

HERE=Path(__file__).resolve().parent
OUT=ROOT/'experiments/results/single_group_csc_v1'
LIB=ROOT/'output/independent48_source/tmp/single_group_csc_v1/assemble.dylib'
asm=ct.CDLL(str(LIB)).assemble
asm.restype=I
asm.argtypes=[IP,I,IP,I,IP,IP,IP,DP,DP]

def contiguous(typ,code,seq):
    data=array(code,seq)
    assert data.itemsize==ct.sizeof(typ)
    return (typ*len(data)).from_buffer(data)

def packed(m,edges,H):
    coeff=contiguous(D,'d',itertools.chain.from_iterable(m['coefficients']))
    offsets=list(itertools.accumulate([0]+list(map(len,m['routes']))))
    nc,nr=offsets[-1],len(edges)
    flat=contiguous(I,'i',itertools.chain.from_iterable(edges))
    assert len(flat)==5*nr and nc==len(coeff)
    starts=(I*(nc+1))()
    indices=(I*(2*nr))()
    values=(D*(2*nr))()
    lower=(D*nr)()
    status=asm(flat,nr,(I*len(offsets))(*offsets),len(offsets)-1,starts,(I*nc)(),indices,values,lower)
    assert status==0 and starts[nc]==2*nr
    ub=contiguous(D,'d',itertools.repeat(H,nc))
    for i in offsets[:-1]:ub[i]=0
    upper=contiguous(D,'d',itertools.repeat(1e20,nr))
    model=screen.new()
    try:
        screen.log(model,0)
        screen.load(model,nc,nr,starts,indices,values,(D*nc)(),ub,coeff,lower,upper)
        screen.solve(model)
        if screen.infeasible(model):return None
        assert screen.optimal(model)
        x=screen.solution(model)
        times=[round(x[k]) for k in range(nc)]
        assert all(abs(times[k]-x[k])<1e-6 and 0<=times[k]<=ub[k] for k in range(nc))
        arr=[times[a:b] for a,b in zip(offsets,offsets[1:])]
        assert all(arr[h][l]-arr[i][k]>=w for i,k,h,l,w in edges)
        sol=m['constant']+sum(c*t for c,t in zip(coeff,times))
        assert abs(sol-m['constant']-screen.objective(model))<1e-6
        return arr,sol
    finally:screen.destroy(model)

def compare(m,edges,H,expected):
    inputs=[]
    load=screen.load
    def capture(model,nc,nr,*args):
        inputs.append((nc,nr,tuple(bytes(a) for a in args)))
        return load(model,nc,nr,*args)
    with patch.object(screen,'load',capture):
        a=screen.optimize(m,edges,H)
        b=packed(m,edges,H)
    assert inputs[0]==inputs[1] and a==b and (b[1] if b else None)==expected
    nc,nr,buf=inputs[0]
    return dict(columns=nc,rows=nr,compared_bytes=sum(map(len,buf)),sha256=hashlib.sha256(b''.join(buf)).hexdigest(),constant=m['constant'],suffix_SOL=expected)

def main():
    old=harness.OUT
    winners=read(old/'winners.json')
    freeze=read(harness.OLD/'freeze.json')
    for p,h in freeze['sha256'].items():assert digest(ROOT/p)==h
    baseline=ROOT/'experiments/results/single_group_lean_v1/freeze.json'
    for p,h in read(baseline)['files'].items():assert digest(ROOT/p)==h
    assert not (OUT/'freeze.json').exists()
    paths=[Path(__file__),HERE/'assemble.c',LIB,Path(screen.__file__),Path(harness.__file__),baseline,ROOT/'experiments/protocols/single_group_csc_v1/PROTOCOL.md']
    save(OUT/'freeze.json',dict(winners=winners,files={str(p.relative_to(ROOT)):digest(p) for p in paths}))
    checks={}
    for x,ref in zip(read(ROOT/'experiments/results/order_milp_v1/oracles.json'),read(ROOT/'experiments/results/single_group_screen_v1/small.json')):
        c=x['case']
        j=dict(frames=c['frames'],delayed_agent=0,delay=x['delay'],incumbent_arrivals=x['seed']['arrivals'])
        m,groups,_,_=lean(j)
        for r in ref['rows']:
            gid=r['group']
            edges,_=order_edges(m,set(groups[gid]['members']) if gid>=0 else set())
            checks[f"{c['id']}_d{x['delay']}_g{gid}"]=compare(m,edges,x['H'],r['suffix_SOL'])
    data={};gains={};bases={}
    cases=read(ROOT/'experiments/results/delay_recovery_real_v1/events.json')['cases']
    for s,name,e,d in freeze['events']:
        label=f'{name}_s{s}_d{d}'
        if label not in winners:continue
        path=ROOT/f'experiments/results/g3_baseline_exclusion_v1/validation_validation_{name}_s{s}_n100_seed9_m10/result.txt'
        mpfile=ROOT/f'experiments/protocols/g3_baseline_exclusion_v1/inputs/{name}.map'
        case=next(c for c in cases if (c['map'],c['scenario'])==(name,s))
        assert e==case['event']
        for p,k in [(path,'result'),(mpfile,'map')]:assert digest(p)==case['original']['file_sha256'][k]
        _,trace=v.parse_result(path.read_text())
        args=data[label]=trace,v.load_map(mpfile),e,d
        with patch.object(harness,'analyze',lean):ctx=harness.prepare(args,lambda *x:None)
        j,m,groups,idx,orig,base,_,_=ctx
        gid=winners[label]
        ref=read(old/(label+'.labels.json'))
        gain=gains[label]=ref['labels'][str(gid)]
        bases[label]=base
        assert ref['baseline']==base
        edges,_=order_edges(m,set(groups[gid]['members']))
        checks[label]=compare(m,edges,j['horizon'],orig-gain)
        with patch.object(harness,'optimize',packed):assert harness.attempt(ctx,gid,lambda *x:None)==gain
    assert len(checks)==25
    save(OUT/'equivalence.json',checks)
    print('gate passed',flush=True)
    rows=[]
    original_attempt=harness.attempt
    for rep in range(7):
        names=list(winners)
        step=rep%len(names)
        for label in names[step:]+names[:step]:
            args=data[label];gid=winners[label]
            for method in (['original','packed'] if (rep+names.index(label))%2==0 else ['packed','original']):
                def measured_attempt(ctx,gid,emit):
                    load=screen.load
                    def measured_load(*args):
                        emit('assembled')
                        return load(*args)
                    def measured_opt(*args):
                        emit('assembly_start')
                        return (packed if method=='packed' else screen.optimize)(*args)
                    with patch.object(screen,'load',measured_load),patch.object(harness,'optimize',measured_opt):
                        return original_attempt(ctx,gid,emit)
                with patch.object(harness,'analyze',lean),patch.object(harness,'attempt',measured_attempt):
                    r,plan=harness.direct(args,gid,rep<6)
                assert r['base']==bases[label] and r['saved'] in (0,gains[label])
                if rep==6:assert r['saved']==gains[label]
                if r['saved'] and rep<6:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
                trace,grid,e,d=args
                suffix=[[tuple(x) for x in f] for f in plan]
                tr=trace[:e['t']+1]+suffix
                assert suffix[0]==trace[e['t']]
                assert all(tr[min(e['t']+k,len(tr)-1)][e['a']]==trace[e['t']][e['a']] for k in range(d+1))
                assert all([p for p,_ in flow.geometry.visits(suffix,i)]==[p for p,_ in flow.geometry.visits(trace[e['t']:],i)] for i in range(len(suffix[0])))
                assert v.validate_path(grid,trace[0],trace[-1],tr)['sum_of_loss']==r['base']-r['saved']
                r.update(case=label,gid=gid,method=method,rep=rep+1,limited=rep<6)
                rows.append(r)
                save(OUT/f'{label}.{method}.r{rep+1}.plan.json',plan)
        save(OUT/'delivery.json',rows)
        print('round',rep+1,flush=True)
    for p,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/p)==h

if __name__=='__main__':main()
