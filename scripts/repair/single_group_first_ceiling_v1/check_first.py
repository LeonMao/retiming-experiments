from pathlib import Path
from time import perf_counter
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_boundary_live_v1'))
import live
from live import ROOT, INPUT, MAP, H, auto, digest, fp, patch, read, rule, save, v

OLD=live.OLD.parent/'single_group_boundary_blind24_v1'
OUT=OLD.parent/HERE.name

def prepare(n,case):
    path=OLD/(n+'.txt')
    assert digest(path)==case['sha']
    _,trace=v.parse_result(path.read_text())
    assert fp(trace)==case['trace'] and auto.event(trace)==case['event']
    args=trace,v.load_map(INPUT/(MAP+'.map')),case['event'],10
    with patch.object(H,'analyze',auto.lean):
        return H.prepare(args,lambda *x:None)

def check_ceiling(ctx,a):
    j,m,groups,index,orig,base,checked,grid=ctx
    gid=rule.selection(ctx,'new')[0]
    assert gid==a['top'][0] and base==a['base']
    size={}
    local=live.compact(ctx,gid,lambda *x:None,size)
    assert local==a['first']
    edges,_=H.order_edges(m,set(groups[gid]['members']))
    arr,obj=auto.packed(m,edges,j['horizon'])
    assert all(arr[h][b]>=arr[i][k]+w for i,k,h,b,w in edges)
    plan=live.witness(m,arr)
    H.validate(j,plan,grid)
    assert plan['objective']==obj and checked(plan['frames'])==base-(orig-obj)
    gain=int(orig-obj)
    assert gain==orig-obj and gain>=local
    return dict(gid=gid,base=base,local=local,full=gain,gap=gain-local,size=size)

def expand_positive(ctx,row,expand):
    times={}
    def emit(tag,*msg):
        times[tag]=perf_counter()
    stats={}
    start=perf_counter()
    gain=expand(ctx,row['gid'],emit,stats)
    end=perf_counter()
    assert 'local_tie' in times and row['local']<=gain<=row['full']
    return dict(gain=gain,additional=gain-row['local'],seeds=len(stats.get('seeds',[])),
                extra_nodes=len(stats.get('extra',[])),resolved='resolved' in times,
                extra_ms=1000*(end-times['local_tie']),local_ms=1000*(times['local_tie']-start))

def positive_adapter():
    # Compile an offline copy with only its eligibility predicate changed.
    # Keeping "gain" intact also preserves the incumbent on every early return.
    import inspect
    source=inspect.getsource(live.expanded)
    guard='if gain != 0:'
    assert source.count(guard)==1
    env=vars(live).copy()
    exec(compile(source.replace(guard,'if gain is None or gain <= 0:'),'<offline positive-first>', 'exec'),env)
    return env['expanded']

def main():
    cases=read(OLD/'cases.json')
    ref=read(OLD/'audit.json')
    names=[n for n,a in ref.items() if (a['first'] or 0)>0]
    assert len(names)==19
    previous=read(OLD.parent/'single_group_warm24_v1/freeze.json')['hashes']
    assert all(digest(ROOT/f)==h for f,h in previous.items())
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',Path(auto.packed.__code__.co_filename),OLD/'audit.json',*(OLD/(n+'.txt') for n in names)]
    hashes=previous|{str(p.relative_to(ROOT)):digest(p) for p in files}
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(cases=names,hashes=hashes))
    upper={}
    for n in names:
        upper[n]=check_ceiling(prepare(n,cases[n]),ref[n])
    save(OUT/'ceilings.json',upper)
    sealed=digest(OUT/'ceilings.json')
    eligible=[n for n in names if upper[n]['gap']>0]
    print('gaps',[(n,upper[n]['gap']) for n in eligible],flush=True)
    results={}
    if len(eligible)>=2:
        expand=positive_adapter()
        for n in eligible:
            results[n]=expand_positive(prepare(n,cases[n]),upper[n],expand)
    save(OUT/'expansion.json',results)
    assert digest(OUT/'ceilings.json')==sealed and all(digest(ROOT/f)==h for f,h in hashes.items())
    print(results)
if __name__=='__main__':main()
