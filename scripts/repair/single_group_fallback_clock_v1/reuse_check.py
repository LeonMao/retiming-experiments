"""Post-run equivalence audit. Start with an empty distance cache for each event/method."""
from contextlib import ExitStack
from fallback import H,ROOT,OUT,OLD,prev,read,save,args_for,patch,auto,api

def inspect(args,gid,method,cached):
    metrics=[];cache={};phase='fallback';counts={}
    grid_key=tuple(args[1])
    def wrap_distance(original):
        def query(grid,start,goal):
            assert grid is args[1]
            key=(grid_key,start,goal)
            hits=counts.setdefault(phase,[0,0])
            if cached and key in cache:
                hits[0]+=1
                return cache[key]
            hits[1]+=1
            val=original(grid,start,goal)
            if cached:cache[key]=val
            return val
        return query
    def wrap_validate(original):
        def validate(*values):
            result=original(*values)
            metrics.append(result)
            return result
        return validate
    frames=[]
    def emit(tag,*values):
        if tag=='fallback':frames.append(values[1])
        if tag=='candidate':frames.append(values[0])
    with ExitStack() as stack:
        modules={H.v,H.flow.geometry.v,H.validate.__globals__['v']}
        for v in modules:
            stack.enter_context(patch.object(v,'shortest_distance',wrap_distance(v.shortest_distance)))
            stack.enter_context(patch.object(v,'validate_path',wrap_validate(v.validate_path)))
        stack.enter_context(patch.object(H,'analyze',auto.lean))
        ctx=H.prepare(args,emit)
        phase='candidate'
        assert api['api']['rule'].selection(ctx,'new')[0]==gid
        gain=prev.METHODS[method](ctx,gid,emit)
    auto.verify(args,frames[-1],ctx[5]-max(0,gain or 0))
    return (metrics,frames,gain),counts

def main():
    design=read(OUT/'freeze.json')
    assert len(read(OUT/'delivery.json'))==len(design['order'])
    cases=read(OLD/'rule_freeze.json')['cases'];rows=[]
    for n,t in design['targets'].items():
        args=args_for(cases[n])
        for m in ('compact','fast'):
            oracle,_=inspect(args,t['gid'],m,False)
            observed,counts=inspect(args,t['gid'],m,True)
            assert oracle==observed
            rows.append(dict(case=n,method=m,gain=observed[-1],identical_metric_sets=len(oracle[0]),identical_plans=len(oracle[1]),counts_hits_misses=counts))
    save(OUT/'reuse.json',rows)
if __name__=='__main__':main()
