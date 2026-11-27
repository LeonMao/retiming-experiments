from collections import deque
from contextlib import ExitStack,contextmanager
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_fallback_clock_v1'))
from fallback import H,patch

def distances(grid,goal,starts):
    pending=set(starts)
    queue=deque([goal])
    seen={goal:0}
    while queue and pending:
        p=queue.popleft()
        pending.discard(p)
        if not pending:break
        x,y=p
        for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            a,b=q
            if 0<=b<len(grid) and 0<=a<len(grid[0]) and grid[b][a] in '.G' and q not in seen:
                seen[q]=seen[p]+1
                queue.append(q)
    return {p:seen[p] for p in starts if p in seen}

def resolver(args,original):
    trace,grid,event,_=args
    endpoints={g:(a,b) for a,b,g in zip(trace[0],trace[event['t']],trace[-1])}
    cache={}
    def query(current,start,goal):
        if current is grid and goal in endpoints and start in endpoints[goal]:
            if goal not in cache:
                cache[goal]=distances(grid,goal,endpoints[goal])
            if start in cache[goal]:return cache[goal][start]
        return original(current,start,goal)
    return query

@contextmanager
def enabled(args):
    with ExitStack() as s:
        # One cache across the independent validators, scoped to this input.
        fn=resolver(args,H.v.shortest_distance)
        for mod in {H.v,H.flow.geometry.v,H.validate.__globals__['v']}:
            old=mod.shortest_distance
            def lookup(grid,start,goal,old=old,mod=mod):
                try:return fn(grid,start,goal)
                except H.v.ValidationError as e:raise mod.ValidationError(e.code,str(e)) from e
            s.enter_context(patch.object(mod,'shortest_distance',lookup))
        yield
