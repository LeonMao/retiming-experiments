from pathlib import Path
import sys,inspect
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'single_group_goal_gate_live_v1'))
from gate import original
fn=original.live.solve
screen=fn.__globals__['screen']
setmethod=screen.bind('setLPmethod',None,screen.P,screen.I)
source=inspect.getsource(fn).replace('screen.solve(model)','setmethod(model,1);screen.solve(model)')
env=fn.__globals__.copy();env['setmethod']=setmethod
exec(source,env)
raw=env['solve_inside']
def solve(index,edges,baseline,coeff,nodes):
    x,nr=raw(index,edges,baseline,coeff,nodes)
    free=set(nodes)
    assert all(index.lo[k]<=t<=index.hi[k] for k,t in enumerate(x))
    assert all(x[k]==baseline[k] for k in range(len(x)) if k not in free)
    assert all(x[v]>=x[u]+w for u,v,w in map(index.arc,edges))
    return x,nr
