from pathlib import Path
from bisect import bisect_right
import inspect
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_strict_upgrade_v1'))
import strict as original

def has_departure(model,index,extra):
    for node in extra:
        a=bisect_right(index.offset,node)-1
        k=node-index.offset[a]
        route=model['routes'][a]
        if k>0 and route[k-1]==route[-1] and route[k]!=route[-1]:
            return True
    return False

source=inspect.getsource(original.strict)
needle='    x,_ = solve(index, edges, baseline, coeff, sorted(nodes+extra))'
assert source.count(needle)==1
source=source.replace(needle,"    if not has_departure(model,index,extra):\n        emit('gate_skip')\n        return gain\n"+needle)
env=vars(original).copy();env['has_departure']=has_departure
exec(compile(source,'<frozen structural gate>','exec'),env)
gated=env['strict']
