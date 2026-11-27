from itertools import chain
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_anchor_v1'))
from anchor import H,api,auto,WitnessFilter,witness
screen=api['api']['screen']
I,D=screen.I,screen.D

def solve_inside(index,edges,baseline,coeff,nodes):
    cols={node:i for i,node in enumerate(nodes)}
    lower=[index.lo[n] for n in nodes]
    upper=[index.hi[n] for n in nodes]
    columns=[[] for n in nodes]
    weights=[]
    for edge in edges:
        src,dst,lag=index.arc(edge)
        i,j=cols.get(src),cols.get(dst)
        if i is None and j is None:
            assert baseline[dst]>=baseline[src]+lag
        elif i is None:
            lower[j]=max(lower[j],baseline[src]+lag)
        elif j is None:
            upper[i]=min(upper[i],baseline[dst]-lag)
        else:
            row=len(weights)
            columns[i].append((row,-1))
            columns[j].append((row,1))
            weights.append(lag)
    if not nodes:return baseline.copy(),0
    starts=[0]
    indices=[];values=[]
    for column in columns:
        for row,value in column:
            indices.append(row)
            values.append(value)
        starts.append(len(indices))
    nc,nr=len(nodes),len(weights)
    objective=[coeff[n] for n in nodes]
    model=screen.new()
    try:
        screen.log(model,0)
        screen.load(model,nc,nr,(I*(nc+1))(*starts),(I*len(indices))(*indices),(D*len(values))(*values),
                    (D*nc)(*lower),(D*nc)(*upper),(D*nc)(*objective),(D*nr)(*weights),(D*nr)(*([1e20]*nr)))
        screen.solve(model)
        assert screen.optimal(model)
        solution=screen.solution(model)
        flat=baseline.copy()
        for i,n in enumerate(nodes):
            t=round(solution[i])
            assert abs(t-solution[i])<1e-6 and lower[i]<=t<=upper[i]
            flat[n]=t
        assert abs(sum(coeff[n]*flat[n] for n in nodes)-screen.objective(model))<1e-6
        return flat,nr
    finally:screen.destroy(model)

def compact(ctx,gid,emit,inspection=None):
    j,m,groups,index,orig,base,checked,grid=ctx
    edges,_=H.order_edges(m,set() if gid<0 else set(groups[gid]['members']))
    baseline=list(chain.from_iterable(j['incumbent_arrivals']))
    idx=WitnessFilter(index)
    idx.earliest=baseline
    feasible,_=idx.feasible(edges)
    emit('filtered')
    if not feasible:return None
    nodes=sorted(idx.patch)
    flat,nr=solve_inside(idx,edges,baseline,list(chain.from_iterable(m['coefficients'])),nodes)
    arr=[flat[a:b] for a,b in zip(idx.offset,idx.offset[1:])]
    assert all(arr[h][l]>=arr[i][k]+w for i,k,h,l,w in edges)
    plan=witness(m,arr)
    gain=orig-plan['objective']
    if gain>0:emit('candidate',plan['frames'])
    if gain>0 or inspection is not None:
        H.validate(j,plan,grid)
        assert checked(plan['frames'])==base-gain
    if gain>0:emit('verified',base-gain)
    if inspection is not None:
        movable=set(nodes)
        assert all(flat[n]==t for n,t in enumerate(baseline) if n not in movable)
        if gid<0:assert not nodes and flat==baseline and gain==0
        inspection.update(cols=len(nodes),rows=nr,full_cols=len(flat),full_rows=len(edges))
    return gain
