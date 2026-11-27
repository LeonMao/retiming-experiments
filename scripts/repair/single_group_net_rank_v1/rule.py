import ctypes as ct
from itertools import chain
from diagnosis import ROOT,H,auto
from run_csc import contiguous,I,IP
LIB=ROOT/'output/independent48_source/tmp/single_group_net_rank_v1/probe.dylib'
native=ct.CDLL(str(LIB)).probe
native.restype=I
native.argtypes=[I,I,I,IP,IP,IP,IP,IP,IP,I,IP,IP,IP]
original_selection=auto.selection

def patches(m,groups,idx,ids):
    fixed=len(m['fixed'])
    owners={}
    changed={gid:[] for gid in ids}
    def add(gid,q,edge):
        a,b,w=idx.arc(edge)
        changed[gid].append((fixed+q,a,b,w))
    for g in ids:
        for q in groups[g]['members']:
            c=m['choices'][q]
            i,s,h,t,_=c['forward']
            assert idx.base[fixed+q]==c['forward']
            owners[(i,s-1,h,t)]=g
            add(g,q,c['reverse'])
    for c in m['choices']:
        if c['kind']!='swap_guard':continue
        i,k,h,l,_=c['forward']
        current=idx.base[fixed+c['id']]
        if current==c['forward']:
            key=(i,k-1,h,l);other=c['reverse']
        else:
            assert current==c['reverse']
            key=(h,l,i,k-1);other=c['forward']
        if key in owners:add(owners[key],c['id'],other)
    return changed

def estimates(ctx,short,check=False):
    j,m,groups,idx,*_=ctx
    changes=patches(m,groups,idx,short)
    flat=[];starts=[0]
    for gid in short:
        flat.extend(changes[gid]);starts.append(len(flat))
    n=len(idx.lo)
    def ints(seq):return contiguous(I,'i',seq)
    out=(I*(2*len(short)))()
    code=native(n,len(idx.base),len(m['routes']),ints(idx.offset),ints(chain.from_iterable(idx.base)),
                ints(idx.lo),ints(idx.hi),ints(chain.from_iterable(m['coefficients'])),ints(idx.earliest),
                len(short),ints(starts),ints(chain.from_iterable(flat)),out)
    assert code==0
    values={g:(out[2*k+1] if out[2*k] else None) for k,g in enumerate(short)}
    if check:
        import sys
        sys.path.insert(0,str(ROOT/'scripts/repair/single_group_earliest_v1'))
        from earliest import WitnessFilter
        coef=list(chain.from_iterable(m['coefficients']))
        base_score=sum(x*c for x,c in zip(idx.earliest,coef))
        for g in short:
            edges,_=H.order_edges(m,set(groups[g]['members']))
            assert sorted(changes[g])==[(k,*idx.arc(edge)) for k,edge in enumerate(edges) if idx.base[k]!=edge]
            arr=WitnessFilter(idx).schedule(edges)
            expected=None if arr is None else base_score-sum(t*c for t,c in zip(chain.from_iterable(arr),coef))
            assert expected==values[g]
    return values

def reorder(ctx,order,check=False):
    top=order[:8]
    pred=estimates(ctx,top,check) if top else {}
    feasible=sorted([g for g in top if pred[g] is not None],key=lambda g:-pred[g])
    return ([g for g in feasible if pred[g]>0]+order[8:]+[g for g in feasible if pred[g]<=0]+
            [g for g in top if pred[g] is None]),pred

def selection(ctx,arm):
    order=original_selection(ctx,'positive')
    if arm=='old':return order
    assert arm=='new'
    return reorder(ctx,order)[0]
