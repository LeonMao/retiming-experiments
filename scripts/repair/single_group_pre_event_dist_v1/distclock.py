from array import array
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter
import sys
import tracemalloc

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_first_pair_clock_v1'))
from pairs import OLD, ROOT, INPUT, MAP, H, ref, auto, digest, fp, live, patch, read, save, v

OUT=OLD.parent/HERE.name
joint=ref.enabled.__wrapped__.__globals__
existing=joint['resolver']

class Table:
    def __init__(self,grid,goals):
        self.grid=grid
        self.width=len(grid[0])
        cells={(x,y) for y,row in enumerate(grid) for x,char in enumerate(row) if char in '.G'}
        self.rows={}
        for goal in goals:
            row=array('i',[-1])*(len(grid)*self.width)
            assert row.itemsize==4
            for (x,y),d in joint['distances'](grid,goal,cells).items():
                row[y*self.width+x]=d
            self.rows[goal]=row

    def resolver(self,args,original):
        def lookup(grid,start,goal):
            x,y=start
            if grid is self.grid and goal in self.rows and 0<=x<self.width and 0<=y<len(grid):
                d=self.rows[goal][y*self.width+x]
                if d>=0:return d
            return original(grid,start,goal)
        return lookup

def audit(args,factory):
    log=[];messages=[]
    def audited(a,original):
        query=factory(a,original)
        def checked(grid,start,goal):
            d=query(grid,start,goal)
            assert d==original(grid,start,goal)
            log.append((start,goal,d))
            return d
        return checked
    class Capture:
        def send(self,msg):
            assert msg[0]!='error',msg
            messages.append(msg)
        def close(self):pass
    with patch.dict(joint,resolver=audited),patch.object(H,'analyze',auto.lean):
        live.worker(args,'expand',Capture())
    msgs=dict((msg[0],msg[1:]) for msg in messages)
    base,plan=msgs['fallback']
    auto.verify(args,plan,base)
    auto.verify(args,msgs['candidate'][0],msgs['verified'][0])
    return log,messages

def main():
    prior=read(OLD/'freeze.json')['hashes']
    assert all(digest(ROOT/f)==h for f,h in prior.items())
    cases=read(OLD/'cases.json');prev=read(OLD/'delivery.json')
    names=['s2_r0','s5_r1']
    srcs=[OLD/(n+'.txt') for n in names]
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',OLD/'delivery.json',OLD/'audit.json',OLD/'cases.json',Path(existing.__code__.co_filename),*srcs]
    hashes=prior|{str(f.relative_to(ROOT)):digest(f) for f in files}
    assert not (OUT/'freeze.json').exists()
    order=[(i+1,n,arm) for i in range(12) for n in names[::1 if i%2==0 else -1] for arm in list(permutations(['old','warm','cold']))[(i+names.index(n))%6]]
    save(OUT/'freeze.json',dict(order=order,hashes=hashes))
    data={};tables={};info={}
    for n,src in zip(names,srcs):
        _,tr=v.parse_result(src.read_text())
        assert digest(src)==cases[n]['sha'] and fp(tr)==cases[n]['trace'] and auto.event(tr)==cases[n]['event']
        grid=v.load_map(INPUT/(MAP+'.map'))
        args=data[n]=(tr,grid,cases[n]['event'],10)
        goals=tuple(tr[-1])
        builds=[]
        for _ in range(7):
            start=perf_counter()
            obj=Table(grid,goals)
            builds.append((perf_counter()-start)*1000)
            del obj
        tracemalloc.start()
        obj=tables[n]=Table(grid,goals)
        retained,peak=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        queries,msgs=audit(args,existing)
        q2,m2=audit(args,obj.resolver)
        assert queries==q2 and msgs==m2
        split_at=200 # two 100-car checks before fallback; verify from observed stream below
        costs=[]
        for i in range(6):
            times={}
            for label in (['old','warm'] if i%2==0 else ['warm','old']):
                start=perf_counter()
                fn=(existing if label=='old' else obj.resolver)(args,H.v.shortest_distance)
                for j,(a,g,d) in enumerate(queries,1):
                    assert fn(grid,a,g)==d
                    if j==split_at:times[label]=(perf_counter()-start)*1000
                times[label+'_all']=(perf_counter()-start)*1000
            costs.append(times)
        old=[r for r in prev if r['case']==n and r['arm']=='expand']
        bad,=[r for r in old if not r['saved']]
        key='filtered' if n=='s2_r0' else 'index_begin'
        need=1000*(median(r['received']['candidate']-r['wall'][key] for r in old if r['saved'])+bad['wall'][key]-.75)
        delta=median(r['old']-r['warm'] for r in costs)
        info[n]=dict(build_ms=builds,retained_bytes=retained,peak_bytes=peak,raw_bytes=sum(len(row)*row.itemsize for row in obj.rows.values()),queries=len(queries),distinct=len(set(queries)),queries_sha=fp(queries),msgs_sha=fp(msgs),replay=costs,need_ms=need,saved_ms=delta,passed=delta>=need)
        print(n,info[n]['saved_ms'],need,info[n]['passed'],flush=True)
    save(OUT/'offline.json',info)
    rows=[]
    for rep,n,arm in order:
        if not info[n]['passed']:continue
        args=data[n]
        def worker(args,mode,conn):
            table=Table(args[1],args[0][-1]) if arm=='cold' else tables[n]
            with patch.dict(joint,resolver=table.resolver) if arm!='old' else nullcontext():
                live.worker(args,mode,conn)
        with patch.object(H,'worker',worker):
            start=perf_counter()
            r,plan=ref.trial(args,'expand',0,'compact')
            elapsed=perf_counter()-start
        if plan is not None:
            assert r['base']==read(OLD/'audit.json')[n]['base']
            auto.verify(args,plan,r['base']-r['saved'])
        if r['saved']:assert r['saved']==(25 if n=='s2_r0' else 17) and r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(rep=rep,case=n,arm=arm,return_s=elapsed,**r))
        save(OUT/'delivery.json',rows)
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
if __name__=='__main__':main()
