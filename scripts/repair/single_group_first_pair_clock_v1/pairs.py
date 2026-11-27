from multiprocessing.sharedctypes import RawArray
from pathlib import Path
from time import perf_counter, process_time
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_boundary_live_v1'))
import live
from live import ROOT, INPUT, MAP, H, ref, auto, digest, fp, patch, read, save, v

OLD=live.OLD.parent/'single_group_boundary_blind24_v1'
OUT=OLD.parent/HERE.name
def schedule(names):
    order=[]
    for i in range(12):
        for n in names[::1 if i%2==0 else -1]:
            j=i+names.index(n)
            for kind in (['AA','AX'] if (j//2)%2==0 else ['AX','AA']):
                labels=['A','B' if kind=='AA' else 'X']
                if j%2:labels.reverse()
                for slot,label in enumerate(labels):
                    order.append(dict(rep=i+1,case=n,pair=kind,label=label,slot=slot+1))
    return order

def main():
    cases=read(OLD/'cases.json')
    audit=read(OLD/'audit.json')
    names=['s2_r0','s5_r1']
    data={}
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',OLD/'delivery.json',OLD/'audit.json',OLD/'cases.json']
    prior=read(OLD/'freeze.json')['hashes']
    for f,h in prior.items():assert digest(ROOT/f)==h
    for n in names:
        src=OLD/(n+'.txt')
        assert digest(src)==cases[n]['sha']
        _,tr=v.parse_result(src.read_text())
        assert fp(tr)==cases[n]['trace'] and auto.event(tr)==cases[n]['event']
        data[n]=tr,v.load_map(INPUT/(MAP+'.map')),cases[n]['event'],10
        files.append(src)
    order=schedule(names)
    hashes=prior|{str(f.relative_to(ROOT)):digest(f) for f in files}
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=order,hashes=hashes))
    rows=[]
    for item in order:
        n=item['case']
        slots=RawArray('d',6)
        def worker(args,arm,conn):
            slots[0]=perf_counter()
            slots[1]=process_time()
            def solve(*args):
                slots[2]=perf_counter()
                slots[3]=process_time()
                result=live.solve(*args)
                slots[4]=perf_counter()
                slots[5]=process_time()
                return result
            with patch.dict(live.compact.__globals__,solve_inside=solve):
                live.worker(args,arm,conn)
        with patch.object(H,'worker',worker):
            start=perf_counter()
            r,plan=ref.trial(data[n],'expand' if item['label']=='X' else 'promote',0,'compact')
            elapsed=perf_counter()-start
        if plan is not None:
            assert r['base']==audit[n]['base'] and r['saved'] in (0,audit[n]['first'])
            auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        tries=[int(k.split('/')[2]) for k in r['received'] if k.startswith('try/')]
        assert tries==audit[n]['top'][:len(tries)] and len(tries)<=1 and 'probe_start' not in r['received']
        for j,key in [(2,'local_solve_begin'),(4,'local_solve_end')]:
            if slots[j]:
                r['wall'][key]=r['wall']['start']+slots[j]-slots[0]
                r['cpu'][key]=r['cpu']['start']+slots[j+1]-slots[1]
        rows.append(dict(**item,**r,return_s=elapsed))
        save(OUT/'delivery.json',rows)
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
if __name__=='__main__':main()
