from pathlib import Path
from time import perf_counter, process_time
import sys
from multiprocessing.sharedctypes import RawArray

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_compact_v1'))
from compare import H,api,auto,patch,ROOT,OUT as OLD_RUN,OLD,ANCHOR,read,save,args_for,METHODS
OUT=OLD_RUN.parent/HERE.name
MARKS=('start','fallback_send','fallback_sent','group_begin','group_end','index_begin','index_end',
       'ready_send','ready_sent','release','score_start','selected','filtered','solve_start','solve_end','candidate','verified')
SLOTS={tag:2*i for i,tag in enumerate(MARKS)}

def instrument(args,gid,gate,method):
    slots=RawArray('d',len(MARKS)*2)
    parent={}
    def stamp(tag):
        i=SLOTS[tag]
        slots[i+1]=process_time()
        slots[i]=perf_counter()
    lean=auto.lean
    index=H.LocalFilter
    def grouped(*args):
        stamp('group_begin')
        result=lean(*args)
        stamp('group_end')
        return result
    def indexed(*args):
        stamp('index_begin')
        result=index(*args)
        stamp('index_end')
        return result
    worker=H.worker
    def observed_worker(args,gid,conn):
        class Traced:
            close=conn.close
            def send(self,msg):
                tag=msg[0]
                if tag in ('fallback','ready'):
                    stamp(tag+'_send')
                    conn.send(msg)
                    stamp(tag+'_sent')
                else:
                    if tag in SLOTS:stamp(tag)
                    conn.send(msg)
        stamp('start')
        worker(args,gid,Traced())
    def direct(args,gid,limited):
        # Same watchdog as H.direct. Retain even a late receive for diagnosis.
        ctx=H.mp.get_context('fork')
        rx,tx=ctx.Pipe(False)
        start=H.clock()
        proc=ctx.Process(target=observed_worker,args=(args,gid,tx))
        proc.start()
        tx.close()
        stages={}
        base=candidate=plan=None
        saved=0
        try:
            while True:
                cutoff=1 if candidate is not None or base is None else .75
                if not rx.poll(max(0,start+cutoff-H.clock())):break
                msg=rx.recv()
                sec=H.clock()-start
                tag=msg[0]
                parent[tag]=sec
                if tag=='error':raise RuntimeError(msg[1])
                if sec>cutoff or tag=='done':break
                stages[tag]=sec
                if tag=='fallback':base,plan=msg[1:]
                if tag=='candidate':candidate=msg[1]
                if tag=='verified' and candidate is not None:
                    saved=base-msg[1]
                    plan=candidate
                    break
        finally:
            if proc.is_alive():proc.terminate()
            proc.join()
            rx.close()
        wall={k:slots[i]-start for k,i in SLOTS.items() if slots[i]}
        cpu={k:slots[i+1] for k,i in SLOTS.items() if slots[i]}
        return dict(stages=stages,received=parent,wall=wall,cpu=cpu,base=base,saved=saved if base is not None else None),plan
    with patch.object(auto,'lean',grouped),patch.object(H,'LocalFilter',indexed),patch.object(H,'direct',direct),patch.object(H,'attempt',METHODS[method]):
        return api['trial'](args,gid,'live',gate)

def main():
    freeze=read(OLD_RUN/'freeze.json')
    digest=api['api']['digest']
    for f,h in freeze['files'].items():assert digest(ROOT/f)==h
    names=list(freeze['targets'])
    order=[]
    for rep in range(6):
        for n in names[rep%4:]+names[:rep%4]:
            i=names.index(n)
            for j in ([0,1] if rep%2==0 else [1,0]):
                methods=['fast','compact'] if (i+j+rep)%2 else ['compact','fast']
                for method in methods:
                    order.append(dict(case=n,rep=rep+1,gate_index=j,gate=freeze['gates'][n][j],method=method))
    cases=read(OLD/'rule_freeze.json')['cases']
    files=[HERE/'measure.py',ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',OLD_RUN/'freeze.json',Path(H.__file__),Path(METHODS['fast'].__code__.co_filename)]
    for n in names:
        c=cases[n]
        files.extend([ROOT/c['source'],ROOT/'experiments/protocols'/c.get('inputs','g2_suo_margin_v1')/'inputs'/(c['map']+'.map')])
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=order,targets=freeze['targets'],files={str(f.relative_to(ROOT)):digest(f) for f in files}))
    data={n:args_for(cases[n]) for n in names}
    refs=read(ANCHOR/'offline.json')
    rows=[]
    for item in order:
        n=item['case'];t=freeze['targets'][n];m=item['method']
        r,plan=instrument(data[n],t['gid'],item['gate'],m)
        if plan is not None:
            assert r['base']==t['baseline']
            gain=refs[n][str(t['gid'])]['gain'] if m=='fast' else read(OLD_RUN/'offline.json')[n][str(t['gid'])]['gain']
            assert r['saved'] in (0,max(0,gain))
            auto.verify(data[n],plan,r['base']-r['saved'])
        if r['saved']:assert r['stages']['candidate']<=.75 and r['stages']['verified']<=1
        rows.append(dict(**item,**r))
        save(OUT/'delivery.json',rows)
        if len(rows)%16==0:print('completed',len(rows),flush=True)
    for f,h in read(OUT/'freeze.json')['files'].items():assert digest(ROOT/f)==h
if __name__=='__main__':main()
