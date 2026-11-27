from pathlib import Path
from time import perf_counter
import sys
import traceback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'single_group_pre_event_dist_v1'))
from distclock import OLD, ROOT, INPUT, MAP, H, Table, joint, live, ref, auto, digest, fp, patch, read, save, v
sys.path.insert(0,str(HERE.parent/'single_group_first_ceiling_v1'))
from check_first import positive_adapter

OUT=OLD.parent/HERE.name
positive=positive_adapter()

class Receiver:
    def __init__(self):
        self.base=None
        self.plan=None
        self.cost=None
        self.pending=None
        self.accepted=[]
        self.log=[]
        self.finished=False

    @property
    def cutoff(self):
        return 1 if self.pending is not None or self.base is None else .75

    def receive(self,msg,sec):
        tag=msg[0]
        self.log.append(dict(tag=tag,time=sec))
        if sec>self.cutoff:
            self.finished=True
            return
        if tag=='fallback':
            self.base,self.plan=msg[1:]
            self.cost=self.base
        elif tag=='candidate':
            if sec<=.75:
                assert self.pending is None
                self.pending=(msg[1],sec)
        elif tag=='verified':
            assert self.pending is not None and self.base is not None
            frames,arrived=self.pending
            cost=msg[1]
            if cost<self.cost:
                self.plan,self.cost=frames,cost
                self.accepted.append(dict(candidate_s=arrived,verified_s=sec,cost=cost))
            self.pending=None
        elif tag in ('done','error'):
            self.finished=True

def protocol_tests():
    cases={}
    for name,events,expected in [
        ('upgrade',[(.1,('fallback',100,'base')),(.3,('candidate','first')),(.4,('verified',90)),(.7,('candidate','better')),(.9,('verified',80))],80),
        ('late_candidate',[(.1,('fallback',100,'base')),(.3,('candidate','first')),(.4,('verified',90)),(.751,('candidate','better'))],90),
        ('late_verification',[(.1,('fallback',100,'base')),(.3,('candidate','first')),(.4,('verified',90)),(.7,('candidate','better')),(1.001,('verified',80))],90),
        ('pending_exit',[(.1,('fallback',100,'base')),(.3,('candidate','first')),(.4,('verified',90)),(.7,('candidate','better')),(.8,('done',))],90),
        ('worse',[(.1,('fallback',100,'base')),(.3,('candidate','first')),(.4,('verified',90)),(.7,('candidate','worse')),(.9,('verified',95))],90),
        ('first_late_verify',[(.1,('fallback',100,'base')),(.7,('candidate','first')),(.8,('verified',90))],90)]:
        state=Receiver()
        for t,msg in events:
            state.receive(msg,t)
        assert state.cost==expected
        cases[name]=True
    save(OUT/'protocol_checks.json',cases)

def worker(args,arm,table,conn):
    def emit(*msg):conn.send(msg)
    try:
        with patch.dict(joint,resolver=table.resolver),ref.enabled(args),patch.object(H,'analyze',auto.lean):
            ctx=H.prepare(args,emit)
            emit('score_start')
            gid=live.rule.selection(ctx,'new')[0]
            emit('selected')
            emit('try/'+str(gid))
            (live.compact if arm=='stop' else positive)(ctx,gid,emit)
            emit('done')
    except Exception:
        emit('error',traceback.format_exc())
    finally:
        conn.close()

def trial(args,arm,table):
    mp=H.mp.get_context('fork')
    rx,tx=mp.Pipe(False)
    state=Receiver()
    start=perf_counter()
    proc=mp.Process(target=worker,args=(args,arm,table,tx))
    proc.start()
    tx.close()
    accepted_plans=[]
    try:
        while not state.finished:
            if not rx.poll(max(0,start+state.cutoff-perf_counter())):break
            try:msg=rx.recv()
            except EOFError:break
            sec=perf_counter()-start
            count=len(state.accepted)
            state.receive(msg,sec)
            if len(state.accepted)>count:
                accepted_plans.append((state.cost,state.plan))
                if arm=='stop':break
            if msg[0]=='error':
                raise RuntimeError(msg[1])
    finally:
        if proc.is_alive():proc.terminate()
        proc.join()
        rx.close()
    result=dict(base=state.base,saved=state.base-state.cost if state.base is not None else None,
                accepted=state.accepted,log=state.log,return_s=perf_counter()-start)
    return result,state.plan,accepted_plans

def main():
    names=['s5_r1','s3_r1','s12_r1','s11_r1']
    cases=read(OLD/'cases.json')
    hashes=read(OLD.parent/'single_group_warm24_v1/freeze.json')['hashes']|read(OLD.parent/'single_group_first_ceiling_v1/freeze.json')['hashes']
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
    files=[Path(__file__),ROOT/'experiments/protocols'/HERE.name/'PROTOCOL.md',OLD.parent/'single_group_first_ceiling_v1/expansion.json']
    hashes.update({str(f.relative_to(ROOT)):digest(f) for f in files})
    order=[(i+1,n,arm) for i in range(6) for n in names[i%4:]+names[:i%4]
           for arm in (('stop','upgrade') if (i+names.index(n))%2==0 else ('upgrade','stop'))]
    assert not (OUT/'freeze.json').exists()
    save(OUT/'freeze.json',dict(order=order,hashes=hashes))
    protocol_tests()
    data={};tables={};builds={}
    for n in names:
        src=OLD/(n+'.txt');assert digest(src)==cases[n]['sha']
        _,tr=v.parse_result(src.read_text())
        assert fp(tr)==cases[n]['trace'] and auto.event(tr)==cases[n]['event']
        grid=v.load_map(INPUT/(MAP+'.map'))
        data[n]=tr,grid,cases[n]['event'],10
        t=perf_counter();tables[n]=Table(grid,tr[-1]);builds[n]=1000*(perf_counter()-t)
    save(OUT/'build.json',builds)
    reference=read(OLD/'audit.json')
    extra=read(OLD.parent/'single_group_first_ceiling_v1/expansion.json')
    rows=[]
    for rep,n,arm in order:
        r,plan,plans=trial(data[n],arm,tables[n])
        if plan is not None:
            assert r['base']==reference[n]['base']
            auto.verify(data[n],plan,r['base']-r['saved'])
        for cost,frames in plans:auto.verify(data[n],frames,cost)
        if r['accepted']:
            assert r['base']-r['accepted'][0]['cost']==reference[n]['first']
            assert r['saved']>=reference[n]['first']
        if len(r['accepted'])==2:
            assert arm=='upgrade' and r['saved']==extra[n]['gain']
        rows.append(dict(rep=rep,case=n,arm=arm,**r))
        save(OUT/'delivery.json',rows)
    assert all(digest(ROOT/f)==h for f,h in hashes.items())
if __name__=='__main__':main()
