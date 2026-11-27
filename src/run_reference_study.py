"""Reproduce the post hoc reference-certificate and controlled radius studies."""
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from run_presolve_study import ROOT, CPP, ARCHIVE

WORK = ROOT / "output/reference-study"
EXE = WORK / "reference-study.exe"


def build(deps):
    WORK.mkdir(parents=True, exist_ok=True)
    sources = [CPP.parent / "followups/reference_study.cpp",
               *(CPP / (s + ".cpp") for s in ("highs_solver","retiming","temporal_model","validate","windows_timing")),
               ROOT / "src/retiming_cut.cpp"]
    subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=gnu++17", "-Wno-invalid-offsetof",
                    '-DRETIMING_BUILD_CONFIG="Release"', '-DRETIMING_COMPILER="GNU"',
                    '-DRETIMING_RELEASE_FLAGS="-O3 -DNDEBUG"',
                    *("-I"+str(deps/p) for p in ("boost_1_85_0","include","highs/include/highs")),
                    *(p.relative_to(ROOT) for p in sources),deps/"highs/lib/libhighs.a",
                    "-static-libgcc","-static-libstdc++","-o",EXE.relative_to(ROOT)],cwd=ROOT,check=True)


def write(stream, row):
    stream.write(json.dumps(row,separators=(",",":")).encode()+b"\n")


def prepare():
    with ZipFile(ARCHIVE/"formal-lemon-timing-v1/evidence.zip") as z:
        selected = {json.loads(line)["id"] for line in z.open("inputs.jsonl")}
    assert len(selected)==60
    counts = [0,0,0]
    with (WORK/"verify.in").open("wb") as v, (WORK/"reference.in").open("wb") as ref, (WORK/"scale.in").open("wb") as scan:
        small = json.loads((ROOT/"experiments/results/advance_domain_v1/small.json").read_bytes())
        fixtures = [dict(seed="zero-cycle",x=[1,1],c=[1,-2],A=[0,1],arcs=[[0,1,0],[1,0,0]]),
                    dict(seed="empty",x=[1],c=[1],A=[],arcs=[])]
        for m in small+fixtures:
            x,c=m["x"],m["c"]
            fixed=set(range(len(x)))-set(m["A"])
            feasible=(y for y in itertools.product(range(4),repeat=len(x))
                      if all(y[i]==x[i] for i in fixed) and all(y[t]-y[s]>=w for s,t,w in m["arcs"]))
            gold=min(sum(a*b for a,b in zip(c,y)) for y in feasible)
            write(v,dict(m,synthetic=True,id="small/"+str(m["seed"]),lo=[0]*len(x),hi=[3]*len(x),gold=gold))
        with ZipFile(ARCHIVE/"formal-main-quality-v1/evidence.zip") as z:
            audit=z.open("measurement/audit.jsonl")
            next(audit)
            for line in z.open("measurement/inputs.jsonl"):
                m=json.loads(line)
                a=json.loads(next(audit))
                assert m["id"]==a["id"]
                m["gold"]=a["runs"][0]["sol"]
                write(v,m)
                counts[0]+=1
                if m["id"] not in selected:
                    continue
                write(ref,m)
                counts[1]+=1
                if m["radius"]==3:
                    repair=json.loads(z.read("generation/plans/"+m["case"]+"/repair.json"))
                    x=m["x"]
                    adjacency=[[] for _ in x]
                    for u,t,w in a["rows"]:
                        if x[t]-x[u]==w:
                            adjacency[u].append(t)
                            adjacency[t].append(u)
                    seen=set(repair["expansion_seeds"])
                    frontier=set(seen)
                    for h in range(1,11):
                        frontier={t for u in frontier for t in adjacency[u]}-seen
                        seen.update(frontier)
                        if h in (1,2,3,5,10):
                            adjustable=sorted(seen.union(repair["local_visits"]))
                            if h==3:
                                assert adjustable==m["A"]
                            write(scan,dict(m,A=adjustable,id=m["id"].rsplit("/",1)[0]+"/"+str(h),
                                            radius=h,gold=m["gold"] if h==3 else None))
                            counts[2]+=1
                else:
                    write(scan,m)
                    counts[2]+=1
    assert counts==[240,60,180]


def execute(repack=False):
    if not repack:
        prepare()
    for mode,expected in (("verify",306),("reference",60),("scale",180)):
        path=WORK/(mode+".jsonl")
        if not repack:
            with (WORK/(mode+".in")).open("rb") as inp,path.open("wb") as out:
                subprocess.run([EXE,mode],stdin=inp,stdout=out,check=True)
        records=[json.loads(line) for line in path.read_bytes().splitlines()]
        assert len({r["id"] for r in records})==len(records)==expected
        if mode=="verify":
            assert sum(r["branch"]=="certified" for r in records if r["id"].startswith("Formal/"))==199
        else:
            for r in records:
                assert [b["block"] for b in r["blocks"]]==list(range(-2,24))
                orders=[tuple(call[0] for call in b["calls"]) for b in r["blocks"][2:]]
                assert len(set(orders))==(24 if mode=="reference" else 2)
                assert len(set(orders.count(o) for o in orders))==1
        print(mode,expected,"verified",flush=True)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(highs="1.12.0",exe=digest(EXE),compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                  inputs={m:digest(WORK/(m+".in")) for m in ("verify","reference","scale")},
                  protocol="Delay cut first, advance second. Fixed original Windows scheduling. Two warmups, 24 measured blocks; reference: 24 orders, scale: two alternating orders.")
    dest=ROOT/"data/registered_reference_study.zip"
    tmp=dest.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        z.writestr("manifest.json",json.dumps(manifest,indent=2))
        for m in ("verify","reference","scale"):
            z.write(WORK/(m+".jsonl"),m+".jsonl")
    tmp.replace(dest)


if __name__=="__main__":
    if sys.argv[1]=="build":
        build(Path(sys.argv[2]).resolve())
    elif sys.argv[1] in ("run","repack"):
        execute(repack=sys.argv[1]=="repack")
    else:
        raise SystemExit("use build DEPENDENCIES or run")

