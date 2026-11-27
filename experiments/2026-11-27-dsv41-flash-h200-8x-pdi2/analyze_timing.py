"""按 GPU 主流的 scheduler.run_batch 注解分解生成停顿；忽略窗口两端不完整的间隔。"""
from pathlib import Path
import collections,csv,gc,gzip,json,re,statistics as st,math
root=Path(__file__).resolve().parent
def pct(nums,p):
    if not nums:return None
    v=sorted(nums);i=(len(v)-1)*p
    return v[int(i)]+(v[math.ceil(i)]-v[int(i)])*(i-int(i))
def series(path):
    with gzip.open(path,"rt") as stream:d=json.load(stream)
    base=d["baseTimeNanoseconds"]/1e6
    gpu=[e for e in d["traceEvents"] if e.get("cat")=="gpu_user_annotation" and e.get("ph")=="X"]
    steps=[e for e in gpu if e["name"].startswith("step[")]
    main=collections.Counter(e["tid"] for e in steps).most_common(1)[0][0]
    steps=[e for e in steps if e["tid"]==main]
    batches=sorted([e for e in gpu if e["tid"]==main and e["name"]=="scheduler.run_batch"],key=lambda e:e["ts"])
    vals=[]
    for b in batches:
        children=[e for e in steps if b["ts"]-2<=e["ts"] and e["ts"]+e["dur"]<=b["ts"]+b["dur"]+2]
        stages=[e for e in children if e["name"].startswith(("step[EXTEND ","step[VERIFY "))]
        if len(stages)!=1:raise ValueError(f"ambiguous device stage {len(stages)}")
        n=stages[0]["name"];pre=n.startswith("step[EXTEND ")
        vals.append(dict(stage="P" if pre else "D",bs=int(re.search(r"\bbs=(\d+)",n)[1]),tok=int(re.search(r"\btoks=(\d+)",n)[1]) if pre else 0,
                         start=base+b["ts"]/1000,end=base+(b["ts"]+b["dur"])/1000,duration=b["dur"]/1000))
    return vals
def transitions(xs):
    ix=[i for i,x in enumerate(xs) if x["stage"]=="D"];pairs=[]
    for a,b in zip(ix,ix[1:]):
        left,right=xs[a],xs[b];pre=xs[a+1:b]
        pairs.append(dict(prev=a,cur=b,bs=right["bs"],prev_bs=left["bs"],ps=len(pre),
                      ids=[(x["bs"],x["tok"]) for x in pre],p_ms=sum(x["duration"] for x in pre),
                      wait=right["start"]-left["end"],step=right["duration"],cycle=right["end"]-left["end"]))
    return pairs
def summarize(pairs):
    if not pairs:return {"n":0}
    return dict(n=len(pairs),**{f"{key}_{stat}":round(pct([p[key] for p in pairs],q),3)
        for key in ("wait","step","cycle","p_ms","bs") for stat,q in (("p50",.5),("max",1))},max_consecutive_p=max(p["ps"] for p in pairs))
def savecsv(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def stats(batch):
    ps=transitions(batch)
    return dict(steps=len(batch),prefill=sum(x["stage"]=="P" for x in batch),
                ordinary=summarize([x for x in ps if x["ps"]==0]),insert=summarize([x for x in ps if x["ps"]]),
                pure8k=summarize([x for x in ps if x["ps"] and all(bs==1 and n==8192 for bs,n in x["ids"])]),
                has8kbatch=summarize([x for x in ps if any(n==8192 for bs,n in x["ids"])]))
prev=root.parent/"mixed-c64-step-trace-20261127"
orig=[{k:(v if k=="stage" else float(v) if k in ("start","end","duration") else int(v)) for k,v in row.items()} for row in csv.DictReader((prev/"rank0-batches.csv").open())]
baseline=stats(orig);ranks={}
for f in sorted((root/"timeline"/"trace").glob("*trace.json.gz")):
    rank=re.search(r"TP-(\d+)",f.name)[1]
    xs=series(f);gc.collect();ranks[rank]=stats(xs)
    if rank=="0":
        savecsv(root/"timeline"/"rank0-batches.csv",xs)
        savecsv(root/"timeline"/"rank0-transitions.csv",transitions(xs))
    print(rank,ranks[rank]["prefill"],ranks[rank]["insert"],flush=True)
assert len(ranks)==8 and ranks["0"]["insert"]["n"]>0
(root/"trace-comparison.json").write_text(json.dumps(dict(pdi0_rank0=baseline,pdi2_ranks=ranks),indent=2))
