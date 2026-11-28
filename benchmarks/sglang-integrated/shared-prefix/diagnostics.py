"""按基线口径统计延迟、命中与 Goodput，并对照指纹、日志和活跃遥测。"""
import collections
import datetime
import gzip
import json
import re
import statistics
from pathlib import Path

from analyze import load,pct,read,summarize


def active_samples(slot,rows):
    lo=min(r["start"] for r in rows);hi=max(r["end"] for r in rows)
    vals=[]
    with gzip.open(slot/"telemetry.jsonl.gz","rt") as f:
        for line in f:
            s=json.loads(line)
            if lo<=s["time"]<=hi and any(float(l.split()[-1])>0 for l in s.get("engine",[]) if l.startswith("sglang:num_running_reqs{")):
                cards=[float(l.split()[-1]) for l in s.get("gpu",[]) if l.startswith("DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{")]
                if len(cards)==8:vals.append(100*statistics.mean(cards))
    return vals


def details(slot,rows):
    lines=[l for l in (slot/"server.log").open() if "TP0 EP0]" in l and "Prefill batch," in l]
    new=sum(int(re.search(r"#new-token: (\d+)",l)[1]) for l in lines)
    assert new==sum(r["input"]-r["cached"] for r in rows if r["ok"])
    boundary = rows[64]["start"]
    refill = [line for line in lines if datetime.datetime.fromisoformat(line[:26] + "+00:00").timestamp() >= boundary]
    refill_tokens = sum(int(re.search(r"#new-token: (\d+)", line)[1]) for line in refill)
    d=slot/"delay-delta.json"
    reasons=collections.Counter()
    if d.exists():
        for k,v in read(d).items():
            reason=re.search(r'output_reason="([^"]*)"',k)[1]
            reasons[reason]+=int(v)
    return len(lines),new,reasons,len(refill),refill_tokens


def aggregate(slots):
    rr=[];it=[];oo=[];tensor=[];nb=nt=0;ds=collections.Counter()
    refill_batches = refill_tokens = 0
    for s in slots:
        rows,i,o=load(s)
        rr.extend(rows);it.extend(i);oo.append(o)
        tensor+=active_samples(s,rows)
        b,t,c,refill_n,refill_t=details(s,rows);nb+=b;nt+=t;ds.update(c)
        refill_batches += refill_n
        refill_tokens += refill_t
    m=summarize(rr,it,oo)
    for key,sub in (("first",[r for r in rr if r["i"]<64]),("refill",[r for r in rr if r["i"]>=64])):
        sub = [r for r in sub if r["ok"]]
        m[key+"_hit"]=100*sum(r["cached"] for r in sub)/sum(r["input"] for r in sub)
        m[key+"_cold"]=sum(r["cached"]==0 for r in sub)
    assert tensor and nb
    m.update(batches=nb,new_tokens=nt,avg_new=nt/nb,tensor50=pct(tensor,.50),tensor95=pct(tensor,.95),
             active_samples=len(tensor),delay_passes=ds["delay"],delay_reasons=dict(ds))
    m.update(rounds=len(slots), refill_batches=refill_batches,
             refill_new_per_batch=refill_tokens/refill_batches if refill_batches else None)
    return m


def measure(slot,ref,hot):
    m=aggregate([slot])
    rows=sorted(map(json.loads,(slot/"requests.jsonl").read_text().splitlines()),key=lambda r:r["i"])
    other=sorted(map(json.loads,(ref/"requests.jsonl").read_text().splitlines()),key=lambda r:r["i"])
    if hot:
        assert [(r["i"],r["output"]) for r in rows]==[(r["i"],r["output"]) for r in other]
        assert {g["first1500"] for g in read(slot/"groups.json")}=={g["first1500"] for g in read(ref/"groups.json")}
        assert not ({r["sha256"] for r in rows}&{r["sha256"] for r in other})
    else:
        keys=("i","sha256","group","input","output")
        assert all([a[k] for k in keys]==[b[k] for k in keys] for a,b in zip(rows,other))
    return m


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds",type=Path,nargs="+")
    folders=parser.parse_args().rounds
    print(json.dumps(aggregate(folders),indent=2))
