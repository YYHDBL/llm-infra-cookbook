"""从逐条响应和官方 ITL 样本复算结果，按正式运行时长计算 Goodput。"""
import collections
import argparse
import json
import math
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def pct(values,q):
    a=sorted(values)
    k=(len(a)-1)*q
    i=int(k)
    return a[i]+(a[math.ceil(k)]-a[i])*(k-i)


def load(slot):
    o=read(slot/"official.jsonl")
    rows=sorted(map(json.loads,(slot/"requests.jsonl").read_text().splitlines()),key=lambda r:r["i"])
    assert [r["i"] for r in rows]==list(range(320)) and sum(r["ok"] for r in rows)==o["completed"]
    assert len(o["itls"])==len(o["ttfts"])==len(o["input_lens"])==len(o["output_lens"])==len(rows)
    assert sorted(collections.Counter(r["group"] for r in rows).values())==[20]*16
    for i,r in enumerate(rows):
        if not r["ok"]:
            assert o["errors"][i]
            r["good"]=False
            continue
        assert r["output"]==o["output_lens"][i]==512 and r["input"]==o["input_lens"][i]
        assert 0<=r["cached"]<=r["input"] and r["cached"]==o["cached_tokens"][i] and abs(r["ttft"]-o["ttfts"][i])<1e-6
        r["tpot"]=(r["e2e"]-r["ttft"])*1000/(r["output"]-1)
        r["good"]=bool(o["itls"][i]) and r["ttft"]<=5 and pct(o["itls"][i],.99)<=.160
    assert sum(r["cached"] for r in rows if r["ok"])==o["cache_report"]["total_cached_tokens"]
    return rows,[x for group in o["itls"] for x in group],o


def summarize(rr,itls,officials):
    n=len(rr)
    rr=[r for r in rr if r["ok"]]
    tokens=sum(r["input"] for r in rr)
    cached=sum(r["cached"] for r in rr)
    duration=sum(o["duration"] for o in officials)
    good=sum(r["good"] for r in rr)
    out=dict(n=n,success=len(rr),input=tokens,output=sum(r["output"] for r in rr),
             cached=cached,hit_pct=100*cached/tokens,good=good,goodput=good/duration,duration=duration,
             total_tps=statistics.median((o["total_input_tokens"]+o["total_output_tokens"])/o["duration"] for o in officials),
             output_tps=statistics.median(o["output_throughput"] for o in officials),
             tpot95=pct([r["tpot"] for r in rr],.95),itl99=1000*pct(itls,.99),
             slow_pct=100*sum(x>.160 for x in itls)/len(itls),intervals=len(itls),
             input_min=min(r["input"] for r in rr),input_max=max(r["input"] for r in rr))
    for group,sub in (("all",rr),("first",[r for r in rr if r["i"]<64]),("refill",[r for r in rr if r["i"]>=64])):
        for q in (50,95):
            out[f"{group}{q}"]=pct([r["ttft"] for r in sub],q/100)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds",type=Path,nargs="+",help="每轮含 requests.jsonl 和 official.jsonl 的目录")
    rows,intervals,officials=[],[],[]
    for folder in parser.parse_args().rounds:
        requests,itls,official=load(folder)
        rows.extend(requests)
        intervals.extend(itls)
        officials.append(official)
    print(json.dumps(summarize(rows,intervals,officials),indent=2))
