"""汇总原配方五轮测量与单独的 profiler 窗口。"""
from pathlib import Path
import json,csv,datetime,subprocess,statistics as st
p=Path(__file__).resolve().parent
old=p.parent/"xjj02-dsv41-32k-v2-r5"
def read(f):return json.loads(f.read_text())
def point(folder):
    return next(r for r in csv.DictReader((folder/"points.csv").open()) if r["point"]=="mixed-c64")
rows=[point(old),point(p)];original,test=rows
def val(row,k):return float(row[k])
comparison={}
for k in ("ttft_p95_ms","itl_p99_ms","output_tok_s","tpot_p50_ms","e2e_p95_ms","accepted_round_success_pct"):
    a,b=[val(r,k) for r in rows];comparison[k]=dict(pdi0=a,pdi1=b,change_pct=(b/a-1)*100 if a else None)
gates={"ttft":val(test,"ttft_p95_ms")<=5000,"itl":val(test,"itl_p99_ms")<=160,
       "throughput":val(test,"output_tok_s")>=2160,"complete":int(test["successful_requests"])==1600}
paired=[]
for i in range(1,6):
    a,b=[read(folder/"mixed-c64"/f"r{i:02d}"/"verified.json") for folder in (old,p)]
    paired.append(dict(round=i,base_tps=a["output_tps"],test_tps=b["output_tps"],base_ttft95=a["ttft_p95_ms"],test_ttft95=b["ttft_p95_ms"],base_itl99=a["itl_p99_ms"],test_itl99=b["itl_p99_ms"]))
with (p/"paired-rounds.csv").open("w") as f:
    writer=csv.DictWriter(f,list(paired[0]));writer.writeheader();writer.writerows(paired)
def utc(t):return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
jit=[]
for i in range(1,6):
    b=read(p/"mixed-c64"/f"r{i:02d}"/"verified.json")
    lines=subprocess.run(["docker","logs","--timestamps","--since",utc(b["start"]),"--until",utc(b["end"]),"dsv41-mixed-c64-pdi1-20261127"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True).stdout.decode(errors="replace").splitlines()
    jit.append(sum("to compile after serving started" in l for l in lines))
result=dict(comparison=comparison,gates=gates,all_pass=all(gates.values()),rounds=paired,jit_message_counts=jit)
def percentile(v,q):
    x=sorted(v);z=(len(x)-1)*q;i=int(z)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(z-i)
for name,folder in [("baseline_tail",old),("candidate_tail",p)]:
    first=[];refill=[];stalls=0;itl=[]
    for i in range(1,6):
        slot=folder/"mixed-c64"/f"r{i:02d}"
        d=slot/read(slot/"verified.json")["attempt"]
        for line in (d/"requests.jsonl").open():
            r=json.loads(line)
            (first if r["request_index"]<64 else refill).append(r["ttft_s"])
        for values in read(d/"official.jsonl")["itls"]:
            if values:
                itl.extend(values)
                stalls+=int(max(values)>=1)
    result[name]=dict(initial_ttft95_s=percentile(first,.95),refill_ttft95_s=percentile(refill,.95),
                      reqs_with_1s_itl=stalls,itl999_ms=percentile(itl,.999)*1000)
(p/"slo-comparison.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
