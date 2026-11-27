"""归并五轮验收与独立的 GPU 时间线，数值只来自服务器归档。"""
from pathlib import Path
import csv,json,math,statistics as st,sys,datetime,subprocess,collections
p=Path(__file__).resolve().parent
dirs=[p.parent/"xjj02-dsv41-32k-v2-r5",p.parent/"mixed-c64-pdi1-20261127",p]
def read(f):return json.loads(f.read_text())
def loadcsv(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def pct(xs,q):
    a=sorted(xs);f=(len(a)-1)*q;i=int(f)
    return a[i]+(a[math.ceil(f)]-a[i])*(f-i)
def savecsv(f,rows):
    with f.open("w") as out:
        w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)
def score():
    output=[];paired=[]
    for index,folder in enumerate(dirs):
        summary=next(x for x in loadcsv(folder/"points.csv") if x["point"]=="mixed-c64")
        first=[];refill=[];all_itl=[];long_gaps=0;n=0;cache=0;tokens=0;total_seconds=0
        for i in range(1,6):
            slot=folder/"mixed-c64"/f"r{i:02d}";v=read(slot/"verified.json")
            orig=slot/v["attempt"]
            audit=[json.loads(l) for l in (orig/"requests.jsonl").open()]
            off=read(orig/"official.jsonl")
            assert len(audit)==320==v["successful"] and all(r["complete"] and r["cached_tokens"]==0 for r in audit)
            assert v["output_tokens"]==off["total_output_tokens"]==174080
            n+=v["successful"];tokens+=v["output_tokens"];cache+=v["cached_tokens"];total_seconds+=v["duration"]
            for r in audit:(first if r["request_index"]<64 else refill).append(r["ttft_s"])
            for vals in off["itls"]:
                all_itl.extend(vals)
                if vals and max(vals)>=1:long_gaps+=1
            paired.append(dict(pdi=index,round=i,output_tps=v["output_tps"],ttft95_ms=v["ttft_p95_ms"],itl99_ms=v["itl_p99_ms"]))
        ttft=pct(first+refill,.95)*1000;itl=pct(all_itl,.99)*1000;tps=st.median(t["output_tps"] for t in paired if t["pdi"]==index)
        assert abs(ttft-float(summary["ttft_p95_ms"]))<.01 and abs(itl-float(summary["itl_p99_ms"]))<.01 and abs(tps-float(summary["output_tok_s"]))<.01
        gap=max(0,ttft/5000-1,itl/160-1,1-tps/2160)
        output.append(dict(pdi=index,successful=n,output_tokens=tokens,cached_tokens=cache,measured_s=total_seconds,ttft95_ms=ttft,itl99_ms=itl,output_tps=tps,max_relative_excess_pct=gap*100,
                           firstwave_ttft95_s=pct(first,.95),refill_ttft95_s=pct(refill,.95),requests_with_1s_itl=long_gaps,itl999_ms=1000*pct(all_itl,.999)))
    savecsv(p/"three-way-slo.csv",output);savecsv(p/"paired-rounds.csv",paired)
    print("SLO",json.dumps(output),flush=True)
def timing():
    traces=[p.parent/"mixed-c64-step-trace-20261127",dirs[1]/"timeline",p/"timeline"]
    output=[]
    for i,folder in enumerate(traces):
        pairs=loadcsv(folder/"rank0-transitions.csv"); batches=loadcsv(folder/"rank0-batches.csv")
        separate=[x for x in pairs if int(x["ps"])];plain=[x for x in pairs if not int(x["ps"])]
        eight=[x for x in separate if all(int(r["bs"])==1 and int(r["tok"])==8192 for r in batches[int(x["prev"])+1:int(x["cur"])])]
        if not separate:raise ValueError("PDI trace does not cover Prefill insertion")
        output.append(dict(pdi=i,steps=len(batches),between_decode=len(pairs),with_prefill=len(separate),max_consecutive_prefills=max(int(r["ps"]) for r in separate),
                    wait_with_prefill_median_ms=st.median(float(r["wait"]) for r in separate),wait_with_prefill_max_ms=max(float(r["wait"]) for r in separate),
                    avg_wait_per_decode_interval_ms=st.mean(float(r["wait"]) for r in pairs),pure_8k_intervals=len(eight),pure_8k_wait_ms=st.median(float(r["wait"]) for r in eight) if eight else None,
                    following_step_ms=st.median(float(r["step"]) for r in separate),ordinary_step_ms=st.median(float(r["step"]) for r in plain)))
    savecsv(p/"three-way-trace.csv",output);print("TRACE",json.dumps(output),flush=True)
if __name__=="__main__":
    {"score":score,"timing":timing}[sys.argv[1]]()
