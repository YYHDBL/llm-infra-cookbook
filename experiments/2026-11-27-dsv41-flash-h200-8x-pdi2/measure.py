"""在同一 SGLang 客户端中预热并执行五轮混合请求，逐轮对照原始请求指纹。"""
import json,os,sys,threading,time
from argparse import Namespace
from pathlib import Path
sys.path.insert(0,"/root/.cache/sglang-bench35-32k-v2-reviewed")
import baseline as b
from baseline_report import report
root=Path(__file__).resolve().parent
old=Path("/root/.cache/benchmarks/xjj02-dsv41-32k-v2-r5")
args=Namespace(url="http://127.0.0.1:8000",model="deepseek-v4.1-flash-1017",tokenizer="/models/DeepSeek-V4.1-Flash-1017",machine="xjj02",action="run",seed=20261126,repeats=5,gpu_metrics_url="http://127.0.0.1:9400/metrics")
def fingerprints(slot):
    v=b.read(slot/"verified.json")
    a=sorted((json.loads(l) for l in (slot/v["attempt"]/"requests.jsonl").open()),key=lambda r:r["request_index"])
    return [(r["prompt_ids_sha256"],r["input_tokens"],r["target_output_tokens"]) for r in a]
with (Path.home()/".cache/sglang-baseline.lock").open("a") as lock,(root/".run.lock").open("a") as local:
    b.lock(lock);b.lock(local);spec=b.snapshot(args)
    assert spec==b.read(old/"manifest.json"),"baseline identity mismatch before adding intervention"
    spec["server"]["prefill_decode_interval"]=2
    b.save(root/"manifest.json",spec)
    stop=threading.Event();t=threading.Thread(target=b.sample_loop,args=(args,root,stop),daemon=True);t.start()
    point=b.Point("mixed",0,0,64)
    try:
        b.wait_for_idle(args.url)
        for i in range(6):
            b.run_round(args,root,point,i,(lock,local))
            if i:
                slot=Path(point.name)/f"r{i:02d}"
                assert fingerprints(root/slot)==fingerprints(old/slot),"paired request fingerprint mismatch"
        b.save(root/"state.json",dict(status="measured",time=time.time()))
    finally:
        stop.set();t.join()
report(root)
