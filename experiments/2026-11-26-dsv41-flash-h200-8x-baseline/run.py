"""在运行中的服务旁调用同版本 SGLang 官方客户端，分开保存预热及测量。"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "/models/DeepSeek-V4.1-Flash-1017"
SHAPES = [(8192, 128), (512, 1024), (2048, 512)]
CONCURRENCY = [1, 8, 32, 64, 128]

def write_state(**data):
    path = ROOT / "state.json"
    draft = path.with_suffix(".new")
    draft.write_text(json.dumps(dict(at=time.time(), **data)))
    draft.replace(path)
    print(data, flush=True)

def phase(isl, osl, concurrency, name, count, repeat=1):
    tag = f"{isl}-{osl}-c{concurrency}-{name}-r{repeat}"
    folder = ROOT / tag
    folder.mkdir()
    command = [
        sys.executable, "-u", str(ROOT / "bench.py"),
        "--backend", "sglang", "--tokenize-prompt", "--base-url", "http://127.0.0.1:8000",
        "--model", MODEL, "--tokenizer", MODEL,
        "--dataset-name", "random-ids", "--random-input-len", str(isl),
        "--random-output-len", str(osl), "--random-range-ratio", "1.0",
        "--max-concurrency", str(concurrency), "--num-prompts", str(count),
        "--request-rate", "inf", "--seed", str(20261126 if name=="measure" else 7126),
        "--extra-request-body", json.dumps({"cache_salt": ROOT.name + tag}),
        "--temperature", "0", "--warmup-requests", "0", "--disable-tqdm",
        "--output-details", "--cache-report", "--output-file", "official.jsonl",
    ]
    (folder/"command.json").write_text(json.dumps(command, indent=2))
    write_state(stage=tag, count=count)
    with (folder/"client.log").open("x") as log:
        subprocess.run(command, cwd=folder, env={**os.environ, "H200_REQUEST_AUDIT":"requests.jsonl"},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads((folder/"official.jsonl").read_text())
    rows = [json.loads(x) for x in (folder/"requests.jsonl").read_text().splitlines()]
    if not (len(rows)==result["completed"]==count and
            all(r["complete"] and r["input_tokens"]==isl and r["output_tokens"]==osl for r in rows) and
            set(result["input_lens"])=={isl} and set(result["output_lens"])=={osl} and
            result["total_output_tokens"]==count*osl):
        raise RuntimeError(f"{tag}: 请求数、长度或生成结果核验失败")
    if not math.isclose(result["output_throughput"],count*osl/result["duration"],rel_tol=1e-7):
        raise RuntimeError(f"{tag}: 吞吐核验失败")
    ordered=sorted(r["ttft_s"]*1000 for r in rows)
    left, fraction=divmod((count-1)*0.95,1)
    i=int(left)
    p95=ordered[i]+fraction*(ordered[min(i+1,count-1)]-ordered[i])
    if abs(p95-result["p95_ttft_ms"])>0.01:
        raise RuntimeError(f"{tag}: TTFT P95 核验失败")
    keys=["completed","duration","total_input_tokens","total_output_tokens","output_throughput",
          "median_ttft_ms","p95_ttft_ms","median_tpot_ms","p95_tpot_ms",
          "median_e2e_latency_ms","p95_e2e_latency_ms","concurrency","cache_report"]
    summary={k:result[k] for k in keys}
    summary.update(tag=tag,isl=isl,osl=osl,limit=concurrency,phase=name,
                   start=min(r["start_unix"] for r in rows),end=max(r["end_unix"] for r in rows))
    (folder/"verified.json").write_text(json.dumps(summary,indent=2))
    with (ROOT/"rounds.jsonl").open("a") as rounds:
        rounds.write(json.dumps(summary)+"\n")
    return summary

def point(isl, osl, concurrency, repeat=1):
    phase(isl,osl,concurrency,"warmup",max(2,concurrency),repeat)
    if not (ROOT/"monitoring-verified").exists():
        write_state(stage="waiting_for_live_monitoring")
        while not (ROOT/"monitoring-verified").exists():
            time.sleep(2)
    return phase(isl,osl,concurrency,"measure",max(100,5*concurrency),repeat)

def main():
    for isl,osl in SHAPES:
        curve={c:point(isl,osl,c) for c in CONCURRENCY}
        for lower,upper in zip(CONCURRENCY,CONCURRENCY[1:]):
            a,b=curve[lower],curve[upper]
            if b["output_throughput"] <= 1.10*a["output_throughput"] and b["p95_e2e_latency_ms"]>1.10*a["p95_e2e_latency_ms"]:
                middle=(lower+upper)//2
                point(isl,osl,middle)
                point(isl,osl,lower,2)
                point(isl,osl,upper,2)
                break
    write_state(stage="complete")

if __name__=="__main__":
    os.chdir(ROOT)
    try:
        main()
    except Exception as exc:
        write_state(stage="failed",error=str(exc))
        raise
