"""在独立目录运行约两分钟的真实流式检查，复用正式客户端、互斥和核验。"""
import argparse
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from sglang.benchmark import serving
import baseline as suite
import bench

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--tokenizer",required=True)
    parser.add_argument("--machine")
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    parser.add_argument("--gpu-metrics-url")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--lock-file",type=Path,default=Path.home()/".cache"/"sglang-baseline.lock")
    args = parser.parse_args()
    args.seed, args.repeats, args.action = 20261126, 1, "check"
    args.url = args.url.rstrip("/")
    os.umask(0o077)
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    args.lock_file.parent.mkdir(parents=True,exist_ok=True)
    with args.lock_file.open("a") as handle:
        suite.lock(handle)
        suite.save(root/"manifest.json",suite.snapshot(args))
        suite.wait_for_idle(args.url)
        tok=serving.get_tokenizer(args.tokenizer)
        eos=tok.eos_token_id
        if eos is None or tok.decode([eos],skip_special_tokens=True)!="":
            raise ValueError("无法用该 tokenizer 的 EOS 验证空文本单 token")
        native=serving.ASYNC_REQUEST_FUNCS["sglang"]
        serving._record_server_prompt_len=bench.record_stream_metadata
        os.environ["SGLANG_IS_IN_CI"]="0"
        stop=threading.Event()
        sampler=threading.Thread(target=suite.sample_loop,args=(args,root,stop))
        sampler.start()
        start=time.monotonic()
        results=[]
        def run(label,point,n,extra=None):
            folder=root/f"{len(results)+1:03d}-{label}"
            folder.mkdir()
            os.environ["SGL_SUITE_SALT"]=f"{root.name}-{folder.name}"
            serving.get_dataset=bench.mixed_dataset if point.family=="mixed" else bench.native_dataset
            sys.argv=["bench.py","--backend","sglang","--tokenize-prompt","--base-url",args.url,
                      "--model",args.model,"--tokenizer",args.tokenizer,"--dataset-name","random-ids",
                      "--random-input-len",str(point.isl or 2048),"--random-output-len",str(point.osl or 512),
                      "--num-prompts",str(n),"--random-range-ratio","1","--request-rate","inf",
                      "--max-concurrency",str(point.concurrency),"--seed",str(args.seed+len(results)),
                      "--temperature","0","--warmup-requests","0","--disable-tqdm","--output-details",
                      "--cache-report","--output-file",str(folder/"official.jsonl")]
            if extra:
                sys.argv+=["--extra-request-body",json.dumps(extra)]
            suite.save(folder/"command.json",sys.argv)
            with (folder/"requests.jsonl").open("x",buffering=1) as audit,(folder/"client.log").open("x") as log:
                serving.ASYNC_REQUEST_FUNCS["sglang"]=bench.audit_handler(native,audit)
                with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    serving.cli_main()
            result=suite.verify(folder,point,n)
            rows=[json.loads(s) for s in (folder/"requests.jsonl").read_text().splitlines()]
            result["empty_text_requests"]=sum(r["empty_text"] for r in rows)
            if extra and result["empty_text_requests"]!=n:
                raise ValueError("特殊 token 探针未复现空文本，不能视为边界验证通过")
            result["label"]=label
            suite.save(folder/"verified.json",result)
            results.append(result)
            print(label,n,"verified",flush=True)
        try:
            run("eos",suite.Point("prefill",512,1,1),2,{"sampling_params":{
                "temperature":0,"ignore_eos":True,"max_new_tokens":1,"skip_special_tokens":True,
                "logit_bias":{str(eos):100.0}}})
            run("32k-prefill",suite.Point("prefill",32768,1,2),4)
            run("decode",suite.Point("decode",512,1024,4),4)
            run("mixed",suite.Point("mixed",0,0,4),4)
            while time.monotonic()-start<111:
                run("prefill",suite.Point("prefill",8192,1,2),4)
            suite.wait_for_idle(args.url)
            suite.save(root/"smoke.json",dict(elapsed_seconds=time.monotonic()-start,
                       requests=sum(r["requests"] for r in results),rounds=results))
        finally:
            stop.set()
            sampler.join()

if __name__=="__main__":
    main()
