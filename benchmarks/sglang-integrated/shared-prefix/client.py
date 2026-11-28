"""保留原生 GSP 数据集、打乱顺序和请求实现，记录请求分组与服务端 SSE 元数据。"""
import collections
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

from sglang.benchmark import serving

native_dataset=serving.get_dataset
native_request=serving.ASYNC_REQUEST_FUNCS["sglang"]
native_meta=serving._record_server_prompt_len
index=itertools.count()
identity={}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def dataset(args,tokenizer,model_id=None):
    rows=native_dataset(args,tokenizer,model_id)
    groups=collections.defaultdict(list)
    for row in rows:
        groups[row.prompt[:1500]].append(row.prompt)
    assert len(groups)==16 and all(len(v)==20 for v in groups.values()) and len(set(r.prompt for r in rows))==320
    report=[]
    for prompts in groups.values():
        shared=os.path.commonprefix(prompts)
        group=digest(shared)
        report.append(dict(group=group,first1500=digest(shared[:1500]),shared_text_tokens=len(tokenizer.encode(shared)),count=len(prompts)))
        for prompt in prompts:
            identity[prompt]=(group,digest(prompt))
    Path("groups.json").write_text(json.dumps(report,indent=2))
    return rows


def record(data,out):
    native_meta(data,out)
    meta=data.get("meta_info",{})
    if "completion_tokens" in meta:
        out.observed_completion=meta["completion_tokens"]
        if meta["completion_tokens"]>0 and not hasattr(out,"first_token_event"):
            out.first_token_event=time.perf_counter()-out.start_time
    if "cached_tokens" in meta:
        out.observed_cached=meta["cached_tokens"]
    if "prompt_tokens" in meta:
        out.observed_prompt=meta["prompt_tokens"]
    if "prefill_finished_time" in meta and "forward_entry_time" in meta:
        out.prefill_window=(meta["forward_entry_time"],meta["prefill_finished_time"])


async def request(request_func_input,pbar=None):
    req=request_func_input
    i=next(index)
    assert "cache_salt" not in (req.extra_request_body or {})
    group,fingerprint=identity[req.prompt]
    start=time.time()
    out=await native_request(req,pbar)
    if hasattr(out,"observed_completion"):
        out.output_len=out.observed_completion
    if not out.generated_text and hasattr(out,"first_token_event"):
        out.ttft=out.first_token_event
    row=dict(i=i,group=group,sha256=fingerprint,start=start,end=time.time(),ok=out.success,
             input=getattr(out,"observed_prompt",None),output=getattr(out,"observed_completion",None),
             cached=getattr(out,"observed_cached",None),ttft=out.ttft,e2e=out.latency,
             prefill_window=getattr(out,"prefill_window",None))
    log.write(json.dumps(row,ensure_ascii=True)+"\n")
    return out


if __name__=="__main__":
    serving.get_dataset=dataset
    serving._record_server_prompt_len=record
    serving.ASYNC_REQUEST_FUNCS["sglang"]=request
    with Path("requests.jsonl").open("x",buffering=1) as log:
        serving.cli_main()
