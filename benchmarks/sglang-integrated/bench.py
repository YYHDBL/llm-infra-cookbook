import array,hashlib,itertools,json,os,random,time
from copy import copy
import numpy as np
from sglang.benchmark import serving

def mixed_dataset(args, tokenizer, model_id=None):
    from baseline import MIX, Point, recipe
    order = recipe(Point("mixed", 0, 0, args.max_concurrency), args.num_prompts, args.seed)
    groups = {}
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        for index,shape in enumerate(dict.fromkeys(MIX)):
            config = copy(args)
            config.seed = int(np.random.SeedSequence([args.seed, index]).generate_state(1)[0])
            # 当前 random-ids 使用全局 RNG；同时给显式读取 config.seed 的版本相同的子种子。
            random.seed(config.seed)
            np.random.seed(config.seed)
            config.random_input_len, config.random_output_len = shape
            config.num_prompts = order.count(shape)
            groups[shape] = iter(native_dataset(config, tokenizer, model_id))
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    return [next(groups[shape]) for shape in order]

native_dataset = serving.get_dataset
native_record_prompt_len = serving._record_server_prompt_len

def record_stream_metadata(data, output):
    native_record_prompt_len(data, output)
    count = (data.get("meta_info") or {}).get("completion_tokens")
    if count is not None:
        output.observed_completion_tokens = count
        if count > 0 and not hasattr(output, "first_token_event_s"):
            output.first_token_event_s = time.perf_counter() - output.start_time

def with_cache_salt(body, salt):
    return {**(body or {}), "cache_salt": salt}

def audit_handler(original, log):
    numbers = itertools.count()

    async def checked(request_func_input, pbar=None):
        request=request_func_input
        sequence=next(numbers)
        if salt := os.environ.get("SGL_SUITE_SALT"):
            request.extra_request_body = with_cache_salt(request.extra_request_body, f"{salt}-{sequence}")
        digest=hashlib.sha256(array.array('I',request.prompt).tobytes()).hexdigest()
        sent=time.time()
        result=await original(request,pbar)
        reason=None
        want=request.output_len
        # 原生客户端可能以目标长度初始化 output_len；只采信 SSE 元数据中的实际生成数。
        result.output_len = getattr(result, "observed_completion_tokens", 0)
        if want == 1 or not result.generated_text:
            result.ttft = getattr(result, "first_token_event_s", 0.0)
        if not result.success:
            reason="transport_or_http_error"
        elif result.output_len<=0 or result.ttft<=0:
            reason="empty_stream"
        elif result.output_len!=want:
            reason="wrong_output_length"
        if reason:
            result.success=False
            if not result.error:
                result.error=reason
        elapsed=result.latency if result.latency>0 else time.time()-sent
        row={
            "request_index":sequence,"prompt_ids_sha256":digest,"start_unix":sent,"end_unix":time.time(),
            "input_tokens":len(request.prompt),"target_output_tokens":want,"client_reported_output_tokens":result.output_len,
            "output_tokens":result.output_len,"empty_text":not bool(result.generated_text),
            "complete":not bool(reason),"failure":reason,"ttft_s":result.ttft if result.ttft>0 else None,
            "e2e_s":elapsed,"tpot_s":(elapsed-result.ttft)/(want-1) if not reason and want>1 else None,
            "reported_input_tokens":result.prompt_len,
            "cached_tokens":getattr(result,"cached_tokens",None),
        }
        log.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        return result
    return checked


if __name__ == "__main__":
    if os.environ.get("SGL_SUITE_MIXED") == "1":
        serving.get_dataset = mixed_dataset
    serving._record_server_prompt_len = record_stream_metadata
    with open(os.environ["H200_REQUEST_AUDIT"],"x",buffering=1) as log:
        serving.ASYNC_REQUEST_FUNCS["sglang"] = audit_handler(serving.ASYNC_REQUEST_FUNCS["sglang"], log)
        serving.cli_main()

