import array,hashlib,itertools,json,os,time
from copy import copy
from sglang.benchmark import serving

def mixed_dataset(args, tokenizer, model_id=None):
    from baseline import MIX, Point, recipe
    order = recipe(Point("mixed", 0, 0, args.max_concurrency), args.num_prompts, args.seed)
    groups = {}
    for shape in dict.fromkeys(MIX):
        config = copy(args)
        config.random_input_len, config.random_output_len = shape
        config.num_prompts = order.count(shape)
        groups[shape] = iter(native_dataset(config, tokenizer, model_id))
    return [next(groups[shape]) for shape in order]

native_dataset = serving.get_dataset
if os.environ.get("SGL_SUITE_MIXED") == "1":
    serving.get_dataset = mixed_dataset

def audit_handler(original, log):
    numbers = itertools.count()

    async def checked(request_func_input, pbar=None):
        request=request_func_input
        sequence=next(numbers)
        if salt := os.environ.get("SGL_SUITE_SALT"):
            request.extra_request_body = {**request.extra_request_body, "cache_salt": f"{salt}-{sequence}"}
        digest=hashlib.sha256(array.array('I',request.prompt).tobytes()).hexdigest()
        sent=time.time()
        result=await original(request,pbar)
        reason=None
        want=request.output_len
        if not result.success:
            reason="transport_or_http_error"
        elif not result.generated_text or result.ttft<=0:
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
            "output_tokens":result.output_len if result.generated_text and result.ttft>0 else 0,
            "complete":not bool(reason),"failure":reason,"ttft_s":result.ttft if result.ttft>0 else None,
            "e2e_s":elapsed,"tpot_s":(elapsed-result.ttft)/(want-1) if not reason and want>1 else None,
            "reported_input_tokens":result.prompt_len,
            "cached_tokens":getattr(result,"cached_tokens",None),
        }
        log.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        return result
    return checked


if __name__ == "__main__":
    with open(os.environ["H200_REQUEST_AUDIT"],"x",buffering=1) as log:
        serving.ASYNC_REQUEST_FUNCS["sglang"] = audit_handler(serving.ASYNC_REQUEST_FUNCS["sglang"], log)
        serving.cli_main()

