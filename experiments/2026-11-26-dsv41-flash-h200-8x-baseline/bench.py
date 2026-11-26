import array,hashlib,itertools,json,os,time
from sglang.benchmark import serving

raw_path=os.environ["H200_REQUEST_AUDIT"]
numbers=itertools.count()
original=serving.ASYNC_REQUEST_FUNCS["sglang"]
with open(raw_path,"x",buffering=1) as log:
    async def checked(request_func_input, pbar=None):
        request=request_func_input
        sequence=next(numbers)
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
            "e2e_s":elapsed,"tpot_s":(elapsed-result.ttft)/(want-1) if not reason else None,
            "cached_tokens":getattr(result,"cached_tokens",None),
        }
        log.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        return result
    serving.ASYNC_REQUEST_FUNCS["sglang"]=checked
    serving.cli_main()

