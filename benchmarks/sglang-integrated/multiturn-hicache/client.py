"""使用镜像内置样本、随机就绪队列和多轮历史，记录原生 /generate 流事件。"""

import asyncio
import hashlib
import json
import random
import os
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

sys.path.insert(0, str(Path(os.environ["SGLANG_SOURCE"]) / "benchmark" / "hicache"))
import bench_multiturn as native


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


async def generate(http, url, payload, row):
    ids = []
    last_event = None
    meta = {}
    done = False
    start = time.perf_counter()
    row["start"] = time.time()
    try:
        async with http.post(url, json=payload) as response:
            response.raise_for_status()
            async for line in response.content:
                line = line.strip()
                if not line:
                    continue
                if not line.startswith(b"data:"):
                    raise ValueError(f"unexpected SSE line: {line[:160]!r}")
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                received = time.perf_counter()
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                meta = event["meta_info"]
                new_ids = event.get("output_ids") or []
                count = meta["completion_tokens"]
                prev = len(ids)
                if len(new_ids) == count:
                    if count < prev or new_ids[:prev] != ids:
                        raise ValueError("non-monotonic cumulative output_ids")
                    ids = new_ids
                elif len(new_ids) == count - prev:
                    ids.extend(new_ids)
                else:
                    raise ValueError(f"output_ids mismatch: {prev=} {count=} chunk={len(new_ids)}")
                if len(ids) > prev:
                    row["chunk_tokens"].append(len(ids) - prev)
                    if last_event is None:
                        row["ttft"] = received - start
                    else:
                        row["itl_ms"].append((received - last_event) * 1000)
                    last_event = received
        expected = payload["sampling_params"]["max_new_tokens"]
        if not done or len(ids) != expected or meta.get("finish_reason", {}).get("type") != "length":
            raise ValueError(f"unexpected completion: {done=}, generated={len(ids)}, finish={meta.get('finish_reason')}")
        if meta["prompt_tokens"] != len(payload["input_ids"]) or not 0 <= meta["cached_tokens"] <= meta["prompt_tokens"]:
            raise ValueError("prompt/cached token counts inconsistent with submitted input")
        row.update(success=True, output=len(ids), cached=meta["cached_tokens"],
                   cached_tokens_details=meta.get("cached_tokens_details"), output_sha256=digest(ids))
        return ids
    except (aiohttp.ClientError, TimeoutError, ValueError, RuntimeError, KeyError, AttributeError) as exc:
        row.update(error=repr(exc), output=len(ids))
        return None
    finally:
        row["e2e"] = time.perf_counter() - start
        row["end"] = row["start"] + row["e2e"]
        if row["success"] and len(ids) > 1:
            row["tpot"] = (row["e2e"] - row["ttft"]) / (len(ids) - 1)


async def run(args, workload, log):
    # 内置生成器在响应完成时从共享栈取子问题。按会话轮次固定分配同一批样本，以便跨配置复核。
    tasks = set()
    failures = 0
    sent = 0
    peak = 0
    questions = workload.sub_question_inputs
    duration_start = time.perf_counter()
    start = time.time()
    last_end = start

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as http:
        async def one(index, item):
            nonlocal failures, last_end
            session, payload = item
            record = workload.client_records[session]
            turn = record["round"] + 1
            history = record["history"]
            assert payload["input_ids"] == history
            sampling = payload["sampling_params"]
            assert sampling["ignore_eos"] and sampling["temperature"] == 0 and "cache_salt" not in payload
            question_len = args.request_length if turn == 1 else args.sub_question_input_length
            row = dict(i=index, session=session, turn=turn, input=len(history), success=False,
                       ttft=None, tpot=None, cached=None, error=None, itl_ms=[], chunk_tokens=[],
                       prompt_sha256=digest(history), question_sha256=digest(history[-question_len:]))
            ids = await generate(http, workload.url, payload, row)
            last_end = max(last_end, row["end"])
            log.write(json.dumps(row, separators=(",", ":")) + "\n")
            workload.pbar.update()
            if ids is None:
                failures += 1
                return
            history.extend(ids)
            record["round"] = turn
            if turn < record["total_rounds"]:
                q = questions[(turn - 1) * args.num_clients + session]
                history.extend(q.prompt)
                workload.ready_queue.append((session, native.gen_payload(history, q.output_len, args.lora_path)))

        while workload.ready_queue.requests or tasks:
            for task in list(tasks):
                if task.done():
                    tasks.remove(task)
                    task.result()
            if not workload.ready_queue.requests:
                if tasks:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                continue
            if len(tasks) >= args.max_parallel:
                # 保留内置 request_sender 在达到并发上限时的轮询间隔。
                await asyncio.sleep(0.05)
                continue
            item = workload.ready_queue.pop()
            tasks.add(asyncio.create_task(one(sent, item)))
            sent += 1
            peak = max(peak, len(tasks))
            await asyncio.sleep(random.expovariate(args.request_rate))

    workload.pbar.close()
    window = {k: getattr(args, k) for k in (
        "num_clients", "num_rounds", "max_parallel", "request_length", "sub_question_input_length",
        "output_length", "seed", "request_rate", "distribution", "ready_queue_policy", "range_ratio")}
    window.update(start=start, end=last_end, duration=last_end-start, sent=sent, failures=failures,
                  peak_inflight=peak, driver_wall_s=time.perf_counter()-duration_start)
    Path("window.json").write_text(json.dumps(window, indent=2) + "\n")
    print(json.dumps(window), flush=True)
    if failures or sent != workload.total_requests:
        raise RuntimeError(f"incomplete run: {failures=} {sent=} expected={workload.total_requests}")


if __name__ == "__main__":
    args = native.parse_args()
    assert args.api_format == "sglang" and args.disable_auto_run and args.disable_random_sample
    assert args.distribution == "poisson" and args.ready_queue_policy == "random"
    assert not args.enable_round_barrier and args.min_rounds == args.max_rounds == 0
    assert args.range_ratio == 1 and args.request_rate > 0 and args.max_parallel > 0
    assert args.sub_question_input_length > 0
    random.seed(args.seed)
    np.random.seed(args.seed)
    workload = native.WorkloadGenerator(args)
    with Path("requests.jsonl").open("x", buffering=1) as log:
        asyncio.run(run(args, workload, log))
