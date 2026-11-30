"""记录原生 /generate 的流事件、计数和可复核的延迟统计。"""
import argparse
import array
import asyncio
import gzip
import hashlib
import json
import os
import random
import time
import uuid
from functools import lru_cache
from pathlib import Path


MIX = ((2048, 512), (2048, 512), (8192, 128), (512, 1024))
TOKENIZER = "/models/DeepSeek-V4.1-Flash-1017"
SPEC_FIELDS = ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts",
               "spec_accept_length", "spec_accept_rate")


def stream_statistics(events):
    raw, per_token = [], []
    for (previous, count), (now, total) in zip(events, events[1:]):
        gap, delta = now - previous, total - count
        raw.append(gap)
        per_token.extend([gap / delta] * delta)
    return raw, per_token


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.getenv("STUDY_TOKENIZER", TOKENIZER), trust_remote_code=True)


def dataset(family, isl, osl, count, seed):
    import numpy as np
    from sglang.benchmark.datasets.random import sample_random_requests

    if family == "mixed":
        if count % 4:
            raise ValueError("混合负载请求数须为 4 的倍数")
        rng = random.Random(seed)
        shapes = [shape for _ in range(count // 4) for shape in rng.sample(MIX, 4)]
    else:
        shapes = [(isl, osl)] * count
    groups = {}
    for i, shape in enumerate(dict.fromkeys(MIX if family == "mixed" else shapes)):
        group_seed = int(np.random.SeedSequence([seed, i]).generate_state(1)[0]) if family == "mixed" else seed
        random.seed(group_seed)
        np.random.seed(group_seed)
        groups[shape] = iter(sample_random_requests(
            input_len=shape[0], output_len=shape[1], num_prompts=shapes.count(shape),
            range_ratio=1.0, tokenizer=tokenizer(), dataset_path="", random_sample=False, return_text=False,
        ))
    return [next(groups[shape]) for shape in shapes]


async def run_load(url, family, isl, osl, concurrency, count, seed, on_first=None, on_send=None):
    import aiohttp
    import orjson

    prompts = dataset(family, isl, osl, count, seed)
    salt = uuid.uuid4().hex
    sem = asyncio.Semaphore(concurrency)
    key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900, connect=15, sock_read=180),
                                     connector=aiohttp.TCPConnector(limit=concurrency), headers=headers) as client:
        async def request(i, prompt):
            payload = orjson.dumps({"input_ids": prompt.prompt, "stream": True, "cache_salt": f"{salt}-{i}",
                                     "sampling_params": {"temperature": 0, "ignore_eos": True,
                                                         "max_new_tokens": prompt.output_len}})
            async with sem:
                if on_send is not None:
                    on_send(i, prompt.prompt_len, prompt.output_len)
                sent = time.time()
                start = time.perf_counter()
                events, final_meta = [], None
                done = False
                async with client.post(url + "/generate", data=payload,
                                       headers={"Content-Type": "application/json"}) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        now = time.perf_counter() - start
                        if not line.startswith(b"data: "):
                            continue
                        body = line[6:].strip()
                        if body == b"[DONE]":
                            done = True
                            continue
                        data = orjson.loads(body)
                        if "error" in data:
                            raise ValueError(f"生成请求 {i} 返回错误")
                        meta = data["meta_info"]
                        total = meta["completion_tokens"]
                        if total > (events[-1][1] if events else 0):
                            events.append([now, total])
                            if len(events) == 1 and on_first is not None:
                                on_first(i, prompt.prompt_len, prompt.output_len)
                        final_meta = meta
                end = time.time()
            if (not done or not events or final_meta["prompt_tokens"] != prompt.prompt_len
                    or final_meta["cached_tokens"] != 0 or events[-1][1] != prompt.output_len
                    or final_meta["finish_reason"]["type"] != "length"):
                raise ValueError(f"请求 {i} 的长度、缓存或流结束校验失败")
            return dict(index=i, input_tokens=prompt.prompt_len, output_tokens=prompt.output_len,
                        prompt_ids_sha256=hashlib.sha256(array.array("I", prompt.prompt).tobytes()).hexdigest(),
                        send_unix=sent, end_unix=end, cached_tokens=final_meta["cached_tokens"], events=events,
                        **{k: final_meta[k] for k in SPEC_FIELDS if k in final_meta})

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(request(i, prompt)) for i, prompt in enumerate(prompts)]
    rows = [task.result() for task in tasks]
    return dict(family=family, isl=isl, osl=osl, concurrency=concurrency, count=count, seed=seed, rows=rows,
                start_unix=min(r["send_unix"] for r in rows), end_unix=max(r["end_unix"] for r in rows))


def summarize(result):
    import numpy as np

    rows = result["rows"]
    all_chunks, all_tokens, steady_chunks, steady_tokens, ttfts = [], [], [], [], []
    good, raw_good = 0, 0
    first_cohort = sorted(rows, key=lambda r: r["send_unix"])[:result["concurrency"]]
    steady_start = max(r["send_unix"] + r["events"][0][0] for r in first_cohort)
    steady_end = min(r["end_unix"] for r in first_cohort)
    for r in rows:
        raw, token = stream_statistics(r["events"])
        ttft = r["events"][0][0]
        ttfts.append(ttft)
        all_chunks.extend(raw)
        all_tokens.extend(token)
        if raw and ttft <= 5:
            good += np.percentile(token, 99) <= .16
            raw_good += np.percentile(raw, 99) <= .16
        for (previous, prior_count), (now, total) in zip(r["events"], r["events"][1:]):
            if steady_start <= r["send_unix"] + previous and r["send_unix"] + now <= steady_end:
                steady_chunks.append(now - previous)
                delta = total - prior_count
                steady_tokens.extend([(now - previous) / delta] * delta)
    duration = result["end_unix"] - result["start_unix"]
    total_tokens = sum(r["output_tokens"] for r in rows)
    counts = {key: sum(r.get(key, 0) for r in rows) for key in SPEC_FIELDS[:3]}
    spec_count = sum("spec_verify_ct" in r for r in rows)
    if spec_count and spec_count != len(rows):
        raise ValueError("仅部分请求包含 speculative counters")

    def p(values, quantile):
        return float(np.percentile(values, quantile)) * 1000 if values else None

    return {**{k: v for k, v in result.items() if k != "rows"},
            "duration_s": duration, "input_tps": sum(r["input_tokens"] for r in rows) / duration,
            "output_tps": total_tokens / duration, "output_tokens": total_tokens,
            "ttft_p95_ms": p(ttfts, 95), "token_itl_p99_ms": p(all_tokens, 99),
            "sse_gap_p99_ms": p(all_chunks, 99), "sse_samples": len(all_chunks), "token_itl_samples": len(all_tokens),
            "goodput_req_s": float(good) / duration, "sse_goodput_req_s": float(raw_good) / duration,
            "good_requests": int(good), "sse_good_requests": int(raw_good),
            "steady_sse_gap_p99_ms": p(steady_chunks, 99), "steady_token_itl_p99_ms": p(steady_tokens, 99),
            "steady_sse_count": len(steady_chunks), "steady_duration_s": max(0, steady_end - steady_start),
            "accept_length": total_tokens / counts["spec_verify_ct"] if spec_count else None,
            "accept_rate": counts["spec_num_correct_drafts"] / counts["spec_num_proposed_drafts"] if spec_count else None,
            **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--family", choices=("decode", "prefill", "mixed"), required=True)
    for field in ("isl", "osl", "concurrency", "count", "seed"):
        parser.add_argument("--" + field, required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("output")
    out.mkdir(parents=True, exist_ok=False)
    result = asyncio.run(run_load(**args))
    with gzip.open(out / "requests.jsonl.gz", "xt") as stream:
        for row in result["rows"]:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    stats = summarize(result)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
