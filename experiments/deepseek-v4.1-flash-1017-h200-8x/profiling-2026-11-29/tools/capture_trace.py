#!/usr/bin/env python3
"""用固定种子的真实压测流量触发 SGLang 短窗口采集。"""

import argparse
import asyncio
import gzip
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

from measure import run_load


DCGM_FIELDS = {
    "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": "tensor_active",
    "DCGM_FI_PROF_TENSOR_UTIL_RATIO": "tensor_active",
    "DCGM_FI_PROF_SM_ACTIVE": "sm_active",
    "DCGM_FI_PROF_DRAM_ACTIVE": "dram_active",
}


def dcgm_values(text):
    from prometheus_client.parser import text_string_to_metric_families

    values = {}
    lines = "\n".join(line for line in text.splitlines() if line.partition("{")[0] in DCGM_FIELDS)
    for family in text_string_to_metric_families(lines):
        for sample in family.samples:
            gpu = sample.labels.get("gpu", "")
            if gpu.isdigit() and 0 <= sample.value <= 1:
                values.setdefault(DCGM_FIELDS[sample.name], {})[gpu] = sample.value
    return values


def sample_dcgm(url, output, stop):
    with output.open("x", buffering=1) as stream:
        while not stop.is_set():
            sample = {"time_unix": time.time()}
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    sample.update(dcgm_values(response.read().decode()))
            except (OSError, ValueError) as error:
                sample["error_type"] = type(error).__name__
            stream.write(json.dumps(sample, separators=(",", ":")) + "\n")
            stop.wait(1)


def request(url, endpoint, payload=None):
    key = os.getenv("SGLANG_ADMIN_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps(payload).encode() if payload is not None else b"{}"
    req = urllib.request.Request(url + "/" + endpoint, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=90) as response:
        return dict(status=response.status, response=response.read().decode().strip())


async def capture(args):
    root = args.output.resolve()
    root.mkdir(parents=True)
    trace = root / "trace"
    trace.mkdir()
    control = dict(backend=args.backend, family=args.family, isl=args.isl, osl=args.osl,
                   concurrency=args.concurrency, count=args.count, seed=args.seed, num_steps=args.steps,
                   decode_trigger=args.trigger)
    payload = dict(output_dir=str(trace), profile_prefix=args.family, num_steps=args.steps,
                   activities=["CPU", "GPU"] if args.backend == "torch" else ["CUDA_PROFILER"],
                   detailed_annotations=True, profile_by_stage=False, with_stack=False,
                   record_shapes=False, merge_profiles=False)
    trigger = None
    seen_first = set()
    stop_sampling = threading.Event()
    sampler = None
    if args.dcgm_url:
        sampler = threading.Thread(target=sample_dcgm, args=(args.dcgm_url, root / "dcgm.jsonl", stop_sampling))
        sampler.start()

    async def arm(reason, index=None):
        control.update(trigger=reason, trigger_index=index, arm_unix=time.time())
        control.update(await asyncio.to_thread(request, args.url, "start_profile", payload))
        control["ack_unix"] = time.time()

    def on_first(index, _isl, _osl):
        nonlocal trigger
        if args.family == "decode" and trigger is None and index < args.concurrency:
            seen_first.add(index)
            target = args.concurrency if args.trigger == "steady" else max(1, args.concurrency // 8)
            if len(seen_first) == target:
                control["initial_first_tokens_at_trigger"] = target
                trigger = asyncio.create_task(arm("initial_cohort_first_tokens", index))

    def on_send(index, isl, _osl):
        nonlocal trigger
        if args.family == "mixed" and trigger is None and isl == 8192 and index >= args.concurrency + 32:
            trigger = asyncio.create_task(arm("late_8k_request", index))

    try:
        if args.family == "prefill":
            trigger = asyncio.create_task(arm("before_prefill_queue"))
            await trigger
        result = await run_load(args.url, args.family, args.isl, args.osl, args.concurrency,
                                args.count, args.seed, on_first=on_first, on_send=on_send)
        if trigger is None:
            raise RuntimeError("压测未达到采集触发点")
        await trigger
        with gzip.open(root / "requests.jsonl.gz", "xt") as stream:
            for row in result["rows"]:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        control["request_window_unix"] = [result["start_unix"], result["end_unix"]]
        if args.backend == "torch":
            for _ in range(30):
                files = list(trace.glob("*.trace.json.gz"))
                if len(files) == args.ranks:
                    break
                await asyncio.sleep(1)
            if len(files) != args.ranks:
                raise RuntimeError(f"采集得到 {len(files)} 份 Trace，预期 {args.ranks}")
            control["rank_traces"] = len(files)
    except Exception as error:
        control["error_type"] = type(error).__name__
        if trigger is not None:
            # 清理异常中断时可能仍在运行的采集。
            try:
                await trigger
                await asyncio.to_thread(request, args.url, "stop_profile")
            except Exception as stop_error:
                control["stop_error_type"] = type(stop_error).__name__
        raise
    finally:
        if sampler is not None:
            stop_sampling.set()
            sampler.join()
        (root / "profile-control.json").write_text(json.dumps(control, indent=2) + "\n")
    print(json.dumps(control), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", required=True)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--backend", choices=("torch", "nsys"), default="torch")
    cli.add_argument("--family", choices=("prefill", "decode", "mixed"), required=True)
    for name in ("isl", "osl", "concurrency", "seed"):
        cli.add_argument("--" + name, type=int, required=True)
    cli.add_argument("--count", type=int)
    cli.add_argument("--trigger", choices=("steady", "admission"), default="steady")
    cli.add_argument("--steps", type=int, default=16, choices=range(10, 31), metavar="[10–30]")
    cli.add_argument("--ranks", type=int, default=8)
    cli.add_argument("--dcgm-url", default="http://127.0.0.1:9400/metrics")
    args = cli.parse_args()
    if args.count is None:
        args.count = {"prefill": max(args.steps + 8, args.concurrency + 24),
                      "decode": args.concurrency, "mixed": 320}[args.family]
    if args.concurrency < 1 or args.ranks < 1 or args.count < args.concurrency:
        cli.error("需要正数并发、正数 rank 和足够的请求")
    if args.family == "mixed" and args.count < args.concurrency + 36:
        cli.error("混合负载需要覆盖触发采集和目标窗口")
    asyncio.run(capture(args))


if __name__ == "__main__":
    main()
