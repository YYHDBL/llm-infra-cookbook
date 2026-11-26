"""一体化 SGLang 服务的 32K 输入基准；plan 和归档校验不依赖推理框架。"""
import argparse
import collections
import dataclasses
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import signal
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIX = ((2048, 512), (2048, 512), (8192, 128), (512, 1024))
LEVELS = (1, 8, 16, 32, 64)
SPEC = "sglang-integrated-32k-v2"
DEFAULT_REPEATS = 5


@dataclasses.dataclass(frozen=True)
class Point:
    family: str
    isl: int
    osl: int
    concurrency: int

    @property
    def name(self):
        return f"{self.family}-{self.isl}x{self.osl}-c{self.concurrency}" if self.isl else f"mixed-c{self.concurrency}"

    @property
    def count(self):
        return max(100, 5 * self.concurrency)

    @property
    def warmup(self):
        return max(4 if self.family == "mixed" else 2, self.concurrency)


def points(spec=SPEC):
    if spec not in (SPEC, "sglang-integrated-40-v1"):
        raise ValueError(f"未知基准规格 {spec}")
    prefill_lengths = (8192, 16384, 32768)
    if spec == "sglang-integrated-40-v1":
        prefill_lengths += (65536,)
    shapes = [("prefill", n, 1) for n in prefill_lengths]
    shapes += [("decode", n, 1024) for n in (512, 8192, prefill_lengths[-1])]
    shapes.append(("mixed", 0, 0))
    return [Point(*shape, c) for shape in shapes for c in LEVELS]


def recipe(point, count, seed):
    if point.family != "mixed":
        return [(point.isl, point.osl)] * count
    if count % 4:
        raise ValueError("混合配比要求请求数是 4 的倍数")
    rng = random.Random(seed)
    return [shape for _ in range(count // 4) for shape in rng.sample(MIX, 4)]


def lock(file):
    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def save(path, value):
    draft = path.with_name(path.name + ".new")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    draft.replace(path)


def read(path):
    return json.loads(path.read_text())


def percentile(samples, fraction):
    ordered = sorted(samples)
    position = (len(ordered) - 1) * fraction
    i = int(position)
    return ordered[i] + (ordered[math.ceil(position)] - ordered[i]) * (position - i)


def verify(folder, point, n):
    official = read(folder / "official.jsonl")
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    counts = collections.Counter(recipe(point, n, 0))
    actual = collections.Counter((r["input_tokens"], r["output_tokens"]) for r in rows)
    server_counts = collections.Counter(zip(official["input_lens"], official["output_lens"], strict=True))
    if (actual != counts or server_counts != counts or official["completed"] != n
            or {r["request_index"] for r in rows} != set(range(n))
            or any(not r["complete"] or not 0 < r["ttft_s"] <= r["e2e_s"] < math.inf
                   or r.get("reported_input_tokens",r["input_tokens"]) != r["input_tokens"]
                   or r["output_tokens"] != r["target_output_tokens"] or r["cached_tokens"] != 0 for r in rows)
            or official["cache_report"]["total_cached_tokens"] != 0):
        raise ValueError(f"{folder}: 请求完成状态、长度配比、缓存或延迟不符合规格")
    total_in = sum(r["input_tokens"] for r in rows)
    total_out = sum(r["output_tokens"] for r in rows)
    duration = official["duration"]
    p95 = percentile([1000 * r["ttft_s"] for r in rows], .95)
    if (total_in != official["total_input_tokens"] or total_out != official["total_output_tokens"]
            or not math.isclose(total_out / duration, official["output_throughput"])
            or not math.isclose(p95, official["p95_ttft_ms"], abs_tol=.001)):
        raise ValueError(f"{folder}: 官方汇总与逐请求记录不一致")
    if point.family == "decode" and not any(official["itls"]):
        raise ValueError(f"{folder}: 没有可用的 ITL 样本")
    return dict(requests=len(rows), successful=official["completed"], cached_tokens=sum(r["cached_tokens"] for r in rows),
                accept_length=official.get("accept_length"),
                input_tokens=total_in, output_tokens=total_out, duration=duration,
                input_tps=total_in/duration, output_tps=total_out/duration,
                ttft_p95_ms=p95, official_ttft_p95_ms=official["p95_ttft_ms"],
                ttft_p99_ms=official["p99_ttft_ms"], itl_p99_ms=official["p99_itl_ms"],
                start=min(r["start_unix"] for r in rows), end=max(r["end_unix"] for r in rows))


def fetch(url, authenticated=False):
    headers = {}
    if authenticated:
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=8) as response:
        return response.read()


METRIC_PREFIXES = ("sglang:num_running_reqs{", "sglang:num_queue_reqs{", "sglang:full_token_usage{",
                   "sglang:token_usage{",
                   "sglang:swa_token_usage{", "sglang:cache_hit_rate{", "sglang:generation_tokens_total{",
                   "DCGM_FI_DEV_GPU_UTIL{", "DCGM_FI_DEV_FB_USED{", "DCGM_FI_PROF_SM_ACTIVE{",
                   "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{", "DCGM_FI_PROF_DRAM_ACTIVE{")

def metrics(url, engine):
    lines = [line for line in fetch(url, engine).decode().splitlines() if line.startswith(METRIC_PREFIXES)]
    if not lines:
        raise ValueError(f"{url} 没有预期的指标")
    return lines


def wait_for_idle(url):
    from prometheus_client.parser import text_string_to_metric_families
    needed = {"sglang:num_running_reqs","sglang:num_queue_reqs"}
    deadline = time.monotonic()+300
    while True:
        lines=metrics(url+"/metrics", True)
        values=[s for family in text_string_to_metric_families("\n".join(lines))
                for s in family.samples if s.name in needed]
        if {s.name for s in values} != needed:
            raise ValueError("缺少运行和排队请求数，无法核对服务是否空闲")
        if all(s.value==0 for s in values):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("等待已有请求排空超过 5 分钟")
        time.sleep(2)


def snapshot(args):
    model_list = json.loads(fetch(args.url + "/v1/models", True))["data"]
    model = next((d for d in model_list if d["id"] == args.model), None)
    if not model:
        raise ValueError(f"服务未列出模型 {args.model}")
    info = json.loads(fetch(args.url + "/server_info", True))
    if info.get("disaggregation_mode") not in (None, "null", "none", "") or "decode" in info:
        raise ValueError("当前规格针对一体化服务")
    limit = model.get("max_model_len") or info.get("context_length")
    matrix = points()
    required = max(p.isl+p.osl for p in matrix)
    if not limit or limit < required:
        raise ValueError(f"完整矩阵要求上下文至少 {required} tokens，当前报告 {limit}")
    from sglang.benchmark import serving
    from baseline_report import dependencies
    dependencies()
    if not callable(serving.ASYNC_REQUEST_FUNCS.get("sglang")) or not callable(serving.get_dataset):
        raise ValueError("当前 SGLang 客户端缺少原生流式或定长数据集接口")
    tok = serving.get_tokenizer(args.tokenizer)
    metrics(args.url + "/metrics", True)
    if args.gpu_metrics_url:
        metrics(args.gpu_metrics_url, False)
    keys = ("model_path","served_model_name","revision","dtype","quantization","kv_cache_dtype","tp_size","ep_size","dp_size",
            "pp_size","max_running_requests","max_prefill_tokens","chunked_prefill_size","speculative_algorithm",
            "speculative_dspark_block_size","enable_hierarchical_cache","mem_fraction_static","attention_backend",
            "dsv4_attn_backend","disable_cuda_graph","cuda_graph_max_bs_decode","version",
            "moe_runner_backend","enable_decoder_swa_bounded_replay","hicache_ratio","hicache_size",
            "hicache_write_policy","hicache_io_backend","hicache_mem_layout","hicache_storage_backend",
            "hicache_storage_prefetch_policy","hicache_host_memory_mode","hicache_host_memory_fraction",
            "hicache_storage_prefetch_retry_poll_interval","hicache_storage_prefetch_retry_max_attempts")
    vocab = hashlib.sha256(json.dumps(tok.get_vocab(),sort_keys=True,ensure_ascii=True).encode()).hexdigest()
    hardware = {"architecture":platform.machine(), "kernel":platform.release()}
    if smi := shutil.which("nvidia-smi"):
        hardware["gpu"] = subprocess.check_output(
            [smi,"--query-gpu=name,uuid,memory.total,driver_version,power.limit","--format=csv,noheader"],
            text=True,timeout=10).splitlines()
    model_files = {}
    for name in ("config.json","model.safetensors.index.json","tokenizer_config.json"):
        path = Path(args.tokenizer)/name
        if path.is_file():
            model_files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.action == "check":
        from bench import mixed_dataset, native_dataset, with_cache_salt
        if with_cache_salt(None, "check") != {"cache_salt":"check"}:
            raise ValueError("缺省请求体未能设置独立 cache_salt")
        for family in ("prefill", "decode", "mixed"):
            point = max((p for p in matrix if p.family == family), key=lambda p:p.isl)
            config=argparse.Namespace(dataset_name="random-ids",random_input_len=point.isl,
                random_output_len=point.osl,num_prompts=4,random_range_ratio=1.0,
                dataset_path="",tokenize_prompt=True,max_concurrency=point.concurrency,seed=args.seed)
            make_dataset=mixed_dataset if point.family=="mixed" else native_dataset
            rows=make_dataset(config,tok,args.model)
            expected=recipe(point,4,args.seed)
            if [(len(r.prompt), r.output_len) for r in rows] != expected:
                raise ValueError(f"客户端生成的请求不符合规格：{point.name}")
    return dict(spec=SPEC, machine=args.machine or platform.node(), url=args.url,
                hardware=hardware,model_file_sha256=model_files,
                model=args.model, tokenizer=args.tokenizer, tokenizer_sha256=vocab, context=limit,
                server={k:info.get(k) for k in keys}, client=importlib.metadata.version("sglang"),
                repeats=args.repeats, seed=args.seed, gpu_metrics_url=args.gpu_metrics_url,
                sources={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ("baseline.py","bench.py")})


def sample_loop(args, root, stop):
    sources = [(args.url+"/metrics", True)]
    if args.gpu_metrics_url:
        sources.append((args.gpu_metrics_url, False))
    while not stop.is_set():
        record = {"time":time.time()}
        for url, engine in sources:
            name = "engine" if engine else "gpu"
            try:
                record[name] = metrics(url, engine)
            except (OSError, ValueError) as exc:
                record[name+"_error"] = str(exc)
        # 每个采样独立结束 gzip 成员；中途停止时已经写完的样本仍可读取。
        with gzip.open(root/"telemetry.jsonl.gz","at") as stream:
            stream.write(json.dumps(record)+"\n")
        stop.wait(5)


def run_round(args, root, point, number, handles):
    slot = root/point.name/("warmup" if number == 0 else f"r{number:02d}")
    slot.mkdir(parents=True, exist_ok=True)
    attempt = slot/uuid.uuid4().hex
    attempt.mkdir()
    seed = args.seed + number if number else args.seed - 1
    n = point.count if number else point.warmup
    isl, osl = (point.isl,point.osl) if point.isl else MIX[0]
    cmd = [sys.executable,"-u",str(HERE/"bench.py"),"--backend","sglang","--tokenize-prompt",
           "--base-url",args.url,"--model",args.model,"--tokenizer",args.tokenizer,
           "--dataset-name","random-ids","--random-input-len",str(isl),"--random-output-len",str(osl),
           "--num-prompts",str(n),"--random-range-ratio","1","--max-concurrency",str(point.concurrency),
           "--request-rate","inf","--temperature","0","--seed",str(seed),"--warmup-requests","0",
           "--disable-tqdm","--output-details","--cache-report","--output-file","official.jsonl"]
    env = dict(os.environ, H200_REQUEST_AUDIT="requests.jsonl", SGL_SUITE_SALT=attempt.name,
               SGL_SUITE_MIXED=str(int(point.family=="mixed")), SGLANG_IS_IN_CI="0")
    save(attempt/"command.json", dict(argv=cmd,seed=seed,point=dataclasses.asdict(point),requests=n,
                                     cache_salt_prefix=attempt.name,repeat=number))
    state = dict(point=point.name, repeat=number, requests=n, attempt=str(attempt.relative_to(root)), time=time.time())
    save(root/"state.json", dict(status="running", **state))
    print(point.name,slot.name,n,flush=True)
    with (attempt/"client.log").open("x") as log:
        subprocess.run(cmd,cwd=attempt,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                       pass_fds=tuple(f.fileno() for f in handles))
    result = verify(attempt,point,n)
    current = read(attempt/"official.jsonl").get("server_info") or {}
    expected = read(root/"manifest.json")
    if not current or any(current.get(k) != v for k,v in expected["server"].items()):
        raise ValueError("测量期间服务模型或启动配置发生变化")
    save(slot/"verified.json", dict(attempt=attempt.name, **result))


def pending(root, point, repeats):
    missing = []
    for i in range(1, repeats+1):
        slot = root/point.name/f"r{i:02d}"
        receipt = slot/"verified.json"
        if receipt.is_file():
            folder = slot/read(receipt)["attempt"]
            if all((folder/name).is_file() for name in ("official.jsonl","requests.jsonl","command.json")):
                continue
        missing.append(i)
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["plan","check","run","report"])
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    parser.add_argument("--tokenizer")
    parser.add_argument("--machine",help="用于比较的机器名称")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--seed",type=int,default=20261126)
    parser.add_argument("--repeats",type=int,default=DEFAULT_REPEATS)
    parser.add_argument("--gpu-metrics-url",help="在服务器本地读取的 DCGM Exporter /metrics 地址")
    parser.add_argument("--lock-file",type=Path,default=Path.home()/".cache"/"sglang-baseline.lock")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if args.repeats < 1 or not 1 <= args.seed <= 2**32-1-args.repeats:
        parser.error("轮数或随机种子无效")
    if args.action=="plan":
        for p in points():
            print(f"{p.name:24}  预热 {p.warmup:3} 条，正式 {p.count:3} 条 × {args.repeats} 轮")
        count = len(points())
        print(f"{count} 个点，{count*args.repeats} 轮正式测量，{count} 轮预热")
        return
    if args.action=="report":
        if not args.output:
            parser.error("需要 --output 指定已有归档")
        from baseline_report import report
        report(args.output)
        return
    if not args.model or not args.tokenizer:
        parser.error("需要 --model（服务 ID）和 --tokenizer（对应权重目录）")
    if args.action=="check":
        print(json.dumps(snapshot(args),indent=2,ensure_ascii=False))
        return
    if not args.output:
        parser.error("需要 --output 指定服务器上的持久结果目录")
    os.umask(0o077)
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    args.lock_file.parent.mkdir(parents=True,exist_ok=True)
    with args.lock_file.open("a") as device, (root/".run.lock").open("a") as directory:
        try:
            lock(device)
            lock(directory)
        except BlockingIOError:
            parser.exit(2,"同一资源或结果目录已有基准在运行。\n")
        spec = snapshot(args)
        manifest = root/"manifest.json"
        if manifest.exists() and read(manifest)!=spec:
            raise ValueError("已有结果的服务、版本或规格不同，请使用新的结果目录")
        if not manifest.exists() and any(p.name!=".run.lock" for p in root.iterdir()):
            raise ValueError("结果目录含其他文件，请使用空目录")
        save(manifest,spec)
        stop = threading.Event()
        sampler = threading.Thread(target=sample_loop,args=(args,root,stop),daemon=True)
        sampler.start()
        def terminate(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,terminate)
        try:
            for point in points():
                missing=pending(root,point,args.repeats)
                if missing:
                    wait_for_idle(args.url)
                    run_round(args,root,point,0,(device,directory))
                    for i in missing:
                        run_round(args,root,point,i,(device,directory))
            from baseline_report import report
            report(root)
            save(root/"state.json",{"status":"complete","time":time.time()})
        except BaseException as exc:
            state=read(root/"state.json") if (root/"state.json").exists() else {}
            save(root/"state.json",dict(state,status="interrupted",error=repr(exc)))
            raise
        finally:
            stop.set()
            sampler.join()

if __name__=="__main__":
    main()
