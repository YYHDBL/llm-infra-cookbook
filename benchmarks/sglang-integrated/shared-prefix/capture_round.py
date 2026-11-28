"""围绕一次客户端命令记录服务状态、清缓存回执、逐轮遥测与服务日志。"""
import argparse
import datetime
import gzip
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path


def get(url):
    with urllib.request.urlopen(url, timeout=15) as response:
        return response.read()


def metrics(url):
    return [line for line in get(url).decode().splitlines()
            if line.startswith(("sglang:", "DCGM_")) and "_bucket{" not in line]


def require_idle(lines):
    for name in ("num_running_reqs", "num_queue_reqs"):
        values = [float(line.rsplit(" ", 1)[1]) for line in lines
                  if line.startswith(f"sglang:{name}{{")]
        if not values or any(values):
            raise RuntimeError(f"无法确认服务空闲：{name}")


def delay_counts(lines):
    return {key: float(value) for key, value in (line.rsplit(" ", 1) for line in lines)
            if key.startswith("sglang:prefill_delayer_outcomes_total{") and 'tp_rank="0"' in key}


def write(name, value):
    Path(name).write_text(json.dumps(value, ensure_ascii=False, indent=2))


def save_logs(container, start, end, name):
    def utc(t):
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()
    with Path(name).open("x") as stream:
        subprocess.run(["docker", "logs", "--timestamps", "--since", utc(start),
                        "--until", utc(end), container], stdout=stream, stderr=subprocess.STDOUT, check=True)


def collect(args):
    if not args.command or args.command[0] != "--" or len(args.command) < 2:
        raise ValueError("在 -- 后提供本轮客户端命令")
    if any(Path(".").iterdir()):
        raise ValueError("请从新的空轮次目录启动采集")
    endpoint = args.url.rstrip("/")
    before = metrics(endpoint + "/metrics")
    require_idle(before)
    write("server_info.json", json.loads(get(endpoint + "/server_info")))
    if args.flush:
        start = time.time()
        req = urllib.request.Request(endpoint + "/flush_cache", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=90) as response:
            write("flush.json", {"http": response.status, "body": response.read().decode()})
        time.sleep(0.4)
        save_logs(args.container, start-0.1, time.time()+0.1, "flush-server.log")
        if "Cache flushed successfully!" not in Path("flush-server.log").read_text():
            raise RuntimeError("没有找到引擎清缓存成功记录")
        before = metrics(endpoint + "/metrics")
        require_idle(before)
    start = time.time()
    stop = threading.Event()
    def sample():
        with gzip.open("telemetry.jsonl.gz", "xt") as stream:
            while not stop.is_set():
                row = {"time": time.time()}
                for name, url in (("engine", endpoint + "/metrics"), ("gpu", args.gpu_metrics)):
                    try:
                        row[name] = metrics(url)
                    except OSError as exc:
                        row[name + "_error"] = str(exc)
                stream.write(json.dumps(row) + "\n")
                stop.wait(3)
    thread = threading.Thread(target=sample)
    thread.start()
    try:
        with Path("client.log").open("x") as out:
            subprocess.run(args.command[1:], stdout=out, stderr=subprocess.STDOUT, check=True)
    finally:
        stop.set()
        thread.join()
        save_logs(args.container, start-0.1, time.time()+0.1, "server.log")
    old = delay_counts(before)
    new = delay_counts(metrics(endpoint + "/metrics"))
    write("delay-delta.json", {key: value-old.get(key, 0) for key, value in new.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--gpu-metrics", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--flush", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    collect(parser.parse_args())
