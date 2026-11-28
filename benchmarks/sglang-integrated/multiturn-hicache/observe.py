"""采集引擎和 DCGM 快照，按 TP0 核算分池备份、回载和 Prefill。"""
import gzip
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


ENGINE = os.environ.get("ENGINE_METRICS_URL", "http://127.0.0.1:8000/metrics")
GPU = os.environ.get("GPU_METRICS_URL", "http://127.0.0.1:9400/metrics")
PIPE = "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE"
GAUGES = ("num_running_reqs", "num_queue_reqs", "max_total_num_tokens_swa", "swa_token_usage",
          "swa_available_tokens", "swa_evictable_tokens", "swa_used_tokens", "hicache_host_used_tokens",
          "hicache_host_total_tokens")
COUNTERS = ("hicache_backup_tokens_total", "load_back_tokens_total", "hicache_dropped_tokens_total",
            "evicted_tokens_total", "hicache_backup_bytes_total", "load_back_bytes_total",
            "hicache_backup_duration_seconds_count", "load_back_duration_seconds_count",
            "prefill_delayer_outcomes_total", "cached_tokens_total")


def fetch(url):
    with urllib.request.urlopen(url, timeout=8) as response:
        return response.read().decode()


class Observer:
    def __init__(self, slot):
        self.slot = Path(slot)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.capture)
        self.error = None

    def start(self):
        (self.slot / "metrics-before.prom").write_text(fetch(ENGINE))
        self.thread.start()

    def capture(self):
        # 保留原始指标行和采集错误；短暂 exporter 故障能在报告中独立核查。
        prefixes = tuple("sglang:" + metric + "{" for metric in GAUGES + COUNTERS)
        try:
            with gzip.open(self.slot / "telemetry.jsonl.gz", "wt") as output:
                while not self.done.is_set():
                    row = {"time": time.time()}
                    for name, url, selection in (("engine", ENGINE, prefixes), ("gpu", GPU, PIPE + "{")):
                        try:
                            row[name] = [line for line in fetch(url).splitlines() if line.startswith(selection)]
                        except OSError as exc:
                            row[name + "_error"] = str(exc)
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
                    output.flush()
                    self.done.wait(1.0)
        except Exception as exc:
            self.error = exc

    def stop(self):
        self.done.set()
        self.thread.join()
        (self.slot / "metrics-after.prom").write_text(fetch(ENGINE))
        if self.error is not None:
            raise self.error


def samples(lines, names):
    from prometheus_client.parser import text_string_to_metric_families

    prefixes = tuple(name + "{" for name in names)
    selected = "\n".join(line for line in lines if line.startswith(prefixes))
    for family in text_string_to_metric_families(selected):
        for sample in family.samples:
            if sample.labels.get("tp_rank", "0") == "0" and sample.labels.get("pp_rank", "0") == "0":
                yield sample


def snapshot_counters(path):
    return {(s.name, tuple(sorted(s.labels.items()))): s.value for s in
            samples(path.read_text().splitlines(), ["sglang:" + name for name in COUNTERS])}


def calculate(slot):
    before = snapshot_counters(slot / "metrics-before.prom")
    after = snapshot_counters(slot / "metrics-after.prom")
    if before.keys() - after.keys():
        raise ValueError("运行期间计数序列消失，无法复算增量")
    deltas = defaultdict(Counter)
    for key, value in after.items():
        name, labels = key
        rank_labels = dict(labels)
        delta = value - before.get(key, 0)
        if delta < 0:
            raise ValueError(f"运行期间计数器重置 {key}")
        group = next((rank_labels[k] for k in ("output_reason", "reason", "pool", "cache_source") if k in rank_labels), "all")
        deltas[name.removeprefix("sglang:")][group] += delta

    window = json.loads((slot / "window.json").read_text())
    peaks = {}
    free_min = None
    pipe = []
    engine_errors = gpu_errors = active = count = 0
    gauge_names = ["sglang:" + k for k in GAUGES]
    with gzip.open(slot / "telemetry.jsonl.gz", "rt") as telemetry:
        for line in telemetry:
            row = json.loads(line)
            if not window["start"] <= row["time"] <= window["end"]:
                continue
            count += 1
            engine_errors += "engine_error" in row
            gpu_errors += "gpu_error" in row
            gauges = {s.name.removeprefix("sglang:"): s.value for s in samples(row.get("engine", ()), gauge_names)}
            if "swa_available_tokens" in gauges:
                free = gauges["swa_available_tokens"]
                free_min = free if free_min is None else min(free_min, free)
                gauges["swa_resident_tokens"] = gauges["max_total_num_tokens_swa"] - free
            for key, value in gauges.items():
                peaks[key] = max(peaks.get(key, value), value)
            if gauges.get("num_running_reqs", 0) > 0:
                active += 1
                cards = {s.labels["gpu"]: s.value for s in samples(row.get("gpu", ()), [PIPE])}
                if set(cards) == set(map(str, range(8))) and all(0 <= v <= 1 for v in cards.values()):
                    pipe.append(100 * statistics.mean(cards.values()))

    new_tokens = []
    with (slot / "server.log").open() as logfile:
        for line in logfile:
            if "TP0 EP0] Prefill batch," in line:
                new_tokens.append(int(re.search(r"#new-token: (\d+)", line)[1]))

    return dict(swa_token_usage_peak=peaks.get("swa_token_usage"), swa_capacity=peaks.get("max_total_num_tokens_swa"),
                swa_available_tokens_min=free_min, swa_evictable_tokens_peak=peaks.get("swa_evictable_tokens"),
                swa_resident_tokens_peak=peaks.get("swa_resident_tokens"), swa_used_tokens_peak=peaks.get("swa_used_tokens"),
                hicache_host_used_tokens_peak=peaks.get("hicache_host_used_tokens"),
                hicache_host_total_tokens=peaks.get("hicache_host_total_tokens"),
                backup_tokens_by_pool=dict(deltas["hicache_backup_tokens_total"]),
                load_back_tokens_by_pool=dict(deltas["load_back_tokens_total"]),
                evicted_tokens=deltas["evicted_tokens_total"]["all"], counter_deltas_tp0=deltas,
                prefill_batches=len(new_tokens), prefill_new_tokens=sum(new_tokens),
                prefill_avg_new_tokens=statistics.mean(new_tokens) if new_tokens else None,
                delayer_postponed=deltas["prefill_delayer_outcomes_total"]["delay"],
                tensor_active_mean_pct=statistics.mean(pipe) if pipe else None,
                tensor_active_p50_pct=statistics.median(pipe) if pipe else None,
                tensor_active_samples=len(pipe), active_engine_samples=active, window_samples=count,
                engine_sample_errors=engine_errors, gpu_sample_errors=gpu_errors)




if __name__ == "__main__":
    print(json.dumps(calculate(Path(sys.argv[1])), allow_nan=False))
