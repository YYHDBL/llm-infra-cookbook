"""复用场景 3 采集口径，补充活跃窗口的可淘汰量、Tensor 管线 P95 和会话释放证据。"""
import gzip
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
prior_file = ROOT.parent / "multiturn-hicache" / "observe.py"
# 单独加载上一场景的采集器实例，使扩充的采样指标只作用于本次实验。
spec = importlib.util.spec_from_file_location("scene4_sampling", prior_file)
scene3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene3)
scene3.GAUGES += ("kv_evictable_tokens", "kv_available_tokens")
Observer = scene3.Observer


def calculate(slot):
    result = scene3.calculate(slot)
    window = json.loads((slot / "window.json").read_text())
    targets = ("kv_evictable_tokens", "swa_evictable_tokens", "kv_available_tokens", "swa_available_tokens")
    names = ["sglang:" + key for key in (*targets, "num_running_reqs")]
    minima = {key: None for key in targets}
    pipe = []
    with gzip.open(slot / "telemetry.jsonl.gz", "rt") as telemetry:
        for line in telemetry:
            row = json.loads(line)
            if not window["start"] <= row["time"] <= window["end"]:
                continue
            gauges = {s.name.removeprefix("sglang:"): s.value for s in scene3.samples(row.get("engine", ()), names)}
            if gauges.get("num_running_reqs", 0) <= 0:
                continue
            for key in targets:
                if key in gauges and (minima[key] is None or gauges[key] < minima[key]):
                    minima[key] = gauges[key]
            cards = {s.labels["gpu"]: s.value for s in scene3.samples(row.get("gpu", ()), [scene3.PIPE])}
            if set(cards) == set(map(str, range(8))) and all(0 <= v <= 1 for v in cards.values()):
                pipe.append(100 * statistics.mean(cards.values()))
    assert len(pipe) == result["tensor_active_samples"]
    result.update({key + "_active_min": value for key, value in minima.items()})
    result["tensor_active_p95_pct"] = (statistics.quantiles(pipe, n=100, method="inclusive")[94]
                                       if len(pipe) > 1 else next(iter(pipe), None))
    result["delayer_outcomes"] = result["counter_deltas_tp0"]["prefill_delayer_outcomes_total"]

    releases = []
    with (slot / "server.log").open() as logfile:
        for line in logfile:
            if "TP0 EP0]" in line and "release_session " in line:
                match = re.search(r"release_session \S+: indexed (\d+) component leaves", line)
                if match:
                    releases.append(int(match[1]))
    result.update(session_release_records=len(releases), session_releases_with_refs=sum(v > 0 for v in releases),
                  session_component_leaves_released=sum(releases))
    return result




if __name__ == "__main__":
    print(json.dumps(calculate(Path(sys.argv[1])), allow_nan=False))
