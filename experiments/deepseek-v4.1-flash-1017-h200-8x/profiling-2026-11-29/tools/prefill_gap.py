#!/usr/bin/env python3
"""用 Torch Chrome Trace 量化 8K Prefill 的 GPU 空档和 CPU 事件重合。"""

import argparse
import gzip
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


STEP = re.compile(r"^step\[EXTEND .*?\btoks=(\d+).*?\bforward_id=(\d+)")
RANK = re.compile(r"(?:^|-)TP-(\d+)(?:-|\.)")
TRANSFER = re.compile(r"transfer_kv|kvcacheio|hicache.*(transfer|backup)|backup.*kv", re.I)
GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
SYNC = {"cudaEventSynchronize": "event_sync", "cudaStreamSynchronize": "stream_sync",
        "cudaDeviceSynchronize": "device_sync", "cuEventSynchronize": "event_sync",
        "cuStreamSynchronize": "stream_sync", "cuCtxSynchronize": "device_sync"}
ANNOTATION = {
    "gloo:all_reduce": "gloo_reduce", "gloo:broadcast": "gloo_bcast",
    "scheduler.process_batch_result": "process_result", "scheduler.get_next_batch_to_run": "next_batch",
    "scheduler.run_batch": "run_batch", "copy_result_to_cpu": "copy_result",
    "scheduler.recv_requests": "recv", "scheduler.process_input_requests": "process_input",
    "scheduler.idle": "idle", "scheduler.sanity_check_cache": "sanity_cache",
}
CPU_OP = {"c10d::allreduce_": "c10d_reduce", "c10d::broadcast_": "c10d_bcast"}
ORDER = ("event_sync", "stream_sync", "device_sync", "gloo_reduce", "gloo_bcast", "launch",
         "c10d_reduce", "c10d_bcast", "copy_result", "process_result", "next_batch", "run_batch", "recv",
         "process_input", "idle", "sanity_cache")


def occupied(start, stop, intervals):
    end, total = start, 0.0
    for left, right in sorted((max(start, l), min(stop, r)) for l, r in intervals):
        left = max(left, end)
        if right > left:
            total += right - left
            end = right
    return total


def split_gap(start, stop, gpu, host):
    points = defaultdict(Counter)
    for l, r, name in [(l, r, "gpu") for l, r in gpu] + host:
        left, right = max(start, l), min(stop, r)
        if right > left:
            points[left][name] += 1
            points[right][name] -= 1
    points[start], points[stop] = points[start], points[stop]
    previous, active, gaps = start, Counter(), []
    for timestamp, deltas in sorted(points.items()):
        if previous < timestamp and not active["gpu"]:
            name = next((tag for tag in ORDER if active[tag]), "unobserved")
            if gaps and gaps[-1][1] == previous and gaps[-1][2] == name:
                gaps[-1] = (gaps[-1][0], timestamp, name)
            else:
                gaps.append((previous, timestamp, name))
        active.update(deltas)
        previous = timestamp
    return gaps


def label(cat, name):
    if cat == "user_annotation":
        return ANNOTATION.get(name)
    if cat in ("cuda_runtime", "cuda_driver"):
        return SYNC.get(name) or ("launch" if "launch" in name.lower() else None)
    if cat == "cpu_op":
        return CPU_OP.get(name)
    return None


def events_from(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)["traceEvents"]
    categories = GPU_CATEGORIES | {"user_annotation", "gpu_user_annotation", "cuda_runtime", "cuda_driver"}
    return [e for e in raw if e.get("ph") == "X" and e.get("dur", 0) > 0 and (
            e.get("cat") in categories or e.get("cat") == "cpu_op"
            and e.get("name") in (*CPU_OP, "aten::_local_scalar_dense"))]


def get_interval(event):
    return event["ts"], event["ts"] + event["dur"]


def analyze(path, tokens):
    events = events_from(path)
    step_tracks = Counter((e["pid"], e["tid"]) for e in events if e["cat"] == "gpu_user_annotation"
                          and STEP.match(e["name"]))
    if not step_tracks:
        raise ValueError(f"{path.name} 缺少 EXTEND GPU 标记")
    device, stream = step_tracks.most_common(1)[0][0]
    track = [e for e in events if e["cat"] == "gpu_user_annotation"
             and (e["pid"], e["tid"]) == (device, stream)]
    annotations = [(STEP.match(e["name"]), get_interval(e)) for e in track]
    batches = sorted(get_interval(e) for e in track if e["name"] == "scheduler.run_batch")
    scheduler = Counter((e["pid"], e["tid"]) for e in events if e["cat"] == "user_annotation"
                        and e["name"] == "scheduler.run_batch").most_common(1)
    if not batches or not scheduler:
        raise ValueError(f"{path.name} 缺少 CPU/GPU scheduler.run_batch 标记")
    pid, tid = scheduler[0][0]
    batch_ids = {e["args"]["correlation"] for e in events if e["name"] == "cudaMemcpyBatchAsync"
                 and "correlation" in e.get("args", {})}
    scalar_ids = {e["args"]["External id"] for e in events if e["name"] == "aten::_local_scalar_dense"
                  and "External id" in e.get("args", {})}
    ends = [r for _, r in batches]
    by_batch = defaultdict(list)
    for e in events:
        category, name = e["cat"], e["name"]
        if (category in GPU_CATEGORIES and e["pid"] == device) or (
                (e["pid"], e["tid"]) == (pid, tid) and label(category, name)) or (
                category == "user_annotation" and name.startswith("gloo:")):
            left, right = get_interval(e)
            for i in range(bisect_right(ends, left), len(batches)):
                batch_left = ends[i - 1] if i else batches[0][0]
                if batch_left >= right:
                    break
                by_batch[i].append(e)

    steps = []
    for i, (batch_start, stop) in enumerate(batches):
        matches = [m for m, (l, r) in annotations if m and l >= batch_start - 2 and r <= stop + 2]
        if len(matches) != 1 or int(matches[0][1]) != tokens:
            continue
        start = ends[i - 1] if i else batch_start
        if start >= stop:
            raise ValueError(f"{path.name} 批次边界不递增")
        gpu, others, host, scalar_calls = [], [], [], []
        copy, worker_gloo, copy_bytes = defaultdict(list), defaultdict(list), Counter()
        for e in by_batch[i]:
            cat, name = e["cat"], e["name"]
            l, r = get_interval(e)
            if cat in GPU_CATEGORIES:
                gpu.append((l, r))
                is_batched_dtoh = (cat == "gpu_memcpy" and "DtoH" in name
                                   and e.get("args", {}).get("correlation") in batch_ids)
                if not is_batched_dtoh:
                    others.append((l, r))
                if cat == "kernel" and TRANSFER.search(name):
                    copy["kv_transfer_kernel"].append((l, r))
                if cat == "gpu_memcpy" and ("DtoH" in name or "HtoD" in name):
                    copy_labels = ["dtoh_memcpy" if "DtoH" in name else "htod_memcpy"]
                    if is_batched_dtoh:
                        copy_labels.append("batched_dtoh")
                    for kind in copy_labels:
                        copy[kind].append((l, r))
                        if start <= l < stop:
                            copy_bytes[kind] += e.get("args", {}).get("bytes", 0)
            elif (e["pid"], e["tid"]) != (pid, tid):
                worker_gloo[name].append((l, r))
            else:
                kind = label(cat, name)
                host.append((l, r, kind))
                if kind == "stream_sync" and e.get("args", {}).get("External id") in scalar_ids:
                    scalar_calls.append((l, r))
        gaps = split_gap(start, stop, gpu, host)
        inclusive = {key: occupied(start, stop, [(l, r) for l, r, t in host if t == key]) for key in ORDER}
        sync_scope = Counter()
        for l, r, key in host:
            if key not in (*SYNC.values(), "gloo_reduce", "gloo_bcast"):
                continue
            if r <= start or l >= stop:
                continue
            parents = [(r0 - l0, t) for l0, r0, t in host if t in ANNOTATION.values()
                       and not t.startswith("gloo_") and l0 <= l and r0 >= r]
            scope = min(parents)[1] if parents else "unobserved"
            sync_scope[f"{key}@{scope}"] += min(stop, r) - max(start, l)
        gap_by_scope = Counter()
        for l, r, name in gaps:
            gap_by_scope[name] += r - l
        gpu_pre = max(0.0, batch_start - start - occupied(start, batch_start, gpu))
        gap_total = sum(gap_by_scope.values())
        gpu_busy = occupied(start, stop, gpu)
        assert abs(gap_total + gpu_busy - (stop - start)) < 2
        copy_us = {k: occupied(start, stop, v) for k, v in copy.items()}
        copy_us["batched_dtoh_alone"] = max(0.0, gpu_busy - occupied(start, stop, others))
        scalar_us = dict(inclusive=occupied(start, stop, scalar_calls), exposure=sum(
            occupied(l, r, scalar_calls) for l, r, name in gaps if name == "stream_sync"))
        gloo_at_stage = {f"{kind}@{stage}": occupied(start, stop, [
            (max(l, stage_l), min(r, stage_r)) for l, r in spans for stage_l, stage_r, tag in host
            if tag == stage and l < stage_r and r > stage_l]) for kind, spans in worker_gloo.items()
            for stage in ("next_batch", "recv")}
        steps.append(dict(forward_id=int(matches[0][2]), complete_cycle=i > 0, duration_us=stop-start,
                          run_batch_us=stop-batch_start, gpu_gap_us=gap_total, pre_batch_gap_us=gpu_pre,
                          inside_gap_us=gap_total-gpu_pre, idle_host_overlap_us=dict(gap_by_scope),
                          scheduler_api_inclusive_us=inclusive, sync_by_scope_us=dict(sync_scope),
                          named_transfer_gpu_us=copy_us, copy_bytes_at_start=dict(copy_bytes),
                          scalar_stream_sync_us=scalar_us, worker_gloo_overlap_us=gloo_at_stage,
                          significant_gaps_us=[(round(l-start, 3), round(r-start, 3), label)
                                               for l, r, label in gaps if r-l >= 100]))
    if not steps:
        raise ValueError(f"{path.name} 没有 {tokens}-token EXTEND")
    match = RANK.search(path.name)
    return int(match.group(1)) if match else device, steps


def summarize(series):
    full = [row for row in series if row["complete_cycle"]]
    if not full:
        raise ValueError("缺少完整调度周期")
    scalar = ("duration_us", "run_batch_us", "gpu_gap_us", "pre_batch_gap_us", "inside_gap_us")
    tables = ("idle_host_overlap_us", "scheduler_api_inclusive_us", "sync_by_scope_us", "named_transfer_gpu_us",
              "copy_bytes_at_start", "scalar_stream_sync_us", "worker_gloo_overlap_us")
    return dict(samples=len(full), means_us={k: mean(s[k] for s in full) for k in scalar},
                medians_us={k: median(s[k] for s in full) for k in scalar},
                **{name: {key: mean(s[name].get(key, 0) for s in full) for key in sorted({
                    k for s in full for k in s[name]})} for name in tables})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="+", help="名称=含 rank Trace 的目录或单文件")
    parser.add_argument("--tokens", default=8192, type=int)
    args = parser.parse_args()
    output = {}
    for case in args.case:
        key, path = case.split("=", 1)
        location = Path(path)
        files = sorted(location.glob("*TP-*.trace.json*")) if location.is_dir() else [location]
        ranks = {}
        for trace in files:
            rank, steps = analyze(trace, args.tokens)
            if rank in ranks:
                raise ValueError(f"同一窗口有重复 rank {rank}")
            ranks[rank] = steps
        output[key] = dict(ranks=ranks, summary=summarize([step for steps in ranks.values() for step in steps]))
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
