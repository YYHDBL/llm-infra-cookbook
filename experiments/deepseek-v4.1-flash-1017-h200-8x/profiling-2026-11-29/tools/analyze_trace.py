#!/usr/bin/env python3
"""将 Torch Chrome Trace 的 GPU 调度步拆成互斥时间段。"""

import argparse
import gzip
import json
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ORDER = ("dspark", "collective", "attention", "moe_gemm", "other_gpu", "gpu_gap")
PATTERNS = {
    "dspark": re.compile(r"accept_draft|verify_tree|speculative_accept|target_verify_scatter|dspark_(accept|verify|draft)"),
    "collective": re.compile(r"nccl|all_?reduce|all_?to_?all|reduce_?scatter|all_?gather|nvlink_pull|deepep|deep_ep"),
    "attention": re.compile(r"attention|flashmla|flash(_fwd|_attn|infer.*paged_kv)|sparse_attn|index_logits|\bswa\b|_swa_|paged_kv"),
    "moe_gemm": re.compile(r"gemm|nvjet|matmul|moe|_router_triton|cublas|grouped_mm|expert.*(route|sort)"),
}
STEP = re.compile(r"^step\[(\w+)([\s\S]*)\]")
SHAPE = re.compile(r"\b(bs|raw_bs|toks|[cg]_(?:sk|sq|sqsq|sqsk)|forward_id)=(\d+)")
RANK = re.compile(r"(?:^|-)TP-(\d+)(?:-|\.)")
GPU_WORK = {"kernel", "gpu_memcpy", "gpu_memset"}
HOST_WORK = {"cuda_runtime", "cuda_driver", "user_annotation"}


def bounds(event):
    return event["ts"], event["ts"] + event["dur"]


def breakdown(start, stop, intervals):
    points = defaultdict(Counter)
    for left, right, name in intervals:
        left, right = max(start, left), min(stop, right)
        if right > left:
            points[left][name] += 1
            points[right][name] -= 1
    points[start], points[stop] = points[start], points[stop]
    totals = dict.fromkeys(ORDER, 0.0)
    active = Counter()
    overlap = host_scheduler = host_launch = 0.0
    previous = start
    for timestamp, changes in sorted(points.items()):
        span = timestamp - previous
        selected = next((name for name in ORDER if active[name]), "gpu_gap")
        totals[selected] += span
        if sum(active[name] for name in ORDER) > 1:
            overlap += span
        if selected == "gpu_gap":
            host_scheduler += span if active["host_scheduler"] else 0
            host_launch += span if active["host_launch"] else 0
        active.update(changes)
        previous = timestamp
    return totals, overlap, host_scheduler, host_launch


def classify(event):
    if event["cat"] != "kernel":
        return "other_gpu"
    name = event["name"].lower()
    return next((group for group, pattern in PATTERNS.items() if pattern.search(name)), "other_gpu")


def load_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        trace = json.load(stream)
    return trace.get("baseTimeNanoseconds"), [
        event for event in trace["traceEvents"] if event.get("ph") == "X" and event.get("dur", 0) > 0
    ]


def partition(path):
    base_ns, events = load_trace(path)
    gpu_annotations = [event for event in events if event.get("cat") == "gpu_user_annotation"]
    streams = Counter((event["pid"], event["tid"]) for event in gpu_annotations if STEP.match(event["name"]))
    if not streams:
        raise ValueError(f"{path.name} 缺少 GPU step 标记，需开启 detailed_annotations")
    device, stream = streams.most_common(1)[0][0]
    annotations = [event for event in gpu_annotations if (event["pid"], event["tid"]) == (device, stream)]
    markers = [event for event in annotations if STEP.match(event["name"])]
    batches = sorted((event for event in annotations if event["name"] == "scheduler.run_batch"), key=lambda e: e["ts"])
    if not batches:
        raise ValueError(f"{path.name} 缺少 GPU scheduler.run_batch 标记")

    origin = batches[0]["ts"]
    windows = []
    previous_stop = origin
    for batch in batches:
        left, stop = bounds(batch)
        if stop <= previous_stop:
            continue
        children = [(STEP.match(event["name"]), event) for event in markers
                    if event["ts"] >= left - 2 and bounds(event)[1] <= stop + 2]
        stages = [(match, event) for match, event in children if match[1] in ("EXTEND", "MIXED", "DECODE", "VERIFY", "TARGET_VERIFY")]
        if len(stages) != 1:
            previous_stop = stop
            continue
        phase, phase_event = stages[0]
        modes = {"EXTEND": "prefill", "MIXED": "mixed", "DECODE": "decode", "VERIFY": "decode", "TARGET_VERIFY": "decode"}
        shape = {key: int(value) for key, value in SHAPE.findall(phase[2])}
        draft_ranges = [bounds(event) for match, event in children if match[1].startswith("DRAFT")]
        windows.append(dict(start=previous_stop, batch_start=left, stop=stop, stage=modes[phase[1]],
                            mode=phase[1], shape=shape, draft_ranges=draft_ranges, phase_us=phase_event["dur"],
                            events=[]))
        previous_stop = stop
    if not windows:
        raise ValueError(f"{path.name} 没有可判定阶段的调度步")

    ends = [window["stop"] for window in windows]
    for event in events:
        category = event.get("cat")
        if category in GPU_WORK and event["pid"] == device:
            name = classify(event)
        elif category in HOST_WORK:
            annotation = event["name"]
            if category in ("cuda_runtime", "cuda_driver") and "launch" in annotation.lower():
                name = "host_launch"
            elif category == "user_annotation" and annotation.startswith("scheduler."):
                name = "host_scheduler"
            else:
                continue
        else:
            continue
        left, right = bounds(event)
        for window in windows[bisect_right(ends, left):]:
            if window["start"] >= right:
                break
            label = name
            if category == "kernel" and event["tid"] == stream and any(
                draft_start - 2 <= left < draft_stop and right <= draft_stop + 2
                for draft_start, draft_stop in window["draft_ranges"]
            ):
                label = "dspark"
            window["events"].append((left, right, label, event["name"], category))

    steps = []
    kernels = defaultdict(Counter)
    other_kernels = defaultdict(Counter)
    collective_kernels = defaultdict(Counter)
    kernel_inclusive = defaultdict(Counter)
    for window in windows:
        start, stop, stage = window["start"], window["stop"], window["stage"]
        spans = [(left, right, label) for left, right, label, _, _ in window["events"]]
        totals, overlap, cpu_scheduler, cpu_launch = breakdown(start, stop, spans)
        for left, right, label, name, category in window["events"]:
            if category != "kernel":
                continue
            kernel_time = max(0, min(right, stop) - max(left, start))
            kernels[stage][name] += kernel_time
            kernel_inclusive[stage][label] += kernel_time
            if label == "other_gpu":
                other_kernels[stage][name] += kernel_time
            if PATTERNS["collective"].search(name.lower()):
                collective_kernels[stage][name] += kernel_time
        batch_start = window["batch_start"]
        pre_batch_gpu_gap = breakdown(start, batch_start, spans)[0]["gpu_gap"] if start < batch_start else 0.0
        steps.append(dict(
            stage=stage, mode=window["mode"], actual_batch_size=window["shape"].get("raw_bs", window["shape"].get("bs")),
            shape=window["shape"], start_us=start - origin, end_us=stop - origin, duration_us=stop - start,
            run_batch_start_us=batch_start - origin, run_batch_us=stop - batch_start,
            pre_batch_us=batch_start - start, draft_span_us=sum(right - left for left, right in window["draft_ranges"]),
            target_forward_span_us=window["phase_us"], pre_batch_gpu_gap_us=pre_batch_gpu_gap,
            run_batch_gpu_gap_us=totals["gpu_gap"] - pre_batch_gpu_gap,
            target_verify_span_us=window["phase_us"] if window["mode"] in ("VERIFY", "TARGET_VERIFY") else 0,
            gpu_overlap_us=overlap, gap_during_host_scheduler_us=cpu_scheduler, gap_during_launch_api_us=cpu_launch,
            exclusive_us=totals,
        ))
    return dict(device=device, main_stream=stream, steps=steps, dropped_steps=len(batches) - len(steps),
                origin_unix_s=(base_ns / 1000 + origin) / 1e6 if base_ns is not None else None,
                stage_summary=summarize(steps), decode_transitions=decode_transitions(steps),
                kernel_inclusive_us=kernel_inclusive,
                top_kernels={stage: [(name[:240], duration) for name, duration in count.most_common(20)]
                             for stage, count in kernels.items()},
                top_other_kernels={stage: [(name[:240], duration) for name, duration in count.most_common(12)]
                                   for stage, count in other_kernels.items()},
                top_collective_kernels={stage: [(name[:240], duration) for name, duration in count.most_common(12)]
                                        for stage, count in collective_kernels.items()})


def summarize(steps):
    groups = defaultdict(list)
    for step in steps:
        groups[(step["stage"], step["actual_batch_size"])].append(step)
    rows = []
    for (stage, size), series in groups.items():
        totals = {name: sum(step["exclusive_us"][name] for step in series) for name in ORDER}
        total = sum(totals.values())
        rows.append(dict(stage=stage, actual_batch_size=size, steps=len(series),
                         median_duration_us=median(step["duration_us"] for step in series),
                         mean_exclusive_us={name: duration / len(series) for name, duration in totals.items()},
                         share={name: duration / total for name, duration in totals.items()}))
    return rows


def decode_transitions(steps):
    decodes = [index for index, step in enumerate(steps) if step["stage"] == "decode"]
    rows = []
    for first, next_ in zip(decodes, decodes[1:]):
        current = steps[next_]
        between = steps[first + 1:next_]
        rows.append(dict(
            previous_step=first, current_step=next_, actual_batch_size=current["actual_batch_size"],
            previous_actual_batch_size=steps[first]["actual_batch_size"],
            prefill_steps=sum(step["stage"] in ("prefill", "mixed") for step in between),
            elapsed_us=current["end_us"] - steps[first]["end_us"],
            prefill_run_batch_us=sum(step["run_batch_us"] for step in between if step["stage"] in ("prefill", "mixed")),
            decode_run_batch_us=current["run_batch_us"],
            pre_batch_gpu_gap_us=sum(step["pre_batch_gpu_gap_us"] for step in steps[first + 1:next_ + 1]),
            cycle_gpu_gap_us=sum(step["exclusive_us"]["gpu_gap"] for step in steps[first + 1:next_ + 1]),
        ))
    return rows


def cross_rank_steps(ranks):
    if len(ranks) < 2:
        return []
    groups = defaultdict(dict)
    for rank_id, rank in ranks.items():
        origin = rank["origin_unix_s"]
        for step in rank["steps"]:
            forward_id = step["shape"].get("forward_id")
            if forward_id is not None:
                key = (step["mode"], forward_id)
                groups[key][rank_id] = (step, origin)
    rows = []
    for (mode, forward_id), by_rank in groups.items():
        if len(by_rank) != len(ranks):
            continue
        durations = {rank_id: step["run_batch_us"] for rank_id, (step, _) in by_rank.items()}
        starts, ends = [], []
        for step, origin in by_rank.values():
            if origin is not None:
                starts.append(origin * 1e6 + step["run_batch_start_us"])
                ends.append(origin * 1e6 + step["end_us"])
        rows.append(dict(mode=mode, forward_id=forward_id, rank_durations_us=durations,
                         gpu_overlap_us={rank_id: step["gpu_overlap_us"] for rank_id, (step, _) in by_rank.items()},
                         start_skew_us=max(starts) - min(starts) if len(starts) == len(ranks) else None,
                         end_skew_us=max(ends) - min(ends) if len(ends) == len(ranks) else None))
    return rows


def align_sse(rank, requests):
    origin = rank["origin_unix_s"]
    if origin is None:
        return []
    by_request = [(row["input_tokens"], [row["send_unix"] + offset for offset, _ in row["events"]],
                   [tokens for _, tokens in row["events"]]) for row in requests]
    steps = rank["steps"]
    matches = []
    for interval in rank["decode_transitions"]:
        if not interval["prefill_steps"]:
            continue
        before, after = interval["previous_step"], interval["current_step"]
        prefill = [step for step in steps[before + 1:after] if step["stage"] in ("prefill", "mixed")]
        left = origin + prefill[0]["run_batch_start_us"] / 1e6
        right = origin + prefill[-1]["end_us"] / 1e6
        groups = defaultdict(list)
        for input_tokens, times, tokens in by_request:
            if not times or times[0] >= origin + steps[before]["end_us"] / 1e6:
                continue
            index = bisect_right(times, left) - 1
            if 0 <= index < len(times) - 1 and times[index + 1] >= right:
                raw_ms = (times[index + 1] - times[index]) * 1000
                groups[str(input_tokens)].append((raw_ms, raw_ms / (tokens[index + 1] - tokens[index])))
        matches.append(dict(
            previous_step=before, current_step=after, prefill_window_unix=[left, right],
            by_input_tokens={length: dict(requests=len(samples),
                                         median_event_gap_ms=median(raw for raw, _ in samples),
                                         median_token_gap_ms=median(token for _, token in samples))
                             for length, samples in groups.items()},
        ))
    return matches


def dcgm_summary(capture, ranks):
    path = capture / "dcgm.jsonl"
    control = capture / "profile-control.json"
    if not path.is_file() or not control.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    load_window = json.loads(control.read_text()).get("request_window_unix")
    windows = {"load": load_window} if load_window else {}
    eligible = [item for item in ranks.values() if item["origin_unix_s"] is not None]
    if len(eligible) == len(ranks):
        start = max(item["origin_unix_s"] for item in eligible)
        stop = min(item["origin_unix_s"] + item["steps"][-1]["end_us"] / 1e6 for item in eligible)
        if stop > start:
            windows["trace_common_gpu_window"] = [start, stop]
    summary = {}
    for name, (start, stop) in windows.items():
        window = [row for row in rows if start <= row["time_unix"] <= stop]
        metrics = {}
        for field in ("tensor_active", "sm_active", "dram_active"):
            by_gpu = defaultdict(list)
            for row in window:
                for gpu, value in row.get(field, {}).items():
                    by_gpu[gpu].append(value)
            if by_gpu:
                medians = {gpu: median(values) for gpu, values in by_gpu.items()}
                metrics[field] = dict(gpu_medians=medians, median_of_gpu_medians=median(medians.values()),
                                      samples_per_gpu={gpu: len(values) for gpu, values in by_gpu.items()})
        summary[name] = dict(time_unix=[start, stop], scrapes=len(window), metrics=metrics)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path, help="单 rank Trace 或含 TP rank Trace 的目录")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    files = sorted(args.trace.glob("*TP-*.trace.json*")) if args.trace.is_dir() else [args.trace]
    if not files:
        cli.error("没有 rank Trace")
    ranks = {}
    for path in files:
        rank = RANK.search(path.name)
        key = rank[1] if rank else "0"
        if key in ranks:
            raise ValueError(f"rank {key} 有多份 Trace，请按采集窗口分目录")
        ranks[key] = partition(path)
    stats = dict(schema_version=1, unit="microseconds", window="previous_batch_end_to_batch_end",
                 exclusive_priority=list(ORDER), ranks=ranks, cross_rank_steps=cross_rank_steps(ranks))
    if args.trace.is_dir():
        stats["dcgm"] = dcgm_summary(args.trace.parent, ranks)
        requests = args.trace.parent / "requests.jsonl.gz"
        if "0" in ranks and requests.is_file():
            with gzip.open(requests, "rt") as stream:
                stats["tp0_sse_prefill_alignment"] = align_sse(ranks["0"], map(json.loads, stream))
    if str(args.output) == "-":
        json.dump(stats, sys.stdout, indent=2)
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(stats, stream, indent=2)


if __name__ == "__main__":
    main()
