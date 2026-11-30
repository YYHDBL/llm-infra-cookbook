"""从 Nsight SQLite 对齐八卡 collective，并导出运行时间与前序证据。"""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import gzip
import io
import json
import math
from pathlib import Path
import sqlite3
import tarfile


FLASH = "allreduce_fusion_kernel_twoshot_sync"
RING = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"


@dataclass(frozen=True)
class Split:
    arrival_ns: int
    after_arrival_ns: int
    span_ns: int
    longest_kernel_ns: int
    finish_skew_ns: int


def split_collective(intervals):
    start, end = zip(*intervals)
    if any(a >= b for a, b in intervals) or max(start) >= min(end):
        raise ValueError("所有 rank 必须有同一段共同执行区间")
    return Split(max(start) - min(start), max(end) - max(start), max(end) - min(start),
                 max(b - a for a, b in intervals), max(end) - min(end))


def quantiles(values):
    data = sorted(values)
    result = {}
    for name, q in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1)):
        i = q * (len(data) - 1)
        lo, hi = math.floor(i), math.ceil(i)
        result[name] = round(data[lo] + (data[hi] - data[lo]) * (i - lo), 3)
    return result


def match(db):
    rows = db.execute("""
        SELECT s.value AS name, k.*
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        WHERE s.value IN (?, ?) ORDER BY k.start, k.end
    """, (FLASH, RING))
    streams = defaultdict(list)
    for row in rows:
        streams[(row["name"], row["deviceId"], row["streamId"])].append(row)
    by_role = defaultdict(dict)
    for (name, device, stream), events in streams.items():
        ranks = by_role[(name, len(events))]
        if device in ranks:
            raise ValueError(f"GPU {device} 的 {name} 有两个等长流，不能用长度配对")
        ranks[device] = stream, events
    signature = ("demangledName", "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ",
                 "staticSharedMemory", "dynamicSharedMemory", "graphId", "graphNodeId")
    groups = defaultdict(list)
    for (name, count), ranks in sorted(by_role.items()):
        if set(ranks) != set(range(8)):
            raise ValueError(f"{name}/{count} 没有在所有 GPU 上出现")
        for ordinal, events in enumerate(zip(*(ranks[i][1] for i in range(8)), strict=True)):
            if len({tuple(e[k] for k in signature) for e in events}) != 1:
                raise ValueError(f"{name}/{count}/{ordinal} 的 CUDA kernel 签名不匹配")
            split = split_collective([(e["start"], e["end"]) for e in events])
            groups[(name, count)].append((split, events))
    return groups


def launch_and_nvtx(db, groups):
    launches = defaultdict(list)
    for event in db.execute("""
        SELECT r.start, r.end, r.globalTid, r.correlationId, s.value AS name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE instr(lower(s.value),'launch') > 0
    """):
        launches[(event["globalTid"] >> 24, event["correlationId"])].append(event)
    nvtx = defaultdict(list)
    for t in db.execute("""
        SELECT n.start, n.end, n.globalTid FROM NVTX_EVENTS n
        LEFT JOIN StringIds s ON s.id=n.textId
        WHERE COALESCE(n.text,s.value)='ncclAllReduce' ORDER BY n.start
    """):
        nvtx[t["globalTid"] >> 24].append(t)
    launch_by_row = {}
    nccl_checks = Counter()
    for (name, _), calls in groups.items():
        for i, (_, events) in enumerate(calls):
            for k in events:
                proc = k["globalPid"] >> 24
                candidates = [r for r in launches[(proc, k["correlationId"])] if r["start"] <= k["start"]]
                # 图节点用父 GraphLaunch。同一 correlationId 在不同进程中可重复。
                from_graph = k["graphNodeId"] is not None
                candidates = [r for r in candidates if ("GraphLaunch" in r["name"]) == from_graph]
                if len(candidates) != 1:
                    raise ValueError(f'{name} GPU{k["deviceId"]} ordinal={i} 的提交 API 不唯一')
                launch = candidates[0]
                launch_by_row[(k["deviceId"], k["streamId"], k["start"])] = launch
                if name == RING:
                    start = launch["start"]
                    ranges = nvtx[proc]
                    j = bisect_right(ranges, start, key=lambda r: r["start"]) - 1
                    if j != i or j < 0 or not (ranges[j]["start"] <= start <= ranges[j]["end"]):
                        raise ValueError(f"NCCL GPU ordinal {i} 与 CPU NVTX ordinal {j} 不匹配")
                    nccl_checks[(k["deviceId"], proc)] += 1
    if {k: len(v) for k, v in nvtx.items()} != {proc: n for (_, proc), n in nccl_checks.items()}:
        raise ValueError("NCCL NVTX 调用总数和 GPU ordinal 不相符")
    return launch_by_row, sum(nccl_checks.values())


def kernel_kind(short, full):
    short, full = short.lower(), full.lower()
    if any(s in short for s in ("nccl", "allreduce", "nvlink_pull")):
        return "collective"
    if ("groupproblemshape" in full or "finalizemoerouting" in short
            or "precomputed_work_tile_map" in short or "expandinputrows" in short):
        return "moe"
    if any(s in short for s in ("gemm", "nvjet")):
        return "gemm"
    if any(s in short for s in ("flash", "sparse_attn", "index_logits", "paged_mqa")):
        return "attention"
    return "other"


def get_detail(db, start, stop):
    gpus = defaultdict(list)
    for k in db.execute("""
        SELECT k.start,k.end,k.deviceId,k.streamId,s.value AS short,d.value AS full
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        JOIN StringIds d ON d.id=k.demangledName
        WHERE k.start < ? AND k.end > ? ORDER BY k.start
    """, (stop, start)):
        gpus[k["deviceId"]].append(k)
    cpus = defaultdict(list)
    for table, category in (("CUPTI_ACTIVITY_KIND_RUNTIME", "cuda_api"), ("OSRT_API", "os_api")):
        for r in db.execute(f"""
            SELECT r.start,r.end,r.globalTid,r.callchainId,s.value AS name FROM {table} r
            JOIN StringIds s ON s.id=r.nameId
            WHERE r.start < ? AND r.end > ? ORDER BY r.start
        """, (stop, start)):
            cpus[(r["globalTid"], category)].append(r)
    return gpus, cpus


def write_report(db, archive):
    groups = match(db)
    launch, nccl_nvtx_checks = launch_and_nvtx(db, groups)
    summary = {"nccl_nvtx_launch_matches": nccl_nvtx_checks, "streams": []}
    calls, timeline, examples = [], [], []
    anchors = defaultdict(list)
    for role, group in groups.items():
        for i, (split, events) in enumerate(group):
            anchors[events[0]["streamId"]].append((events[0]["start"], role, i, events))
    for seq in anchors.values():
        seq.sort(key=lambda a: a[0])
    for role, group in groups.items():
        label = ("flashinfer" if role[0] == FLASH else "nccl-ring-ll") + f"-{role[1]}"
        late_counts = Counter()
        first_counts = Counter()
        for ordinal, (split, events) in enumerate(group):
            on = min(e["start"] for e in events)
            first, late = min(events, key=lambda e: e["start"]), max(events, key=lambda e: e["start"])
            first_counts[first["deviceId"]] += 1
            late_counts[late["deviceId"]] += 1
            for e in events:
                l = launch[(e["deviceId"], e["streamId"], e["start"])]
                calls.append({
                    "group": label, "ordinal": ordinal, "rank": e["deviceId"], "stream": e["streamId"],
                    "start_ns": e["start"], "end_ns": e["end"], "start_offset_ns": e["start"] - on,
                    "end_offset_ns": e["end"] - on, "launch_api": l["name"], "launch_start_ns": l["start"],
                    "launch_end_ns": l["end"], "graph_node_id": e["graphNodeId"], **asdict(split),
                })
        longest = sorted(range(len(group)), key=lambda i: group[i][0].longest_kernel_ns, reverse=True)
        top = longest[:max(1, math.ceil(len(group) * .01))]
        summary["streams"].append(dict(
            group=label, kernel=role[0], matched_calls=len(group), first_counts=first_counts,
            last_counts=late_counts, top_1pct_count=len(top),
            top_1pct_last_counts=Counter(max(group[i][1], key=lambda e: e["start"])["deviceId"] for i in top),
            stream_by_rank=[e["streamId"] for e in group[0][1]],
            **{k.replace("_ns", "_us"): quantiles([getattr(split, k) / 1000 for split, _ in group])
               for k in ("arrival_ns", "after_arrival_ns", "span_ns", "longest_kernel_ns", "finish_skew_ns")},
            top_1pct_arrival_share=quantiles([group[i][0].arrival_ns / group[i][0].span_ns for i in top]),
        ))
        for ordinal in longest[:3]:
            split, events = group[ordinal]
            first, late = min(events, key=lambda k: k["start"]), max(events, key=lambda k: k["start"])
            origin, end = first["start"], max(k["end"] for k in events)
            seq = anchors[events[0]["streamId"]]
            idx = bisect_left(seq, events[0]["start"], key=lambda a: a[0])
            predecessor = seq[idx - 1][3] if idx else None
            selected_ranks = (first["deviceId"], late["deviceId"])
            if predecessor and max(predecessor[r]["end"] for r in selected_ranks) >= origin:
                predecessor = None
            lower = min(predecessor[r]["end"] for r in selected_ranks) if predecessor else origin - 8_000_000
            lower = max(lower, origin - 12_000_000)
            gpu, cpu = get_detail(db, lower, end)
            detail = {}
            for r in selected_ranks:
                k = events[r]
                l = launch[(r, k["streamId"], k["start"])]
                same_stream = [a for a in gpu[r] if a["streamId"] == k["streamId"]]
                anchor = max(lower, predecessor[r]["end"]) if predecessor else lower
                totals, gpu_precursors = Counter(), []
                for a in same_stream:
                    elapsed = min(a["end"], k["start"]) - max(a["start"], anchor)
                    if elapsed > 0:
                        bucket = kernel_kind(a["short"], a["full"])
                        totals[bucket] += elapsed
                        gpu_precursors.append(dict(name=a["short"], kind=bucket, active_ns=elapsed))
                    timeline.append(dict(group=label, ordinal=ordinal, rank=r, track="gpu",
                                         name=a["short"], kind=kernel_kind(a["short"], a["full"]),
                                         start_ns=a["start"] - origin, end_ns=a["end"] - origin))
                osrt_precursors = []
                for category in ("cuda_api", "os_api"):
                    for a in cpu[(l["globalTid"], category)]:
                        timeline.append(dict(group=label, ordinal=ordinal, rank=r, track=category,
                                             name=a["name"], kind=category,
                                             start_ns=a["start"] - origin, end_ns=a["end"] - origin))
                        elapsed = min(a["end"], k["start"]) - max(a["start"], anchor)
                        if category == "os_api" and elapsed > 50_000:
                            frames = db.execute("""
                                SELECT s.value FROM OSRT_CALLCHAINS o JOIN StringIds s ON s.id=o.symbol
                                WHERE o.id=? ORDER BY o.stackDepth LIMIT 9
                            """, (a["callchainId"],))
                            osrt_precursors.append(dict(name=a["name"], active_ns=elapsed,
                                                        start_ns=a["start"] - origin, end_ns=a["end"] - origin,
                                                        frames=[f[0] for f in frames]))
                detail[r] = dict(
                    window_start_ns=anchor - origin, window_length_ns=k["start"] - anchor,
                    gpu_stream_type_ns=totals, gpu_stream_no_kernel_ns=k["start"] - anchor - sum(totals.values()),
                    largest_gpu_precursors=sorted(gpu_precursors, key=lambda x: x["active_ns"], reverse=True)[:6],
                    osrt_precursors=osrt_precursors,
                    launch_name=l["name"], launch_start_offset_ns=l["start"] - origin,
                    launch_end_offset_ns=l["end"] - origin, kernel_start_offset_ns=k["start"] - origin,
                )
            examples.append(dict(group=label, ordinal=ordinal, earliest_rank=selected_ranks[0],
                                 latest_rank=selected_ranks[1], prior_collective_anchor=predecessor is not None,
                                 prior_anchor_cut_at_12ms=bool(predecessor and lower > min(predecessor[r]["end"] for r in selected_ranks)),
                                 **asdict(split), precursor=detail))
    summary["tail_examples"] = examples
    summary["stream_summary_unit"] = "microseconds for per-stream *_us quantiles; nanoseconds for individual/timeline records"
    add(archive, "collectives-summary.json", json.dumps(summary, indent=2).encode())
    for name, rows in (("collectives-events.csv.gz", calls), ("collectives-timeline.csv.gz", timeline)):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        add(archive, name, gzip.compress(stream.getvalue().encode(), mtime=0))


def add(tar, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    tar.addfile(member, io.BytesIO(data))


if __name__ == "__main__":
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
            write_report(db, tar)
