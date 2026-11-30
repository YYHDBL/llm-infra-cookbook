"""使用标准库复算公开日志中的单个窗口；支持逐 token 和原始 SSE 间隔。"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path


def percentile(counts, fraction):
    total = sum(counts.values())
    if not total:
        return None
    position = (total - 1) * fraction
    left, right = math.floor(position), math.ceil(position)
    seen = 0
    low = None
    for value, count in sorted(counts.items()):
        seen += count
        if seen > left and low is None:
            low = value
        if seen > right:
            return low + (value - low) * (position - left)


def read(folder, name):
    with gzip.open(folder / (name + ".csv.gz"), "rt") as source:
        yield from csv.DictReader(source)


def analyze(folder, name):
    windows = {r["window"]: r for r in read(folder, "windows")}
    meta = windows[name]
    raw = meta["interval_mode"] == "sse"
    tokens, events, ttfts = Counter(), Counter(), Counter()
    inputs = outputs = cached = recorded = successes = good = sse_good = 0
    for r in read(folder, name):
        recorded += 1
        if int(r["success"]) == 0:
            continue
        successes += 1
        inputs += int(r["input_tokens"])
        outputs += int(r["output_tokens"])
        cached += int(r["cached_tokens"])
        ttft = int(r["ttft_us"])
        ttfts[ttft] += 1
        local_tokens, local_events = Counter(), Counter()
        for pair in r["intervals"].split():
            n, us = map(int, pair.split(":"))
            assert n > 0 and us >= 0
            local_tokens[us / n if raw else us] += n
            if raw:
                local_events[us] += 1
        for samples, combined in ((local_tokens, tokens), (local_events, events)):
            combined.update(samples)
        if ttft <= 5_000_000:
            if local_tokens and percentile(local_tokens, .99) <= 160_000:
                good += 1
            if local_events and percentile(local_events, .99) <= 160_000:
                sse_good += 1
    assert recorded == int(meta["recorded"]) and successes == int(meta["success"])
    seconds = float(meta["duration_s"])
    return dict(window=name, planned=int(meta["planned"]), recorded=recorded, successful=successes,
                total_tok_s=(inputs + outputs) / seconds, output_tok_s=outputs / seconds,
                hit_pct=100 * cached / inputs, ttft_p95_s=percentile(ttfts, .95) / 1e6,
                token_itl_p99_ms=percentile(tokens, .99) / 1000 if tokens else None,
                token_goodput_rps=good / seconds if tokens else None,
                sse_itl_p99_ms=percentile(events, .99) / 1000 if events else None,
                sse_goodput_rps=sse_good / seconds if events else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="含 windows.csv.gz 的目录")
    parser.add_argument("window", help="窗口名，与 windows.csv.gz 第一列一致")
    args = parser.parse_args()
    print(json.dumps(analyze(args.dataset, args.window), indent=2))
