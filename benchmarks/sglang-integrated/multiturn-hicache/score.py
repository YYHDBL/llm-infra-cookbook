"""从逐请求 SSE 记录核验运行窗口、会话历史及场景 3 的延迟、缓存和吞吐。"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def quantile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[math.ceil(position)] - ordered[lower]) * (position - lower)


def token_intervals(row):
    # serving.py 将每段间隔按新增 token 平分；首个有效事件记在 TTFT 中。
    result = []
    for ms, count in zip(row["itl_ms"], row["chunk_tokens"][1:]):
        result.extend([ms / count] * count)
    return result


def latency(rows, duration):
    ttft = [r["ttft"] for r in rows]
    intervals = [ms for r in rows for ms in r["itl_ms"]]
    token_itls = [ms for r in rows for ms in r["token_itls"]]
    token_good = sum(r["token_good"] for r in rows)
    inputs = sum(r["input"] for r in rows)
    cached = sum(r["cached"] for r in rows)
    return dict(
        input_tokens=inputs, cached_tokens=cached, output_tokens=sum(r["output"] for r in rows),
        cache_hit_rate=cached / inputs if inputs else None,
        ttft_p50_s=quantile(ttft, .5), ttft_p95_s=quantile(ttft, .95),
        tpot_p95_ms=quantile((r["tpot"] * 1000 for r in rows), .95),
        itl_p99_ms=quantile(intervals, .99), intervals=len(intervals),
        slow_itl_fraction=sum(ms > 160 for ms in intervals) / len(intervals) if intervals else None,
        token_itl_p99_ms=quantile(token_itls, .99), token_intervals=len(token_itls),
        token_slow_itl_fraction=sum(ms > 160 for ms in token_itls) / len(token_itls) if token_itls else None,
        token_good=token_good, token_goodput=token_good / duration,
        good=sum(r["good"] for r in rows),
    )


def concurrency(rows, start, end, cap):
    events = Counter()
    for row in rows:
        events[row["start"]] += 1
        events[row["end"]] -= 1
    events[end] += 0
    # 时间中央 80% 消除起压和收尾影响，完整运行另算平均值。
    low, high = start + .1 * (end - start), end - .1 * (end - start)
    at = start
    level = peak = 0
    total = middle = saturated = near_cap = 0.
    for timestamp, delta in sorted(events.items()):
        total += level * (timestamp - at)
        dt = max(0, min(timestamp, high) - max(at, low))
        middle += level * dt
        saturated += dt * (level == cap)
        near_cap += dt * (level >= math.ceil(.9375 * cap))
        level += delta
        peak = max(peak, level)
        assert 0 <= level <= cap, (timestamp, level, cap)
        at = timestamp
    assert level == 0
    return dict(peak_concurrency=peak, mean_concurrency=total / (end - start),
                steady_mean_concurrency=middle / (high - low),
                steady_fraction_at_cap=saturated / (high - low),
                steady_fraction_near_cap=near_cap / (high - low))


def score_run(slot, *, persist=True):
    slot = Path(slot)
    window = read(slot / "window.json")
    rows = [json.loads(line) for line in (slot / "requests.jsonl").open()]
    start, end = window["start"], window["end"]
    duration = window["duration"]
    clients, rounds = window["num_clients"], window["num_rounds"]
    assert duration > 0 and abs((end - start) - duration) < .05
    assert window["sent"] == len(rows) and sum(not r["success"] for r in rows) == window["failures"]
    assert sorted(r["i"] for r in rows) == list(range(len(rows)))
    assert len({(r["session"], r["turn"]) for r in rows}) == len(rows)
    by_session = defaultdict(list)
    by_turn = defaultdict(list)
    for r in rows:
        assert start - .001 <= r["start"] <= r["end"] <= end + .001
        by_session[r["session"]].append(r)
        by_turn[r["turn"]].append(r)
        if r["success"]:
            assert r["output"] == window["output_length"] and 0 <= r["cached"] <= r["input"]
            assert sum(r["chunk_tokens"]) == r["output"] and min(r["chunk_tokens"]) >= 1
            assert len(r["itl_ms"]) == len(r["chunk_tokens"]) - 1
            assert all(math.isfinite(ms) and ms >= 0 for ms in r["itl_ms"])
            assert r["ttft"] >= 0 and r["tpot"] >= 0
            assert abs(r["tpot"] * (r["output"] - 1) + r["ttft"] - r["e2e"]) < 1e-5
            itl99 = quantile(r["itl_ms"], .99)
            r["good"] = r["ttft"] <= 5 and itl99 is not None and itl99 <= 160
            r["token_itls"] = token_intervals(r)
            assert len(r["token_itls"]) == r["output"] - r["chunk_tokens"][0]
            token_itl99 = quantile(r["token_itls"], .99)
            r["token_good"] = r["ttft"] <= 5 and token_itl99 is not None and token_itl99 <= 160
    for sequence in by_session.values():
        sequence.sort(key=lambda r: r["turn"])
        assert [r["turn"] for r in sequence] == list(range(1, len(sequence) + 1))
        assert len(sequence) <= rounds
        for prev, cur in zip(sequence, sequence[1:]):
            assert prev["end"] <= cur["start"]
            if prev["success"] and cur["success"]:
                assert cur["input"] == prev["input"] + prev["output"] + window["sub_question_input_length"]
        if sequence[0]["success"]:
            assert sequence[0]["input"] == window["request_length"]
    assert len(by_session) <= clients and set(by_turn) <= set(range(1, rounds + 1))

    ok = [r for r in rows if r["success"]]
    result = latency(ok, duration)
    expected = clients * rounds
    result.update(requests=expected, submitted=len(rows), success=len(ok),
                  success_rate=len(ok) / expected, duration=duration, clients=clients,
                  rounds=rounds, seed=window.get("seed"), rate=window.get("request_rate"),
                  max_parallel=window["max_parallel"], distinct_sessions=len(by_session))
    # 同一 seed 可核验所有会话的问题。不同配置的生成结果允许不同。
    ordered = sorted(rows, key=lambda r: (r["session"], r["turn"]))
    for field in ("question_sha256", "prompt_sha256"):
        assert all(len(r[field]) == 64 and len(bytes.fromhex(r[field])) == 32 for r in ordered)
        result[field] = hashlib.sha256("\n".join(r[field] for r in ordered).encode()).hexdigest()
    result.update(total_tps=(result["input_tokens"] + result["output_tokens"]) / duration,
                  output_tps=result["output_tokens"] / duration, goodput=result["good"] / duration,
                  slo_passed=(len(ok) == expected and result["ttft_p95_s"] is not None
                              and result["ttft_p95_s"] <= 5 and result["itl_p99_ms"] is not None
                              and result["itl_p99_ms"] <= 160))
    result.update(concurrency(rows, start, end, window["max_parallel"]))
    result["turns"] = {}
    for n in range(1, rounds + 1):
        successful = [r for r in by_turn[n] if r["success"]]
        result["turns"][str(n)] = dict(latency(successful, duration), success=len(successful), requests=clients)
    result["later"] = latency([r for r in ok if r["turn"] >= 2], duration)
    assert sum(tm["token_good"] for tm in result["turns"].values()) == result["token_good"]
    assert sum(tm["token_intervals"] for tm in result["turns"].values()) == result["token_intervals"]
    # 同一会话两次派发之间，实测有多少个不同的其他会话得到服务。
    arrivals = sorted(rows, key=lambda r: (r["start"], r["i"]))
    last = {}
    distances = []
    for i, r in enumerate(arrivals):
        sid = r["session"]
        if sid in last:
            distances.append(len({q["session"] for q in arrivals[last[sid] + 1:i]}))
        last[sid] = i
    result["intervening_sessions_p50"] = quantile(distances, .5)
    result["intervening_sessions_p95"] = quantile(distances, .95)
    if persist:
        (slot / "score.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def format_value(value, places=2):
    return "—" if value is None else f"{value:,.{places}f}"


def table(headers, rows):
    return ["| " + " | ".join(map(str, row)) + " |" for row in
            (headers, ["---"] * len(headers), *rows)]


def ttft_pair(group):
    return " / ".join(format_value(group[k]) for k in ("ttft_p50_s", "ttft_p95_s"))


def percent(fraction, places=2):
    return "—" if fraction is None else f"{fraction * 100:.{places}f}%"


def pool_counts(counts):
    if not counts:
        return "—"
    return "、".join(f"{k} {format_value(v, 0)}" for k, v in counts.items())


def comparison(before, after):
    def relative(key):
        v = before[key]
        return "基数为零" if not v else f"{100 * (after[key] / v - 1):+.2f}%"
    return (f"总吞吐 {relative('total_tps')}，输出吞吐 {relative('output_tps')}，"
            f"Goodput {relative('goodput')}，TTFT P95 {relative('ttft_p95_s')}，"
            f"输入命中率变化 {(after['cache_hit_rate'] - before['cache_hit_rate']) * 100:+.2f} 个百分点。")


def report(slots, path):
    """slots 为按实验顺序排列的 (显示名称, 运行目录)，也可只传已完成轮次。"""
    slots = [(label, Path(slot)) for label, slot in slots]
    runs = dict((label, read(slot / "score.json")) for label, slot in slots)
    settings = {label: read(slot / "command.json") for label, slot in slots}
    mechanisms = {label: read(slot / "mechanism.json") for label, slot in slots}
    baseline = "baseline400" if "baseline400" in runs else "baseline"
    lines = ["# 场景 3 固定 C64 长多轮对比", ""]
    pairs = []
    if "gpu" in runs:
        pairs.append(("HiCache write_through 相对纯 GPU 缓存", "gpu", baseline))
    if "writeback" in runs:
        pairs.append(("write_back 相对 write_through", baseline, "writeback"))
    if "b1" in runs:
        source = {"gpu": "gpu", "wt": baseline, "wb": "writeback"}[settings["b1"]["cache"]]
        pairs.append(("相同缓存配置下，B1 相对 PDI=1 + FCFS", source, "b1"))
    if "lpm" in runs and "b1" in runs and settings["lpm"]["b1"] == settings["b1"]["b1"]:
        pairs.append(("LPM 相对 FCFS", "b1", "lpm"))
    for title, base_label, new_label in pairs:
        if base_label not in runs:
            continue
        a, b = runs[base_label], runs[new_label]
        same_questions = a["question_sha256"] == b["question_sha256"]
        assert all(a[k] == b[k] for k in ("seed", "rate", "clients", "rounds", "max_parallel"))
        lines += [f"**{title}。** " + comparison(a, b) +
                  ("" if same_questions else " 两组各会话问题指纹有差异。"), ""]
    final = [runs[k] for k in ("final1", "final2", "final3") if k in runs]
    if len(final) == 3:
        assert len({m["seed"] for m in final}) == 3
        assert len({(m["rate"], m["clients"], m["rounds"], m["max_parallel"]) for m in final}) == 1
        assert len({(settings[k]["cache"], settings[k]["b1"], settings[k]["policy"])
                    for k in ("final1", "final2", "final3")}) == 1
        def limits(key, places):
            vals = [m[key] for m in final]
            return f"{format_value(min(vals), places)}～{format_value(max(vals), places)}"
        lines += [f"三个种子最初的复核窗口共发出 {sum(m['submitted'] for m in final):,} 条，"
                  f"{sum(m['slo_passed'] for m in final)}/3 次同时满足三项 SLO，"
                  f"成功 {sum(m['success'] for m in final):,}/{sum(m['requests'] for m in final):,} 条。"
                  f"TTFT P95 为 {limits('ttft_p95_s', 2)} s，ITL P99 为 {limits('itl_p99_ms', 1)} ms，"
                  f"Goodput 为 {limits('goodput', 3)} 条/s。", ""]
        full_path = slots[0][1].parent / "final-windows.json"
        if full_path.is_file():
            full = [runs[k] for k in read(full_path).values()]
            if full:
                lines += [f"同种子补足 1,920 次发送后，完整的 {len(full)} 个窗口共发出 "
                          f"{sum(m['submitted'] for m in full):,} 条，成功 {sum(m['success'] for m in full):,} 条，"
                          f"{sum(m['slo_passed'] for m in full)}/{len(full)} 次同时满足三项 SLO。"
                          "下表保留了首次窗口与补测。", ""]
    lines += ["## 运行结果", ""]
    main = []
    trends = []
    schedule = []
    cache_rows = []
    token_rows = []
    for label, m in runs.items():
        obs = mechanisms[label]
        main.append([label, f"{m['success']}/{m['requests']}（{percent(m['success_rate'])}）", format_value(m["duration"], 1),
                     format_value(m["total_tps"], 0), format_value(m["output_tps"], 0),
                     format_value(m["goodput"], 3), ttft_pair(m), ttft_pair(m["turns"]["1"]),
                     ttft_pair(m["later"]), format_value(m["tpot_p95_ms"]), format_value(m["itl_p99_ms"]),
                     percent(m["slow_itl_fraction"]), "达标" if m["slo_passed"] else "未达标"])
        for turn, tm in m["turns"].items():
            trends.append([label, turn, f"{tm['success']}/{tm['requests']}", ttft_pair(tm),
                           format_value(tm["tpot_p95_ms"]), format_value(tm["itl_p99_ms"]),
                           percent(tm["cache_hit_rate"]), str(tm["good"]), format_value(tm["token_itl_p99_ms"]),
                           percent(tm["token_slow_itl_fraction"]), str(tm["token_good"]), format_value(tm["token_goodput"], 3)])
        token_rows.append([label, format_value(m["itl_p99_ms"]), format_value(m["token_itl_p99_ms"]),
                           percent(m["slow_itl_fraction"]), percent(m["token_slow_itl_fraction"]),
                           str(m["good"]), str(m["token_good"]), format_value(m["goodput"], 3),
                           format_value(m["token_goodput"], 3)])
        schedule.append([label, m["seed"], m["rate"], m["distinct_sessions"],
                         format_value(m["peak_concurrency"], 0), format_value(m["mean_concurrency"]),
                         format_value(m["steady_mean_concurrency"]), percent(m["steady_fraction_at_cap"]),
                         percent(m["steady_fraction_near_cap"]), format_value(m["intervening_sessions_p50"], 0)])
        cache_rows.append([label, percent(m["cache_hit_rate"]), percent(m["turns"]["1"]["cache_hit_rate"]),
                           percent(m["later"]["cache_hit_rate"]), percent(obs["swa_token_usage_peak"]),
                           format_value(obs["swa_resident_tokens_peak"], 0) + " / " + format_value(obs["swa_capacity"], 0),
                           format_value(obs["swa_evictable_tokens_peak"], 0),
                           format_value(obs["hicache_host_used_tokens_peak"], 0), pool_counts(obs["backup_tokens_by_pool"]),
                           pool_counts(obs["load_back_tokens_by_pool"]), format_value(obs["prefill_batches"], 0),
                           format_value(obs["prefill_avg_new_tokens"], 1), format_value(obs["delayer_postponed"], 0),
                           format_value(obs["tensor_active_mean_pct"], 2)])
    lines += table(["运行", "成功请求", "时长 s", "总 tok/s", "输出 tok/s", "Goodput 条/s",
                    "全部 TTFT P50/P95 s", "首轮 TTFT P50/P95 s", "后续 TTFT P50/P95 s",
                    "TPOT P95 ms", "ITL P99 ms", "ITL >160 ms", "三项 SLO"], main)
    lines += ["", "总吞吐包含每轮逻辑输入和输出。缓存命中率按已缓存输入 token 之和除以输入 token 之和。"
              "Goodput 为同时满足 TTFT ≤5 s 和单请求 ITL P99 ≤160 ms 的成功请求数除以运行时长。", "",
              "## 两种 ITL 口径对照", ""]
    lines += table(["运行", "SSE P99 ms", "逐 token P99 ms", "SSE >160 ms", "逐 token >160 ms",
                    "SSE 达标条数", "逐 token 达标条数", "SSE Goodput 条/s", "逐 token Goodput 条/s"], token_rows)
    lines += ["", "主表沿用 bench_multiturn 的 SSE 事件间隔。逐 token 列沿用场景 2 的 serving.py 算法，"
              "将间隔 Δt 除以下一事件新增的 k 个 token，再按 k 个样本计算分位数与超标占比。"
              "首个有效事件计入 TTFT。分轮逐 token Goodput 使用整次运行时长，六轮相加为总体 Goodput。", "",
              "## 缓存与调度机制", ""]
    lines += table(["运行", "总输入命中率", "首轮命中率", "后续命中率", "SWA usage 峰值",
                    "SWA 驻留峰值 / 池容量 tok", "SWA 可淘汰峰值 tok", "Host Full 峰值 tok",
                    "写入 Host tok（按池）", "加载 GPU tok（按池）", "Prefill 批数",
                    "每批新算 tok", "推迟次数", "活跃期 PIPE_TENSOR_ACTIVE 均值 %"], cache_rows)
    lines += ["", "Host Full 用量对应 hicache_host_used_tokens。GPU SWA 可淘汰量表示当前可回收的缓存，"
              "实际写入和回载分别用独立计数器的运行期增量。表中横线表示未观测到相应指标。", "",
              "## 分轮表现", ""]
    lines += table(["运行", "轮次", "成功请求", "TTFT P50/P95 s", "TPOT P95 ms", "ITL P99 ms",
                    "输入命中率", "SSE 达标请求数", "逐 token ITL P99 ms", "逐 token >160 ms",
                    "逐 token 达标请求数", "逐 token Goodput 条/s"], trends)
    lines += ["", "## 负载核验", ""]
    lines += table(["运行", "种子", "设定 req/s", "不同会话", "并发峰值", "平均在途", "稳态平均在途",
                    "稳态满载占比", "稳态并发≥60占比", "相邻轮次间其他会话 P50"], schedule)
    lines += ["", "稳态采用每次运行时间中央 80%，并发按时间加权。TTFT 从请求发出到首个有效输出，"
              "ITL 采用含新增 token 的相邻流事件抵达间隔，一次返回多个 token 时保留用户实际看到的停顿。"
              "总体 ITL P99 对所有成功请求的间隔合并取分位数。", ""]
    Path(path).write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("slots", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", type=Path)
    mode.add_argument("--check", action="store_true", help="只读复算并与已有 score.json 核对")
    args = parser.parse_args()
    if args.report:
        report([(s.name, s) for s in args.slots], args.report)
    else:
        for slot in args.slots:
            data = score_run(slot, persist=not args.check)
            if args.check and json.loads(json.dumps(data)) != read(slot / "score.json"):
                raise ValueError(f"{slot.name} 的统计结果与归档不符")
