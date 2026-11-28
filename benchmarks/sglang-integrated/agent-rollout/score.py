"""按原生 agentic rollout 请求、会话生命周期和 SSE token 计数复算场景 4。"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def pct(values, p):
    data = sorted(values)
    if not data:
        return None
    at = (len(data) - 1) * p
    i = int(at)
    return data[i] + (data[math.ceil(at)] - data[i]) * (at - i)


def digest(parts):
    encoded = json.dumps(parts, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare(row, args):
    turn = row["turn"]
    output = args["output_tokens"]
    expected_in = args["initial_tokens"] + turn * (output + args["tool_tokens"])
    assert row["context_tokens"] == expected_in
    assert row["input_tokens"] == (args["tool_tokens"] if turn else args["initial_tokens"])
    if row.get("error"):
        return False
    assert len(row["question_sha256"]) == 64 and len(bytes.fromhex(row["question_sha256"])) == 32
    meta = row["meta_info"]
    assert meta["prompt_tokens"] == expected_in and meta["completion_tokens"] == output
    assert meta["finish_reason"]["type"] == "length" and 0 <= meta["cached_tokens"] <= expected_in
    assert 0 < row["sent_body_bytes"] and row["send_input_ids"] == (
        expected_in if args["mode"] == "full-history" else row["input_tokens"])
    events = row["events"]
    assert events and events[-1][1] == output and events[0][1] > 0
    assert row["ttft_s"] == events[0][0] and 0 <= row["ttft_s"] <= row["latency_s"]
    raw, tokens = [], []
    for (earlier, n0), (later, n1) in zip(events, events[1:]):
        gap = (later - earlier) * 1000
        k = n1 - n0
        assert gap >= 0 and k > 0
        raw.append(gap)
        tokens.extend([gap / k] * k)
    assert len(tokens) == output - events[0][1]
    row["token_itl"] = tokens
    row["sse_itl"] = raw
    row["tpot_ms"] = (row["latency_s"] - row["ttft_s"]) * 1000 / (output - 1)
    itl99 = pct(tokens, .99)
    row["good"] = row["ttft_s"] <= 5 and itl99 is not None and itl99 <= 160
    row["strict_good"] = row["ttft_s"] <= 5 and bool(tokens) and max(tokens) <= 160
    return True


def summarize(rows, expected, duration):
    ok = [r for r in rows if not r.get("error")]
    ttft = [r["ttft_s"] for r in ok]
    token_itl = [x for r in ok for x in r["token_itl"]]
    raw_itl = [x for r in ok for x in r["sse_itl"]]
    inputs = sum(r["context_tokens"] for r in ok)
    physical = sum(r["send_input_ids"] for r in ok)
    output = sum(r["meta_info"]["completion_tokens"] for r in ok)
    cached = sum(r["meta_info"]["cached_tokens"] for r in ok)
    good = sum(r["good"] for r in ok)
    strict = sum(r["strict_good"] for r in ok)
    return dict(requests=expected, submitted=sum("submitted_at" in r for r in rows), success=len(ok),
                success_rate=len(ok) / expected, input_tokens=inputs, sent_input_tokens=physical,
                sent_body_bytes=sum(r["sent_body_bytes"] for r in ok), output_tokens=output, cached_tokens=cached,
                mean_context_tokens=inputs / len(ok) if ok else None, cache_hit_rate=cached / inputs if inputs else None,
                total_tps=(inputs + output) / duration, output_tps=output / duration,
                good=good, goodput=good / duration, good_rate=good / expected,
                strict_good=strict, strict_goodput=strict / duration,
                ttft_p50_s=pct(ttft, .5), ttft_p95_s=pct(ttft, .95), ttft_p99_s=pct(ttft, .99),
                ttft_max_s=max(ttft, default=None), ttft_over_5s=sum(t > 5 for t in ttft),
                tpot_p95_ms=pct((r["tpot_ms"] for r in ok), .95),
                itl_p99_ms=pct(token_itl, .99), token_intervals=len(token_itl),
                slow_itl_fraction=sum(x > 160 for x in token_itl) / len(token_itl) if token_itl else None,
                raw_sse_itl_p99_ms=pct(raw_itl, .99), sse_intervals=len(raw_itl),
                queue_p95_s=pct((r["client_wait_s"] for r in ok), .95))


def concurrency(rows, start, end, cap):
    changes = Counter()
    for r in rows:
        if "submitted_at" in r:
            changes[r["submitted_at"]] += 1
            changes[r.get("completed_at", r.get("failed_at"))] -= 1
    changes[end] += 0
    lo = start + .1 * (end - start)
    hi = end - .1 * (end - start)
    at = start
    n = peak = 0
    area = central_area = full = near = 0.
    for t, delta in sorted(changes.items()):
        assert start <= t <= end
        area += n * (t - at)
        middle = max(0., min(hi, t) - max(at, lo))
        central_area += n * middle
        full += middle * (n == cap)
        near += middle * (n >= math.ceil(.9375 * cap))
        n += delta
        assert 0 <= n <= cap
        peak = max(peak, n)
        at = t
    assert n == 0
    return dict(peak_concurrency=peak, mean_concurrency=area / (end - start),
                steady_mean_concurrency=central_area / (hi - lo), steady_fraction_at_cap=full / (hi - lo),
                steady_fraction_near_cap=near / (hi - lo))


def score_run(slot, *, persist=True):
    slot = Path(slot)
    native = slot / "native"
    manifest = read(native / "manifest.json")
    args = manifest["arguments"]
    turns, conversations = args["turns"], args["conversations"]
    rows = sorted(jsonl(native / "requests.jsonl"), key=lambda r: (r["conversation"], r["turn"]))
    rollouts = jsonl(native / "rollouts.jsonl")
    life_events = jsonl(native / "sessions.jsonl")
    assert len({r["conversation"] for r in rollouts}) == len(rollouts)
    assert all(0 <= r["conversation"] < conversations for r in rollouts)
    assert len({(r["conversation"], r["turn"]) for r in rows}) == len(rows)
    by_conversation = defaultdict(list)
    by_turn = defaultdict(list)
    for r in rows:
        assert 0 <= r["turn"] < turns and 0 <= r["conversation"] < conversations
        prepare(r, args)
        by_conversation[r["conversation"]].append(r)
        by_turn[r["turn"] + 1].append(r)
    events = defaultdict(list)
    for e in life_events:
        assert e["event"] in ("open", "close")
        events[e["conversation"]].append(e)
    opens = [e for e in life_events if e["event"] == "open" and not e.get("error")]
    closes = [e for e in life_events if e["event"] == "close" and not e.get("error")]
    assert len({e["id"] for e in opens}) == len(opens)
    if args["mode"] == "full-history":
        assert not life_events
    complete = []
    for r in rollouts:
        cid = r["conversation"]
        seq = by_conversation[cid]
        assert [v["turn"] for v in seq] == list(range(len(seq)))
        if r["started_at"] is None:
            assert r.get("error") and not seq
            continue
        assert r["finished_at"] >= r["started_at"]
        assert all(r["started_at"] <= v["client_wait_started_at"] <=
                   v.get("failed_at", v.get("completed_at")) <= r["finished_at"] for v in seq)
        assert all(prev["completed_at"] <= curr["client_wait_started_at"] for prev, curr in zip(seq, seq[1:]))
        if not r.get("error"):
            assert len(seq) == turns and all(not v.get("error") for v in seq)
            if args["mode"] != "full-history":
                session = events[cid]
                assert [e["event"] for e in session] == ["open", "close"] and session[0]["id"] == session[1]["id"]
                assert all(not e.get("error") for e in session)
            complete.append(r["finished_at"] - r["started_at"])
    if manifest["status"] == "completed":
        assert len(complete) == conversations and len(rows) == conversations * turns
    active = [r for r in rollouts if r["started_at"] is not None]
    start, end = min(r["started_at"] for r in active), max(r["finished_at"] for r in active)
    duration = end - start
    assert manifest["started_at"] <= start < end <= manifest["finished_at"]
    window = dict(start=start, end=end, duration=duration, manifest_start=manifest["started_at"],
                  manifest_end=manifest["finished_at"], turns=turns, conversations=conversations, seed=args["seed"],
                  max_parallel=args["concurrency"], mode=args["mode"])
    if persist:
        write(slot / "window.json", window)
    m = summarize(rows, conversations * turns, duration)
    m.update(window, status=manifest["status"], rollout_success=len(complete),
             rollout_e2e_p50_s=pct(complete, .50), rollout_e2e_p95_s=pct(complete, .95),
             rollout_e2e_p99_s=pct(complete, .99), rollout_e2e_mean_s=mean(complete) if complete else None,
             sessions_open=len(opens), sessions_closed=len(closes))
    m.update(concurrency(rows, start, end, args["concurrency"]))
    m["turn_results"] = {str(t): summarize(by_turn[t], conversations, duration) for t in range(1, turns + 1)}
    late_turns = range(max(1, turns - 4), turns + 1)
    late = summarize([r for t in late_turns for r in by_turn[t]], conversations * len(late_turns), duration)
    m.update(last_five=late, late_ttft_p99_s=late["ttft_p99_s"])
    m["slo_passed"] = (m["success_rate"] == 1 and m["ttft_p95_s"] is not None and m["ttft_p95_s"] <= 5 and
                       m["itl_p99_ms"] is not None and m["itl_p99_ms"] <= 160)
    m["workload_sha256"] = digest([[r.get(k) for k in ("conversation", "turn", "context_tokens", "input_tokens",
                                                  "question_sha256", "tool_delay_s")] for r in rows])
    m["output_sha256"] = digest([[r["conversation"], r["turn"], r.get("output_sha256")] for r in rows])
    assert sum(t["good"] for t in m["turn_results"].values()) == m["good"]
    assert sum(t["token_intervals"] for t in m["turn_results"].values()) == m["token_intervals"]
    if persist:
        write(slot / "score.json", m)
    return m


def fmt(value, places=2):
    return "—" if value is None else f"{value:,.{places}f}"


def ratio(value, places=2):
    return "—" if value is None else f"{100 * value:.{places}f}%"


def table(headers, rows):
    return ["| " + " | ".join(str(cell).replace("|", "／").replace("\n", " ") for cell in row) + " |"
            for row in [headers, ["---"] * len(headers), *rows]]


def report(root, ordered_labels):
    root = Path(root)
    data, mechanisms, states = {}, {}, {}
    csv_rows = []
    pair_groups = defaultdict(list)
    for label in ordered_labels:
        slot = root / label
        if (slot / "status.json").exists():
            states[label] = read(slot / "status.json")
        elif (root / (label + "-error.json")).exists():
            states[label] = {"status": "failed", "reason": str(read(root / (label + "-error.json")))}
        else:
            states[label] = {"status": "未取得结果", "reason": "缺少正式窗口"}
        if (slot / "score.json").is_file():
            data[label] = m = read(slot / "score.json")
            if not (slot / "status.json").exists():
                states[label] = {"status": m["status"], "reason": ""}
            if m["status"] == "completed":
                pair_groups[m["seed"], m["conversations"], m["turns"], m["max_parallel"]].append(label)
        obs_path = slot / "mechanism.json"
        mechanisms[label] = read(obs_path) if obs_path.exists() else {}
        row = dict(label=label)
        if label in data:
            row.update((k, v) for k, v in data[label].items() if not isinstance(v, dict))
            late = data[label]["last_five"]
            row.update(late_ttft_over_5s=late["ttft_over_5s"], late_ttft_max_s=late["ttft_max_s"],
                       late_itl_p99_ms=late["itl_p99_ms"], late_good_rate=late["good_rate"])
        row.update({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, dict) else v
                    for k, v in mechanisms[label].items()})
        row.update(states[label])
        csv_rows.append(row)
    headers = list(dict.fromkeys(k for row in csv_rows for k in row))
    with (root / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(csv_rows)

    lines = ["# 场景 4 长程工具调用对照", "", "## 主对照", ""]
    main, details, transport, tails, physical = [], [], [], [], []
    for label in ordered_labels:
        if label not in data:
            main.append([label, states[label]["status"], *(["—"] * 13)])
            continue
        m = data[label]
        main.append([label, "达标" if m["slo_passed"] else "未达标", f"{m['success']}/{m['submitted']}",
                     fmt(m["total_tps"], 0), fmt(m["output_tps"], 0), fmt(m["goodput"], 3), ratio(m["good_rate"]),
                     " / ".join(fmt(m[k]) for k in ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s")),
                     fmt(m["tpot_p95_ms"]), fmt(m["itl_p99_ms"]), ratio(m["slow_itl_fraction"]),
                     fmt(m["raw_sse_itl_p99_ms"]), fmt(m["rollout_e2e_p50_s"]), fmt(m["rollout_e2e_p95_s"]),
                     ratio(m["cache_hit_rate"])])
        late = m["last_five"]
        tails.append([label, f"{late['success']}/{late['requests']}", fmt(late["ttft_p95_s"]), fmt(late["ttft_p99_s"]),
                      fmt(late["ttft_max_s"]), late["ttft_over_5s"], fmt(late["itl_p99_ms"]), ratio(late["good_rate"])])
        turns = sorted(set([1, 4, 8, 12, 16]) | set(range(max(1, m["turns"] - 4), m["turns"] + 1)))
        for turn in turns:
            tm = m["turn_results"].get(str(turn))
            if tm:
                details.append([label, turn, f"{tm['success']}/{tm['requests']}", fmt(tm["mean_context_tokens"], 0),
                                ratio(tm["cache_hit_rate"]), fmt(tm["ttft_p95_s"]), fmt(tm["ttft_p99_s"]),
                                fmt(tm["itl_p99_ms"]), tm["ttft_over_5s"], ratio(tm["good_rate"])])
        transport.append([label, m["mode"], m["seed"], fmt(m["duration"], 1), fmt(m["input_tokens"], 0),
                          fmt(m["sent_input_tokens"], 0), fmt(m["sent_body_bytes"] / (1024 ** 2), 1),
                          f"{m['sessions_open']}/{m['sessions_closed']}", fmt(m["queue_p95_s"]),
                          fmt(m["peak_concurrency"], 0), fmt(m["steady_mean_concurrency"]),
                          ratio(m["steady_fraction_at_cap"]), fmt(m["strict_goodput"], 3)])
        o = mechanisms[label]
        def counts(k):
            d = o.get(k, {})
            return "、".join(f"{x} {fmt(y, 0)}" for x, y in d.items()) or "—"
        physical.append([label, ratio(m["cache_hit_rate"]), fmt(o.get("prefill_batches"), 0),
                         fmt(o.get("prefill_avg_new_tokens"), 1), fmt(o.get("kv_evictable_tokens_active_min"), 0),
                         fmt(o.get("swa_evictable_tokens_active_min"), 0), fmt(o.get("swa_available_tokens_active_min"), 0),
                         fmt(o.get("hicache_host_used_tokens_peak"), 0), counts("backup_tokens_by_pool"),
                         counts("load_back_tokens_by_pool"), fmt(o.get("delayer_postponed"), 0),
                         fmt(o.get("tensor_active_p50_pct"), 1) + " / " + fmt(o.get("tensor_active_p95_pct"), 1),
                         ratio(o.get("swa_token_usage_peak")), fmt(o.get("swa_resident_tokens_peak"), 0),
                         fmt(o.get("delayer_outcomes",{}).get("wait_success",0),0),
                         fmt(o.get("delayer_outcomes",{}).get("wait_timeout",0),0)])
    lines += table(["运行", "三项 SLO", "成功/发送", "逻辑总 tok/s", "输出 tok/s", "Goodput 条/s", "达标请求占比",
                    "TTFT P50/P95/P99 s", "TPOT P95 ms", "逐 token ITL P99 ms", "逐 token >160 ms",
                    "原始 SSE P99 ms", "Rollout P50 s", "Rollout P95 s", "输入命中率"], main)
    lines += ["", "逻辑总吞吐使用每轮完整上下文加输出的 token 数。计时从最早会话实际启动到最后一个会话结束，包含工具等待及普通会话的打开和关闭。"
              "TTFT 从 /generate 提交开始。逐 token ITL 将两个连续有效 SSE 事件间隔除以后一个事件的新增 token 数，并按该数量加权。"
              "Goodput 为成功、TTFT ≤5 s、单请求逐 token ITL P99 ≤160 ms 的请求数除以测量时长。", ""]
    for label in ordered_labels:
        if states[label].get("reason"):
            lines += [f"- {label}：{states[label]['status']}。{states[label]['reason']}"]
    lines += ["", "## 后五轮尾延迟", ""]
    lines += table(["运行", "成功/计划", "TTFT P95 s", "TTFT P99 s", "TTFT 最大 s", "TTFT >5 s 条数",
                    "逐 token ITL P99 ms", "达标率"], tails)
    lines += ["", "## 逐轮表现", ""]
    lines += table(["运行", "Turn", "成功/计划", "上下文 tok", "缓存命中率", "TTFT P95 s", "TTFT P99 s",
                    "逐 token ITL P99 ms", "TTFT >5 s 条数", "达标率"], details)
    lines += ["", "## 缓存与调度", ""]
    lines += table(["运行", "输入命中率", "Prefill 批数", "批均新算 tok", "活跃 KV 可淘汰最小 tok",
                    "活跃 SWA 可淘汰最小 tok", "活跃 SWA 可用最小 tok", "Host Full 峰值 tok",
                    "分池写入 tok", "分池回载 tok", "推迟次数", "活跃 PIPE_TENSOR_ACTIVE P50/P95 %",
                    "SWA 活跃占用峰值", "SWA 驻留峰值 tok", "Delayer 等待成功", "Delayer 等待超时"], physical)
    lines += ["", "## HTTP 负载与配对", ""]
    lines += table(["运行", "历史传输方式", "种子", "窗口 s", "逻辑输入 tok", "上行输入 tok", "上行 JSON MiB",
                    "会话打开/关闭", "客户端排队 P95 s", "并发峰值", "稳态平均在途", "稳态满载占比",
                    "所有逐 token 间隔均≤160 ms 的 Goodput 条/s"], transport)
    lines += ["", "上行字节按成功请求实际发送的 JSON 请求体统计。稳态为运行时间中央 80%，并发按时间加权。"
              "完整历史模式无需显式打开、关闭服务端会话。", ""]
    for pairs in pair_groups.values():
        if len(pairs) >= 2:
            inputs = {data[k]["workload_sha256"] for k in pairs}
            outputs = {data[k]["output_sha256"] for k in pairs}
            lines += ["、".join(pairs) + f" 的输入与设定工具等待指纹{'一致' if len(inputs) == 1 else '不同'}，"
                      f"生成 token 指纹{'一致' if len(outputs) == 1 else '不同'}。", ""]
    (root / "完整对照表.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("slots", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", type=Path)
    mode.add_argument("--check", action="store_true", help="只读复算并与已有 score.json 核对")
    args = parser.parse_args()
    if args.report:
        report(args.report, [s.name for s in args.slots])
    else:
        for slot in args.slots:
            data = score_run(slot, persist=not args.check)
            if args.check and json.loads(json.dumps(data)) != read(slot / "score.json"):
                raise ValueError(f"{slot.name} 的统计结果与归档不符")
