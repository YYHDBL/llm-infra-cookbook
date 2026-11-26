"""由已核验的轮次生成 CSV 和含图的离线 HTML。"""
import base64
import csv
import gzip
import html
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from prometheus_client.parser import text_string_to_metric_families

from baseline import LEVELS, points, read


def dependencies():
    return FigureCanvasAgg


def image(figure):
    stream = io.BytesIO()
    FigureCanvasAgg(figure).print_png(stream)
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(figure.get_label())}">'


def stats(values):
    return tuple(float(v) for v in np.percentile(values, [50, 95, 99]))


def summarize(root, point, repeats):
    rounds = []
    merged = defaultdict(list)
    by_shape = defaultdict(lambda: defaultdict(list))
    for i in range(1, repeats+1):
        slot = root/point.name/f"r{i:02d}"
        if not (slot/"verified.json").exists():
            continue
        row = read(slot/"verified.json")
        folder = slot/row["attempt"]
        official = read(folder/"official.jsonl")
        row.setdefault("accept_length", official.get("accept_length"))
        intervals = np.fromiter((v*1000 for request in official["itls"] for v in request), dtype=float)
        if len(intervals):
            merged["itl"].append(intervals)
        for line in (folder/"requests.jsonl").read_text().splitlines():
            sample=json.loads(line)
            shape=(sample["input_tokens"],sample["output_tokens"])
            for key in ("ttft_s","e2e_s","tpot_s"):
                if sample[key] is not None:
                    ms=sample[key]*1000
                    merged[key].append(ms)
                    by_shape[shape][key].append(ms)
        rounds.append(row)
    if not rounds:
        return None
    tps_key = "input_tps" if point.family=="prefill" else "output_tps"
    throughputs = [r[tps_key] for r in rounds]
    latencies = [r["itl_p99_ms" if point.family=="decode" else "ttft_p99_ms"] for r in rounds]
    result = dict(point=point.name,family=point.family,input_len=point.isl or None,output_len=point.osl or None,
                  concurrency=point.concurrency,rounds=len(rounds),expected_rounds=repeats,
                  successful_requests=sum(r["successful"] for r in rounds),
                  accepted_round_success_pct=100*sum(r["successful"] for r in rounds)/sum(r["requests"] for r in rounds),
                  accepted_round_cached_tokens=sum(r["cached_tokens"] for r in rounds),
                  measured_seconds=sum(r["duration"] for r in rounds),
                  input_tok_s=median(r["input_tps"] for r in rounds),
                  output_tok_s=median(r["output_tps"] for r in rounds))
    lengths = [r["accept_length"] for r in rounds if r["accept_length"] is not None]
    result["accept_length"] = median(lengths) if lengths else None
    for key in ("ttft_s","tpot_s","e2e_s","itl"):
        arr=np.concatenate(merged[key]) if key=="itl" and merged[key] else merged[key]
        if len(arr):
            for q,val in zip((50,95,99),stats(arr)):
                result[f"{key.removesuffix('_s')}_p{q}_ms"]=val
    for name,values in (("tps",throughputs),("round_p99",latencies)):
        result[name+"_min"]=min(values)
        result[name+"_max"]=max(values)
        result[name+"_cv_pct"]=100*stdev(values)/np.mean(values) if len(values)>1 and np.mean(values)>0 else None
    result["variable"] = (any((result[k] or 0)>10 for k in ("tps_cv_pct","round_p99_cv_pct"))
                          or max(latencies)>1.3*median(latencies))
    classes=[]
    for (isl,osl),samples in by_shape.items():
        data=dict(concurrency=point.concurrency,input_len=isl,output_len=osl,requests=len(samples["ttft_s"]))
        for key in ("ttft_s","e2e_s"):
            for q,val in zip((50,95,99),stats(samples[key])):
                data[f"{key[:-2]}_p{q}_ms"]=val
        classes.append(data)
    return result,classes,rounds


def write_csv(path,rows):
    columns=list(dict.fromkeys(key for row in rows for key in row))
    draft=path.with_suffix(".new")
    with draft.open("w",newline="") as f:
        writer=csv.DictWriter(f,columns)
        writer.writeheader()
        writer.writerows(rows)
    draft.replace(path)


def stage_chart(family,rows,details,matrix_points):
    prefill=family=="prefill"
    throughput="input_tok_s" if prefill else "output_tok_s"
    delay="ttft_p99_ms" if prefill else "itl_p99_ms"
    title="P99 TTFT (ms)" if prefill else "P99 ITL (ms)"
    fig=Figure(figsize=(12,7),layout="constrained",label=family)
    axes=fig.subplots(2,2,gridspec_kw={"height_ratios":[1,1.2]})
    axes[1,1].remove()
    axes[1,0].remove()
    ax_curve=fig.add_subplot(2,1,2)
    lengths=sorted({p.isl for p in matrix_points if p.family==family})
    for ax,metric,label in [(axes[0,0],throughput,"Input tok/s" if prefill else "Output tok/s"),
                            (axes[0,1],delay,title)]:
        matrix=np.full((len(lengths),len(LEVELS)),np.nan)
        for row in rows:
            matrix[lengths.index(row["input_len"]),LEVELS.index(row["concurrency"])]=row[metric]
        ax.imshow(matrix,aspect="auto",cmap="Blues",vmin=0)
        for row in rows:
            i,j=lengths.index(row["input_len"]),LEVELS.index(row["concurrency"])
            val=row[metric]
            ax.text(j,i,f"{val:,.1f}"+("*" if row["variable"] else ""),ha="center",va="center",
                    color="white" if val>0.65*np.nanmax(matrix) else "black",fontsize=8)
        ax.set(xticks=range(5),xticklabels=LEVELS,yticks=range(len(lengths)),yticklabels=lengths,
               title=label,xlabel="Concurrency",ylabel="Input tokens")
    for length in lengths:
        group=sorted((r for r in rows if r["input_len"]==length),key=lambda r:r["concurrency"])
        if not group:
            continue
        xs=[r[delay] for r in group]
        ys=[r[throughput] for r in group]
        line,=ax_curve.plot(xs,ys,"o-",label=f"ISL {length}")
        for j,r in enumerate(group):
            rr=details[r["point"]]
            low,high=np.percentile([v["input_tps" if prefill else "output_tps"] for v in rr],[10,90])
            ax_curve.vlines(xs[j],low,high,color=line.get_color())
            ax_curve.annotate(str(r["concurrency"]),(xs[j],ys[j]),xytext=(4,4),textcoords="offset points",fontsize=8)
            if j and ys[j]<=1.1*ys[j-1] and xs[j]>1.1*xs[j-1]:
                ax_curve.scatter(xs[j],ys[j],s=100,facecolors="none",edgecolors="red")
                r["plateau_from_concurrency"]=group[j-1]["concurrency"]
    ax_curve.set(xlabel=title,ylabel="Input tok/s" if prefill else "Output tok/s",title="Throughput vs. latency")
    ax_curve.legend()
    return image(fig)


def timeline(root,windows):
    samples=[]
    file=root/"telemetry.jsonl.gz"
    if not windows or not file.is_file():
        return samples
    with gzip.open(file,"rt") as f:
        for line in f:
            item=json.loads(line)
            t=item["time"]
            if not any(start<=t<=end for start,end in windows):
                continue
            values=defaultdict(list)
            for name in ("engine","gpu"):
                for family in text_string_to_metric_families("\n".join(item.get(name,[]))):
                    for sample in family.samples:
                        values[sample.name].append(sample.value)
            samples.append((t,values))
    return samples


def report(root):
    manifest=read(root/"manifest.json")
    matrix_points=points(manifest["spec"])
    rows,classes,details=[],[],{}
    for point in matrix_points:
        info=summarize(root,point,manifest["repeats"])
        if info:
            row,group,rounds=info
            rows.append(row)
            details[point.name]=rounds
            if point.family=="mixed":
                classes.extend(group)
    if not rows:
        raise ValueError("尚无已核验的正式轮次")
    unfinished = []
    for cmd in sorted(root.glob("*/*/*/command.json")):
        folder=cmd.parent
        receipt=folder.parent/"verified.json"
        if receipt.exists() and read(receipt)["attempt"]==folder.name:
            continue
        # 重新预热可能替换预热回执，只统计正式轮次中未纳入结果的尝试。
        if folder.parent.name=="warmup":
            continue
        audit=folder/"requests.jsonl"
        try:
            logged=[json.loads(line) for line in audit.read_text().splitlines()] if audit.exists() else []
            complete=sum(bool(r["complete"]) for r in logged)
            failed=len(logged)-complete
        except json.JSONDecodeError:
            complete=failed=None
        unfinished.append(dict(attempt=str(folder.relative_to(root)),completed=complete,failed=failed))
    body=["<h1>一体化推理服务基线</h1>",
          "<p>"+html.escape(f'{manifest["machine"]} · {manifest["model"]}')+"</p>",
          f"<p>已核验 {sum(r['rounds'] for r in rows)}/{len(matrix_points)*manifest['repeats']} 个正式轮次。"
          "吞吐取轮间中位数，延迟分位数合并有效样本。星号表示轮间波动，红圈标出疑似饱和区间的右端点，误差须为吞吐 P10–P90。</p>"]
    for family in ("prefill","decode"):
        group=[r for r in rows if r["family"]==family]
        if group:
            body+=["<h2>"+family.capitalize()+"</h2>",stage_chart(family,group,details,matrix_points)]
    if classes:
        fig=Figure(figsize=(12,4),layout="constrained",label="混合请求分类型延迟")
        for ax,key in zip(fig.subplots(1,2),("ttft_p95_ms","e2e_p95_ms")):
            for isl,osl in ((2048,512),(8192,128),(512,1024)):
                group=sorted((r for r in classes if r["input_len"]==isl),key=lambda r:r["concurrency"])
                ax.plot([r["concurrency"] for r in group],[r[key] for r in group],"o-",label=f"{isl}/{osl}")
            ax.set(xlabel="Concurrency",ylabel=key,xticks=LEVELS)
            ax.legend()
        body+=["<h2>混合请求</h2>", image(fig)]
        write_csv(root/"mixed.csv",classes)
    anomalies=[r for r in rows if r["variable"] or "plateau_from_concurrency" in r]
    windows=[(v["start"],v["end"]) for r in anomalies for v in details[r["point"]]]
    samples=timeline(root,windows)
    for row in anomalies:
        rr=details[row["point"]]
        fig=Figure(figsize=(11,5),layout="constrained",label=row["point"])
        a,b,c,d=fig.subplots(2,2).flat
        a.plot(range(1,len(rr)+1),[r["input_tps" if row["family"]=="prefill" else "output_tps"] for r in rr],"o")
        a.set(xlabel="Round",ylabel="tok/s")
        b.plot(range(1,len(rr)+1),[r["itl_p99_ms" if row["family"]=="decode" else "ttft_p99_ms"] for r in rr],"o")
        b.set(xlabel="Round",ylabel="P99 (ms)")
        for ax,keys in [(c,["sglang:num_running_reqs","sglang:num_queue_reqs"]),
                        (d,["DCGM_FI_DEV_GPU_UTIL","sglang:full_token_usage","sglang:token_usage"])]:
            for key in keys:
                xx,yy=[],[]
                for run in rr:
                    for t,values in samples:
                        if run["start"]<=t<=run["end"] and values.get(key):
                            xx.append(t-rr[0]["start"])
                            yy.append(max(values[key])*(100 if key.startswith("sglang:") and key.endswith("token_usage") else 1))
                    xx.append(float("nan"))
                    yy.append(float("nan"))
                if len(xx)>len(rr):
                    ax.plot(xx,yy,label=key.split(":")[-1],linewidth=1)
            ax.set_xlabel("Seconds since first measured round")
            if ax.lines:
                ax.legend(fontsize=7)
        body+=["<h3>"+row["point"]+"</h3>",image(fig)]
    body+=['<p><a href="points.csv">测试点明细 CSV</a></p>']
    if unfinished:
        write_csv(root/"excluded.csv",unfinished)
        body+=[f'<p>有 {len(unfinished)} 个未纳入正式汇总的尝试，见 <a href="excluded.csv">退出及重试记录</a>。其中可能包括尚在进行的轮次。</p>']
    if classes:
        body+=['<p><a href="mixed.csv">混合负载分类型明细 CSV</a></p>']
    write_csv(root/"points.csv",rows)
    draft=root/"report.html.new"
    draft.write_text('<!doctype html><meta charset="utf-8"><title>推理服务基线</title>'
                     '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 16px}img{max-width:100%}</style>'
                     +"\n".join(body))
    draft.replace(root/"report.html")
