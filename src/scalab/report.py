"""Build an offline HTML view of measured data and recorded attack metrics.

This viewer does not run attacks or claim that synthetic data are measurements.
Only a bounded trace preview is embedded; the original NPZ remains authoritative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import load_dataset


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preview(data, max_traces=40, max_points=512):
    """Sample rows across batches without interpreting labels or key values."""
    batches = np.unique(data["batch_ids"])
    selections = [np.flatnonzero(data["batch_ids"] == batch) for batch in batches]
    rows = []
    # Round-robin keeps small previews representative of available batch names.
    for row_offset in range(max_traces):
        for selected in selections:
            if row_offset < len(selected):
                rows.append(int(selected[row_offset]))
            if len(rows) == max_traces:
                break
        if len(rows) == max_traces:
            break
    previews = []
    dt_us = float(np.asarray(data["sample_interval_ns"]).item()) / 1000
    for row in rows:
        length = int(data["valid_lengths"][row])
        indices = np.unique(np.linspace(0, length - 1, min(length, max_points), dtype=int))
        previews.append({
            "index": row,
            "batch": str(data["batch_ids"][row]),
            "length": length,
            "time_us": (indices * dt_us).tolist(),
            "power": data["traces"][row, indices].astype(float).tolist(),
        })
    return previews


def build_report(data_path, metrics_path, output_path):
    data_path, metrics_path, output_path = map(Path, (data_path, metrics_path, output_path))
    data = load_dataset(data_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError("Metrics must be a JSON object")
    digest = _sha256(data_path)
    if metrics.get("dataset_sha256") and metrics["dataset_sha256"] != digest:
        raise ValueError("Metrics describe a different NPZ file (SHA-256 mismatch)")
    source = np.asarray(data.get("data_source", "unspecified"))
    source = str(source.item()) if source.ndim == 0 else "unspecified"
    if metrics.get("data_source", source) != source:
        raise ValueError("Data source markers differ between the NPZ and metrics JSON")
    curves = metrics.get("results") or metrics.get("test_batches")
    if not isinstance(curves, dict) or not curves:
        raise ValueError("Metrics need nonempty results or test_batches")
    for name, values in curves.items():
        for key in ("checkpoints", "ge", "sr"):
            if key not in values or not isinstance(values[key], list):
                raise ValueError(f"{name}: missing curve array {key}")
        if not (len(values["checkpoints"]) == len(values["ge"]) == len(values["sr"])):
            raise ValueError(f"{name}: checkpoint and metric lengths differ")
    display_curves = {
        name: {key: values[key] for key in ("checkpoints", "ge", "sr", "n95", "final_scores")
               if key in values}
        for name, values in curves.items()
    }
    display_metrics = {key: metrics[key] for key in ("target_byte", "history", "best_epoch")
                       if key in metrics}
    payload = {
        "source": source, "sha256": digest, "data_file": data_path.name,
        "metrics_file": metrics_path.name, "total_traces": len(data["traces"]),
        "batch_count": len(np.unique(data["batch_ids"])),
        "preview": _preview(data), "metrics": display_metrics, "curves": display_curves,
    }
    # Escape all HTML-significant characters before placing JSON in a script node.
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    embedded = embedded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(HTML.replace("__PAYLOAD__", embedded), encoding="utf-8")
    return output_path


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AES 侧信道实验 · 离线报告</title>
<style>
:root{font-family:system-ui,-apple-system,"PingFang SC",sans-serif;color:#193046;background:#f4f7fa}
*{box-sizing:border-box}body{margin:0}main{max-width:1120px;margin:0 auto;padding:36px 24px}
header{border-left:5px solid #009b91;padding-left:20px;margin:12px 0 26px}h1{font-size:30px;margin:8px 0}h2{font-size:19px;margin:0 0 14px}p{line-height:1.65}small,.muted{color:#63768a}
.eyebrow{font-size:12px;letter-spacing:.13em;color:#00897e;font-weight:700}.badge{display:inline-block;background:#e4f4f0;border-radius:6px;padding:5px 10px;font-size:13px;word-break:break-all}
.notice{background:#fff8e8;border:1px solid #f1d997;border-radius:10px;padding:14px 18px;margin-bottom:20px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.card,section{background:#fff;border:1px solid #dfe7ed;border-radius:12px;padding:20px}.card strong{display:block;font-size:25px;margin-top:5px}
section{margin:16px 0}select{font:inherit;padding:7px;border:1px solid #cad7e0;border-radius:6px;margin:0 12px 8px 6px;max-width:100%}label{font-size:14px}
.chart{width:100%;overflow:hidden}.chart svg{width:100%;height:auto;display:block}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}.legend{font-size:13px;display:flex;gap:18px;flex-wrap:wrap;margin:4px 0 10px}.legend span:before{content:"";display:inline-block;width:14px;height:3px;background:var(--c);vertical-align:middle;margin-right:6px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #e7edf2;text-align:left;padding:10px}th{font-weight:600;background:#f7fafc}.table-wrap{overflow:auto}code{font-size:12px;overflow-wrap:anywhere}.foot{font-size:13px;line-height:1.7;padding-top:16px;border-top:1px solid #dfe7ed}
@media(max-width:760px){main{padding:20px 12px}.grid{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}h1{font-size:25px}section{padding:14px}}
</style></head><body><main>
<header><div class="eyebrow">AES SCA LAB / EXPERIMENT VIEW</div><h1>侧信道攻击实验报告</h1><p class="muted">从功耗轨迹到密钥字节排名 · 离线可复查</p><span id="source" class="badge"></span></header>
<div id="notice" class="notice"></div>
<div class="grid"><div class="card"><small>数据集轨迹总数</small><strong id="count"></strong></div><div class="card"><small>采集批次数</small><strong id="batches"></strong></div><div class="card"><small>分析目标</small><strong id="byte"></strong></div><div class="card"><small>评估范围</small><strong style="font-size:20px">单字节</strong></div></div>
<section><h2>功耗轨迹预览</h2><label>批次<select id="batch"></select></label><label>轨迹<select id="trace"></select></label><div id="wave" class="chart"></div><p id="wave-note" class="muted"></p></section>
<div class="two"><section><h2>平均密钥猜测排名 GE</h2><div id="ge-legend" class="legend"></div><div id="ge" class="chart"></div><small>零起始排名；0 为唯一第一名。并列候选按最不利名次处理。</small></section><section><h2>攻击成功率 SR</h2><div id="sr-legend" class="legend"></div><div id="sr" class="chart"></div><small>同批次随机排列的成功比例，用于反映轨迹顺序敏感性。</small></section></div>
<section><h2>评估汇总</h2><div class="table-wrap"><table><thead><tr><th>算法 / 测试批次</th><th>最大轨迹数</th><th>最终 GE</th><th>最终 SR</th><th>N95</th></tr></thead><tbody id="summary"></tbody></table></div><p class="muted">N95：在本次记录的轨迹数检查点中，首次达到 SR ≥ 95% 且之后保持达标的数量。“未达到”表示右删失，不能记为 0。重复排列共享有限轨迹，不代表独立设备实验。</p></section>
<section id="scores-section"><h2>候选密钥字节 Top 10</h2><label>基线<select id="method"></select></label><div class="table-wrap"><table><thead><tr><th>排序</th><th>候选字节</th><th>分数</th></tr></thead><tbody id="scores"></tbody></table></div><p class="muted">分数来自该批次全部评估轨迹：CPA 为最大绝对相关系数，DPA 为最大绝对均值差；两者数值不宜直接比较。并列排序仅用于展示，不改变保守排名定义。</p></section>
<section id="training-section"><h2>CNN 训练记录</h2><div id="loss-legend" class="legend"></div><div id="loss" class="chart"></div><p id="training-note" class="muted"></p></section>
<div class="foot"><div id="files"></div><div>数据 SHA-256：<code id="hash"></code></div><div>仅用于自有或授权实验平台。此页面不推断完整 AES-128 密钥恢复，也不把合成轨迹视为硬件测量。</div><div>生成命令：<code id="command"></code></div></div>
</main><script id="payload" type="application/json">__PAYLOAD__</script><script>
"use strict";
const D=JSON.parse(document.getElementById("payload").textContent), M=D.metrics;
const colors=["#008f83","#dc7b39","#4055b5","#a44788","#6d8e30","#61778c"];
const el=id=>document.getElementById(id), put=(id,text)=>el(id).textContent=text;
const make=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
const num=x=>Number.isFinite(Number(x))?Number(x).toLocaleString(undefined,{maximumFractionDigits:3}):"—";
function option(parent,value,text){const o=make("option",text);o.value=value;parent.append(o);}
function legend(id,series){el(id).replaceChildren();series.forEach((s,i)=>{const n=make("span",s.name);n.style.setProperty("--c",colors[i%colors.length]);el(id).append(n);});}
function plot(id,series,xlabel,ylabel,limits){
  const host=el(id);host.replaceChildren();const points=series.flatMap(s=>s.x.map((x,i)=>[Number(x),Number(s.y[i])])).filter(p=>p.every(Number.isFinite));
  if(!points.length){host.textContent="没有可绘制的数据";return;}
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg");svg.setAttribute("viewBox","0 0 900 300");svg.setAttribute("role","img");svg.setAttribute("aria-label",ylabel+" 随 "+xlabel+" 变化");
  const add=(tag,attrs,text)=>{const n=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.append(n);return n;};
  const extent=points.reduce((a,p)=>[Math.min(a[0],p[0]),Math.max(a[1],p[0]),Math.min(a[2],p[1]),Math.max(a[3],p[1])],[Infinity,-Infinity,Infinity,-Infinity]);
  let [xmin,xmax]=extent;
  let ymin=limits?limits[0]:extent[2],ymax=limits?limits[1]:extent[3];
  if(xmin===xmax){xmin-=.5;xmax+=.5;}if(ymin===ymax){ymin-=.5;ymax+=.5;}
  const X=x=>70+(x-xmin)/(xmax-xmin)*800,Y=y=>250-(y-ymin)/(ymax-ymin)*210;
  for(let i=0;i<=4;i++){const y=ymin+(ymax-ymin)*i/4,x=xmin+(xmax-xmin)*i/4;add("line",{x1:70,x2:870,y1:Y(y),y2:Y(y),stroke:"#e6edf2"});add("text",{x:60,y:Y(y)+4,"text-anchor":"end",fill:"#63768a","font-size":12},num(y));add("text",{x:X(x),y:270,"text-anchor":"middle",fill:"#63768a","font-size":12},num(x));}
  series.forEach((s,i)=>{const pts=s.x.map((x,j)=>[Number(x),Number(s.y[j])]).filter(p=>p.every(Number.isFinite));add("polyline",{points:pts.map(p=>X(p[0])+","+Y(p[1])).join(" "),fill:"none",stroke:colors[i%colors.length],"stroke-width":2.2});if(pts.length<20)pts.forEach(p=>{const c=add("circle",{cx:X(p[0]),cy:Y(p[1]),r:3,fill:colors[i%colors.length]});const t=document.createElementNS(ns,"title");t.textContent=s.name+": "+num(p[0])+", "+num(p[1]);c.append(t);});});
  add("text",{x:470,y:294,"text-anchor":"middle",fill:"#63768a","font-size":12},xlabel);add("text",{x:70,y:20,fill:"#63768a","font-size":12},ylabel);host.append(svg);
}
put("source","数据来源 · "+D.source);
put("notice",D.source.startsWith("synthetic")?"合成数据演示：仅注入预设的泄露与噪声，用于验证软件流程。以下结果不代表真实芯片的攻击性能。":D.source==="unspecified"||D.source==="unknown"?"数据来源尚未标明，请核对采集记录；此报告不自动认定这些轨迹来自真实硬件。":"本页按数据集标记展示来源；真实采集条件和设备信息需结合原始实验记录核查。");
put("count",num(D.total_traces));put("batches",D.batch_count);put("byte","Byte "+M.target_byte);
const batches=[...new Set(D.preview.map(t=>t.batch))];batches.forEach(b=>option(el("batch"),b,b));
function wave(){const t=D.preview.find(t=>String(t.index)===el("trace").value);if(!t)return;plot("wave",[{name:"功耗",x:t.time_us,y:t.power}],"时间 / μs","功耗 / 原始采样单位");put("wave-note",`原始有效点数 ${t.length}，预览 ${t.power.length} 点。已剔除尾部无效区；等间距抽样仅用于显示，可能遗漏窄脉冲。共嵌入 ${D.preview.length} / ${D.total_traces} 条轨迹，预览不参与攻击计算。`);}
function traces(){el("trace").replaceChildren();D.preview.filter(t=>t.batch===el("batch").value).forEach(t=>option(el("trace"),String(t.index),"Trace "+t.index));wave();}
el("batch").onchange=traces;el("trace").onchange=wave;traces();
const entries=Object.entries(D.curves);["ge","sr"].forEach(key=>{const series=entries.map(([name,r])=>({name,x:r.checkpoints,y:r[key]}));legend(key+"-legend",series);plot(key,series,"攻击轨迹数",key.toUpperCase(),key==="sr"?[0,1]:undefined);});
entries.forEach(([name,r])=>{const tr=make("tr");[name,r.checkpoints.at(-1),num(r.ge.at(-1)),(100*r.sr.at(-1)).toFixed(1)+"%",r.n95===null||r.n95===undefined?"未达到":r.n95].forEach(t=>tr.append(make("td",t)));el("summary").append(tr);});
const candidates=entries.filter(([,r])=>Array.isArray(r.final_scores)&&r.final_scores.length===256);
if(!candidates.length)el("scores-section").hidden=true;else{candidates.forEach(([n])=>option(el("method"),n,n));const show=()=>{el("scores").replaceChildren();D.curves[el("method").value].final_scores.map((score,key)=>({score,key})).sort((a,b)=>b.score-a.score||a.key-b.key).slice(0,10).forEach((r,i)=>{const tr=make("tr");[i+1,"0x"+r.key.toString(16).padStart(2,"0"),num(r.score)].forEach(v=>tr.append(make("td",v)));el("scores").append(tr);});};el("method").onchange=show;show();}
if(!Array.isArray(M.history)||!M.history.length)el("training-section").hidden=true;else{const s=[{name:"训练损失",x:M.history.map(r=>r.epoch),y:M.history.map(r=>r.train_loss)},{name:"验证损失",x:M.history.map(r=>r.epoch),y:M.history.map(r=>r.val_loss)}];legend("loss-legend",s);plot("loss",s,"Epoch","交叉熵损失");put("training-note","验证集选择的最佳轮次："+M.best_epoch+"。测试批次不用于选择最佳模型；分类准确率不等于密钥恢复成功率。");}
put("files","数据文件："+D.data_file+" · 指标文件："+D.metrics_file);put("hash",D.sha256);put("command",`python -m scalab.report --data ${JSON.stringify(D.data_file)} --metrics ${JSON.stringify(D.metrics_file)} --output report.html`);
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a standalone offline SCA HTML report")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/demo.html"))
    args = parser.parse_args(argv)
    try:
        output = build_report(args.data, args.metrics, args.output)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Report error: {exc}\n")
    print(f"Saved offline report: {output}")


if __name__ == "__main__":
    main()
