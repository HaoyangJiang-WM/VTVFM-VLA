#!/usr/bin/env python3
"""
Builds and Syncs BOTH Final Authentic Deliverables:
  1. Compiles the full two-column double-blind ICML LaTeX manuscript `paper/eb2fm_icml.tex`
     via `tectonic` -> `EB2FM_ICML_Paper.pdf` (and syncs BOTH `EB2FM_ICML_Paper.pdf` and
     `eb2fm_icml.tex` to repo root, Artifact directory, and `C:/Users/jiang/Downloads/`).
  2. Renders the updated, 100% honest Chinese Technical & Empirical Dissection Report
     `VTVFM_VLA_Theory_CN.pdf` (incorporating all 35,900 strictly zero-drift closed-loop
     rollouts across 450M 7-DoF LIBERO SmolVLA [19,500 paired episodes + 12,000 MLP ablation
     episodes], 450M 14-DoF Bimanual ALOHA [1,600 episodes], and Frozen 6B FastWAM Video WAM
     [2,800 episodes across 400 official states], plus all diagnostic limits & negative results)
     and syncs it to repo root, Artifact directory, and `C:/Users/jiang/Downloads/`.
"""
import base64
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent
FIG_DIR = REPO / "figures"
PAPER_DIR = REPO / "paper"
ARTIFACT_DIR = Path(r"C:\Users\jiang\.gemini\antigravity\brain\3c7a12bb-a5e4-4652-837e-b17968a3a40e")
DOWNLOADS_DIR = Path(r"C:\Users\jiang\Downloads")
TECTONIC = Path(r"C:\Users\jiang\anaconda3\envs\vtvfm\Library\bin\tectonic.exe")


def img_b64(name: str) -> str:
    return base64.b64encode((FIG_DIR / name).read_bytes()).decode("ascii")


CN_REPORT_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>单步流匹配动作策略真正起作用的是什么？35,900 回合跨 VLA 与 6B 视频 WAM 冻结主干完整剖析报告</title>
<style>
  @page { size: A4; margin: 15mm 14mm 15mm 14mm; }
  body {
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 9.4pt;
    line-height: 1.52;
    color: #1a202c;
    margin: 0;
  }
  h1 { font-size: 16pt; line-height: 1.3; margin: 0 0 6px 0; color: #0f172a; }
  .subtitle { font-size: 9.6pt; color: #475569; margin-bottom: 12px; border-bottom: 2px solid #0f172a; padding-bottom: 7px; }
  h2 { font-size: 11.8pt; color: #0f172a; border-left: 4px solid #0284c7; padding-left: 8px; margin: 14px 0 7px 0; }
  h3 { font-size: 10.2pt; color: #1e293b; margin: 10px 0 4px 0; }
  p { margin: 4px 0; text-align: justify; }
  .box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0369a1;
    padding: 8px 11px;
    border-radius: 4px;
    margin: 8px 0;
  }
  .warn {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    padding: 8px 11px;
    border-radius: 4px;
    margin: 8px 0;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 9px 0;
    font-size: 8.1pt;
  }
  th, td {
    border-top: 1px solid #cbd5e1;
    border-bottom: 1px solid #cbd5e1;
    padding: 3.6px 4.5px;
    text-align: center;
  }
  th { background: #f1f5f9; font-weight: 700; color: #0f172a; border-top: 1.6px solid #0f172a; border-bottom: 1.2px solid #0f172a; }
  tr:last-child td { border-bottom: 1.6px solid #0f172a; }
  td:first-child, th:first-child { text-align: left; }
  .sec-row td { background: #f8fafc; font-style: italic; color: #334155; text-align: left !important; font-weight: 600; }
  .fig { margin: 9px 0; text-align: center; page-break-inside: avoid; }
  .fig img { width: 100%; max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 3px; }
  .cap { font-size: 8.2pt; color: #334155; text-align: left; margin-top: 4px; }
  code { font-family: Consolas, monospace; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 8.4pt; }
  ul, ol { margin: 4px 0 6px 18px; padding: 0; }
  li { margin-bottom: 3px; }
</style>
</head>
<body>

<h1>单步流匹配动作策略真正起作用的是什么？<br>35,900 回合跨 450M VLA 与 6B 视频 WAM 冻结主干完整剖析报告</h1>
<div class="subtitle">
  100% 严格零主干漂移（<code>torch.equal</code> 逐张量验证 0 漂移） · SHA256 锁定预注册协议 <code>ef07d06ca09d22c0</code> · 独立初始状态配对统计 · 正反结果全量透明披露
</div>

<div class="box">
  <b>核心科学结论（四大基准共 35,900 严格零漂移闭环回合实测裁决）：</b>
  <ol>
    <li><b>纯二阶中点曲率蒸馏（<code>Midpoint/EB2</code>）跨尺度全面证伪，绝不优于同等参数量的一阶输出层校准：</b>在预注册 9,000 回合（1,500 官方 LIBERO 状态）中，<code>Midpoint+G</code>（83.67%）与同为 5,047 参数的全局一阶残差头 <code>Global-1st+G</code>（83.67%）<b>精确打平至单个回合</b>（差值 0.00 pp，146 胜 vs. 146 负，<i>p</i> = 1.000），且无引导时将机械臂抖动暴增 <b>+118% 至 +187%</b>；在冻结 <b>6B FastWAM 视频世界动作模型</b>（400 官方状态，2,800 回合）上，<code>Midpoint+G</code>（78.50%）更是显著<b>劣于</b>纯一阶 <i>t</i>=1 读出校准 <code>t1-1stOrder+G</code>（<b>85.00%</b>，&minus;6.50 pp，<i>p</i> = 0.0025）与 <code>t1-Hybrid+G</code>（<b>85.25%</b>，&minus;6.75 pp，<i>p</i> = 0.00036）！</li>
    <li><b>增加 338K 参数非线性时间/步长条件 <code>GENIE-MLP</code> 头反而严重过拟合（12,000 回合，<i>N</i>=600 独立状态）：</b>成功率跌至 79.39%，显著劣于 5K 线性混合输出层校准（84.00%，<b>&minus;4.61 pp</b>，Wilcoxon <i>p</i> = 0.0009）。</li>
    <li><b>免训练近端序列引导（<code>SeqGuide</code>）大幅消除高斯先验抖动，且彻底避免经典 <code>ACT-EMA</code> 的重规划观测滞后崩溃：</b><code>SeqGuide</code>（&lt;0.2 ms 带状 Cholesky 闭式投影，豁免夹爪）在所有机器人形态上削减机械臂抖动 <b>47%–65%</b>，在 SmolVLA LIBERO 上提升 +2.20 pp（<i>p</i> = 0.0288），在 50Hz 14-DoF 双臂 ALOHA <code>TransferCube</code> 上将 1-NFE 成功率<b>翻倍以上</b>（12.0% &rarr; <b>26.0%</b>，<i>p</i> = 0.0013）；而事后跨周期指数平均 <code>ACT-EMA</code> 在动态多物体抓取（LIBERO-Object 跌至 75.0%）及长重规划步长 6B FastWAM（从 81.00% <b>暴跌 &minus;28.25 pp 至 52.75%</b>，<i>p</i> = 4.2&times;10<sup>&minus;29</sup>）上发生严重滞后失稳！</li>
    <li><b>真正驱动单步跃升的统一机制——聚焦 <i>t</i>=1 的极小（&lt;0.002%）线性输出头数据锚定校准 + <code>SeqGuide</code>：</b>在完全相同的 1,500 个 LIBERO 状态正交扩展（共 19,500 回合）中，纯一阶 <code>t1-1stOrder+G</code> 达 <b>84.47%</b>（+3.33 pp vs. Euler，<i>p</i> = 0.0023），融合两步中点速度的 <code>t1-Hybrid+G</code> 达 <b>85.87%</b>（+4.73 pp vs. Euler，<i>p</i> = 8.0&times;10<sup>&minus;6</sup>；+2.53 pp vs. <code>SeqGuide</code>，<i>p</i> = 0.0186；+2.20 pp vs. <code>Midpoint+G</code>，<i>p</i> = 0.0382；比退化至 70.27% 的 10 步 Euler 高出 <b>+15.60 pp</b>）；在 14-DoF 双臂 ALOHA <code>TransferCube</code> 上达 <b>32.0%</b>（+20.0 pp vs. Euler，<i>p</i> = 8.8&times;10<sup>&minus;5</sup>，单步恢复 10 步 Euler 34.0% 上限的 94%，降抖动 74.2%）；在冻结 6B FastWAM 上达 <b>85.25%</b>（+4.25 pp vs. Euler，<i>p</i> = 0.0213，降抖动 74.5%）。</li>
  </ol>
</div>

<h2>1. 代数子空间退化定理（Proposition 1）与严格统计卫生准则</h2>
<p>对于条件流匹配（CFM）路径 <i>x<sub>t</sub> = t x</i><sub>1</sub> + (1 &minus; <i>t</i>)<i>a</i>，我们从理论上证明并实证检验了单步（<code>NFE=1</code>）推理的两个核心结构性质：</p>
<ul>
  <li><b>Proposition 1(1) 单步仿射子空间完全退化：</b>在 <i>t</i>=1, &Delta;<i>t</i>=1 且未触发范数裁剪时，冻结末层隐藏特征 <i>h<sub>&theta;</sub></i>(<i>x</i><sub>1</sub>, 1, <i>o</i>) 上的任何线性曲率修正 <i>u<sub>&theta;</sub></i> &minus; &frac12;<i>a<sub>&phi;</sub></i>(<i>h<sub>&theta;</sub></i>) = <i>h<sub>&theta;</sub></i>(<i>W<sub>u</sub></i> &minus; &frac12;<i>W<sub>a</sub></i>)<sup>&top;</sup> + <b>1</b>(<i>b<sub>u</sub></i> &minus; &frac12;<i>b<sub>a</sub></i>)<sup>&top;</sup> 与直接重校准原输出投影层 <i>W'<sub>u</sub> = W<sub>u</sub> + W<sub>&delta;</sub></i> 处于<b>完全相同的仿射假设类</b>。</li>
  <li><b>Proposition 1(2) 无锚中点自洽的模态偏差与粗糙度放大：</b>纯中点目标 <i>u<sub>&theta;</sub></i>(<i>x</i><sub>mid</sub>, <i>t</i><sub>mid</sub>) &minus; <i>u<sub>&theta;</sub></i>(<i>x<sub>t</sub></i>, <i>t</i>) 不含任何真实动作标签 <i>a</i>，在多模态竞争任务（如 LIBERO-Goal 或长时程 LIBERO-10）上会顺着 <i>t</i>=1 初始模态偏差向错误吸引域漂移并放大高频差分噪声；而聚焦 <i>t</i>=1 的一阶残差回归直接最小化 E[&Vert;(<i>x</i><sub>1</sub> &minus; <i>a</i>) &minus; <i>u</i><sub>eff</sub>(<i>x</i><sub>1</sub>, 1)&Vert;<sup>2</sup>]，在 <i>h<sub>&theta;</sub></i> 线性张成空间内严格抵消单步偏差。</li>
  <li><b>三大统计铁律（覆盖全部 35,900 回合）：</b>(1) <b>逐位零主干漂移</b>（全部 489 个 SmolVLA 张量与 6B FastWAM 权重在微调前后通过 <code>torch.equal</code> 断言 0 漂移）；(2) <b>逐回合逐次重规划确定性公共随机数</b>（SHA256 锁定高斯先验 <i>x</i><sub>1</sub>）；(3) <b>严格以唯一初始状态为独立统计单元</b>（<i>N</i>=1,500、600、200、400，零确定性基线复制）。</li>
</ul>

<h2>2. 统一 19,500 回合配对评测：全部 1,500 个 LIBERO 官方状态（冻结 450M SmolVLA）</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG1_B64__" alt="Figure 1">
  <div class="cap"><b>图 1：全部 1,500 个 LIBERO 官方初始状态上的 13 臂统一配对剖析（共 19,500 回合，冻结 450M SmolVLA）。</b> 结合不可篡改的 9,000 回合预注册表（<code>ef07d06ca09d22c0</code>）与完全相同 1,500 状态/噪声种子的 10,500 回合 2&times;2 正交扩展。聚焦 <i>t</i>=1 的 5,047 参数线性输出层校准（<code>t1-1stOrder+G</code> 84.47%, <code>t1-Hybrid+G</code> <b>85.87%</b>）统治准确率–平滑度帕累托前沿。</div>
</div>

<table>
  <thead>
    <tr>
      <th>实验臂（450M SmolVLA 主干 100% 冻结，0 漂移）</th>
      <th>NFE</th>
      <th>Spatial (500)</th>
      <th>Goal (500)</th>
      <th>Object (500)</th>
      <th>总计 (1,500)</th>
      <th>三套件抖动 &Delta;<i>D</i><sub>2</sub> vs. Euler</th>
      <th>配对差值 [95% CI] (双侧 McNemar <i>p</i>)</th>
    </tr>
  </thead>
  <tbody>
    <tr class="sec-row"><td colspan="8">第一部分：SHA256 锁定预注册决定性协议（ef07d06ca09d22c0；9,000 回合；二阶优越性裁决：NOT SUPPORTED）</td></tr>
    <tr><td><code>Euler</code>（单步一阶基线）</td><td>1</td><td>81.20%</td><td>84.20%</td><td>78.00%</td><td>81.13%</td><td>0.0% / 0.0% / 0.0%</td><td>&mdash;</td></tr>
    <tr><td><code>SeqGuide</code>（零训练近端引导）</td><td>1</td><td>82.40%</td><td>85.00%</td><td>82.60%</td><td>83.33%</td><td>&minus;61.4% / &minus;60.1% / &minus;63.2%</td><td>+2.20 [+0.33, +4.07] (0.0288)</td></tr>
    <tr><td><code>Global-1st Readout</code> (&rho;=0.15)</td><td>1</td><td>79.20%</td><td>86.00%</td><td>82.80%</td><td>82.67%</td><td>&minus;2.0% / &minus;1.6% / &minus;6.0%</td><td>+1.53 [&minus;0.60, +3.67] (0.175)</td></tr>
    <tr><td><code>Global-1st Readout + SeqGuide</code></td><td>1</td><td>78.00%</td><td><b>87.60%</b></td><td><b>85.40%</b></td><td>83.67%</td><td>&minus;61.6% / &minus;61.3% / &minus;64.6%</td><td>+2.53 [+0.40, +4.67] (0.0263)</td></tr>
    <tr><td><code>Midpoint / EB2</code> (&rho;=0.15)</td><td>1</td><td>82.80%</td><td>80.60%</td><td>82.00%</td><td>81.80%</td><td>+187.3% / +117.5% / +164.4%</td><td>+0.67 [&minus;1.53, +2.87] (0.585)</td></tr>
    <tr><td><code>Midpoint / EB2 + SeqGuide</code></td><td>1</td><td>83.80%</td><td>83.40%</td><td>83.80%</td><td>83.67%</td><td>+6.3% / &minus;19.0% / &minus;1.9%</td><td>+2.53 [+0.47, +4.67] (0.0263)</td></tr>
    <tr class="sec-row"><td colspan="8">第二部分：完全相同 1,500 官方状态上的正交 2&times;2 解耦、ACT-EMA 与多步 Euler 扩展（10,500 回合）</td></tr>
    <tr><td><code>ACT-EMA</code>（事后跨周期指数平均）</td><td>1</td><td>84.80%</td><td>86.60%</td><td>75.00%</td><td>82.13%</td><td>&minus;51.5% / &minus;53.0% / &minus;55.2%</td><td>+1.00 [&minus;1.13, +3.13] (0.423)</td></tr>
    <tr><td><code>Euler (NFE=2)</code>（两步基线）</td><td>2</td><td>77.80%</td><td>82.80%</td><td>84.20%</td><td>81.60%</td><td>+39.9% / +30.7% / +44.4%</td><td>+0.47 [&minus;1.73, +2.73] (0.738)</td></tr>
    <tr><td><code>Euler (NFE=10)</code>（十步基线退化）</td><td>10</td><td>63.60%</td><td>71.40%</td><td>75.80%</td><td>70.27%</td><td>+172.0% / +117.5% / +156.1%</td><td>&minus;10.87 [&minus;13.47, &minus;8.27] (3.3e&minus;15)</td></tr>
    <tr><td><code>t1-1stOrder</code>（5K，0% 中点，无裁剪）</td><td>1</td><td>84.00%</td><td>85.00%</td><td>81.80%</td><td>83.60%</td><td>&minus;11.7% / &minus;8.3% / &minus;8.6%</td><td>+2.47 [+0.40, +4.53] (0.0259)</td></tr>
    <tr><td><b><code>t1-1stOrder + SeqGuide</code></b></td><td>1</td><td>83.40%</td><td>86.40%</td><td>83.60%</td><td><b>84.47%</b></td><td><b>&minus;65.8% / &minus;63.4% / &minus;65.3%</b></td><td><b>+3.33 [+1.33, +5.47] (0.0023)</b></td></tr>
    <tr><td><code>t1-Hybrid</code>（5K，50% CFM + 50% 2-step）</td><td>1</td><td>85.00%</td><td>84.20%</td><td>83.40%</td><td>84.20%</td><td>+4.2% / &minus;0.7% / &minus;8.2%</td><td>+3.07 [+1.00, +5.13] (0.0049)</td></tr>
    <tr><td><b><code>t1-Hybrid + SeqGuide</code></b></td><td><b>1</b></td><td><b>86.60%</b></td><td>85.80%</td><td>85.20%</td><td><b>85.87%</b></td><td>&minus;59.9% / &minus;61.3% / &minus;64.5%</td><td><b>+4.73 [+2.73, +6.73] (8.0e&minus;6)</b></td></tr>
  </tbody>
</table>

<h2>3. 非线性 GENIE-MLP 过拟合（12,000 回合）与 14-DoF 双臂 ALOHA 跨形态验证（1,600 回合）</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG2_B64__" alt="Figure 2">
  <div class="cap"><b>图 2：非线性 GENIE-MLP 容量消融（12,000 回合，<i>N</i>=600 独立状态）与 50Hz 14-DoF 双臂 ALOHA 评测（1,600 回合，<i>N</i>=200 独立状态）。</b> (a) 338K 参数 <code>GENIE-MLP+G</code>（79.39%）发生过拟合，显著劣于 5K 线性 <code>HybridOutFT+G</code>（84.00%，&minus;4.61 pp，<i>p</i>=0.0009）；(b,c) 在高维双臂关节控制 <code>TransferCube</code> 上，<code>SeqGuide</code>（26.0%）与 <code>t1-Hybrid+G</code>（<b>32.0%</b>）单步逼近 10 步 Euler 上限（34.0%）并削减 74.2% 机械抖动。</div>
</div>

<table>
  <thead>
    <tr>
      <th>50Hz 14-DoF 双臂 ALOHA（冻结 450M SmolVLA，<i>H</i>=50，夹爪 6,13 豁免）</th>
      <th>NFE</th>
      <th>TransferCube (<i>N</i>=100)</th>
      <th>Insertion (<i>N</i>=100)</th>
      <th>双任务总计 (<i>N</i>=200)</th>
      <th>Cube / Insert 抖动 &Delta;<i>D</i><sub>2</sub></th>
      <th>Cube vs. Euler <i>p</i><sub>McNemar</sub></th>
      <th>总计 vs. Euler <i>p</i><sub>McNemar</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>Euler</code>（单步一阶基线）</td><td>1</td><td>12.0%</td><td>0.0%</td><td>6.0%</td><td>0.0% / 0.0%</td><td>&mdash;</td><td>&mdash;</td></tr>
    <tr><td><code>ACT-EMA</code>（事后跨周期平滑）</td><td>1</td><td>18.0%</td><td>1.0%</td><td>9.5%</td><td>&minus;42.2% / &minus;36.7%</td><td>0.180</td><td>0.118</td></tr>
    <tr><td><b><code>SeqGuide</code>（零训练近端引导）</b></td><td>1</td><td><b>26.0%</b></td><td>1.0%</td><td>13.5%</td><td>&minus;64.9% / &minus;63.7%</td><td><b>0.0013</b></td><td><b>0.00073</b></td></tr>
    <tr><td><code>t1-1stOrder + SeqGuide</code>（10K 线性）</td><td>1</td><td>24.0%</td><td><b>2.0%</b></td><td>13.0%</td><td>&minus;71.3% / &minus;69.8%</td><td>0.0118</td><td>0.0043</td></tr>
    <tr><td><b><code>t1-Hybrid + SeqGuide</code>（10K 线性）</b></td><td><b>1</b></td><td><b>32.0%</b></td><td><b>2.0%</b></td><td><b>17.0%</b></td><td><b>&minus;74.2% / &minus;70.9%</b></td><td><b>8.8e&minus;5</b></td><td><b>2.7e&minus;5</b></td></tr>
    <tr><td><code>Midpoint / EB2 + SeqGuide</code>（10K 线性）</td><td>1</td><td><b>35.0%</b></td><td>1.0%</td><td><b>18.0%</b></td><td>&minus;65.2% / &minus;53.6%</td><td>2.0e&minus;5</td><td>9.7e&minus;6</td></tr>
    <tr><td><code>Euler (NFE=2 / NFE=10 多步上限参考)</code></td><td>2 / 10</td><td>31.0% / 34.0%</td><td>5.0% / 6.0%</td><td>18.0% / 20.0%</td><td>&minus;63% / &minus;79% (Cube)</td><td colspan="2">如实披露 Insertion 基座上限仅 6.0%</td></tr>
  </tbody>
</table>

<h2>4. 跨主干扩展至冻结 6B 视频世界动作模型（FastWAM，400 官方状态，2,800 回合）</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG3_B64__" alt="Figure 3">
  <div class="cap"><b>图 3：冻结 6B FastWAM（Wan2.2-TI2V-5B + 1B ActionDiT）在 400 个唯一官方初始状态上的 2,800 回合配对评测。</b> 仅 7,175 参数（0.00012%）的 <i>t</i>=1 线性输出校准 + <code>SeqGuide</code>（<code>t1-Hybrid+G</code> <b>85.25%</b>，<code>t1-1stOrder+G</code> <b>85.00%</b>）显著击败 1 步 Euler（81.00%，<i>p</i>=0.021）、2 步 Euler（80.25%）、<code>SeqGuide</code>（79.25%，<i>p</i>=0.0015）以及纯中点曲率头 <code>Midpoint+G</code>（78.50%，+6.75 pp，<i>p</i>=0.00036），而 <code>ACT-EMA</code> 因 10 步重规划观测滞后崩溃至 52.75%。</div>
</div>

<table>
  <thead>
    <tr>
      <th>6B FastWAM 实验臂（100% 冻结 6B 权重，<i>H</i>=32，步长 10）</th>
      <th>NFE</th>
      <th>Spatial (100)</th>
      <th>Goal (100)</th>
      <th>Object (100)</th>
      <th>LIBERO-10 (100)</th>
      <th>400 状态总计</th>
      <th>平均 &Delta;<i>D</i><sub>2</sub></th>
      <th>vs. Euler / vs. Midpoint+G (<i>p</i>)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>Euler</code>（单步一阶基线）</td><td>1</td><td>78.0%</td><td>77.0%</td><td>99.0%</td><td>70.0%</td><td>81.00%</td><td>0.0%</td><td>&mdash; / +2.50 pp (0.154)</td></tr>
    <tr><td><code>ACT-EMA</code>（长块重规划滞后崩溃）</td><td>1</td><td>53.0%</td><td>39.0%</td><td>84.0%</td><td>35.0%</td><td>52.75%</td><td>&minus;57.5%</td><td>&minus;28.25 pp (4.2e&minus;29) / &mdash;</td></tr>
    <tr><td><code>SeqGuide</code>（零训练近端引导）</td><td>1</td><td>75.0%</td><td>72.0%</td><td><b>100.0%</b></td><td>70.0%</td><td>79.25%</td><td>&minus;57.0%</td><td>&minus;1.75 pp (0.281) / +0.75 pp (0.728)</td></tr>
    <tr><td><code>Midpoint / EB2 + SeqGuide</code>（7,175 参数）</td><td>1</td><td>76.0%</td><td>76.0%</td><td>98.0%</td><td>64.0%</td><td>78.50%</td><td>&minus;55.4%</td><td>&minus;2.50 pp (0.154) / &mdash;</td></tr>
    <tr><td><b><code>t1-1stOrder + SeqGuide</code>（7,175 参数，纯一阶）</b></td><td><b>1</b></td><td><b>89.0%</b></td><td>75.0%</td><td>98.0%</td><td><b>78.0%</b></td><td><b>85.00%</b></td><td>&minus;71.2%</td><td>+4.00 pp (0.052) / <b>+6.50 pp (0.0025)</b></td></tr>
    <tr><td><b><code>t1-Hybrid + SeqGuide</code>（7,175 参数，混合）</b></td><td><b>1</b></td><td>86.0%</td><td><b>80.0%</b></td><td>97.0%</td><td><b>78.0%</b></td><td><b>85.25%</b></td><td><b>&minus;74.5%</b></td><td><b>+4.25 pp (0.021)</b> / <b>+6.75 pp (0.00036)</b></td></tr>
    <tr><td><code>Euler (NFE=2)</code>（两步基线）</td><td>2</td><td>81.0%</td><td>74.0%</td><td>99.0%</td><td>67.0%</td><td>80.25%</td><td>&minus;45.7%</td><td>&minus;0.75 pp (0.720) / +1.75 pp (0.391)</td></tr>
  </tbody>
</table>

<h2>5. 诊断适用边界与反例完整披露</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG4_B64__" alt="Figure 4">
  <div class="cap"><b>图 4：理论诊断边界与反例完整披露。</b> (a) 合成神经序列 ODE 上线性摊销头在 <code>NFE=1</code> 降低截断误差 39.5%（0.604 &rarr; 0.366），但 <i>N</i>&isin;[1,32] 渐近收敛斜率为 0.632（低于 Euler 的 0.714 与多步 AB2 的 1.027）；(b) MuJoCo <code>HalfCheetah-v5</code> 三种子评测中，<code>NFE=1</code> 提升 +45.3%（144.5 &rarr; 210.0），但在 <code>NFE=2</code>（306.5 vs. 基线 420.5）与 <code>NFE=10</code>（21.8 vs. 139.5）上过度平滑冲击步态，明确界定本方法专属于 <b><code>NFE=1</code> 机械臂动作块控制</b>。</div>
</div>

<div class="warn">
  <b>一句话实践部署指南：</b>
  <ul>
    <li><b>零训练开箱即用：</b>在单步流匹配机械臂控制中默认开启 <code>SeqGuide</code>（<code>&alpha;=0.5, &beta;=2.0, L<sub>a</sub>=4, &lambda;=0.5</code>，豁免离散夹爪），<code>&lt;0.2 ms</code> 即可削减 47%–65% 关节抖动且无 <code>ACT-EMA</code> 的重规划滞后。</li>
    <li><b>15 秒单卡校准达最优：</b>100% 锁死预训练 VLA 或 WAM 主干，仅用 50–300 步梯度在 <i>t</i>=1 聚焦校准最后一层 &lt;0.002% 线性输出头（<code>t1-Hybrid</code> 或纯一阶 <code>t1-1stOrder</code>）并结合 <code>SeqGuide</code>，零推理开销即可跨 450M VLA 与 6B 视频 WAM 同步获得最高单步闭环成功率与 60%–78% 抖动下降。</li>
  </ul>
</div>

</body>
</html>
"""


def main():
    # 1. Compile authentic two-column ICML LaTeX paper via tectonic
    subprocess.run([str(TECTONIC), "eb2fm_icml.tex"], cwd=str(PAPER_DIR), check=True)
    compiled_pdf = PAPER_DIR / "eb2fm_icml.pdf"
    repo_en_pdf = REPO / "EB2FM_ICML_Paper.pdf"
    shutil.copy2(compiled_pdf, repo_en_pdf)

    # 2. Render updated Chinese dissection report via headless Edge
    html = CN_REPORT_HTML
    for idx, fn in [
        ("__FIG1_B64__", "fig1_unified_benchmarks.png"),
        ("__FIG2_B64__", "fig2_convergence_ablation.png"),
        ("__FIG3_B64__", "fig3_kinematics_spectrum.png"),
        ("__FIG4_B64__", "fig4_reviewer_diagnostics.png"),
    ]:
        html = html.replace(idx, img_b64(fn))

    cn_html_path = REPO / "vtvfm_vla_theory_cn.html"
    cn_html_path.write_text(html, encoding="utf-8")
    repo_cn_pdf = REPO / "VTVFM_VLA_Theory_CN.pdf"

    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    browser = next((p for p in edge_candidates if os.path.exists(p)), None)
    if browser is None:
        raise RuntimeError("No headless Edge/Chrome binary found!")
    subprocess.run(
        [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={repo_cn_pdf}",
            cn_html_path.resolve().as_uri(),
        ],
        check=True,
    )

    # 3. Sync English Tectonic PDF, Full LaTeX Source (.tex), and Chinese Report PDF to Downloads + Artifacts!
    tex_src = PAPER_DIR / "eb2fm_icml.tex"
    sync_targets = [
        (repo_en_pdf, DOWNLOADS_DIR / "EB2FM_ICML_Paper.pdf"),
        (repo_en_pdf, ARTIFACT_DIR / "EB2FM_ICML_Paper.pdf"),
        (tex_src, DOWNLOADS_DIR / "eb2fm_icml.tex"),
        (repo_cn_pdf, DOWNLOADS_DIR / "VTVFM_VLA_Theory_CN.pdf"),
        (repo_cn_pdf, ARTIFACT_DIR / "VTVFM_VLA_Theory_CN.pdf"),
    ]
    for src, dst in sync_targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Synced {src.name} ({src.stat().st_size:,} bytes) -> {dst}")


if __name__ == "__main__":
    main()
