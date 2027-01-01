#!/usr/bin/env python3
"""
Builds and Syncs BOTH Final Authentic Deliverables:
  1. Compiles the full two-column double-blind Official ICML 2027 LaTeX manuscript
     `paper/eb2fm_icml.tex` via `tectonic` -> `EB2FM_ICML_Paper.pdf` (and syncs BOTH
     `EB2FM_ICML_Paper.pdf` and `eb2fm_icml.tex` to repo root, Artifact directory,
     and `C:/Users/jiang/Downloads/`).
  2. Renders the updated, 100% honest Chinese Technical & Empirical Dissection Report
     `VTVFM_VLA_Theory_CN.pdf` (incorporating all 54,900 homogeneous-A40 zero-drift
     closed-loop rollouts across 450M 7-DoF LIBERO SmolVLA [37,500 paired episodes
     across 25 arms including Clean 2x2, 543K LoRA-CFM, and OFP-LoRA + 12,000 MLP
     ablation episodes], 450M 14-DoF Bimanual ALOHA [1,600 episodes], and Frozen 6B
     FastWAM Video WAM [2,800 episodes across 400 official states], plus 1,000
     ODE/locomotion diagnostic rollouts) and syncs it to repo root, Artifact directory,
     and `C:/Users/jiang/Downloads/`.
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
<title>单步流匹配动作策略真正起作用的是什么？53,900 回合（主表 41,900 同构 A40）跨 VLA 与 6B 视频 WAM 冻结主干完整剖析报告</title>
<style>
  @page { size: A4; margin: 12.0mm 12.0mm 12.0mm 12.0mm; }
  body {
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 8.85pt;
    line-height: 1.44;
    color: #1a202c;
    margin: 0;
  }
  h1 { font-size: 14.8pt; line-height: 1.25; margin: 0 0 5px 0; color: #0f172a; }
  .subtitle { font-size: 8.9pt; color: #475569; margin-bottom: 8px; border-bottom: 2px solid #0f172a; padding-bottom: 5px; }
  h2 { font-size: 10.9pt; color: #0f172a; border-left: 4px solid #0284c7; padding-left: 8px; margin: 9px 0 4px 0; page-break-after: avoid; }
  p { margin: 3.5px 0; text-align: justify; }
  .box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0369a1;
    padding: 7px 10px;
    border-radius: 4px;
    margin: 6px 0;
  }
  .warn {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    padding: 7px 10px;
    border-radius: 4px;
    margin: 6px 0;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 7px 0;
    font-size: 7.65pt;
  }
  th, td {
    border-top: 1px solid #cbd5e1;
    border-bottom: 1px solid #cbd5e1;
    padding: 2.8px 3.8px;
    text-align: center;
  }
  th { background: #f1f5f9; font-weight: 700; color: #0f172a; border-top: 1.6px solid #0f172a; border-bottom: 1.2px solid #0f172a; }
  tr:last-child td { border-bottom: 1.6px solid #0f172a; }
  td:first-child, th:first-child { text-align: left; }
  .sec-row td { background: #f8fafc; font-style: italic; color: #334155; text-align: left !important; font-weight: 600; }
  .fig { margin: 7px 0; text-align: center; page-break-inside: avoid; }
  .fig img { width: 100%; max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 3px; }
  .cap { font-size: 7.95pt; color: #334155; text-align: left; margin-top: 3px; }
  code { font-family: Consolas, monospace; background: #f1f5f9; padding: 1px 3.5px; border-radius: 3px; font-size: 7.95pt; }
  ul, ol { margin: 3.5px 0 4px 18px; padding: 0; }
  li { margin-bottom: 2.2px; }
</style>
</head>
<body>

<h1>单步流匹配动作策略真正起作用的是什么？<br>53,900 回合（主表 41,900 同构 A40）跨 450M VLA 与 6B 视频 WAM 冻结主干完整剖析报告</h1>
<div class="subtitle">
  主表 41,900 回合 100% 单一集群同构 Linux <code>MUJOCO_GL=egl</code> NVIDIA A40 + 附表 12,000 回合单机 4090 非线性消融 · 100% 零主干漂移（<code>torch.equal</code> 含 6B 视频 DiT 全检） · 锁定协议 <code>ef07d06ca09d22c0</code>
</div>

<div class="box">
  <b>核心科学结论（53,900 个严格零漂移、表内 100% 同构硬件配对闭环操作回合实测裁决）：</b>
  <ol>
    <li><b>免训练近端序列引导（<code>SeqGuide</code>）稳健削减 47%–65% 物理抖动并消除 <code>ACT-EMA</code> 滞后崩溃：</b><code>SeqGuide</code>（<code>&lt;0.05 ms</code> 五对角投影，锥形 4 步边界锚定，豁免离散夹爪）在所有机器人构型上降低 47%–65% 关节抖动，在抖动敏感的 50Hz 14-DoF 双臂 ALOHA <code>TransferCube</code> 上将单步成功率提升 2.6 倍（10.0% &rarr; <b>26.0%</b>，<i>p</i> = 0.0004），为无引导单步自蒸馏 <code>OFP-LoRA</code> 带来 +1.87 pp 增益（<i>p</i> = 0.036）与 &minus;60% 降抖动，并完全避免了事后指数平均 <code>ACT-EMA</code> 在 6B FastWAM 10 步重规划下的严重观测滞后崩溃（80.00% &rarr; <b>53.50%</b>，<b>&minus;26.50 pp</b>，<i>p</i> = 9.5&times;10<sup>&minus;26</sup>）。（诚实披露：<code>SeqGuide</code> 单独在 LIBERO 上的准确率提升较温和，+2.60 pp，McNemar <i>p</i> = 0.0097，30 任务簇 <i>p</i> = 0.065；在 FastWAM 上单独为 &minus;0.75 pp，<i>p</i> = 0.72）。</li>
    <li><b>查询时刻 <i>t</i>=1 聚焦决定准确率跃升，而纯中点目标以牺牲平滑度（及 6B WAM 准确率）为代价：</b>在全局 <i>t</i> 训练下，无论在锁定协议（83.87% vs. 83.80%，<i>p</i> = 1.000；原始存档 83.67% vs. 83.67%）还是全量 4,800 帧无混杂 <code>Clean 2&times;2</code> 对照（83.47% vs. 84.00%，<i>p</i> = 0.66）中，中点曲率头均不优于一阶读出头。聚焦 50% <i>t</i>=1 训练后，纯中点 <code>t1-Midpoint+G</code> 在 VLA 上确实也能显著提升总体成功率（LIBERO <b>85.73%</b>，与 <code>t1-Hybrid+G</code> 85.87% 统计持平 <i>p</i> = 0.95；ALOHA <code>TransferCube</code> 36.0% vs. 30.0%），但存在两大明确缺陷：(i) <b>在 LIBERO 上彻底丧失了 <code>SeqGuide</code> 的降抖动效果</b>（平均抖动 +6.4% vs. Euler），且在 LIBERO-Goal Task 0 上单任务跌落 &minus;30 pp；(ii) <b>在冻结 6B FastWAM 上显著劣于数据锚定 <i>t</i>=1 校准</b>（78.50% vs. 纯一阶 85.25%，&minus;6.75 pp，<i>p</i> = 0.0016；vs. 混合 85.75%，&minus;7.25 pp，<i>p</i> = 5.7&times;10<sup>&minus;5</sup>，40 任务簇 <i>p</i> = 0.0008）。</li>
    <li><b>338K 参数非线性 <code>GENIE-MLP</code> 过拟合（12,000 回合，<i>N</i>=600）：</b>成功率跌至 79.39%，显著劣于 5K 线性混合校准（84.00%，&minus;4.61 pp，<i>p</i> = 0.0009）。</li>
    <li><b>仅 5,047 参数（&lt;0.002%）的 <i>t</i>=1 混合线性读出校准 + <code>SeqGuide</code> 兼顾高成功率与 60%–76% 降抖动，同帧池与全帧池均统计无异于 108 倍参数量的 543K 多层 LoRA 与单步自蒸馏：</b>纯一阶 <i>t</i>=1 CFM 校准已贡献大部分准确率增益（84.47%–85.40% LIBERO，85.25% FastWAM），融合 50% 两步中点（<code>t1-Hybrid+G</code>）在全部基准提供一致非负边缘优势（跨全部 2,100 状态合并 +1.38 至 +1.48 pp）。在同构 A40 LIBERO（1,500 状态，37,500 回合）上，<b>严格同一 640 帧池下</b> 5K <code>t1-Hybrid+G</code>（<b>85.87%</b>，+5.00 pp vs. Euler，30 任务簇 <i>p</i> = 0.0025，Holm 校正 <i>p</i><sub>Holm</sub> = 0.0051）<b>与 108 倍参数量的 640 帧 16 层 <code>LoRA-CFM+G</code>（87.00%，&minus;1.13 pp，<i>p</i> = 0.26）及 <code>OFP-LoRA+G</code>（86.53%，&minus;0.67 pp，<i>p</i> = 0.52）统计无显著差异</b>；全量 4,800 帧无混杂 <code>Clean-t1-Hybrid+G</code> 达 <b>86.93%</b>（+6.07 pp vs. Euler，<i>p</i> = 2.4&times;10<sup>&minus;9</sup>，30 任务簇 <i>p</i> = 0.0013，vs. <code>LoRA-CFM+G</code> 93 胜 94 负 <i>p</i> = 1.000）；在 14-DoF ALOHA <code>TransferCube</code> 达 <b>30.0%</b>（<i>p</i> = 8.8&times;10<sup>&minus;5</sup>，降抖动 74.5%）；在冻结 6B FastWAM 达 <b>85.75%</b>（+5.75 pp vs. Euler，<i>p</i> = 0.0014，40 任务簇 <i>p</i> = 0.0048，降抖动 75.7%；全部主检验 Holm–Bonferroni <i>p</i><sub>Holm</sub> &le; 0.0053）。</li>
  </ol>
</div>

<h2>1. 硬件/渲染器同构性核查、10 步 Euler 退化机理与代数子空间退化（Proposition 1）</h2>
<ul>
  <li><b>Proposition 1 单步仿射子空间等价：</b>在 <i>t</i>=1, &Delta;<i>t</i>=1 未裁剪时，<i>u<sub>&theta;</sub></i> &minus; &frac12;<i>a<sub>&phi;</sub></i>(<i>h<sub>&theta;</sub></i>) = <i>h<sub>&theta;</sub></i>(<i>W<sub>u</sub></i> &minus; &frac12;<i>W<sub>a</sub></i>)<sup>&top;</sup> + <b>1</b>(<i>b<sub>u</sub></i> &minus; &frac12;<i>b<sub>a</sub></i>)<sup>&top;</sup> 与重校准原线性读出层 <i>W<sub>u</sub> + W<sub>&delta;</sub></i> 完全等价；无真实动作锚定的纯中点差分会放大序列轴高频噪声。</li>
  <li><b>跨平台 OpenGL 渲染差异与 100% 同构 A40 收口：</b>审计证实单一平台内复跑 100% 逐位确定，但 Linux <code>MUJOCO_GL=egl</code>（NVIDIA A40）与 Windows <code>wgl</code>（RTX 4090）存在 1-ULP 像素栅格化微差，经 200+ 步闭环接触后分叉。我们保留不可篡改的原始 <code>results/decisive/</code> 存档，同时在 <code>gulf</code> A40 集群补齐全部尾部分片，使本报告主表 <b>37,500 LIBERO + 1,600 ALOHA + 2,800 FastWAM = 100% 单一集群同构 Linux EGL A40 配对</b>。</li>
  <li><b>为何 SmolVLA LIBERO 上 10 步 Euler 退化至 70.27%？</b>逐张量核验确认我们的 10 步循环与官方 <code>SmolVLAPolicy.sample_actions</code> 最大范数差 <code>&lt;9&times;10<sup>&minus;4</sup></code>（KV-Cache 拷贝完全正确）；退化源于 SmolVLA 训练采用偏向 <i>t</i>&rarr;1 的 <code>Beta(1.5, 1)</code> 采样（平移至 <code>[0.001, 1.0]</code>），小 <i>t</i> 密度不足且无正则 10 步累积块内高频粗糙度（+116% 至 +173% 抖动）。</li>
</ul>

<h2>2. 同构 A40 37,500 回合配对评测：1,500 个 LIBERO 官方状态（25 臂：含 Clean 2&times;2、LoRA 与 OFP）</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG1_B64__" alt="Figure 1">
  <div class="cap"><b>图 1：100% 同构 Linux EGL NVIDIA A40 集群上全部 1,500 个 LIBERO 官方状态的 25 臂配对剖析（37,500 回合，冻结 450M SmolVLA）。</b> 5,047 参数线性头 <code>Clean-t1-Hybrid+G</code>（86.93%）与 108 倍参数量的 543K 16 层 <code>LoRA-CFM+G</code>（87.00%，<i>p</i>=1.000）及 <code>OFP-LoRA+G</code>（86.53%）并列第一梯队，而纯中点 <code>t1-Mid+G</code>（85.73%）虽成功率接近但丧失平滑性（+6.4% 抖动）。</div>
</div>

<table>
  <thead>
    <tr>
      <th>实验臂（100% 同构 Linux EGL A40，450M 主干 0 漂移）</th>
      <th>NFE / 参数</th>
      <th>Spatial</th>
      <th>Goal</th>
      <th>Object</th>
      <th>总计 (1,500)</th>
      <th>三套件抖动 &Delta;<i>D</i><sub>2</sub></th>
      <th>vs. Euler [95% CI] (McNemar <i>p</i>)</th>
    </tr>
  </thead>
  <tbody>
    <tr class="sec-row"><td colspan="8">第一组：代码锁定协议（ef07d06ca09d22c0）同构 A40 全量表（全局二阶优越性裁决：NOT SUPPORTED，p = 1.000）</td></tr>
    <tr><td><code>Euler</code>（单步一阶基线）</td><td>1 / 0</td><td>81.20%</td><td>83.40%</td><td>78.00%</td><td>80.87%</td><td>0.0 / 0.0 / 0.0%</td><td>&mdash;</td></tr>
    <tr><td><code>SeqGuide</code>（&alpha;=0.5, &beta;=2.0）</td><td>1 / 0</td><td>83.40%</td><td>84.40%</td><td>82.60%</td><td>83.47%</td><td>&minus;61.3 / &minus;60.4 / &minus;63.2%</td><td>+2.60 [+0.73, +4.53] (0.0097; 簇 0.065)</td></tr>
    <tr><td><code>Global-1st Readout + SeqGuide</code></td><td>1 / 5K</td><td>78.00%</td><td>88.00%</td><td>85.40%</td><td>83.80%</td><td>&minus;61.5 / &minus;61.4 / &minus;64.6%</td><td>+2.93 [+0.87, +5.00] (0.0093)</td></tr>
    <tr><td><code>Global-Midpoint / EB2</code>（无引导）</td><td>1 / 5K</td><td>82.40%</td><td>81.60%</td><td>82.00%</td><td>82.00%</td><td>+188.3 / +115.9 / +164.4%</td><td>+1.13 [&minus;1.07, +3.33] (0.338)</td></tr>
    <tr><td><code>Global-Midpoint / EB2 + SeqGuide</code></td><td>1 / 5K</td><td>84.00%</td><td>83.80%</td><td>83.80%</td><td>83.87%</td><td>+6.7 / &minus;19.7 / &minus;1.9%</td><td>+3.00 [+0.93, +5.13] (vs 1st <i>p</i>=1.000)</td></tr>
    <tr class="sec-row"><td colspan="8">第二组：SeqGuide 消融、多步 Euler、640 帧 t=1 线性头 vs. 543K Rank-8 LoRA 与单步自蒸馏 OFP-LoRA</td></tr>
    <tr><td><code>SeqGuide Anchor-Only</code> (&alpha;=0, &beta;=2.0)</td><td>1 / 0</td><td>86.20%</td><td>83.60%</td><td>81.60%</td><td>83.80%</td><td>&minus;34.6 / &minus;34.5 / &minus;38.9%</td><td>+2.93 [+1.07, +4.80] (0.0028; 簇 0.030)</td></tr>
    <tr><td><code>ACT-EMA</code> / <code>Euler (NFE=10)</code></td><td>1 / 10</td><td>84.8 / 63.6%</td><td>86.6 / 71.4%</td><td>75.0 / 75.8%</td><td>82.13 / 70.27%</td><td>&minus;53% / +148% (均值)</td><td>+1.27 (0.298) / &minus;10.60 (8.8e&minus;15)</td></tr>
    <tr><td><code>t1-Midpoint + SeqGuide</code>（0% CFM）</td><td>1 / 5K</td><td>87.00%</td><td>79.60%</td><td>90.60%</td><td>85.73%</td><td>+9.7 / &minus;1.7 / +11.3%</td><td>+4.87 [+2.80, +6.93] (2.4e&minus;5; 丧失平滑)</td></tr>
    <tr><td><code>t1-1stOrder + SeqGuide</code>（0% Mid）</td><td>1 / 5K</td><td>83.40%</td><td>86.40%</td><td>83.60%</td><td>84.47%</td><td><b>&minus;65.7 / &minus;63.6 / &minus;65.3%</b></td><td>+3.60 [+1.60, +5.73] (0.0010; 簇 0.039)</td></tr>
    <tr><td><b><code>t1-Hybrid + SeqGuide</code>（640 帧池）</b></td><td><b>1 / 5K</b></td><td>86.60%</td><td>85.80%</td><td>85.20%</td><td><b>85.87%</b></td><td>&minus;59.8 / &minus;61.5 / &minus;64.5%</td><td><b>+5.00 [+3.00, +7.00] (1.9e&minus;6; 簇 0.0025)</b></td></tr>
    <tr><td><code>OFP-LoRA</code>（单步自蒸馏，无引导）</td><td>1 / 543K</td><td>84.80%</td><td>85.00%</td><td>84.20%</td><td>84.67%</td><td>+8.6 / +6.2 / &minus;1.8%</td><td>+3.80 [+1.73, +5.87] (0.0005)</td></tr>
    <tr><td><code>OFP-LoRA + SeqGuide</code>（640 帧池）</td><td>1 / 543K</td><td>86.20%</td><td>87.00%</td><td>86.40%</td><td>86.53%</td><td>&minus;57.9 / &minus;58.8 / &minus;61.8%</td><td>+5.67 [+3.73, +7.67] (5.2e&minus;8; 簇 0.0007)</td></tr>
    <tr><td><code>LoRA-CFM + SeqGuide</code>（640 帧池）</td><td>1 / 543K</td><td>82.80%</td><td><b>89.20%</b></td><td>89.00%</td><td><b>87.00%</b></td><td>&minus;64.6 / &minus;63.4 / &minus;64.5%</td><td>+6.13 [+4.20, +8.20] (9.0e&minus;9; 簇 0.0030)</td></tr>
    <tr class="sec-row"><td colspan="8">第三组：无混杂全量 4,800 帧 Clean 2&times;2 线性头对照（统一 WD=1e-4、不裁剪、夹爪豁免，5,047 参数）</td></tr>
    <tr><td><code>Clean-Glb-1st + G</code> / <code>Clean-Glb-Mid + G</code></td><td>1 / 5K</td><td>76.0 / 85.2%</td><td>87.6 / 84.2%</td><td>88.4 / 81.0%</td><td>84.00 / 83.47%</td><td>&minus;62.2% / &minus;59.7% (均值)</td><td>全局中点 vs 一阶 &minus;0.53 pp (<i>p</i>=0.66)</td></tr>
    <tr><td><code>Clean-t1-1st + G</code> / <code>Clean-t1-Mid + G</code></td><td>1 / 5K</td><td>78.6 / <b>87.8%</b></td><td>86.4 / 84.2%</td><td><b>91.2</b> / 85.8%</td><td>85.40 / 85.93%</td><td>&minus;65.6% / &minus;47.1% (均值)</td><td>t1 中点 vs 全局中点 +2.47 pp (<i>p</i>=0.011)</td></tr>
    <tr><td><b><code>Clean-t1-Hybrid + SeqGuide</code></b></td><td><b>1 / 5K</b></td><td>84.40%</td><td>88.00%</td><td>88.40%</td><td><b>86.93%</b></td><td>&minus;59.6 / &minus;60.5 / &minus;65.6%</td><td><b>+6.07 [+4.13, +8.00] (2.4e&minus;9; 簇 0.0013)</b></td></tr>
  </tbody>
</table>

<h2>3. 非线性 GENIE-MLP 过拟合（12,000 回合）与同构 A40 14-DoF 双臂 ALOHA（1,600 回合）</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG2_B64__" alt="Figure 2">
  <div class="cap"><b>图 2：非线性 GENIE-MLP 容量消融（12,000 回合）与同构 A40 50Hz 14-DoF 双臂 ALOHA（1,600 回合）。</b> (a) 338K <code>GENIE-MLP+G</code>（79.39%）过拟合；(b,c) 在 <code>TransferCube</code> 上，<code>SeqGuide</code> 将单步从 10.0% 提至 26.0%（<i>p</i>=0.0004），<code>t1-Hybrid+G</code>（30.0%，&minus;74.5% 抖动）与 <code>Midpoint+G</code>（36.0%，&minus;65.7% 抖动）逼近 10 步 Euler（35.0%）。</div>
</div>

<table>
  <thead>
    <tr>
      <th>14-DoF 双臂 ALOHA（同构 Linux EGL A40，<i>H</i>=50）</th>
      <th>NFE</th>
      <th>TransferCube (100)</th>
      <th>Insertion (100)</th>
      <th>总计 (200)</th>
      <th>Cube / Ins 抖动 &Delta;<i>D</i><sub>2</sub></th>
      <th>Cube vs. Euler <i>p</i></th>
      <th>总计 vs. Euler <i>p</i></th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>Euler</code> / <code>ACT-EMA</code></td><td>1</td><td>10.0% / 18.0%</td><td>1.0% / <b>3.0%</b></td><td>5.5% / 10.5%</td><td>0% / &minus;42.2% (Cube)</td><td>&mdash; / 0.115</td><td>&mdash; / 0.052</td></tr>
    <tr><td><b><code>SeqGuide</code>（零训练）</b> / <code>t1-1stOrder+G</code></td><td>1</td><td><b>26.0%</b> / 25.0%</td><td>1.0% / 1.0%</td><td>13.5% / 13.0%</td><td>&minus;65.3% / &minus;71.9% (Cube)</td><td><b>0.0004</b> / 0.0015</td><td><b>0.0009</b> / 0.0026</td></tr>
    <tr><td><b><code>t1-Hybrid+G</code></b> / <code>Midpoint+G</code></td><td><b>1</b></td><td><b>30.0%</b> / <b>36.0%</b></td><td>2.0% / 2.0%</td><td>16.0% / <b>19.0%</b></td><td><b>&minus;74.5%</b> / &minus;65.7% (Cube)</td><td><b>8.8e&minus;5</b> / 1.5e&minus;6</td><td><b>1.0e&minus;4</b> / 1.6e&minus;6</td></tr>
    <tr><td><code>Euler (NFE=2 / NFE=10 多步参考)</code></td><td>2 / 10</td><td>31.0% / 35.0%</td><td>5.0% / 6.0%</td><td>18.0% / 20.5%</td><td>&minus;63.1% / &minus;78.9% (Cube)</td><td colspan="2">Insertion 冻结基座上限仅 5%–6%</td></tr>
  </tbody>
</table>

<h2>4. 同构 A40 扩展至冻结 6B 视频世界动作模型（FastWAM，400 官方状态，2,800 回合，全 6B 权重 0 漂移）</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG3_B64__" alt="Figure 3">
  <div class="cap"><b>图 3：冻结 6B FastWAM 在 400 个官方初始状态上的 2,800 回合同构 A40 评测（含 5B 视频 DiT 在内 100% 参数 <code>torch.equal</code> 零漂移）。</b> 7,175 参数（0.00012%）的 <code>t1-Hybrid+G</code>（<b>85.75%</b>）与 <code>t1-1stOrder+G</code>（<b>85.25%</b>）显著击败 1 步 Euler（80.00%，<i>p</i>=0.0014，40 任务簇 <i>p</i>=0.0048）及同样 <i>t</i>=1 训练的纯中点 <code>Midpoint+G</code>（78.50%，+7.25 pp，<i>p</i>=5.7&times;10<sup>&minus;5</sup>），而 <code>ACT-EMA</code> 崩溃至 53.50%。</div>
</div>

<table>
  <thead>
    <tr>
      <th>6B FastWAM 实验臂（同构 A40，全 6B 权重 0 漂移）</th>
      <th>NFE</th>
      <th>Spatial</th>
      <th>Goal</th>
      <th>Object</th>
      <th>LIBERO-10</th>
      <th>400 状态总计</th>
      <th>平均 &Delta;<i>D</i><sub>2</sub></th>
      <th>vs. Euler / vs. Midpoint+G (McNemar <i>p</i>; 40-簇 <i>p</i>)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>Euler</code> / <code>ACT-EMA</code></td><td>1</td><td>78.0 / 53.0%</td><td>76.0 / 39.0%</td><td>99.0 / 85.0%</td><td>67.0 / 37.0%</td><td>80.00 / 53.50%</td><td>0.0 / &minus;58.9%</td><td>ACT-EMA &minus;26.50 pp (9.5e&minus;26; 簇 3.1e&minus;7)</td></tr>
    <tr><td><code>SeqGuide</code> / <code>Midpoint+G</code></td><td>1</td><td>75.0 / 76.0%</td><td>72.0 / 76.0%</td><td><b>100.0</b> / 99.0%</td><td>70.0 / 63.0%</td><td>79.25 / 78.50%</td><td>&minus;57.2 / &minus;56.1%</td><td>&minus;0.75 pp (0.72) / &minus;1.50 pp (0.43) vs. Euler</td></tr>
    <tr><td><b><code>t1-1stOrder + SeqGuide</code>（7,175 参数）</b></td><td><b>1</b></td><td><b>89.0%</b></td><td>76.0%</td><td>98.0%</td><td>78.0%</td><td><b>85.25%</b></td><td>&minus;72.3%</td><td>+5.25 pp (0.011) / <b>+6.75 pp (0.0016; 簇 0.035)</b></td></tr>
    <tr><td><b><code>t1-Hybrid + SeqGuide</code>（7,175 参数）</b></td><td><b>1</b></td><td>86.0%</td><td><b>80.0%</b></td><td>98.0%</td><td><b>79.0%</b></td><td><b>85.75%</b></td><td><b>&minus;75.7%</b></td><td><b>+5.75 pp (0.0014; 簇 0.0048)</b> / <b>+7.25 pp (5.7e&minus;5; 簇 0.0008)</b></td></tr>
    <tr><td><code>Euler (NFE=2)</code>（两步基线）</td><td>2</td><td>81.0%</td><td>77.0%</td><td><b>100.0%</b></td><td>65.0%</td><td>80.75%</td><td>&minus;47.4%</td><td>+0.75 pp (0.728; 簇 0.570) vs. 1-step Euler</td></tr>
  </tbody>
</table>

<h2>5. 诊断适用边界与反例完整披露</h2>
<div class="fig">
  <img src="data:image/png;base64,__FIG4_B64__" alt="Figure 4">
  <div class="cap"><b>图 4：理论诊断边界与反例披露。</b> (a) 神经序列 ODE 上线性摊销头在 <code>NFE=1</code> 降低截断误差 39.5%，但渐近收敛斜率为 0.632（低于多步 AB2 的 1.027）；(b) <code>HalfCheetah-v5</code> 三种子评测中，<code>Midpoint+G</code> 在 <code>NFE=1</code> 提升 +45.3%（144.5 &rarr; 210.0，单独 <code>SeqGuide</code> 为 140.2），但在 <code>NFE=2, 10</code> 上过度阻尼冲击步态（306.5 vs. Euler 420.5）。</div>
</div>

<div class="warn">
  <b>实践部署建议：</b>对于任意预训练流匹配 VLA 或数十亿参数视频 WAM，100% 冻结主干权重，开启免训练 <code>SeqGuide</code>（<code>&lt;0.05 ms</code>）并用 300 步梯度在 <i>t</i>=1 聚焦校准最后一层 <code>&lt;0.002%</code> 线性读出头（<code>t1-Hybrid</code>），无需修改主干任何一层即可获得与 108 倍参数量多层 LoRA / 单步自蒸馏同等的高成功率与 60%–76% 机械抖动下降。
</div>

</body>
</html>
"""


def main():
    # 1. Compile authentic two-column Official ICML 2027 LaTeX paper via tectonic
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
    cn_html_path.unlink(missing_ok=True)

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
