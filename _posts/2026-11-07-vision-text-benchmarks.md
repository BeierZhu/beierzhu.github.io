---
layout: post
title: "大模型测评（二）：视觉文本基准"
date: 2026-11-07
date_locale: zh
permalink: /blog/2026/vision-text-benchmarks/
list_description: false
description: "梳理主流视觉文本基准。"
tags: [大模型, 测评基准]
categories: [blog]
related_posts: false
toc:
  beginning: true
_styles: |
  #toc.section-nav { list-style: none; margin: 0; padding: 0; }
  #toc .benchmark-toc-row { display: grid; grid-template-columns: 13rem minmax(0, 1fr); gap: .5rem 1.5rem; align-items: baseline; margin: 0; padding: .75rem 0; border-top: 1px solid var(--global-divider-color); }
  #toc .benchmark-toc-section { color: var(--global-text-color); font-weight: 600; }
  #toc .benchmark-toc-section:hover { color: var(--global-theme-color); text-decoration: none; }
  #toc .benchmark-toc-num { margin-right: .5rem; color: var(--global-theme-color); font-variant-numeric: tabular-nums; }
  #toc .benchmark-toc-names { display: flex; flex-wrap: wrap; gap: .4rem; }
  #toc .benchmark-toc-names a { padding: .1rem .65rem; border: 1px solid var(--global-divider-color); border-radius: 999px; color: var(--global-text-color); font-size: .85rem; line-height: 1.6; }
  #toc .benchmark-toc-names a:hover { border-color: var(--global-theme-color); color: var(--global-theme-color); text-decoration: none; }
  @media (max-width: 575px) { #toc .benchmark-toc-row { grid-template-columns: minmax(0, 1fr); } }
  .benchmark-data-row .benchmark-citation-toggle { scroll-margin-top: 90px; }
  .benchmark-inline-examples { margin-top: .75rem; padding: .65rem .75rem; border: 1px solid var(--global-divider-color); border-radius: 4px; font-size: inherit; line-height: inherit; }
  .benchmark-inline-examples-heading { margin: 0; padding: 0; }
  .benchmark-inline-examples .benchmark-examples-panel { font-size: inherit; line-height: inherit; }
  .benchmark-inline-examples-content > :first-child, .benchmark-inline-examples-content .benchmark-example:first-child > :first-child { margin-top: 0; padding-top: 0; }
  .benchmark-inline-examples-content > :last-child { margin-bottom: 0; }
  .benchmark-preview-table table { width: 100%; min-width: 800px; table-layout: fixed; margin-bottom: 0; }
  .benchmark-preview-table thead { background-image: linear-gradient(var(--global-divider-color), var(--global-divider-color)), linear-gradient(var(--global-divider-color), var(--global-divider-color)); background-size: 100% 1px; background-position: top, bottom; background-repeat: no-repeat; }
  .benchmark-preview-table th { white-space: nowrap; text-align: left; vertical-align: middle; padding: .5rem 0; border: 0; }
  .benchmark-preview-table td { vertical-align: top; }
  .benchmark-preview-table tbody tr { background-image: linear-gradient(var(--global-divider-color), var(--global-divider-color)); background-size: 100% 1px; background-position: bottom; background-repeat: no-repeat; }
  .benchmark-data-row td { padding-top: .4rem; padding-bottom: .4rem; }
  .benchmark-data-row td { white-space: normal; overflow-wrap: anywhere; }
  .benchmark-data-row td:nth-child(4):not(.benchmark-count-cell) { white-space: nowrap; overflow-wrap: normal; }
  .benchmark-data-row td.benchmark-count-cell, .benchmark-data-row td.benchmark-metric-cell { white-space: normal; overflow-wrap: anywhere; }
  .benchmark-preview-table .benchmark-data-row td.benchmark-metric-cell { text-align: left; }
  .benchmark-citation-toggle, .benchmark-datasets-toggle, .benchmark-performance-toggle, .benchmark-examples-toggle { padding: 0; border: 0; background: none; color: var(--global-theme-color); font: inherit; font-weight: normal; text-decoration: none; cursor: pointer; }
  .benchmark-citation-toggle { max-width: 100%; white-space: normal; text-align: left; }
  .benchmark-citation-toggle { color: var(--global-text-color); font-weight: 500; }
  .benchmark-citation-toggle:hover, .benchmark-examples-toggle:hover, .benchmark-datasets-toggle:hover { color: var(--global-theme-color); }
  .benchmark-publication-year { color: var(--global-text-color-light); font-size: .85em; }
  .benchmark-datasets-toggle { color: inherit; border-bottom: 1px dotted currentColor; }
  .benchmark-examples-toggle { color: var(--global-text-color-light); }
  .benchmark-data-row td:nth-child(5) { color: var(--global-text-color-light); }
  .benchmark-performance-toggle { color: var(--global-theme-color); }
  .benchmark-performance-toggle::before { content: ""; display: inline-block; width: .95em; height: .95em; margin-right: .3em; vertical-align: -.12em; background-color: currentColor; -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect x='1' y='8' width='3.5' height='7' rx='.8'/%3E%3Crect x='6.25' y='2' width='3.5' height='13' rx='.8'/%3E%3Crect x='11.5' y='5' width='3.5' height='10' rx='.8'/%3E%3C/svg%3E") center / contain no-repeat; mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect x='1' y='8' width='3.5' height='7' rx='.8'/%3E%3Crect x='6.25' y='2' width='3.5' height='13' rx='.8'/%3E%3Crect x='11.5' y='5' width='3.5' height='10' rx='.8'/%3E%3C/svg%3E") center / contain no-repeat; }
  .benchmark-performance-toggle:hover { text-decoration: underline; }
  #table-of-contents { scroll-margin-top: 90px; }
  html[data-theme="dark"] #table-of-contents, html[data-theme="dark"] #markdown-content { --global-theme-color: #FF7018; }
  .benchmark-preview-table th { color: var(--global-text-color-light); font-size: .8rem; font-weight: 500; letter-spacing: .04em; }
  .benchmark-preview-table tbody tr.benchmark-data-row:hover { background-color: rgba(127, 127, 127, .07); }
  #markdown-content h2 { display: flex; align-items: baseline; gap: .6rem; margin-top: 3rem; margin-bottom: .35rem; }
  #markdown-content h2 .benchmark-section-num { color: var(--global-theme-color); font-variant-numeric: tabular-nums; }
  #markdown-content h2 + p { margin-bottom: 1.25rem; color: var(--global-text-color-light); font-size: .95rem; letter-spacing: .02em; }
  .benchmark-back-to-toc { margin-left: auto; color: var(--global-text-color-light); font-size: .8rem; font-weight: 400; white-space: nowrap; }
  .benchmark-back-to-toc:hover { color: var(--global-theme-color); text-decoration: none; }
  .benchmark-publication-year { display: block; white-space: nowrap; font-weight: 400; }
  .benchmark-citation-row[hidden], .benchmark-datasets-row[hidden], .benchmark-performance-row[hidden], .benchmark-examples-row[hidden] { display: none; }
  .benchmark-citation-row td, .benchmark-datasets-row td { padding: .75rem; white-space: normal; overflow-wrap: anywhere; font-size: .85rem; line-height: 1.6; }
  .benchmark-dataset-list { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .35rem 1rem; margin: 0; padding: 0; list-style: none; }
  .benchmark-performance-row td { padding: .75rem; white-space: normal; }
  .benchmark-performance-panel, .benchmark-task-list-panel { position: sticky; left: 0; width: min(100%, calc(100vw - 60px)); }
  @media (max-width: 575px) { .benchmark-task-list-panel { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .benchmark-performance-chart { width: 100%; height: 430px; }
  .benchmark-performance-status { margin: .5rem 0; font-size: .85rem; }
  .benchmark-examples-row td { padding: .75rem; white-space: normal; overflow-wrap: anywhere; }
  .benchmark-examples-panel { position: sticky; left: 0; width: min(100%, calc(100vw - 60px)); font-size: .95rem; line-height: 1.65; }
  .benchmark-example-image { display: block; width: auto; max-width: 100%; height: auto; }
  .benchmark-example { padding: .75rem 0; border-bottom: 1px solid var(--global-divider-color); }
  .benchmark-example:first-child { padding-top: 0; }
  .benchmark-example:last-child { padding-bottom: 0; border-bottom: 0; }
  .benchmark-example p { margin-bottom: .4rem; }
  .benchmark-example p:last-child { margin-bottom: 0; }
  .benchmark-example .highlight { margin: 0; max-width: 100%; }
  .benchmark-example pre { max-width: 100%; overflow-x: auto; white-space: pre; }
  .benchmark-example-correct { background-color: rgba(97, 169, 189, .25); }
  .benchmark-example-result-correct { color: #198754; font-weight: bold; }
  .benchmark-example-result-incorrect { color: #bd4147; font-weight: bold; }
  .benchmark-preview-table .benchmark-subtask-table { width: 100%; min-width: 0; margin: 0; table-layout: fixed; }
  .benchmark-subtask-table th, .benchmark-subtask-table td { padding: .4rem .55rem; border: 0; border-bottom: 1px solid var(--global-divider-color); text-align: left; vertical-align: top; white-space: normal; }
  .benchmark-subtask-table th:first-child { width: 22%; }
  .benchmark-subtask-table th:nth-child(2) { width: 38%; }
  .benchmark-subtask-table th:nth-child(3) { width: 40%; }
  .benchmark-subtask-table.seed-bench-dimensions-table th:first-child { width: 32%; }
  .benchmark-subtask-table.seed-bench-dimensions-table th:nth-child(2) { width: 20%; }
  .benchmark-subtask-table.seed-bench-dimensions-table th:nth-child(3) { width: 48%; }
  .benchmark-subtask-table.okvqa-categories-table th:first-child { width: 8%; }
  .benchmark-subtask-table.okvqa-categories-table th:nth-child(2) { width: 55%; }
  .benchmark-subtask-table.okvqa-categories-table th:nth-child(3) { width: 37%; }
  .benchmark-subtask-table.mmmu-disciplines-table th:first-child { width: 28%; }
  .benchmark-subtask-table.mmmu-disciplines-table th:nth-child(2) { width: 10%; }
  .benchmark-subtask-table.mmmu-disciplines-table th:nth-child(3) { width: 62%; }
  .benchmark-subtask-table tbody:last-child tr:last-child th, .benchmark-subtask-table tbody:last-child tr:last-child td { border-bottom: 0; }
  @media (max-width: 767px) {
    .benchmark-preview-table table { min-width: 0; table-layout: auto; }
    .benchmark-preview-table table, .benchmark-preview-table tbody, .benchmark-preview-table tr, .benchmark-preview-table td { display: block; width: 100%; }
    .benchmark-preview-table thead { display: none; }
    .benchmark-preview-table tr[hidden] { display: none; }
    .benchmark-preview-table .benchmark-data-row { padding: .9rem 0 .5rem; }
    .benchmark-preview-table .benchmark-data-row td { padding: .15rem 0; }
    .benchmark-preview-table .benchmark-data-row td:nth-child(1) { font-size: 1.05rem; }
    .benchmark-preview-table .benchmark-data-row td:nth-child(2) { color: var(--global-text-color-light); font-size: .85rem; }
    .benchmark-preview-table .benchmark-data-row td:nth-child(4), .benchmark-preview-table .benchmark-data-row td:nth-child(5) { display: flex; flex-wrap: wrap; align-items: baseline; gap: .15rem 1rem; font-size: .9rem; }
    .benchmark-preview-table .benchmark-data-row td:nth-child(4)::before, .benchmark-preview-table .benchmark-data-row td:nth-child(5)::before { flex: 0 0 4.5em; color: var(--global-text-color-light); font-size: .8rem; }
    .benchmark-preview-table .benchmark-data-row td:nth-child(4)::before { content: "规模"; }
    .benchmark-preview-table .benchmark-data-row td:nth-child(5)::before { content: "评测指标"; }
    .benchmark-dataset-list { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .benchmark-preview-table .benchmark-subtask-table { display: table; table-layout: fixed; }
    .benchmark-preview-table .benchmark-subtask-table thead { display: table-header-group; }
    .benchmark-preview-table .benchmark-subtask-table tbody { display: table-row-group; }
    .benchmark-preview-table .benchmark-subtask-table tr { display: table-row; }
    .benchmark-preview-table .benchmark-subtask-table th, .benchmark-preview-table .benchmark-subtask-table td { display: table-cell; width: auto; }
  }
---

<br>
## 1. 综合视觉理解

General Visual Understanding

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="综合视觉理解基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mme-citation" title="展开或收起引用">MME (2023)</button></td>
        <td>感知与认知</td>
        <td>包含<b>感知和认知</b>两大维度、共 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mme-subtasks" title="展开或收起14项子任务">14 项任务</button>。每张图像对应正负两道问题（Yes or No），以汇总分数测评。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mme-examples" title="展开或收起MME文字样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：1.2K<br>问题：2.4K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mme-score-details" title="展开或收起 MME Score 说明、模型结果图和最高分表">Score</button></td>
      </tr>
      <tr id="mme-score-details" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <p>最终得分为 Accuracy 与 Accuracy+ 的总和（Score = Accuracy + Accuracy+，Sum）；Accuracy 是单题准确率，Accuracy+ 是同一图像对应两题均答对的比例。</p>
          {% include charts/mme-qwen-score.liquid %}
          <table class="benchmark-subtask-table" aria-label="MME 各评测维度的最高分">
            <thead>
              <tr><th scope="col">评测维度</th><th scope="col">子任务数量</th><th scope="col">最高分</th></tr>
            </thead>
            <tbody>
              <tr><td>Perception（感知）</td><td>10</td><td>2,000</td></tr>
              <tr><td>Cognition（认知）</td><td>4</td><td>800</td></tr>
              <tr><td>Overall（合计）</td><td>14</td><td>2,800</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mme-subtasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MME 的 14 项子任务">
            <caption>MME 的 14 项子任务</caption>
            <thead>
              <tr>
                <th scope="col">类别</th>
                <th scope="col">子任务</th>
                <th scope="col">中文名称</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="rowgroup" rowspan="10">Perception</th>
                <td>Existence</td>
                <td>物体存在性识别</td>
              </tr>
              <tr><td>Count</td><td>物体计数</td></tr>
              <tr><td>Position</td><td>物体位置识别</td></tr>
              <tr><td>Color</td><td>颜色识别</td></tr>
              <tr><td>OCR</td><td>光学字符识别</td></tr>
              <tr><td>Poster</td><td>电影海报识别</td></tr>
              <tr><td>Celebrity</td><td>名人识别</td></tr>
              <tr><td>Scene</td><td>场景识别</td></tr>
              <tr><td>Landmark</td><td>地标识别</td></tr>
              <tr><td>Artwork</td><td>艺术作品识别</td></tr>
            </tbody>
            <tbody>
              <tr>
                <th scope="rowgroup" rowspan="4">Cognition</th>
                <td>Commonsense Reasoning</td>
                <td>常识推理</td>
              </tr>
              <tr><td>Numerical Calculation</td><td>数值计算</td></tr>
              <tr><td>Text Translation</td><td>文本翻译</td></tr>
              <tr><td>Code Reasoning</td><td>代码推理</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mme-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Fu et al. <em>MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models.</em> arXiv:2306.13394, 2023。<a href="https://arxiv.org/abs/2306.13394">论文链接</a>。
        </td>
      </tr>
      <tr id="mme-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mme-example.png' | relative_url }}" alt="MME 样例截图，展示感知、OCR 与认知任务中的 Yes/No 问题" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmbench-citation" title="展开或收起引用">MMBench (2023)</button></td>
        <td>感知与推理</td>
        <td>包含<b>感知和推理</b>两大维度，<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mmbench-dimensions" title="展开或收起20个评测维度">20 个评测维度</button>，提供中英文两个版本。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mmbench-examples" title="展开或收起MMBench样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：3.2K<br>问题：3.2K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmbench-chart-details" title="展开或收起 MMBench 英文版与中文版 Accuracy 对比图">Accuracy</button></td>
      </tr>
      <tr id="mmbench-chart-details" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <p>每个模型依次显示英文版和中文版的 Accuracy</p>
          <p><b>评测方法：</b>CircularEval 将一道含 N 个选项的问题循环移位为 N 种顺序；模型须在所有轮次都答对，该题才计为正确。自由文本回答无法直接提取选项时，使用 GPT-4 匹配对应选项，以减少严格字符串匹配造成的误判。</p>
          {% include charts/mmbench-qwen.liquid %}
        </td>
      </tr>
      <tr id="mmbench-dimensions" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MMBench 的 20 个评测维度">
            <caption>MMBench 的 20 个评测维度</caption>
            <thead>
              <tr><th scope="col">一级维度</th><th scope="col">二级维度</th><th scope="col">三级评测能力</th></tr>
            </thead>
            <tbody>
              <tr>
                <th scope="rowgroup" rowspan="3">Perception（感知）</th>
                <td>Coarse Perception</td>
                <td>Image Style、Image Scene、Image Emotion、Image Quality、Image Topic</td>
              </tr>
              <tr>
                <td>Fine-grained Perception (Single-instance)</td>
                <td>Object Localization、Attribute Recognition、Celebrity Recognition、OCR</td>
              </tr>
              <tr>
                <td>Fine-grained Perception (Cross-instance)</td>
                <td>Spatial Relationship、Attribute Comparison、Action Recognition</td>
              </tr>
              <tr>
                <th scope="rowgroup" rowspan="3">Reasoning（推理）</th>
                <td>Attribute Reasoning</td>
                <td>Physical Property Reasoning、Function Reasoning、Identity Reasoning</td>
              </tr>
              <tr>
                <td>Relation Reasoning</td>
                <td>Social Relation、Nature Relation、Physical Relation</td>
              </tr>
              <tr>
                <td>Logic Reasoning</td>
                <td>Structuralized Image-Text Understanding、Future Prediction</td>
              </tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mmbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Liu et al. <em>MMBench: Is Your Multi-modal Model an All-around Player?</em> arXiv:2307.06281, 2023。
          <a href="https://arxiv.org/abs/2307.06281">论文链接</a>。
        </td>
      </tr>
      <tr id="mmbench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mmbench-example.png' | relative_url }}" alt="MMBench 样例截图，展示英文与中文版本的磁铁间磁力选择题" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmt-bench-citation" title="展开或收起引用与详细信息">MMT-Bench (2024)</button></td>
        <td>多任务视觉理解</td>
        <td>覆盖视觉识别、目标定位、OCR、计数、视觉推理、时序理解、3D 感知、GUI 导航及具身智能等 14 类能力。</td>
        <td class="benchmark-count-cell">问题：31.3K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmt-bench-performance" title="展开或收起五种 Qwen 模型在 MMT-Bench 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmt-bench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmt-bench-qwen.liquid %}
        </td>
      </tr>
      <tr id="mmt-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Ying et al. <em>MMT-Bench: A Comprehensive Multimodal Benchmark for Evaluating Large Vision-Language Models Towards Multitask AGI.</em> arXiv:2404.16006, 2024. <a href="https://arxiv.org/abs/2404.16006">论文链接</a> · <a href="https://github.com/OpenGVLab/MMT-Bench">官方仓库</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="realworldqa-citation" title="展开或收起引用">RealWorldQA (2024)</button></td>
        <td>真实场景空间理解</td>
        <td>涵盖物体相对位置、距离判断、方向识别、物体大小比较及道路场景理解等。数据包含<b>车辆拍摄</b>的图像。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="realworldqa-examples" title="展开或收起RealWorldQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：0.8K<br>问题：0.8K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="realworldqa-chart-details" title="展开或收起 RealWorldQA Accuracy 图表">Accuracy</button></td>
      </tr>
      <tr id="realworldqa-chart-details" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/realworldqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="realworldqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          来源：xAI, <em>Grok-1.5 Vision Preview</em>, 2024（官方博客发布，非独立学术论文）。
        </td>
      </tr>
      <tr id="realworldqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/realworldqa-example.png' | relative_url }}" alt="RealWorldQA 样例截图，夜间道路场景下询问当前车道可行驶方向" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="seed-bench-citation" title="展开或收起引用">SEED-Bench (2023)</button></td>
        <td>感知、空间与时序理解</td>
        <td> 包含<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="seed-bench-dimensions" title="展开或收起12个评测维度">12 个评测维度</button>的<b>四选一选择题</b>。相比MME，样本数量更多，覆盖范围更广。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="seed-bench-examples" title="展开或收起SEED-Bench样例">[样例]</button></td>
        <td class="benchmark-count-cell">问题：19K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="seed-bench-performance" title="展开或收起五种 Qwen 模型在 SEED-Bench 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="seed-bench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/seed-bench-qwen.liquid %}
        </td>
      </tr>
      <tr id="seed-bench-dimensions" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table seed-bench-dimensions-table" aria-label="SEED-Bench 的 12 个评测维度">
            <caption>SEED-Bench 的 12 个评测维度</caption>
            <thead>
              <tr><th scope="col">评测维度</th><th scope="col">中文名称</th><th scope="col">评测内容</th></tr>
            </thead>
            <tbody>
              <tr><td colspan="3"><b>一、空间理解（Spatial Understanding）：9 个</b></td></tr>
              <tr><td>1. Scene Understanding</td><td>场景理解</td><td>理解图像整体场景和语义</td></tr>
              <tr><td>2. Instance Identity</td><td>物体识别</td><td>识别物体类别或判断其是否存在</td></tr>
              <tr><td>3. Instance Attribute</td><td>物体属性</td><td>识别物体的颜色、形状、材质等</td></tr>
              <tr><td>4. Instance Location</td><td>物体定位</td><td>判断指定物体在图像中的位置</td></tr>
              <tr><td>5. Instance Counting</td><td>物体计数</td><td>统计指定类别物体的数量</td></tr>
              <tr><td>6. Spatial Relation</td><td>空间关系</td><td>判断物体之间的相对位置</td></tr>
              <tr><td>7. Instance Interaction</td><td>物体交互</td><td>理解人物或物体之间的交互关系</td></tr>
              <tr><td>8. Visual Reasoning</td><td>视觉推理</td><td>结合图像信息与常识进行推理</td></tr>
              <tr><td>9. Text Recognition</td><td>文字识别</td><td>识别并理解图像中的文字</td></tr>
            </tbody>
            <tbody>
              <tr><td colspan="3"><b>二、时序理解（Temporal Understanding）：3 个</b></td></tr>
              <tr><td>10. Action Recognition</td><td>动作识别</td><td>识别视频中的具体动作</td></tr>
              <tr><td>11. Action Prediction</td><td>动作预测</td><td>根据已有视频预测后续动作</td></tr>
              <tr><td>12. Procedure Understanding</td><td>过程理解</td><td>识别视频中的关键动作及其先后顺序</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="seed-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Li et al. <em>SEED-Bench: Benchmarking Multimodal LLMs with Generative Comprehension.</em> arXiv:2307.16125, 2023.
          <a href="https://arxiv.org/abs/2307.16125">论文链接</a> ·
          <a href="https://github.com/AILab-CVC/SEED-Bench">官方仓库</a>。
          <p>注：规模采用原论文 Table 1 的 19,242 道选择题，包含 9 个图像空间理解维度与 3 个视频时序理解维度。原论文采用候选答案似然排序确定预测选项，并以 Accuracy 评估。</p>
        </td>
      </tr>
      <tr id="seed-bench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/seed-bench-example.png' | relative_url }}" alt="SEED-Bench 样例截图，展示图像空间理解与视频时序理解问题" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="scienceqa-citation" title="展开或收起引用">ScienceQA (2022)</button></td>
        <td>科学问答</td>
        <td>面向小学至高中科学教育的多模态问答基准，采用多项选择题，覆盖自然科学、社会科学和语言科学。</td>
        <td class="benchmark-count-cell">图像：7.8K<br>问题：21.2K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="scienceqa-chart-details" title="展开或收起 ScienceQA Accuracy 图表">Accuracy</button></td>
      </tr>
      <tr id="scienceqa-chart-details" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/scienceqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="scienceqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Lu et al. <em>Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering.</em> NeurIPS, 2022. arXiv:2209.09513. <a href="https://arxiv.org/abs/2209.09513">论文链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmstar-citation" title="展开或收起引用">MMStar (2024)</button></td>
        <td>依赖视觉的综合能力</td>
        <td>从现有多模态基准收集候选样本，减少无需图像即可作答的问题数据泄漏。包含<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mmstar-dimensions" title="展开或收起6大核心能力与18个细分维度">6 大核心能力与 18 个细分维度</button>。</td>
        <td class="benchmark-count-cell">样本：1.5K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmstar-chart-details" title="展开或收起 MMStar Accuracy 图表">Accuracy</button></td>
      </tr>
      <tr id="mmstar-chart-details" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmstar-qwen.liquid %}
        </td>
      </tr>
      <tr id="mmstar-dimensions" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MMStar 的六大核心能力与18个细分评测维度">
            <caption>MMStar 的六大核心能力与 18 个细分评测维度</caption>
            <thead>
              <tr><th scope="col">核心能力</th><th scope="col">英文名称</th><th scope="col">细分评测维度</th></tr>
            </thead>
            <tbody>
              <tr><td>粗粒度感知</td><td>Coarse Perception (CP)</td><td>Image Style &amp; Quality（图像风格与质量）、Image Scene &amp; Topic（场景与主题）、Image Emotion（图像情感）</td></tr>
              <tr><td>细粒度感知</td><td>Fine-grained Perception (FP)</td><td>Attribute &amp; Celebrity Recognition（属性与名人识别）、Object Location（物体定位）、Object Counting（物体计数）</td></tr>
              <tr><td>实例推理</td><td>Instance Reasoning (IR)</td><td>Single-instance Attribute Reasoning（单实例属性推理）、Cross-instance Attribute Comparison（跨实例属性比较）、Cross-instance Relation Reasoning（跨实例关系推理）</td></tr>
              <tr><td>逻辑推理</td><td>Logical Reasoning (LR)</td><td>Diagram Reasoning（图表推理）、Code &amp; Sequence Reasoning（代码与序列推理）、Common Reasoning（常识推理）</td></tr>
              <tr><td>科学与技术</td><td>Science &amp; Technology (ST)</td><td>Natural Science（自然科学）、Engineering（工程学）、Geography &amp; Earth Science（地理与地球科学）</td></tr>
              <tr><td>数学能力</td><td>Mathematics (MA)</td><td>Numeric Commonsense &amp; Calculation（数值常识与计算）、Geometry（几何）、Statistical Analysis（统计分析）</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mmstar-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Chen et al. <em>Are We on the Right Way for Evaluating Large Vision-Language Models?</em> arXiv:2403.20330, 2024. <a href="https://arxiv.org/abs/2403.20330">论文链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="muirbench-citation" title="展开或收起引用">MuirBench (2024)</button></td>
        <td>多图像理解</td>
        <td>涵盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="muirbench-tasks" title="展开或收起12类任务">12 类任务</button>和 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="muirbench-relations" title="展开或收起10种图像关系">10 种图像关系</button>，评估模型对多张图像的联合感知、比较与推理能力。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="muirbench-examples" title="展开或收起MuirBench样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：11.3K<br>问题：2.6K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="muirbench-performance" title="展开或收起五种 Qwen 模型在 MuirBench 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="muirbench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/muirbench-qwen.chart.liquid %}
        </td>
      </tr>
      <tr id="muirbench-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MuirBench 的 12 类任务">
            <caption>MuirBench 的 12 类任务</caption>
            <thead>
              <tr><th scope="col">任务</th><th scope="col">中文名称</th></tr>
            </thead>
            <tbody>
              <tr><td>Action Understanding</td><td>动作理解</td></tr>
              <tr><td>Attribute Similarity</td><td>属性相似性判断</td></tr>
              <tr><td>Cartoon Understanding</td><td>漫画理解</td></tr>
              <tr><td>Counting</td><td>多图像计数</td></tr>
              <tr><td>Diagram Understanding</td><td>示意图理解</td></tr>
              <tr><td>Difference Spotting</td><td>图像差异识别</td></tr>
              <tr><td>Geographic Understanding</td><td>地理理解</td></tr>
              <tr><td>Image-Text Matching</td><td>图文匹配</td></tr>
              <tr><td>Ordering</td><td>图像排序</td></tr>
              <tr><td>Scene Understanding</td><td>场景理解</td></tr>
              <tr><td>Visual Grounding</td><td>视觉定位</td></tr>
              <tr><td>Visual Retrieval</td><td>图像检索</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="muirbench-relations" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <b>MuirBench 的 10 种图像关系：</b>Temporal（时间顺序）、Ordered Pages（页面顺序）、Complementary（互补）、Cropped/Zoomed（裁剪/缩放）、Narrative（叙事）、Scene-Multiview（场景多视角）、Object-Multiview（物体多视角）、Overall Similarity（整体相似）、Partial Similarity（部分相似）、Independent Images（独立图像）。
        </td>
      </tr>
      <tr id="muirbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Wang et al. <em>MuirBench: A Comprehensive Benchmark for Robust Multi-image Understanding.</em> arXiv:2406.09411, 2024. <a href="https://arxiv.org/abs/2406.09411">论文链接</a> · <a href="https://muirbench.github.io/">项目主页</a>。
          <p><b>数据构建：</b>共 2,600 道选择题，包括 1,300 道可回答问题和 1,300 道对应的不可回答问题。每题包含 2–9 张图像，平均 4.3 张。可回答数据来自已有数据集（40.8%）、现有数据集改编（21.7%）及新构建数据（37.5%）；不可回答样本通过替换或调整图像顺序（24.2%）、修改问题（35.3%）或修改选项（40.5%）构造。</p>
          <p><b>评测方法：</b>使用 Accuracy 衡量全部选择题的正确率，不可回答问题需选择“以上选项均不正确”。论文报告的人类准确率为 93.15%，GPT-4o 为 68.00%，Gemini Pro 为 49.35%。</p>
        </td>
      </tr>
      <tr id="muirbench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/muirbench-example.png' | relative_url }}" alt="MuirBench 样例：多图像地图与图表理解、幻灯片排序、多视角建筑匹配，以及不可回答问题中的汽车停放顺序判断" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="blink-citation" title="展开或收起引用">BLINK (2024)</button></td>
        <td>基础视觉感知</td>
        <td>聚焦无需人类专业知识、仅需“瞟一眼”（blink）便能完成的任务。涵盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="blink-tasks" title="展开或收起14项视觉感知任务">14 项视觉感知任务</button>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="blink-examples" title="展开或收起BLINK样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：7.4K<br>问题：3.8K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="blink-performance" title="展开或收起五种 Qwen 模型在 BLINK 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="blink-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/blink-qwen.liquid %}
        </td>
      </tr>
      <tr id="blink-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="BLINK 的 14 项视觉感知任务">
            <caption>BLINK 的 14 项视觉感知任务</caption>
            <thead>
              <tr><th scope="col">任务</th><th scope="col">中文名称</th><th scope="col">评测内容</th></tr>
            </thead>
            <tbody>
              <tr><td>Visual Correspondence</td><td>视觉对应</td><td>判断不同视角或光照下，两张图像中对应的同一场景点</td></tr>
              <tr><td>Relative Reflectance</td><td>相对反射率</td><td>排除光照和阴影影响，比较两点表面本征颜色的深浅</td></tr>
              <tr><td>Relative Depth</td><td>相对深度</td><td>判断两个指定点中哪个距离相机更近</td></tr>
              <tr><td>Spatial Reasoning</td><td>空间关系推理</td><td>判断物体之间的相对位置、方向或接触关系</td></tr>
              <tr><td>Multi-view Reasoning</td><td>多视角推理</td><td>根据不同视角图像判断相机的相对运动方向</td></tr>
              <tr><td>Jigsaw</td><td>图像拼图</td><td>根据形状、颜色和纹理连续性选择正确的缺失图像块</td></tr>
              <tr><td>Art Style</td><td>艺术风格识别</td><td>判断哪幅画作与参考图像的艺术风格更相近</td></tr>
              <tr><td>Object Localization</td><td>目标定位</td><td>比较候选边界框，选择更准确定位目标物体的边界框</td></tr>
              <tr><td>Counting</td><td>目标计数</td><td>统计图像中满足指定条件的物体数量</td></tr>
              <tr><td>Forensics Detection</td><td>图像真实性检测</td><td>从真实照片与 AI 生成图像中识别真实照片</td></tr>
              <tr><td>IQ Test</td><td>图形智力测试</td><td>根据图形变化规律或空间关系选择正确图像</td></tr>
              <tr><td>Visual Similarity</td><td>视觉相似性</td><td>判断哪张候选图像与参考图像在视觉上更相似</td></tr>
              <tr><td>Semantic Correspondence</td><td>语义对应</td><td>匹配不同物体图像中语义相同的部位或关键点</td></tr>
              <tr><td>Functional Correspondence</td><td>功能对应</td><td>识别不同物体中执行相同操作时对应的功能部位</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="blink-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Fu et al. <em>BLINK: Multimodal Large Language Models Can See but Not Perceive.</em> ECCV, 2024. <a href="https://arxiv.org/abs/2404.12390">论文链接</a> · <a href="https://zeyofu.github.io/blink/">项目主页</a>。
        </td>
      </tr>
      <tr id="blink-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/blink-example.png' | relative_url }}" alt="BLINK 样例，展示相对深度、图像拼图、多视角推理、视觉对应、反射率、语义与功能对应、视觉相似性、IQ测试及图像真实性检测任务" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="simplevqa-citation" title="展开或收起引用">SimpleVQA (2025)</button></td>
        <td>视觉事实性</td>
        <td>涵盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="simplevqa-tasks" title="展开或收起9类任务">9 类任务</button>和 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="simplevqa-domains" title="展开或收起9个知识领域">9 个知识领域</button>。采用开放式<b>简短问答</b>，要求模型结合视觉识别与内化知识回答客观事实问题。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="simplevqa-examples" title="展开或收起SimpleVQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">问答：2,025</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="simplevqa-performance" title="展开或收起五种 Qwen 模型在 SimpleVQA 上的 Correct 与 F-score 柱状图">Correct / F-score</button></td>
      </tr>
      <tr id="simplevqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <p><b>评测指标：</b>使用 LLM-as-a-Judge 将回答分为 Correct（正确）、Incorrect（错误）和 Not Attempted（未作答）。Correct 为全部问题中的正确率；CGA（Correct Given Attempted）为已作答问题中的正确率；F-score 为 Correct 与 CGA 的调和平均值。</p>
          {% include charts/simplevqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="simplevqa-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <b>SimpleVQA 的 9 类任务</b>
          <ol>
            <li>Logic &amp; Science（逻辑与科学）</li>
            <li>Object Identification Recognition（物体身份识别）</li>
            <li>Time &amp; Event（时间与事件）</li>
            <li>Person &amp; Emotion（人物与情感）</li>
            <li>Location &amp; Building（地点与建筑）</li>
            <li>Text Processing（文本处理）</li>
            <li>Quantity &amp; Position Relationship（数量与位置关系）</li>
            <li>Art &amp; Culture（艺术与文化）</li>
            <li>Object Attributes Recognition（物体属性识别）</li>
          </ol>
        </td>
      </tr>
      <tr id="simplevqa-domains" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <b>SimpleVQA 的 9 个知识领域</b>
          <ol>
            <li>Literature, Education &amp; Sports（文学、教育与体育）</li>
            <li>Euro-American History &amp; Culture（欧美历史与文化）</li>
            <li>Contemporary Society（当代社会）</li>
            <li>Engineering, Technology &amp; Application（工程、技术与应用）</li>
            <li>Film, Television &amp; Media（电影、电视与媒体）</li>
            <li>Natural Science（自然科学）</li>
            <li>Art（艺术）</li>
            <li>Chinese History &amp; Culture（中国历史与文化）</li>
            <li>Life（生活）</li>
          </ol>
        </td>
      </tr>
      <tr id="simplevqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Cheng et al. <em>SimpleVQA: Multimodal Factuality Evaluation for Multimodal Large Language Models.</em> arXiv:2502.13059, 2025. <a href="https://arxiv.org/abs/2502.13059">论文链接</a>。
        </td>
      </tr>
      <tr id="simplevqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/simplevqa-example.png' | relative_url }}" alt="SimpleVQA 中英文样例，展示逻辑与科学、物体识别、时间与事件三类视觉事实问题" loading="lazy">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 2. 幻觉与可靠性

Hallucination & Reliability

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="视觉幻觉与可靠性基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="chair-citation" title="展开或收起引用与详细信息">CHAIR (2018)</button></td>
        <td>图像描述物体幻觉</td>
        <td>据 MS COCO 实例分割标注与人工描述，判断模型是否提及图中不存在的物体，按描述级和物体级评估幻觉程度。</td>
        <td class="benchmark-count-cell">图像：500</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="chair-performance" title="展开或收起五种 Qwen 模型在 CHAIR 上的 CHAIRs 与 CHAIRi 柱状图">CHAIR<sub>s</sub><br>CHAIR<sub>i</sub></button></td>
      </tr>
      <tr id="chair-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <p><b>评测指标：</b>CHAIR（Caption Hallucination Assessment with Image Relevance）包含两个指标，均为越低越好。CHAIR<sub>s</sub>（Sentence-level）为包含至少一个幻觉物体的描述数占生成描述总数的比例；多句描述仍按一条完整描述统计。CHAIR<sub>i</sub>（Instance-level）为幻觉物体提及次数占全部物体提及次数的比例。</p>

          $$
          \mathrm{CHAIR}_s=\frac{\text{包含幻觉物体的描述数}}{\text{生成描述总数}}
          $$

          $$
          \mathrm{CHAIR}_i=\frac{\text{幻觉物体提及次数}}{\text{全部物体提及次数}}
          $$

          <script type="application/json" id="hallucination-qwen-data">
            {% include charts/hallucination-qwen.chart.json %}
          </script>
          {% include charts/hallucination-qwen.liquid prefix="chair" bench="CHAIR" keys="chairs,chairi" labels="CHAIRs,CHAIRi" summaries="Qwen-VL-Chat 7.0，Qwen2-VL-7B 32.8，Qwen2.5-VL-7B 27.4，Qwen3-VL-8B 47.8，Qwen3.5-9B 43.6|Qwen-VL-Chat 4.62，Qwen2-VL-7B 6.11，Qwen2.5-VL-7B 6.14，Qwen3-VL-8B 8.09，Qwen3.5-9B 7.7" %}
        </td>
      </tr>
      <tr id="chair-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Rohrbach et al. <em>Object Hallucination in Image Captioning.</em> EMNLP, 2018. <a href="https://aclanthology.org/D18-1437/">论文链接</a> · <a href="https://github.com/LisaAnne/Hallucination">官方仓库</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="pope-citation" title="展开或收起引用与详细信息">POPE (2023)</button></td>
        <td>物体幻觉</td>
        <td>将开放式图像描述中的幻觉转化为 Yes/No 物体存在性判断。</td>
        <td class="benchmark-count-cell">图像：500<br>问题：9K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="pope-performance" title="展开或收起五种 Qwen 模型在 POPE 上的 F1 与 Accuracy 柱状图">F1 / Accuracy</button></td>
      </tr>
      <tr id="pope-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/hallucination-qwen.liquid prefix="pope" bench="POPE" keys="pope_f1,pope_accuracy" labels="F1,Accuracy" summaries="Qwen-VL-Chat 81.37，Qwen2-VL-7B 87.12，Qwen2.5-VL-7B 86.45，Qwen3-VL-8B 88.01，Qwen3.5-9B 88.82|Qwen-VL-Chat 83.96，Qwen2-VL-7B 88.09，Qwen2.5-VL-7B 87.69，Qwen3-VL-8B 88.72，Qwen3.5-9B 89.62" %}
        </td>
      </tr>
      <tr id="pope-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Li et al. <em>Evaluating Object Hallucination in Large Vision-Language Models.</em> EMNLP, 2023. arXiv:2305.10355. <a href="https://arxiv.org/abs/2305.10355">论文链接</a> · <a href="https://github.com/RUCAIBox/POPE">官方仓库</a>。
          <p><b>三种负样本采样策略：</b></p>
          <table class="benchmark-subtask-table" aria-label="POPE 三种负样本采样策略">
            <thead>
              <tr><th scope="col">采样策略</th><th scope="col">中文名称</th><th scope="col">构建方式</th></tr>
            </thead>
            <tbody>
              <tr><td>Random</td><td>随机采样</td><td>随机选取当前图像中不存在的物体</td></tr>
              <tr><td>Popular</td><td>高频采样</td><td>选取在整个数据集中频繁出现、但当前图像中不存在的物体</td></tr>
              <tr><td>Adversarial</td><td>对抗采样</td><td>选取与图像中真实物体频繁共现、但当前图像中不存在的物体</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="hallusionbench-citation" title="展开或收起引用与详细信息">Hallusion<wbr>Bench (2023)</button></td>
        <td>视觉幻觉与语言先验</td>
        <td>覆盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="hallusionbench-categories" title="展开或收起2类任务">2 类任务</button>，通过对比原始图像、修改图像及无图像输入，分析模型是否依赖语言先验或忽略视觉证据。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="hallusionbench-examples" title="展开或收起HallusionBench样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：346<br>问题：1,129</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="hallusionbench-performance" title="展开或收起五种 Qwen 模型在 HallusionBench 上的 aAcc、fAcc 与 qAcc 柱状图">aAcc / fAcc / qAcc</button></td>
      </tr>
      <tr id="hallusionbench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <p><b>评测指标：</b>All Accuracy（aAcc）为全部问题的单题准确率；Figure Accuracy（fAcc）为同一图像的所有问题均答对的比例；Question Pair Accuracy（qAcc）为同一问题在不同视觉条件下均答对的比例。另以 Yes Percentage Difference 和 False Positive Ratio 检测 Yes/No 偏置，并进行回答一致性及失败原因诊断。</p>
          {% include charts/hallucination-qwen.liquid prefix="hallusionbench" bench="HallusionBench" keys="hallusion_aacc,hallusion_facc,hallusion_qacc" labels="aAcc,fAcc,qAcc" summaries="Qwen-VL-Chat 50.22，Qwen2-VL-7B 65.72，Qwen2.5-VL-7B 69.18，Qwen3-VL-8B 72.01，Qwen3.5-9B 71.05|Qwen-VL-Chat 15.9，Qwen2-VL-7B 34.89，Qwen2.5-VL-7B 41.62，Qwen3-VL-8B 48.27，Qwen3.5-9B 52.31|Qwen-VL-Chat 11.87，Qwen2-VL-7B 32.97，Qwen2.5-VL-7B 40.0，Qwen3-VL-8B 41.54，Qwen3.5-9B 40.0" %}
        </td>
      </tr>
      <tr id="hallusionbench-categories" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="HallusionBench 两类任务与九个子类别">
            <thead>
              <tr><th scope="col">任务类型</th><th scope="col">子类别</th><th scope="col">问题数</th></tr>
            </thead>
            <tbody>
              <tr><td>Visual Dependent（视觉依赖）</td><td>Illusion（视觉错觉）</td><td>144</td></tr>
              <tr><td></td><td>Math（数学与几何）</td><td>108</td></tr>
              <tr><td></td><td>Video（视频与图像序列）</td><td>170</td></tr>
              <tr><td></td><td>Poster（海报）</td><td>89</td></tr>
              <tr><td></td><td>Others（其他视觉理解）</td><td>80</td></tr>
              <tr><td>Visual Supplement（视觉补充）</td><td>Chart（统计图表）</td><td>206</td></tr>
              <tr><td></td><td>Table（表格）</td><td>155</td></tr>
              <tr><td></td><td>Map（地图）</td><td>96</td></tr>
              <tr><td></td><td>OCR（文字识别）</td><td>81</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="hallusionbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Guan et al. <em>HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models.</em> arXiv:2310.14566, 2023. <a href="https://arxiv.org/abs/2310.14566">论文链接</a> · <a href="https://github.com/tianyi-lab/HallusionBench">官方仓库</a>。
        </td>
      </tr>
      <tr id="hallusionbench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/hallusionbench-example.png' | relative_url }}" alt="HallusionBench 样例，展示 Visual Dependent 与 Visual Supplement 两类问题，包括视觉错觉、数学、海报、视频、表格、图表、地图和 OCR" loading="lazy">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 3. 多学科知识

Multidisciplinary Knowledge

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="多学科知识基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmmu-citation" title="展开或收起引用">MMMU (2024)</button></td>
        <td>专家级多学科理解</td>
        <td>收集大学考试和教材中的多模态问题，覆盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mmmu-disciplines" title="展开或收起6大学科及30个专业">6 大学科</button>。包含图表、示意图、地图、化学结构、乐谱等<b>图像类型</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mmmu-examples" title="展开或收起MMMU样例">[样例]</button></td>
        <td class="benchmark-count-cell">问题：11.5K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmmu-performance" title="展开或收起五种 Qwen 模型在 MMMU 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmmu-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <script type="application/json" id="mmmu-qwen-data">
            {% include charts/mmmu-qwen.chart.json %}
          </script>
          {% include charts/mmmu-qwen.liquid id="mmmu-qwen-chart" builder="buildMMMUQwenOption" value_key="mmmu" metric="MMMU Accuracy" aria_label="MMMU Accuracy（%）：Qwen-VL-Chat 31.6，Qwen2-VL-7B 46.05，Qwen2.5-VL-7B 47.81，Qwen3-VL-8B 51.97，Qwen3.5-9B 55.2。" %}
        </td>
      </tr>
      <tr id="mmmu-disciplines" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table mmmu-disciplines-table" aria-label="MMMU 六大学科、占比及30个专业">
            <thead>
              <tr><th scope="col">学科</th><th scope="col">占比</th><th scope="col">30 个专业</th></tr>
            </thead>
            <tbody>
              <tr><td>Art &amp; Design（艺术与设计）</td><td>11%</td><td>Art（艺术）、Design（设计）、Music（音乐）、Art Theory（艺术理论）</td></tr>
              <tr><td>Business（商业）</td><td>14%</td><td>Accounting（会计）、Economics（经济学）、Finance（金融）、Management（管理）、Marketing（市场营销）</td></tr>
              <tr><td>Science（科学）</td><td>23%</td><td>Biology（生物学）、Chemistry（化学）、Geography（地理学）、Math（数学）、Physics（物理学）</td></tr>
              <tr><td>Health &amp; Medicine（健康与医学）</td><td>17%</td><td>Basic Medical Science（基础医学）、Clinical Medicine（临床医学）、Diagnostics（医学诊断）、Pharmacy（药学）、Public Health（公共卫生）</td></tr>
              <tr><td>Humanities &amp; Social Science（人文与社会科学）</td><td>9%</td><td>History（历史）、Literature（文学）、Psychology（心理学）、Sociology（社会学）</td></tr>
              <tr><td>Tech &amp; Engineering（技术与工程）</td><td>26%</td><td>Agriculture（农业）、Architecture Engineering（建筑工程）、Computer Science（计算机科学）、Electronics（电子学）、Energy Power（能源动力）、Materials（材料）、Mechanical Engineering（机械工程）</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mmmu-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Yue et al. <em>MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI.</em> arXiv:2311.16502, 2024.
          <a href="https://arxiv.org/abs/2311.16502">论文链接</a> ·
          <a href="https://mmmu-benchmark.github.io/">项目主页</a>。
        </td>
      </tr>
      <tr id="mmmu-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mmmu-example.png' | relative_url }}" alt="MMMU 样例截图，展示艺术与设计、商业、科学、健康与医学、人文与社会科学、技术与工程六大学科题目" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmmu-pro-citation" title="展开或收起引用">MMMU-Pro (2025)</button></td>
        <td>专家级多学科推理</td>
        <td>在 MMMU 基础上<b>过滤可仅凭文本解答的问题</b>，将<b>选项从 4 个扩充至 10 个</b>，并引入 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mmmu-pro-vision-only" title="展开或收起 Vision-only 设置">Vision-only 设置</button>。</td>
        <td class="benchmark-count-cell">图像：1.73K<br>问题：1.73K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmmu-pro-performance" title="展开或收起五种 Qwen 模型在 MMMU-Pro 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmmu-pro-vision-only" class="benchmark-datasets-row" hidden>
        <td colspan="5"><b>Vision-only：</b>将问题与选项嵌入截图或照片，以纯视觉形式输入。</td>
      </tr>
      <tr id="mmmu-pro-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <p><b>综合成绩：</b>Standard 与 Vision-only 两种设置的 Accuracy 平均值。</p>
          {% include charts/mmmu-qwen.liquid id="mmmu-pro-qwen-chart" builder="buildMMMUProQwenOption" value_key="mmmu_pro" metric="MMMU-Pro Accuracy" aria_label="MMMU-Pro Accuracy（%）：Qwen-VL-Chat 15.64，Qwen2-VL-7B 30.61，Qwen2.5-VL-7B 35.4，Qwen3-VL-8B 41.39，Qwen3.5-9B 49.31。" %}
        </td>
      </tr>
      <tr id="mmmu-pro-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Yue et al. <em>MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark.</em> ACL, 2025.
          <a href="https://aclanthology.org/2025.acl-long.736/">论文链接</a> ·
          <a href="https://mmmu-benchmark.github.io/#leaderboard">项目主页</a>。
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 4. 数学能力

Mathematical Ability

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="数据能力基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mathvista-citation" title="展开或收起引用">MathVista (2024)</button></td>
        <td>视觉数学推理</td>
        <td>强调<b>视觉上下文的多样性</b>，涵盖几何图形、函数图像、统计图表、自然图像和抽象场景等。包含<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mathvista-tasks" title="展开或收起五类主要任务">五类主要任务</button>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mathvista-examples" title="展开或收起MathVista样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：5.5K<br>问题：6.1K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mathvista-performance" title="展开或收起五种 Qwen 模型在 MathVista 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mathvista-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          <script type="application/json" id="math-reasoning-qwen-data">
            {% include charts/math-reasoning-qwen.chart.json %}
          </script>
          {% include charts/math-reasoning-qwen.liquid id="mathvista-qwen-chart" builder="buildMathVistaQwenOption" value_key="mathvista" metric="MathVista Accuracy" aria_label="MathVista Accuracy（%）：Qwen-VL-Chat 34.74，Qwen2-VL-7B 63.29，Qwen2.5-VL-7B 71.59，Qwen3-VL-8B 77.07，Qwen3.5-9B 82.14。" %}
        </td>
      </tr>
      <tr id="mathvista-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MathVista 的五类主要任务">
            <caption>MathVista 的五类主要任务</caption>
            <thead>
              <tr><th scope="col">任务类型</th><th scope="col">简称</th><th scope="col">任务说明</th></tr>
            </thead>
            <tbody>
              <tr><td>Figure Question Answering</td><td>FQA</td><td>图表与统计图形问答</td></tr>
              <tr><td>Geometry Problem Solving</td><td>GPS</td><td>几何问题求解</td></tr>
              <tr><td>Math Word Problem</td><td>MWP</td><td>数学应用题</td></tr>
              <tr><td>Textbook Question Answering</td><td>TQA</td><td>教材与科学知识问答</td></tr>
              <tr><td>Visual Question Answering</td><td>VQA</td><td>视觉场景问答</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mathvista-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Lu et al. <em>MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts.</em> ICLR, 2024.
          <a href="https://arxiv.org/abs/2310.02255">论文链接</a> ·
          <a href="https://mathvista.github.io/">项目主页</a>。
          <p><b>数据来源：</b>整合 31 个数据集，包括 9 个数学专项问答数据集、19 个通用视觉问答数据集，以及新构建的 IQTest、FunctionQA 和 PaperQA；新增数据集共 736 道题。</p>
          <p><b>数据划分：</b>Testmini（1,000 道）用于模型开发与验证；Test（5,141 道）用于标准评测，答案不公开，通过在线评测平台评估。</p>
        </td>
      </tr>
      <tr id="mathvista-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mathvista-example.png' | relative_url }}" alt="MathVista 样例截图，展示 IQTest 数字谜题、FunctionQA 函数图像问题和 PaperQA 图表推理问题" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="math-vision-citation" title="展开或收起引用">MATH-Vision (2024)</button></td>
        <td>竞赛级视觉数学</td>
        <td>基于<b>真实数学竞赛题</b>的视觉数学推理基准，覆盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="math-vision-subjects" title="展开或收起16个数学领域">16 个数学领域</button>和 5 个难度等级。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="math-vision-examples" title="展开或收起MATH-Vision样例">[样例]</button></td>
        <td class="benchmark-count-cell">问题：3.0K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="math-vision-performance" title="展开或收起五种 Qwen 模型在 MATH-Vision 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="math-vision-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/math-reasoning-qwen.liquid id="math-vision-qwen-chart" builder="buildMathVisionQwenOption" value_key="math_vision" metric="MATH-Vision Accuracy" aria_label="MATH-Vision Accuracy（%）：Qwen-VL-Chat 6.88，Qwen2-VL-7B 12.57，Qwen2.5-VL-7B 21.41，Qwen3-VL-8B 44.47，Qwen3.5-9B 53.06。" %}
        </td>
      </tr>
      <tr id="math-vision-subjects" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MATH-Vision 的 16 个数学领域">
            <caption>MATH-Vision 的 16 个数学领域</caption>
            <thead>
              <tr><th scope="col">序号</th><th scope="col">英文领域</th><th scope="col">中文名称</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">1</th><td>Transformation Geometry</td><td>变换几何</td></tr>
              <tr><th scope="row">2</th><td>Algebra</td><td>代数</td></tr>
              <tr><th scope="row">3</th><td>Analytic Geometry</td><td>解析几何</td></tr>
              <tr><th scope="row">4</th><td>Topology</td><td>拓扑学</td></tr>
              <tr><th scope="row">5</th><td>Arithmetic</td><td>算术</td></tr>
              <tr><th scope="row">6</th><td>Combinatorial Geometry</td><td>组合几何</td></tr>
              <tr><th scope="row">7</th><td>Statistics</td><td>统计学</td></tr>
              <tr><th scope="row">8</th><td>Solid Geometry</td><td>立体几何</td></tr>
              <tr><th scope="row">9</th><td>Metric Geometry - Length</td><td>度量几何（长度）</td></tr>
              <tr><th scope="row">10</th><td>Metric Geometry - Area</td><td>度量几何（面积）</td></tr>
              <tr><th scope="row">11</th><td>Metric Geometry - Angle</td><td>度量几何（角度）</td></tr>
              <tr><th scope="row">12</th><td>Combinatorics</td><td>组合数学</td></tr>
              <tr><th scope="row">13</th><td>Counting</td><td>计数</td></tr>
              <tr><th scope="row">14</th><td>Descriptive Geometry</td><td>画法几何</td></tr>
              <tr><th scope="row">15</th><td>Graph Theory</td><td>图论</td></tr>
              <tr><th scope="row">16</th><td>Logic</td><td>逻辑</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="math-vision-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Wang et al. <em>Measuring Multimodal Mathematical Reasoning with MATH-Vision Dataset.</em> arXiv:2402.14804, 2024.
          <a href="https://arxiv.org/abs/2402.14804">论文链接</a> ·
          <a href="https://mathvision-cuhk.github.io/">项目主页</a>。
          <p>数据集包含 3,040 道来自真实数学竞赛、带有视觉上下文的题目，覆盖 16 个数学学科领域与 5 个难度等级。</p>
          <p><b>与 MathVista 的区别：</b>MathVista 汇集多种来源的数据，覆盖图表、自然图像等多类视觉数学任务；MATH-Vision 则集中于真实竞赛数学题，更强调从题目图形中提取信息并完成数学推理。</p>
        </td>
      </tr>
      <tr id="math-vision-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/math-vision-example.png' | relative_url }}" alt="MATH-Vision 样例截图，给出等腰三角形图形与几何条件，要求求角 CDE" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mathverse-citation" title="展开或收起引用">MathVerse (2024)</button></td>
        <td>依赖视觉的数学推理</td>
        <td>与 MATH-Vision 的竞赛题不同，MathVerse 聚焦高中数学的<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mathverse-subjects" title="展开或收起三大数学领域及12个子领域">三大领域</button>，排除微积分、图论等大学知识。其特点是为每道题构建<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mathverse-versions" title="展开或收起六种不同的配置">六种问题</button>，通过逐步减少文本冗余、增加图像信息，考察模型是否真正理解数学图形，而非依赖文本完成推理。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mathverse-examples" title="展开或收起MathVerse样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：2.4K<br>问题：15.7K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mathverse-performance" title="展开或收起五种 Qwen 模型在 MathVerse 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mathverse-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/math-reasoning-qwen.liquid id="mathverse-qwen-chart" builder="buildMathVerseQwenOption" value_key="mathverse" metric="MathVerse Accuracy" aria_label="MathVerse Accuracy（%）：Qwen-VL-Chat 14.01，Qwen2-VL-7B 29.62，Qwen2.5-VL-7B 48.58，Qwen3-VL-8B 59.09，Qwen3.5-9B 77.79。" %}
        </td>
      </tr>
      <tr id="mathverse-subjects" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MathVerse 的三大数学领域及 12 个子领域">
            <caption>MathVerse 的三大数学领域及 12 个子领域</caption>
            <colgroup><col style="width: 28%"><col style="width: 72%"></colgroup>
            <thead>
              <tr><th scope="col">数学领域</th><th scope="col">子领域</th></tr>
            </thead>
            <tbody>
              <tr><td>Plane Geometry（平面几何）</td><td>Length、Area、Angle、Analytic Geometry、Applied Geometry</td></tr>
              <tr><td>Solid Geometry（立体几何）</td><td>Length、Area、Volume</td></tr>
              <tr><td>Functions（函数）</td><td>Coordinate、Property、Expression、Applied Function</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mathverse-versions" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <ul class="benchmark-dataset-list" aria-label="MathVerse 的六种文本与视觉信息配置">
            <li>Text-dominant</li>
            <li>Text-lite</li>
            <li>Text-only</li>
            <li>Vision-intensive</li>
            <li>Vision-dominant</li>
            <li>Vision-only</li>
          </ul>
        </td>
      </tr>
      <tr id="mathverse-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Zhang et al. <em>MathVerse: Does Your Multi-modal LLM Truly See the Diagrams in Visual Math Problems?</em> arXiv:2403.14624, 2024.
          <a href="https://arxiv.org/abs/2403.14624">论文链接</a>。
          <p><b>知识范围：</b>聚焦高中阶段的平面几何、立体几何和函数问题，不涉及微积分、图论等高等院校高级学科知识。</p>
        </td>
      </tr>
      <tr id="mathverse-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mathverse-example.png' | relative_url }}" alt="MathVerse 样例图，展示同一道圆几何题在 Text Dominant、Text Lite、Text Only、Vision Intensive、Vision Dominant 和 Vision Only 六种配置中的呈现方式" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="we-math-citation" title="展开或收起引用与评测说明">We-Math (2024)</button></td>
        <td>知识驱动的数学推理</td>
        <td>面向视觉数学推理的<b>知识驱动</b>评测基准。将多步数学题拆解为单步子题。联合评估原题与子题的正确性，将表现划分为<b>知识不足、泛化不足、完全掌握和机械记忆</b>，区分基础知识缺失、知识组合困难及复杂题答对但子题答错等现象，而非仅关注最终答案正确率。</td>
        <td class="benchmark-count-cell">图像：6.3K<br>问题：6.5K</td>
        <td class="benchmark-metric-cell"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="we-math-performance" title="展开或收起五种 Qwen 模型在 We-Math 上的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="we-math-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/math-reasoning-qwen.liquid id="we-math-qwen-chart" builder="buildWeMathQwenOption" value_key="we_math" metric="We-Math Accuracy" aria_label="We-Math Accuracy（%）：Qwen-VL-Chat 32.93，Qwen2-VL-7B 42.18，Qwen2.5-VL-7B 54.43，Qwen3-VL-8B 66.09，Qwen3.5-9B 62.7。" %}
        </td>
      </tr>
      <tr id="we-math-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Qiao et al. <em>We-Math: Does Your Large Multimodal Model Achieve Human-like Mathematical Reasoning?</em> arXiv:2407.01284, 2024.
          <a href="https://arxiv.org/abs/2407.01284">论文链接</a> ·
          <a href="https://we-math.github.io/">项目主页</a>。
          <p><b>数据规模：</b>图像约 6.3K，问题 6,524 道；Testmini 包含 1,740 道题，其中单步题 1,215 道、两步题 360 道、三步题 165 道。</p>
          <p><b>评测指标：</b>Accuracy、IK / IG / CM / RM、Score_average（Strict / Loose）。通过原题与子题的回答情况识别不同推理问题：IK 表示知识不足，IG 表示泛化不足，CM 表示完全掌握，RM 表示机械记忆。</p>
          <p><b>评测设置：</b>Strict 要求原题及全部子题均正确才判为 CM；Loose 则允许原题正确且部分子题错误的情况归入 CM。</p>
          <p><b>知识概念增强（KCA）：</b>论文通过补充基础知识验证，KCA 能够缓解 IK，但对 IG 的改善有限。</p>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 5. 文本与图表理解

Text & Chart Understanding

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="文本、图表与示意图理解基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ai2d-citation" title="展开或收起引用">AI2D (2016)</button></td>
        <td>科学图表理解</td>
        <td>小学科学示意图的视觉问答基准，<b>采用四选一选择题</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="ai2d-examples" title="展开或收起AI2D样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：5.0K<br>问题：15K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="ai2d-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Kembhavi et al. <em>A Diagram Is Worth A Dozen Images.</em> CVPR, 2016. arXiv:1603.07396.
          <a href="https://arxiv.org/abs/1603.07396">论文链接</a>。
          <p><b>任务形式：</b>输入科学示意图与自然语言问题，输出四个候选选项中的正确答案。主要考察图表元素识别、实体关系理解与科学知识推理。</p>
          <p><b>数据规模：</b>包含 5,000+ 张科学示意图和 15,000+ 道问答题；其中训练集 4,000 张图像，测试集 1,000 张图像。</p>
        </td>
      </tr>
      <tr id="ai2d-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/ai2d-example.png' | relative_url }}" alt="AI2D 样例截图，展示青蛙生命周期示意图及模型选择答案" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="textvqa-citation" title="展开或收起引用">TextVQA (2019)</button></td>
        <td>场景文字问答</td>
        <td>自然场景中包含文字的图像问答基准，<b>回答开放式问题</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="textvqa-examples" title="展开或收起TextVQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：3.3K<br>问题：5.7K</td>
        <td class="benchmark-metric-cell">VQA Accuracy</td>
      </tr>
      <tr id="textvqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Singh et al. <em>Towards VQA Models That Can Read.</em> CVPR, 2019.
          <a href="https://openaccess.thecvf.com/content_CVPR_2019/papers/Singh_Towards_VQA_Models_That_Can_Read_CVPR_2019_paper.pdf">论文链接</a> ·
          <a href="https://textvqa.org/">数据集主页</a>。
          <p>规模按 TextVQA 0.5.1 测试集统计。</p>
        </td>
      </tr>
      <tr id="textvqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/textvqa-example.png' | relative_url }}" alt="TextVQA 样例截图，询问彩色蜡笔的品牌，答案为 Crayola" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mtvqa-citation" title="展开或收起引用">MTVQA (2024)</button></td>
        <td>多语言文字问答</td>
        <td><b>多语言</b>视觉问答基准，涵盖文档和自然场景中的<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mtvqa-image-types" title="展开或收起文本密集型图像类型">文本密集型图像</button>，覆盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mtvqa-languages" title="展开或收起9种语言">9 种语言</button>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mtvqa-examples" title="展开或收起MTVQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：2.1K<br>问题：6.8K</td>
        <td class="benchmark-metric-cell">Accuracy / ANLS</td>
      </tr>
      <tr id="mtvqa-image-types" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <ul class="benchmark-dataset-list" aria-label="MTVQA 涵盖的文本密集型图像">
            <li>菜单</li>
            <li>标识</li>
            <li>地图</li>
            <li>账单</li>
            <li>PPT</li>
            <li>研究论文</li>
          </ul>
        </td>
      </tr>
      <tr id="mtvqa-languages" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <ul class="benchmark-dataset-list" aria-label="MTVQA 支持的9种语言">
            <li>阿拉伯语</li>
            <li>韩语</li>
            <li>日语</li>
            <li>泰语</li>
            <li>越南语</li>
            <li>俄语</li>
            <li>法语</li>
            <li>德语</li>
            <li>意大利语</li>
          </ul>
        </td>
      </tr>
      <tr id="mtvqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Tang et al. <em>MTVQA: Benchmarking Multilingual Text-Centric Visual Question Answering.</em> arXiv:2405.11985, 2024.
          <a href="https://arxiv.org/abs/2405.11985">论文链接</a>。
        </td>
      </tr>
      <tr id="mtvqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mtvqa-example.png' | relative_url }}" alt="MTVQA 样例截图，展示阿拉伯语、俄语、泰语和越南语的文本密集图像问答" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ocr-vqa-citation" title="展开或收起引用">OCR-VQA (2019)</button></td>
        <td>书籍封面文字问答</td>
        <td>书籍封面的<b>文字驱动视觉问答</b>基准，<b>回答开放式问题</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="ocr-vqa-examples" title="展开或收起OCR-VQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：21K<br>问题：100K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="ocr-vqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Mishra et al. <em>OCR-VQA: Visual Question Answering by Reading Text in Images.</em> ICDAR, 2019.
          <a href="https://ieeexplore.ieee.org/document/8978122">论文链接</a> ·
          <a href="https://ocr-vqa.github.io/">数据集主页</a>。
          <p><b>数据集构成：</b>OCR-VQA-200K 包含 207,572 张书籍封面图像和 1,002,146 个问答对，平均每张图像对应 4.83 个问题；包含 117,378 位作者、203,471 个书名、32 种图书类别和 320,794 个不同答案。Train / Val / Test 按 80% / 10% / 10% 划分，测试集约 100K 个问答对。</p>
          <p><b>问题类型：</b>Book Title（书名）、Author Name（作者）、Book Genre（类别）、Year（出版年份）和 Edition（版本）。书名、作者和类别是主要任务；年份与版本仅在部分封面中出现。问题基于模板生成，并经人工改写以增加表达多样性。</p>
          <p><b>评测指标：</b>Accuracy，即预测正确的问题占比。论文报告的最佳基线模型 BLOCK+CNN+W2V 整体准确率为 48.3%；二分类问题为 58.2%，书籍类别识别为 22.0%，作者识别为 42.9%。</p>
        </td>
      </tr>
      <tr id="ocr-vqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/ocr-vqa-example.png' | relative_url }}" alt="OCR-VQA 样例截图，识别书籍封面并回答书名、作者和类别" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ocrbench-citation" title="展开或收起引用">OCRBench (2023)</button></td>
        <td>综合 OCR 能力</td>
        <td>综合 OCR 评测基准，涵盖 5 大任务：文字识别、场景文字问答、文档问答、关键信息抽取和手写数学公式识别。</td>
        <td class="benchmark-count-cell">样本：1.0K</td>
        <td class="benchmark-metric-cell">Score（满分 1,000）</td>
      </tr>
      <tr id="ocrbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Liu et al. <em>OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models.</em> arXiv:2305.07895, 2023.
          <a href="https://arxiv.org/abs/2305.07895">论文链接</a> ·
          <a href="https://github.com/Yuliang-Liu/MultimodalOCR">官方仓库</a>。
          <p><b>数据集构成：</b>共 1,000 个经人工筛选和校正的问答样本：文字识别 300 个、场景文字问答 200 个、文档问答 200 个、关键信息抽取 200 个、手写数学公式识别 100 个。文字识别覆盖常规、不规则、艺术字、手写、数字串和非语义文本；非语义文本通过打乱单词中字母顺序构造，以检验模型是否真正识别字符。</p>
          <p><b>评测指标：</b>采用统一的 GT-in-output 判定，模型回答包含 Ground Truth 即算正确；五大任务的正确样本数相加得到 Score，满分 1,000。考虑到模型回答常包含解释，论文未直接沿用原始任务的 Exact Match 或 ANLS；同时过滤短答案样本，并人工核验、修正答案及补充多答案。关键信息抽取任务还使用专门提示词，要求模型直接依据图中文字回答。</p>
          <p><b>评测特点：</b>重点考察非语义字符、模糊图像、多语言文字、手写文本及数学公式。论文报告多模态大模型在非语义文本上的平均表现较语义文本下降 57.0%，传统场景文字识别 SOTA 方法约下降 4.6%；模型在手写文本、中文识别和手写数学公式方面仍有不足，文档问答和关键信息抽取也对图像分辨率要求较高。</p>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="docvqa-citation" title="展开或收起引用">DocVQA (2021)</button></td>
        <td>文档问答</td>
        <td>真实文档图像的<b>文档视觉问答</b>基准，图像来自<b>工业文献档案库</b>，覆盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="docvqa-industries" title="展开或收起5个行业">5 个行业</button>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="docvqa-examples" title="展开或收起DocVQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：1.3K<br>问题：5.2K</td>
        <td class="benchmark-metric-cell">ANLS / Accuracy</td>
      </tr>
      <tr id="docvqa-industries" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p>工业文献档案库覆盖以下 5 个行业：</p>
          <ul class="benchmark-dataset-list">
            <li>Tobacco：烟草</li>
            <li>Food：食品</li>
            <li>Drug：药品</li>
            <li>Fossil Fuel：化石燃料</li>
            <li>Chemical：化工</li>
          </ul>
        </td>
      </tr>
      <tr id="docvqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Mathew et al. <em>DocVQA: A Dataset for VQA on Document Images.</em> WACV, 2021.
          <a href="https://arxiv.org/abs/2007.00398">论文链接</a>。
          <p><b>数据规模：</b>测试集 5,188 个问题、1,287 张图像；完整数据集 50,000 个问题、12,767 张图像。数据划分：Train / Val / Test = 80% / 10% / 10%。</p>
          <p><b>ANLS（Average Normalized Levenshtein Similarity）：</b>基于编辑距离计算预测答案与标准答案的相似度，降低 OCR 拼写错误等细微差异带来的惩罚。</p>
          <p><b>Accuracy：</b>预测答案与任意一个 Ground Truth 完全匹配的比例。</p>
        </td>
      </tr>
      <tr id="docvqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/docvqa-example.png' | relative_url }}" alt="DocVQA 样例截图，询问信件上的邮政编码、日期和公司地址" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="chartqa-citation" title="展开或收起引用">ChartQA (2022)</button></td>
        <td>图表问答</td>
        <td>真实世界图表的视觉问答基准，<b>回答开放式问题</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="chartqa-examples" title="展开或收起ChartQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：1.6K<br>问题：2.5K</td>
        <td class="benchmark-metric-cell">Relaxed Accuracy</td>
      </tr>
      <tr id="chartqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Masry et al. <em>ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning.</em> Findings of ACL, 2022.
          <a href="https://arxiv.org/abs/2203.10244">论文链接</a>。
          <p><b>数据集构成：</b>ChartQA-H 包含 9,608 个由人工编写的问答对；ChartQA-M 包含 23,111 个基于人工撰写图表摘要、由 T5 自动生成的问答对。全数据集共 20,882 张真实世界图表，来源包括 Statista、Pew Research、Our World in Data（OWID）和 OECD。</p>
          <p><b>问题类型：</b>Data Retrieval（13.0%）、Visual（10.7%）、Compositional（43.0%）、Visual &amp; Compositional（33.3%）。</p>
          <p><b>Relaxed Accuracy：</b>数值答案与标准答案的误差在 5% 以内即视为正确；非数值答案采用 Exact Match。</p>
          <p>ChartQA 不仅要求读取图表文本或数值，也考察结合视觉属性与底层数据进行组合推理，例如比较数据差异、计算平均值或寻找最大值。</p>
        </td>
      </tr>
      <tr id="chartqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/chartqa-example.png' | relative_url }}" alt="ChartQA 样例截图，询问巴西经济评价意见差异最大的年份及橙色折线峰值" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="charxiv-citation" title="展开或收起引用">CharXiv (2024)</button></td>
        <td>科研图表理解</td>
        <td>针对 ChartQA 等现有图表基准图表来源有限、视觉多样性不足的问题，从 arXiv 科研论文中收集真实复杂图表，构建 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="charxiv-tasks" title="展开或收起两类任务">描述和推理</button>两类任务。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="charxiv-examples" title="展开或收起CharXiv样例">[样例]</button></td>
        <td class="benchmark-count-cell">图表：2.3K<br>问题：11.6K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="charxiv-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="CharXiv 的两类任务">
            <caption>CharXiv 的两类任务</caption>
            <thead>
              <tr><th scope="col">任务</th><th scope="col">子类别</th><th scope="col">评测内容</th></tr>
            </thead>
            <tbody>
              <tr><th scope="rowgroup" rowspan="5">Descriptive</th><td>Information Extraction（信息提取）</td><td>识别标题、坐标轴标签及刻度值</td></tr>
              <tr><td>Enumeration（枚举）</td><td>提取图例标签、计算刻度间隔及色条数值</td></tr>
              <tr><td>Pattern Recognition（模式识别）</td><td>判断曲线交叉、数据趋势及子图布局</td></tr>
              <tr><td>Counting（计数）</td><td>统计曲线、图例标签及子图数量</td></tr>
              <tr><td>Compositionality（组合性）</td><td>统计多个坐标轴的刻度标签总数</td></tr>
              <tr><th scope="rowgroup" rowspan="4">Reasoning</th><td>Text-in-Chart</td><td>根据图表分析回答图中明确标注的文本信息</td></tr>
              <tr><td>Text-in-General</td><td>根据图表进行比较、判断与推理，输出文本答案</td></tr>
              <tr><td>Number-in-Chart</td><td>识别并推断图表中明确标注的数值</td></tr>
              <tr><td>Number-in-General</td><td>通过数值计算或估计得到数值答案</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="charxiv-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Wang et al. <em>CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs.</em> arXiv:2406.18521, 2024. <a href="https://arxiv.org/abs/2406.18521">论文链接</a>。
          <p><b>数据构建：</b>从 2020–2023 年 arXiv 论文的 8 个学科领域中人工筛选 2,323 张真实图表，覆盖复杂图表类型及多子图结构。每张图表包含 4 道描述性问题和 1 道人工编写或审核的推理问题；25% 的描述性问题不可回答。ChartQA 的图表仅来自 4 个网站，视觉风格相对有限。</p>
          <p><b>数据划分：</b>验证集与测试集分别包含 1,000 和 1,323 张图表，不提供训练集。</p>
          <p><b>评测方法：</b>采用开放式简短问答，由 GPT-4o 判断答案正确性并计算 Accuracy。论文报告 GPT-4o 在 Descriptive 和 Reasoning 上分别为 84.45% 和 47.10%，人类分别为 92.10% 和 80.50%。</p>
          <p><b>主要发现：</b>对已有基准进行问题改写或图表替换后，部分开源模型准确率下降最多 34.5 个百分点。基础图表感知是复杂推理的重要前提；当视觉信息提取不准确时，更长的 CoT 推理不一定改善表现。多子图理解、组合计数及不可回答问题判断仍具挑战。</p>
        </td>
      </tr>
      <tr id="charxiv-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/charxiv-example.png' | relative_url }}" alt="CharXiv 样例，展示科研论文中的多子图折线图、描述性问题与不可回答问题，以及关于图表趋势的推理问题" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="infographic-vqa-citation" title="展开或收起引用">InfoVQA (2022)</button></td>
        <td>信息图问答</td>
        <td>面向<b>信息图（Infographics）</b>的视觉问答基准，输入包含文本、图表、表格、地图等视觉元素的信息图像。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="infographic-vqa-examples" title="展开或收起InfoVQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：0.6K<br>问题：3.3K</td>
        <td class="benchmark-metric-cell">ANLS / Accuracy</td>
      </tr>
      <tr id="infographic-vqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Mathew et al. <em>InfographicVQA.</em> WACV, 2022.
          <a href="https://openaccess.thecvf.com/content/WACV2022/html/Mathew_InfographicVQA_WACV_2022_paper.html">论文链接</a>。
        </td>
      </tr>
      <tr id="infographic-vqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/infovqa-example.png' | relative_url }}" alt="InfoVQA 样例截图，展示加拿大邮政与亚马逊配送员工人数和媒体覆盖地图，以及三个基于信息图的问答" loading="lazy">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 6. 高分辨率视觉理解

High-Resolution Visual Understanding

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="高分辨率视觉理解基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mme-realworld-citation" title="展开或收起引用">MME-RealWorld (2025)</button></td>
        <td>高分辨率真实场景理解</td>
        <td>面向真实世界复杂场景的<b>高分辨率多模态理解</b>基准，重点考察细粒度视觉感知与复杂场景推理，覆盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mme-realworld-domains" title="展开或收起5大领域与评测任务">5 大领域与 43 个子任务</button>。图像平均分辨率约为 <b>2000×1500（接近 2K）</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mme-realworld-examples" title="展开或收起MME-RealWorld样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：13.4K<br>问题：29.4K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="mme-realworld-domains" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table mme-realworld-domains-table" aria-label="MME-RealWorld 的五大领域与评测任务">
            <thead>
              <tr><th scope="col">领域</th><th scope="col">Perception（感知）</th><th scope="col">Reasoning（推理）</th></tr>
            </thead>
            <tbody>
              <tr><td>OCR in the Wild（真实场景文字识别）</td><td>联系信息、身份信息、商品广告、标识文字、书籍地图及海报识别</td><td>场景理解、人物角色理解</td></tr>
              <tr><td>Remote Sensing（遥感）</td><td>物体计数、颜色识别、空间关系理解</td><td>—</td></tr>
              <tr><td>Diagram and Table（图表与表格）</td><td>表格信息提取、图表信息提取</td><td>表格推理、图表推理</td></tr>
              <tr><td>Autonomous Driving（自动驾驶）</td><td>物体识别、属性识别、物体计数</td><td>意图预测、交互关系理解、驾驶员注意力理解</td></tr>
              <tr><td>Monitoring（视频监控）</td><td>物体计数、位置识别、属性识别</td><td>多物体数量计算、意图推理、属性推理</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mme-realworld-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Zhang et al. <em>MME-RealWorld: Could Your Multimodal LLM Challenge High-Resolution Real-World Scenarios that are Difficult for Humans?</em> ICLR, 2025. arXiv:2408.13257.
          <a href="https://arxiv.org/abs/2408.13257">论文链接</a>。
          <p><b>数据构建：</b>从超过 300K 张公开数据集及互联网图像中筛选出 13,366 张高质量图像，由 25 名专业标注人员和 7 名多模态模型领域专家参与构建与审核。每题为五选一，选项 E 表示图像中不存在相关对象或信息。</p>
          <p><b>评测指标：</b>Accuracy。Avg 按各子任务样本数加权平均；Avg-C 为各子任务准确率的非加权平均。论文另提供中文版本 MME-RealWorld-CN，包含 5,917 个问答对。</p>
        </td>
      </tr>
      <tr id="mme-realworld-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mme-realworld-example.png' | relative_url }}" alt="MME-RealWorld 样例截图，展示真实场景文字识别与遥感图像问答" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="vstar-bench-citation" title="展开或收起引用">V* Bench (2024)</button></td>
        <td>高分辨率视觉搜索</td>
        <td>面向约 2K 高分辨率图像的<b>细粒度视觉搜索与定位</b>基准，包含属性识别和空间关系推理两类任务，要求定位目标并识别其属性或与其他物体的相对位置。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="vstar-bench-examples" title="展开或收起 V* Bench 样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：0.2K<br>问题：0.2K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="vstar-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Wu and Xie. <em>V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs.</em> CVPR, 2024.
          <p><b>数据与任务：</b>从 SA-1B 筛选 191 张高分辨率图像，平均分辨率约 2K。Attribute Recognition 共 115 道，识别指定物体的颜色、材质等属性；Spatial Relationship Reasoning 共 76 道，判断两个物体的相对空间位置。</p>
          <p><b>评测方式：</b>多项选择题；开放式问题设 4 个选项，二分类问题设 2 个选项，以 Accuracy 评估。</p>
        </td>
      </tr>
      <tr id="vstar-bench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/vstar-bench-example.png' | relative_url }}" alt="V* Bench 样例：在玩具堆的高分辨率图像中定位猩猩，并判断它拿着什么乐器" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="hr-bench-citation" title="展开或收起引用">HR-Bench (2025)</button></td>
        <td>超高分辨率细粒度感知</td>
        <td>评估多模态大模型在<b>超高分辨率图像</b>中的细粒度感知能力，提供 4K 和 8K 设置，包含单实例细粒度感知（FSP）与跨实例细粒度感知（FCP）。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="hr-bench-examples" title="展开或收起 HR-Bench 样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：0.2K<br>问题：0.2K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="hr-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Wang et al. <em>Divide, Conquer and Combine: A Training-Free Framework for High-Resolution Image Perception in Multimodal Large Language Models.</em> AAAI, 2025.
          <p><b>数据与任务：</b>200 张来自 DIV8K 和互联网的 8K 图像，人工标注问题与答案。FSP 共 100 道，识别单个物体的颜色、材质等属性；FCP 共 100 道，判断多个物体间的相对位置。另提供 HR-Bench 4K 版本，通过标注目标位置并裁剪原始 8K 图像生成。</p>
          <p><b>评测方式：</b>多项选择题采用 Cyclic Permutation 循环移位选项顺序，以降低选项顺序对模型表现的影响，最终以 Accuracy 衡量性能。</p>
        </td>
      </tr>
      <tr id="hr-bench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/hr-bench-example.png' | relative_url }}" alt="HR-Bench 样例：高分辨率迪士尼城堡场景中，放大定位雨伞并询问其颜色" loading="lazy">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 7. 传统视觉问答与图像描述生成

Classic VQA & Image Captioning

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="传统视觉问答与图像描述生成基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="vqav2-citation" title="展开或收起引用">VQAv2 (2017)</button></td>
        <td>通用视觉问答</td>
        <td>通用开放式视觉问答基准，给定图像和自然语言问题，要求模型结合视觉信息、语言理解与常识知识生成答案。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="vqav2-examples" title="展开或收起VQAv2样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：81K<br>问题：448K</td>
        <td class="benchmark-metric-cell">VQA Accuracy</td>
      </tr>
      <tr id="vqav2-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Goyal et al. <em>Making the V in VQA Matter: Elevating the Role of Image Understanding in Visual Question Answering.</em> CVPR, 2017.
          <a href="https://openaccess.thecvf.com/content_cvpr_2017/papers/Goyal_Making_the_V_in_CVPR_2017_paper.pdf">论文链接</a> ·
          <a href="https://visualqa.org/download.html">数据集主页</a>。
          <p><b>数据集构成：</b>VQAv2.0 完整数据集包含 204,721 张 COCO 图像、1,105,904 个问题和 11,059,040 个人工标注答案。训练集包含 443,757 个问题，验证集包含 214,354 个问题，测试集包含 447,793 个问题。</p>
        </td>
      </tr>
      <tr id="vqav2-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/vqav2-example.png' | relative_url }}" alt="VQAv2 样例截图，展示关于戴眼镜的人、孩子位置、雨伞方向和床上儿童数量的问答" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="vizwiz-citation" title="展开或收起引用">VizWiz (2018)</button></td>
        <td>视障场景视觉问答</td>
        <td>面向视障人士的真实场景视觉问答基准，由视障用户使用手机拍摄图片并口述问题。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="vizwiz-examples" title="展开或收起VizWiz样例">[样例]</button></td>
        <td class="benchmark-count-cell">问题：31K</td>
        <td class="benchmark-metric-cell">VQA Accuracy 等 </td>
      </tr>
      <tr id="vizwiz-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Gurari et al. <em>VizWiz Grand Challenge: Answering Visual Questions from Blind People.</em> CVPR, 2018.
          <a href="https://arxiv.org/abs/1802.08218">论文链接</a>。
        </td>
      </tr>
      <tr id="vizwiz-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/vizwiz-example.png' | relative_url }}" alt="VizWiz 样例截图，展示视障用户询问化妆品是否含防晒成分以及识别十欧元纸币" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="gqa-citation" title="展开或收起引用">GQA (2019)</button></td>
        <td>组合式视觉推理</td>
        <td>基于 Visual Genome 场景图自动生成的<b>组合式视觉问答</b>数据集，通过遍历物体、属性及关系构造多样化问题。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="gqa-examples" title="展开或收起GQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：113K<br>问题：23M</td>
        <td class="benchmark-metric-cell">Accuracy </td>
      </tr>
      <tr id="gqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Hudson et al. <em>GQA: A New Dataset for Real-World Visual Reasoning and Compositional Question Answering.</em> CVPR, 2019.
          <a href="https://arxiv.org/abs/1902.09506">论文链接</a>。
        </td>
      </tr>
      <tr id="gqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/gqa-example.png' | relative_url }}" alt="GQA 样例截图，展示两张场景图及关于物体属性、位置、颜色和关系的组合式问题" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="okvqa-citation" title="展开或收起引用">OK-VQA (2019)</button></td>
        <td>外部知识视觉问答</td>
        <td>面向<b>外部知识(Outside Knowledge VQA)</b>的视觉问答基准，要求模型结合图像内容与外部世界知识回答问题。涵盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="okvqa-categories" title="展开或收起10类知识领域">10 类知识领域</button>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="okvqa-examples" title="展开或收起OK-VQA样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：14K<br>问题：14K</td>
        <td class="benchmark-metric-cell">VQA Accuracy</td>
      </tr>
      <tr id="okvqa-categories" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table okvqa-categories-table" aria-label="OK-VQA 的 10 类知识领域">
            <caption>OK-VQA 的 10 类知识领域</caption>
            <thead>
              <tr>
                <th scope="col">序号</th>
                <th scope="col">英文类别</th>
                <th scope="col">中文含义</th>
              </tr>
            </thead>
            <tbody>
              <tr><th scope="row">1</th><td>Vehicles and Transportation</td><td>交通工具与运输</td></tr>
              <tr><th scope="row">2</th><td>Brands, Companies and Products</td><td>品牌、公司与产品</td></tr>
              <tr><th scope="row">3</th><td>Objects, Materials and Clothing</td><td>物体、材料与服装</td></tr>
              <tr><th scope="row">4</th><td>Sports and Recreation</td><td>体育与休闲活动</td></tr>
              <tr><th scope="row">5</th><td>Cooking and Food</td><td>烹饪与食物</td></tr>
              <tr><th scope="row">6</th><td>Geography, History, Language and Culture</td><td>地理、历史、语言与文化</td></tr>
              <tr><th scope="row">7</th><td>People and Everyday Life</td><td>人物与日常生活</td></tr>
              <tr><th scope="row">8</th><td>Plants and Animals</td><td>植物与动物</td></tr>
              <tr><th scope="row">9</th><td>Science and Technology</td><td>科学与技术</td></tr>
              <tr><th scope="row">10</th><td>Weather and Climate</td><td>天气与气候</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="okvqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Marino et al. <em>OK-VQA: A Visual Question Answering Benchmark Requiring External Knowledge.</em> CVPR, 2019.
          <a href="https://arxiv.org/abs/1906.00067">arXiv:1906.00067</a>。
        </td>
      </tr>
      <tr id="okvqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/okvqa-example.png' | relative_url }}" alt="OK-VQA 样例截图，询问图中教堂最常在星期几开放，答案为 Sunday" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="flickr30k-citation" title="展开或收起引用">Flickr30K (2014)</button></td>
        <td>图像描述生成</td>
        <td>经典<b>图像描述生成（Image Captioning）</b>基准，包含日常生活、人物活动和自然场景等图像。每张图像由 5 名不同标注者独立撰写英文描述。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="flickr30k-examples" title="展开或收起Flickr30K样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：32K<br>描述：159K</td>
        <td class="benchmark-metric-cell"> CIDEr等</td>
      </tr>
      <tr id="flickr30k-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Young et al. <em>From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions.</em> TACL, 2014.
          <a href="https://aclanthology.org/Q14-1006/">论文链接</a>。
        </td>
      </tr>
      <tr id="flickr30k-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/flickr30k-example.png' | relative_url }}" alt="Flickr30K 样例截图，展示两张日常场景图片及每张图片对应的五条英文描述" loading="lazy">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 8. 视觉定位与计数

Visual Grounding & Counting

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="视觉定位与计数基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="countbench-citation" title="展开或收起引用">CountBench (2023)</button></td>
        <td>物体计数</td>
        <td>面向真实场景图像的<b>物体计数</b>基准，评估模型根据文本描述判断图像中指定类别的物体数量，数量范围为 2–10。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="countbench-examples" title="展开或收起 CountBench 样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：0.5K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="countbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <em>Teaching CLIP to Count to Ten.</em> ICCV, 2023.
          <p><b>数据集构成：</b>从 LAION-400M 图文数据集中自动筛选，并经人工验证，共包含 540 张图像及对应文本描述。物体数量从 2 到 10，每种数量各有 60 张图像，确保指定物体数量与文本描述一致。</p>
          <p><b>评测方式：</b>采用 Zero-shot Counting Classification。将每张图像的原始描述分别替换为数量 2–10，生成 9 个候选描述；计算图像与各描述的相似度，以最高相似度对应的数量作为预测，并以 Accuracy 评估。</p>
        </td>
      </tr>
      <tr id="countbench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/countbench-example.png' | relative_url }}" alt="CountBench 样例截图，展示从两只斑马到十朵圣诞花的不同数量图像与文本描述" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="tallyqa-citation" title="展开或收起引用">TallyQA (2018)</button></td>
        <td>复杂计数问答</td>
        <td>面向真实场景图像的<b>视觉计数问答</b>基准，区分简单计数和复杂计数：简单计数考察物体检测与数量统计；复杂计数还需结合物体属性、动作或空间关系筛选目标，例如统计正在吃东西的狗或坐着的长颈鹿。答案数量范围为 0–15。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="tallyqa-examples" title="展开或收起 TallyQA 样例">[样例]</button></td>
        <td class="benchmark-count-cell">问题：287.9K</td>
        <td class="benchmark-metric-cell">Accuracy / RMSE</td>
      </tr>
      <tr id="tallyqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Acharya et al. <em>TallyQA: Answering Complex Counting Questions.</em> arXiv:1810.12440, 2018.
          <a href="https://arxiv.org/abs/1810.12440">论文链接</a>。
          <p><b>数据集构成：</b>共包含 287,907 个问答对，其中简单计数问题 211,430 个，复杂计数问题 76,477 个。图像来自 COCO 和 Visual Genome；训练集使用两个数据集的图像，测试集仅使用 Visual Genome 图像，答案为 0–15 的整数。</p>
          <p><b>数据划分：</b>Train、Test-Simple 和 Test-Complex 分别包含 249,318、22,991 和 15,598 个问题。Train 中有 3,902 个新构建的人工标注问题和 245,416 个从其他数据集导入的问题；Test-Simple 全部来自导入数据集，Test-Complex 全部由 AMT 人工构建并经过人工审核。</p>
          <p><b>评测指标：</b>Accuracy 统计预测数量与标准答案完全一致的比例；RMSE（Root Mean Squared Error）衡量预测数量与真实数量之间的均方根误差。</p>
        </td>
      </tr>
      <tr id="tallyqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/tallyqa-example.png' | relative_url }}" alt="TallyQA 样例：问题询问有多少只长颈鹿坐着，图中以半透明区域标出目标长颈鹿" loading="lazy">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="refcoco-citation" title="展开或收起引用">RefCOCO (2016)</button></td>
        <td>指代表达理解</td>
        <td>基于 MS COCO 的<b>视觉指代表达理解</b>基准，给定图像和自然语言描述，要求定位对应的目标物体；允许使用空间位置描述。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="refcoco-examples" title="展开或收起RefCOCO样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：20K<br>描述：142K</td>
        <td class="benchmark-metric-cell">Acc@0.5</td>
      </tr>
      <tr id="refcoco-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Yu et al. <em>Modeling Context in Referring Expressions.</em> ECCV, 2016.
          <a href="https://arxiv.org/abs/1608.00272">论文链接</a>。
          <p><b>任务形式：</b>输入图像和自然语言指代表达（Referring Expression），输出目标物体的 Bounding Box，考察视觉属性识别、空间关系理解与细粒度定位。</p>
          <p><b>数据划分：</b>RefCOCO 和 RefCOCO+ 使用 Train / Val / TestA / TestB 划分；TestA 含多个人物实例的图像，TestB 含多个非人物物体实例的图像。</p>
          <p><b>Acc@0.5：</b>预测框与 Ground Truth 的 IoU 大于 0.5 时计为正确，统计定位准确率。</p>
        </td>
      </tr>
      <tr id="refcoco-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/refcoco-series-example.png' | relative_url }}" alt="RefCOCO、RefCOCO+ 和 RefCOCOg 样例截图，展示长颈鹿目标及不同指代表达">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="refcocoplus-citation" title="展开或收起引用">RefCOCO+ (2016)</button></td>
        <td>依赖外观的指代定位</td>
        <td>在 RefCOCO 基础上禁止使用 left、right 等<b>绝对位置词</b>，要求模型更多依赖物体外观属性进行目标定位。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="refcocoplus-examples" title="展开或收起RefCOCO+样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：20K<br>描述：142K</td>
        <td class="benchmark-metric-cell">Acc@0.5</td>
      </tr>
      <tr id="refcocoplus-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Yu et al. <em>Modeling Context in Referring Expressions.</em> ECCV, 2016.
          <a href="https://arxiv.org/abs/1608.00272">论文链接</a>。
          <p><b>数据划分与指标：</b>采用 Train / Val / TestA / TestB 划分，TestA 含多个人物实例图像，TestB 含多个非人物物体实例图像。Acc@0.5 以预测框与 Ground Truth 的 IoU 是否大于 0.5 判断定位正确。</p>
        </td>
      </tr>
      <tr id="refcocoplus-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/refcoco-series-example.png' | relative_url }}" alt="RefCOCO、RefCOCO+ 和 RefCOCOg 样例截图，展示长颈鹿目标及不同指代表达">
          </div>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="refcocog-citation" title="展开或收起引用">RefCOCOg (2016)</button></td>
        <td>复杂指代表达理解</td>
        <td>基于 MS COCO 的视觉指代表达理解基准，采用非交互式众包标注，表达通常更长、更复杂，强调<b>细粒度语义理解</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="refcocog-examples" title="展开或收起RefCOCOg样例">[样例]</button></td>
        <td class="benchmark-count-cell">图像：26K<br>描述：95K</td>
        <td class="benchmark-metric-cell">Acc@0.5</td>
      </tr>
      <tr id="refcocog-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Mao et al. <em>Generation and Comprehension of Unambiguous Object Descriptions.</em> CVPR, 2016.
          <a href="https://openaccess.thecvf.com/content_cvpr_2016/html/Mao_Generation_and_Comprehension_CVPR_2016_paper.html">论文链接</a>。
          <p><b>数据划分：</b>提供 Google 和 UMD 两种划分，分别按物体实例和图像划分。Acc@0.5 以预测框与 Ground Truth 的 IoU 是否大于 0.5 判断定位正确。</p>
        </td>
      </tr>
      <tr id="refcocog-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/refcoco-series-example.png' | relative_url }}" alt="RefCOCO、RefCOCO+ 和 RefCOCOg 样例截图，展示长颈鹿目标及不同指代表达">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 9. 多模态指令遵循

Multimodal Instruction Following

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="多模态指令遵循基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mia-bench-citation" title="展开或收起引用与详细信息">MIA-Bench (2025)</button></td>
        <td>多模态指令遵循</td>
        <td>MIA（<b>Multimodal Instruction Adherence</b>，多模态指令遵循）基准，重点考察模型理解图像时精确执行多层次组合指令的能力，涵盖描述内容、文本长度、提及要求、文体、语法、数学、视角和 OCR 等 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mia-bench-categories" title="展开或收起8类子指令">8 类子指令</button>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mia-bench-examples" title="展开或收起MIA-Bench样例指令">[样例]</button></td>
        <td class="benchmark-count-cell">图像-Prompt 对：400</td>
        <td class="benchmark-metric-cell">Meta-Avg（0–100）</td>
      </tr>
      <tr id="mia-bench-categories" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="MIA-Bench 的八类子指令">
            <thead>
              <tr><th scope="col">子指令类别</th><th scope="col">中文名称</th><th scope="col">评测内容</th></tr>
            </thead>
            <tbody>
              <tr><td>Description</td><td>内容描述</td><td>根据要求描述图像中的特定对象、场景或细节</td></tr>
              <tr><td>Length Limit</td><td>长度限制</td><td>按指定句数、词数或文本长度生成回答</td></tr>
              <tr><td>Mention</td><td>内容提及</td><td>按要求提及或避免提及特定对象、实体或信息</td></tr>
              <tr><td>Genre</td><td>文体要求</td><td>按指定文体生成内容，如诗歌、叙事或双关语</td></tr>
              <tr><td>Grammar</td><td>语法要求</td><td>遵循指定语法规则，如时态、大小写及数字格式</td></tr>
              <tr><td>Math</td><td>数学要求</td><td>根据图像中的数学问题、图表或解答进行计算与推理</td></tr>
              <tr><td>Perspective</td><td>视角要求</td><td>从指定人物或物体的视角观察和描述，理解可见范围与空间关系</td></tr>
              <tr><td>OCR</td><td>文字识别</td><td>读取并理解菜单、票据、标识等文本密集图像中的文字</td></tr>
            </tbody>
          </table>
        </td>
      </tr>
      <tr id="mia-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Qian et al. <em>MIA-Bench: Towards Better Instruction Following Evaluation of Multimodal LLMs.</em> ICLR, 2025. arXiv:2407.01509. <a href="https://arxiv.org/abs/2407.01509">论文链接</a> · <a href="https://github.com/apple/ml-mia-bench">官方仓库</a>。
          <p><b>数据构建：</b>包含 400 组图像与指令对，图像来自 COCO 2017 Validation Set、SBU、TextVQA 和 Flickr，涵盖动物、食物、地标、体育、艺术、风景及文本等内容。每条 Prompt 由人工编写，并按 Basic、Intermediate、Advanced、Creative 和 Complex 五种难度组织。构建时要求指令可回答、不泄露答案，且必须依赖图像信息。</p>
          <p><b>评测方法：</b>由 GPT-4o 担任 Judge，将复杂指令拆解为多个子指令，按各项要求及其权重评分；单条样本满分 10 分。对 400 条样本得分取平均后除以 10，得到百分制 Meta-Avg。包含多个子指令时，Description 通常权重更高。</p>
          <p><b>主要结果：</b>论文评测 29 个多模态大模型，GPT-4o 得分最高，为 88.58。实验显示，模型在传统多模态基准上的表现与复杂指令遵循能力并不完全一致。</p>
          <p><b>指令遵循能力增强：</b>作者构建 5,000 组图像-Prompt 训练数据（DIT），使用 GPT-4V 生成回答并经人工抽检。在 LLaVA-NeXT-13B 上进行 1 epoch SFT 后，MIA-Bench 得分由 69.16 提升至 78.85；加入 LLaVA-Instruct150K 混合训练后为 78.90，其他部分多模态基准上则出现轻微性能下降。</p>
        </td>
      </tr>
      <tr id="mia-bench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <div class="benchmark-examples-panel">
            <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mia-bench-example.png' | relative_url }}" alt="MIA-Bench 样例：左侧为多只狗的图像，右侧指令要求从中间角色的第一人称视角，用两句话叙述并遵循指定文体、季节提及和时态要求" loading="lazy">
          </div>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
## 10. 视频理解

Video Understanding

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="长视频理解基准">
    <colgroup>
      <col style="width: 15%">
      <col style="width: 14%">
      <col style="width: 47%">
      <col style="width: 12%">
      <col style="width: 12%">
    </colgroup>
    <thead>
      <tr>
        <th scope="col">名称</th>
        <th scope="col">核心能力</th>
        <th scope="col">简介</th>
        <th scope="col">规模</th>
        <th scope="col">评测指标</th>
      </tr>
    </thead>
    <tbody>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="lvbench-citation" title="展开或收起引用与详细信息">LVBench (2025)</button></td>
        <td>极长视频理解</td>
        <td>面向极长视频理解的综合评测基准，要求模型理解数十分钟至数小时的视频内容，涵盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="lvbench-capabilities" title="展开或收起六大核心能力">六大核心能力</button>。通过长时间跨度的视频和人工标注的问答对，评估模型的长期记忆、跨事件关联与时序推理能力。</td>
        <td class="benchmark-count-cell">视频：0.1K（117 小时）<br>问题：1.5K</td>
        <td class="benchmark-metric-cell">Accuracy</td>
      </tr>
      <tr id="lvbench-capabilities" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <table class="benchmark-subtask-table" aria-label="LVBench 的六大核心能力">
            <thead>
              <tr><th scope="col">核心能力</th><th scope="col">英文名称</th><th scope="col">评测内容</th><th scope="col">占比</th></tr>
            </thead>
            <tbody>
              <tr><td>时间定位</td><td>Temporal Grounding (TG)</td><td>定位视频中的特定事件，识别事件发生时间、持续时长及先后顺序</td><td>14.2%</td></tr>
              <tr><td>视频总结</td><td>Summarization (Sum)</td><td>综合整个视频的信息，概括主要事件、关键发展及核心主题</td><td>3.7%</td></tr>
              <tr><td>复杂推理</td><td>Reasoning (Rea)</td><td>理解事件之间的因果关系，分析人物情绪、行为意图并预测后续发展</td><td>12.9%</td></tr>
              <tr><td>实体识别</td><td>Entity Recognition (ER)</td><td>识别并追踪视频中的人物、物体和地点，理解实体之间的关系及行为</td><td>43.6%</td></tr>
              <tr><td>事件理解</td><td>Event Understanding (EU)</td><td>理解视频类型、识别重要事件及场景转换，把握长视频的整体结构</td><td>41.9%</td></tr>
              <tr><td>关键信息检索</td><td>Key Information Retrieval (KIR)</td><td>提取和理解视频中的文字、数字及其他精确信息</td><td>18.7%</td></tr>
            </tbody>
          </table>
          <p>一个问题可以组合考察多项能力，因此各项占比并非互斥分布。</p>
        </td>
      </tr>
      <tr id="lvbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/lvbench-details.liquid %}
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mlvu-citation" title="展开或收起引用与详细信息">MLVU (2025)</button></td>
        <td>多任务长视频理解</td>
        <td>多任务长视频理解基准，覆盖全局视频理解、局部线索定位及多片段动作排序与计数，系统评估 MLLM 在不同视频类型和时长下的理解能力。</td>
        <td class="benchmark-count-cell">视频：1.7K<br>问题：3.1K<br>平均时长：930 秒</td>
        <td class="benchmark-metric-cell">M-Avg / G-Avg</td>
      </tr>
      <tr id="mlvu-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/mlvu-details.liquid %}
        </td>
      </tr>
    </tbody>
  </table>
</div>

<script src="{{ '/assets/js/benchmark-citations.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/benchmark-toc.js' | relative_url }}" defer></script>
<script>
  window.buildMMEQwenScoreOption = (
    {% include charts/mme-qwen-score.chart.js %}
  );
  window.buildMMBenchQwenOption = (
    {% include charts/mmbench-qwen.chart.js %}
  );
  window.buildMMTBenchQwenOption = (
    {% include charts/mmt-bench-qwen.chart.js %}
  );
  window.buildSeedBenchQwenOption = (
    {% include charts/seed-bench-qwen.chart.js %}
  );
  window.buildMuirBenchQwenOption = (
    {% include charts/muirbench-qwen.chart.js %}
  );
  window.buildBlinkQwenOption = (
    {% include charts/blink-qwen.chart.js %}
  );
  window.buildSimpleVQAOptions = (
    {% include charts/simplevqa-qwen.chart.js %}
  );
  window.buildSimpleVQACorrectOption = window.buildSimpleVQAOptions.correct;
  window.buildSimpleVQAFScoreOption = window.buildSimpleVQAOptions.fscore;
  window.buildHallucinationOptions = (
    {% include charts/hallucination-qwen.chart.js %}
  );
  Object.keys(window.buildHallucinationOptions).forEach(function (key) {
    window["buildHallucination_" + key] = window.buildHallucinationOptions[key];
  });
  window.buildMMMUQwenOption = (
    {% include charts/mmmu-qwen.chart.js %}
  ).mmmu;
  window.buildMMMUProQwenOption = (
    {% include charts/mmmu-qwen.chart.js %}
  ).mmmuPro;
  window.buildMathReasoningQwenOptions = (
    {% include charts/math-reasoning-qwen.chart.js %}
  );
  window.buildMathVistaQwenOption = window.buildMathReasoningQwenOptions.mathvista;
  window.buildMathVisionQwenOption = window.buildMathReasoningQwenOptions.mathVision;
  window.buildMathVerseQwenOption = window.buildMathReasoningQwenOptions.mathverse;
  window.buildWeMathQwenOption = window.buildMathReasoningQwenOptions.weMath;
  window.buildRealWorldQAOption = (
    {% include charts/realworldqa-qwen.chart.js %}
  );
  window.buildScienceQAOption = (
    {% include charts/scienceqa-qwen.chart.js %}
  );
  window.buildMMStarOption = (
    {% include charts/mmstar-qwen.chart.js %}
  );
</script>
<script src="{{ '/assets/js/benchmark-overlap-chart.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/benchmark-performance.js' | relative_url }}" defer></script>
