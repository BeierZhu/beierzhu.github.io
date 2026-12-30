---
layout: post
title: "大模型测评（三）：音频与全模态基准"
date: 2026-11-16
date_locale: zh
permalink: /blog/2026/audio-omni-benchmarks/
list_description: false
description: "梳理主流音频与全模态测评基准"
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
  #toc .benchmark-toc-parent { display: block; margin-top: 1rem; color: var(--global-text-color); font-weight: 600; }
  #toc .benchmark-toc-parent:hover { color: var(--global-theme-color); text-decoration: none; }
  #markdown-content h3 { font-size: 1.4rem; margin-top: 2rem; margin-bottom: .35rem; }
  #markdown-content h3 + p { margin-bottom: 1.25rem; color: var(--global-text-color-light); font-size: .95rem; letter-spacing: .02em; }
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
  .benchmark-citation-toggle, .benchmark-datasets-toggle, .benchmark-performance-toggle, .benchmark-examples-toggle { padding: 0; border: 0; background: none; color: var(--global-theme-color); font: inherit; font-weight: normal; text-decoration: none; cursor: pointer; }
  .benchmark-citation-toggle { max-width: 100%; white-space: normal; text-align: left; }
  .benchmark-citation-toggle { color: var(--global-text-color); font-weight: 500; }
  .benchmark-citation-toggle:hover, .benchmark-examples-toggle:hover, .benchmark-datasets-toggle:hover { color: var(--global-theme-color); }
  .benchmark-publication-year { color: var(--global-text-color-light); font-size: .85em; }
  .benchmark-datasets-toggle { color: inherit; border-bottom: 1px dotted currentColor; }
  .benchmark-examples-toggle { color: var(--global-text-color-light); }
  .benchmark-data-row td:nth-child(4) { white-space: nowrap; overflow-wrap: normal; }
  .benchmark-data-row td:nth-child(5) { color: var(--global-text-color-light); }
  .benchmark-performance-toggle { color: var(--global-theme-color); }
  .benchmark-performance-toggle::before { content: ""; display: inline-block; width: .95em; height: .95em; margin-right: .3em; vertical-align: -.12em; background-color: currentColor; -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect x='1' y='8' width='3.5' height='7' rx='.8'/%3E%3Crect x='6.25' y='2' width='3.5' height='13' rx='.8'/%3E%3Crect x='11.5' y='5' width='3.5' height='10' rx='.8'/%3E%3C/svg%3E") center / contain no-repeat; mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect x='1' y='8' width='3.5' height='7' rx='.8'/%3E%3Crect x='6.25' y='2' width='3.5' height='13' rx='.8'/%3E%3Crect x='11.5' y='5' width='3.5' height='10' rx='.8'/%3E%3C/svg%3E") center / contain no-repeat; }
  .benchmark-performance-toggle:hover { text-decoration: underline; }
  #table-of-contents { scroll-margin-top: 90px; }
  html[data-theme="dark"] #table-of-contents, html[data-theme="dark"] #markdown-content { --global-theme-color: #FF7018; }
  .benchmark-preview-table th { color: var(--global-text-color-light); font-size: .8rem; font-weight: 500; letter-spacing: .04em; }
  .benchmark-preview-table tbody tr.benchmark-data-row:hover { background-color: rgba(127, 127, 127, .07); }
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
  }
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
  .benchmark-example { padding: .75rem 0; border-bottom: 1px solid var(--global-divider-color); }
  .benchmark-example:first-child { padding-top: 0; }
  .benchmark-example:last-child { padding-bottom: 0; border-bottom: 0; }
  .benchmark-example p { margin-bottom: .4rem; }
  .benchmark-field { display: grid; grid-template-columns: 3.6rem minmax(0, 1fr); gap: .15rem .85rem; margin-bottom: .65rem; }
  .benchmark-field:last-child { margin-bottom: 0; }
  .benchmark-field-label { padding-top: .2rem; color: var(--global-text-color-light); font-size: .78rem; font-weight: 500; letter-spacing: .06em; white-space: nowrap; }
  .benchmark-field-body { min-width: 0; overflow-wrap: anywhere; }
  .benchmark-field-body > :last-child { margin-bottom: 0; }
  .benchmark-translation { color: var(--global-text-color-light); font-size: .92em; }
  @media (max-width: 575px) { .benchmark-field { grid-template-columns: minmax(0, 1fr); } .benchmark-field-label { padding-top: 0; } }
  .benchmark-answer { display: inline-block; padding: 0 .6rem; border-radius: 4px; background: rgba(255, 112, 24, .13); color: var(--global-theme-color); font-weight: 600; }
  .benchmark-audio-item { display: flex; align-items: center; gap: .6rem; margin-bottom: .4rem; }
  .benchmark-audio-item:last-child { margin-bottom: 0; }
  .benchmark-audio-name { flex: 0 0 3.2rem; color: var(--global-text-color-light); font-size: .85em; }
  .benchmark-example audio { display: block; width: 100%; max-width: 420px; height: 36px; }
  .benchmark-example p:last-child { margin-bottom: 0; }
  .benchmark-example .highlight { margin: 0; max-width: 100%; }
  .benchmark-example pre { max-width: 100%; overflow-x: auto; white-space: pre; }
  .benchmark-example-correct { background-color: rgba(97, 169, 189, .25); }
  .benchmark-example-result-correct { color: #198754; font-weight: bold; }
  .benchmark-example-result-incorrect { color: #bd4147; font-weight: bold; }
  .benchmark-winogrande-example { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: .5rem 1rem; }
  .benchmark-winogrande-example p { margin-bottom: 0; }
  .benchmark-winogrande-choices { white-space: nowrap; }
  @media (max-width: 575px) { .benchmark-winogrande-example { grid-template-columns: minmax(0, 1fr); } }
  .benchmark-example-image { display: block; width: auto; max-width: 100%; height: auto; }
---

<br>
## 1. 音频基准

Audio Benchmarks

### 1.1 自动语音识别

Automatic Speech Recognition

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="自动语音识别基准">
    <colgroup>
      <col style="width: 17%">
      <col style="width: 15%">
      <col style="width: 49%">
      <col style="width: 7%">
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
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="librispeech-citation" title="展开或收起引用">LibriSpeech (2015)</button></td>
        <td>英语语音识别</td>
        <td> 基于公共有声书构建，提供高质量的音频与文本对齐数据，通过 Clean（容易）和 Other（困难）子集评估 ASR 性能。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="librispeech-examples" title="展开或收起 LibriSpeech 样例">[样例]</button></td>
        <td title="音频：约 1K 小时；说话人：2,484">10.5 h</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="librispeech-performance" title="展开或收起 Qwen 音频模型的 WER 柱状图">WER</button></td>
      </tr>
      <tr id="librispeech-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/librispeech-audio.liquid %}
        </td>
      </tr>
      <tr id="librispeech-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/librispeech-examples.liquid %}
        </td>
      </tr>
      <tr id="librispeech-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Panayotov et al. <em>LibriSpeech: An ASR Corpus Based on Public Domain Audio Books.</em> ICASSP, 2015.
          <a href="https://www.clsp.jhu.edu/wp-content/uploads/2015/11/icassp2015_librispeech.pdf">论文链接</a> ·
          <a href="https://www.openslr.org/12/">数据集链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="aishell1-citation" title="展开或收起引用">AISHELL-1 (2017)</button></td>
        <td>中文语音识别</td>
        <td>包含不同性别、年龄和<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="aishell1-accents" title="展开或收起地域口音分类">地域口音</button>的语音数据，语音文本涵盖金融、科技、体育、娱乐和新闻五个领域。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="aishell1-examples" title="展开或收起 AISHELL-1 样例">[样例]</button></td>
        <td title="语音：约 170 小时；说话人：400">5 h</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="aishell1-performance" title="展开或收起 Qwen 音频模型的 CER 柱状图">CER</button></td>
      </tr>
      <tr id="aishell1-accents" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <ul class="benchmark-dataset-list">
            <li>北方</li>
            <li>南方</li>
            <li>广东-广西-福建</li>
            <li>其他</li>
          </ul>
        </td>
      </tr>
      <tr id="aishell1-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/aishell1-audio.liquid %}
        </td>
      </tr>
      <tr id="aishell1-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/aishell1-examples.liquid %}
        </td>
      </tr>
      <tr id="aishell1-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Bu et al. <em>AISHELL-1: An Open-Source Mandarin Speech Corpus and A Speech Recognition Baseline.</em> O-COCOSDA, 2017.
          <a href="https://arxiv.org/abs/1709.05522">论文链接</a> ·
          <a href="https://openslr.org/33/">数据集下载</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="aishell2-citation" title="展开或收起引用">AISHELL-2 (2018)</button></td>
        <td>中文语音识别</td>
        <td>AISHELL-1 的大规模工业级扩展。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="aishell2-examples" title="展开或收起 AISHELL-2 样例">[样例]</button></td>
        <td title="语音：约 1K 小时；说话人：1,991">4 h</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="aishell2-performance" title="展开或收起 Qwen 音频模型的 CER 柱状图">CER</button></td>
      </tr>
      <tr id="aishell2-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/aishell2-audio.liquid %}
        </td>
      </tr>
      <tr id="aishell2-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/aishell2-examples.liquid %}
        </td>
      </tr>
      <tr id="aishell2-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <em>AISHELL-2: Transforming Mandarin ASR Research Into Industrial Scale.</em>
          <a href="https://arxiv.org/abs/1808.10583">论文链接</a> ·
          <a href="https://www.aishelltech.com/aishell_2">数据集链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="fleurs-citation" title="展开或收起引用与详细信息">FLEURS (2022)</button></td>
        <td>多语言语音识别</td>
        <td>基于 FLoRes-101 构建 <b>102 种语言在句子级别相互对齐的语音与文本数据</b>，支持语音识别、语言识别、语音翻译。</td>
        <td title="语音：约 1.4K 小时；语言：102 种">1.4K h</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="fleurs-performance" title="展开或收起三种 Qwen 音频模型在 FLEURS 中文和英文上的 CER">CER</button></td>
      </tr>
      <tr id="fleurs-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/fleurs-audio.liquid %}
        </td>
      </tr>
      <tr id="fleurs-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/fleurs-details.liquid %}
        </td>
      </tr>
    </tbody>
  </table>
</div>

### 1.2 基础音频感知

Basic Audio Perception

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="基础音频感知基准">
    <colgroup>
      <col style="width: 17%">
      <col style="width: 15%">
      <col style="width: 49%">
      <col style="width: 7%">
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
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="deaftest-citation" title="展开或收起引用">DeafTest (2024)</button></td>
        <td>底层声学感知</td>
        <td>评估底层声学属性的感知能力，包含声音计数、响度比较、音高比较和时长比较四类任务。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="deaftest-examples" title="展开或收起 DeafTest 样例">[样例]</button></td>
        <td title="问题：400；任务：4 类">400</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="deaftest-performance" title="展开或收起 Qwen 音频模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="deaftest-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Gong et al. <em>AV-Odyssey Bench: Can Your Multimodal LLMs Really Understand Audio-Visual Information?</em> arXiv:2412.02611, 2024.
          <a href="https://arxiv.org/abs/2412.02611">论文链接</a> ·
          <a href="https://av-odyssey.github.io/">项目主页</a>。
        </td>
      </tr>
      <tr id="deaftest-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/deaftest-audio.liquid %}
        </td>
      </tr>
      <tr id="deaftest-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/deaftest-examples.liquid %}
        </td>
      </tr>
    </tbody>
  </table>
</div>

### 1.3 音频理解与推理

Audio Understanding and Reasoning

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="音频理解与推理基准">
    <colgroup>
      <col style="width: 17%">
      <col style="width: 15%">
      <col style="width: 49%">
      <col style="width: 7%">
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
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmau-citation" title="展开或收起引用与详细信息">MMAU (2024)</button></td>
        <td>音频理解与推理</td>
        <td>覆盖语音、环境声音和音乐三个领域，评估模型的细粒度音频感知、知识检索及多步推理能力。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mmau-examples" title="展开或收起 MMAU 样例">[样例]</button></td>
        <td title="音频片段：10K；任务类型：27；平均时长：10.14 秒">1,000</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmau-performance" title="展开或收起 Qwen 音频模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmau-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmau-audio.liquid %}
        </td>
      </tr>
      <tr id="mmau-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Sakshi et al. <em>MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark.</em> arXiv:2410.19168, 2024.
          <a href="https://arxiv.org/abs/2410.19168">论文链接</a> ·
          <a href="https://sakshi113.github.io/mmau_homepage/">项目主页</a>。
        </td>
      </tr>
      <tr id="mmau-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mmau-example.png' | relative_url }}" alt="MMAU 样例，展示环境声音、语音和音乐三个领域的信息提取与推理问题及答案" loading="lazy">
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmsu-citation" title="展开或收起引用与详细信息">MMSU (2025)</button></td>
        <td>语音理解与推理</td>
        <td>覆盖<b>语义、音系和副语言现象</b>，评估模型对语音内容、声学线索及说话人表达意图的细粒度感知与推理能力。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mmsu-examples" title="展开或收起 MMSU 样例">[样例]</button></td>
        <td title="问答对：5,000；任务：47 类；平均音频：7.01 秒">5,000</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmsu-performance" title="展开或收起 Qwen 音频模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmsu-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmsu-audio.liquid %}
        </td>
      </tr>
      <tr id="mmsu-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/mmsu-details.liquid %}
        </td>
      </tr>
      <tr id="mmsu-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/mmsu-example.png' | relative_url }}" alt="MMSU 样例，展示语义、音系和副语言三个领域的感知与推理问题及答案" loading="lazy">
        </td>
      </tr>
    </tbody>
  </table>
</div>

### 1.4 语音交互与指令遵循

Speech Interaction and Instruction Following

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="语音交互与指令遵循基准">
    <colgroup>
      <col style="width: 17%">
      <col style="width: 15%">
      <col style="width: 49%">
      <col style="width: 7%">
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
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="voicebench-citation" title="展开或收起引用与详细信息">VoiceBench (2024)</button></td>
        <td>语音助手交互</td>
        <td>面向大语言模型语音助手的综合评测基准，区别于传统 ASR 和音频分析任务，<b>直接以语音作为指令输入</b>，评估通用知识、指令遵循和安全性，并通过说话人、环境及内容三类变化系统评估模型在真实语音交互场景下的鲁棒性。</td>
        <td title="语音指令：5,783；子数据集：7 个；最长：30 秒">5,783</td>
        <td>Score</td>
      </tr>
      <tr id="voicebench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/voicebench-details.liquid %}
        </td>
      </tr>
    </tbody>
  </table>
</div>

<br>
<br>
## 2. 全模态基准

Omni-modal Benchmarks

### 2.1 通用全模态理解与推理

General Omni-modal Understanding and Reasoning

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="通用全模态理解与推理基准">
    <colgroup>
      <col style="width: 17%">
      <col style="width: 15%">
      <col style="width: 49%">
      <col style="width: 7%">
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
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="omnibench-citation" title="展开或收起引用">OmniBench (2024)</button></td>
        <td>三模态联合推理</td>
        <td>静态图像、音频和文本理解与推理，音频包括语音、环境音和音乐，涵盖时空实体理解、因果推理和抽象概念理解。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="omnibench-examples" title="展开或收起 OmniBench 样例">[样例]</button></td>
        <td title="问答对：1,142；平均音频：9.22 秒；最长：30 秒">1,142</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="omnibench-performance" title="展开或收起 Qwen2.5-Omni-7B 的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="omnibench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/omnibench-audio.liquid %}
        </td>
      </tr>
      <tr id="omnibench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Li et al. <em>OmniBench: Towards The Future of Universal Omni-Language Models.</em> NeurIPS, 2025（2024 年首次发布）。
          <a href="https://arxiv.org/abs/2409.15272">论文链接</a> ·
          <a href="https://m-a-p.ai/OmniBench">项目主页、代码与数据</a>。
        </td>
      </tr>
      <tr id="omnibench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/omnibench-example.png' | relative_url }}" alt="OmniBench 样例，展示目标识别、情境理解、身份关系、动作活动、故事因果、未来推断、文本符号和数量任务" loading="lazy">
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="av-odyssey-citation" title="展开或收起引用与详细信息">AV-Odyssey (2024)</button></td>
        <td>音视频交错理解</td>
        <td>相比 OmniBench，扩展了音频属性、应用领域和<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="av-odyssey-task-types" title="展开或收起 AV-Odyssey Bench 任务类型">任务类型</button>，支持文本、图像、视频与音频交错输入。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="av-odyssey-examples" title="展开或收起 AV-Odyssey Bench 样例">[样例]</button></td>
        <td title="问题：4,555；平均时长：16 秒">4,555</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="av-odyssey-performance" title="展开或收起 Qwen2.5-Omni-7B 的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="av-odyssey-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/av-odyssey-audio.liquid %}
        </td>
      </tr>
      <tr id="av-odyssey-task-types" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p>围绕七个音频相关维度组织 26 类任务：</p>
          <div class="table-responsive">
            <table class="table table-sm" aria-label="AV-Odyssey Bench 任务类型">
              <thead>
                <tr><th style="width: 30%">音频维度</th><th>涵盖任务</th></tr>
              </thead>
              <tbody>
                <tr><td>Timbre（音色）</td><td>乐器、歌手、动物、材质和交通工具识别</td></tr>
                <tr><td>Tone（语气）</td><td>语音情感与幽默理解</td></tr>
                <tr><td>Melody（旋律）</td><td>音乐情感、风格分类，以及舞蹈/电影与音乐匹配</td></tr>
                <tr><td>Space（空间）</td><td>四通道空间音频下的声源角度与距离估计</td></tr>
                <tr><td>Time（时间）</td><td>音频定位、音视频同步与动作顺序识别</td></tr>
                <tr><td>Hallucination（幻觉）</td><td>判断特定声音是否真实存在</td></tr>
                <tr><td>Intricacy（复杂综合理解）</td><td>结合视觉与多种音频属性进行动作预测和回溯</td></tr>
              </tbody>
            </table>
          </div>
        </td>
      </tr>
      <tr id="av-odyssey-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Gong et al. <em>AV-Odyssey Bench: Can Your Multimodal LLMs Really Understand Audio-Visual Information?</em> arXiv:2412.02611, 2024.
          <a href="https://arxiv.org/abs/2412.02611">论文链接</a> ·
          <a href="https://av-odyssey.github.io/">项目主页</a>。
        </td>
      </tr>
      <tr id="av-odyssey-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <img class="benchmark-example-image" src="{{ '/assets/img/benchmarks/av-odyssey-example.png' | relative_url }}" alt="AV-Odyssey Bench 样例，展示动物识别、危险场景识别、梗图理解、音乐情感分析、舞蹈音乐匹配、音频距离估计、时间定位、幻觉评估和动作预测等任务" loading="lazy">
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="daily-omni-citation" title="展开或收起引用与详细信息">Daily-Omni (2025)</button></td>
        <td>音视频时序推理</td>
        <td>采用 30/60 秒真实视频，重点评估<b>音频事件与视觉事件的时间同步</b>、事件顺序及跨模态因果推理、比较和上下文理解。</td>
        <td title="视频：684 段；问答：1,197 道；时长：30/60 秒；任务：6 类">1,197</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="daily-omni-performance" title="展开或收起 Qwen2.5-Omni-7B 的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="daily-omni-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/daily-omni-audio.liquid %}
        </td>
      </tr>
      <tr id="daily-omni-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/daily-omni-details.liquid %}
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="video-mme-citation" title="展开或收起引用与详细信息">Video-MME (2025)</button></td>
        <td>视频理解</td>
        <td>覆盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="video-mme-dataset-details" title="展开或收起 Video-MME 的领域与时间尺度">多领域和不同时间尺度</button>的视频，评估模型的<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="video-mme-capabilities" title="展开或收起 Video-MME 的评测维度">视觉感知、时序推理及长视频信息整合能力</button>。</td>
        <td title="视频：900 个（总计 254 小时）；问答：2,700 对；类别：6 大领域、30 个子类别">2,700</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="video-mme-performance" title="展开或收起 Qwen2.5-Omni-7B 的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="video-mme-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/video-mme-omni.liquid %}
        </td>
      </tr>
      <tr id="video-mme-dataset-details" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p><b>视频领域：</b>Knowledge（知识）、Film &amp; Television（影视）、Sports Competition（体育竞技）、Artistic Performance（艺术表演）、Life Record（生活记录）和 Multilingual（多语言）。<b>细粒度类别：</b>包括科技、纪录片、新闻报道、电竞、魔术表演和时尚等。</p>
          <p><b>时间尺度：</b>Short（小于 2 分钟）、Medium（4–15 分钟）和 Long（30–60 分钟）；视频整体覆盖 11 秒至 1 小时。</p>
        </td>
      </tr>
      <tr id="video-mme-capabilities" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <div class="table-responsive">
            <table class="table table-sm" aria-label="Video-MME 评测维度">
              <thead>
                <tr><th style="width: 30%">评测维度</th><th>能力说明</th></tr>
              </thead>
              <tbody>
                <tr><td>Perception（感知）</td><td>识别视频中的物体、动作及视觉属性等。</td></tr>
                <tr><td>Reasoning（推理）</td><td>结合视频内容进行空间、时序及复杂关系推理。</td></tr>
                <tr><td>Information Synthesis（信息综合）</td><td>整合视频中分散的信息，完成跨片段的信息关联与综合判断。</td></tr>
              </tbody>
            </table>
          </div>
        </td>
      </tr>
      <tr id="video-mme-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/video-mme-details.liquid %}
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="video-holmes-citation" title="展开或收起引用与详细信息">Video-Holmes (2025)</button></td>
        <td>复杂视频推理</td>
        <td>基于悬疑短片构建，强调模型<b>主动搜寻并关联分散在不同视频片段中的线索</b>，涵盖<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="video-holmes-task-list" title="展开或收起 Video-Holmes 的七类任务">七类任务</button>。</td>
        <td title="视频：270 部；问答对：1,837；时长：1–5 分钟">1,837</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="video-holmes-performance" title="展开或收起 Qwen2.5-Omni-7B（Full omni）的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="video-holmes-task-list" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          {% include benchmarks/video-holmes-tasks.liquid %}
        </td>
      </tr>
      <tr id="video-holmes-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/video-holmes-omni.liquid %}
        </td>
      </tr>
      <tr id="video-holmes-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/video-holmes-details.liquid %}
        </td>
      </tr>
    </tbody>
  </table>
</div>

### 2.2 情感理解

Emotion Understanding

<div class="table-responsive benchmark-preview-table" markdown="0">
  <table aria-label="全模态情感理解基准">
    <colgroup>
      <col style="width: 17%">
      <col style="width: 15%">
      <col style="width: 49%">
      <col style="width: 7%">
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
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="dfew-citation" title="展开或收起引用">DFEW (2020)</button></td>
        <td>面部表情识别</td>
        <td>从高清中采集的面部表情片段，涵盖复杂光照、面部遮挡和姿态变化等干扰；视频平均时长约 4 秒（含音频）。</td>
        <td title="视频片段：16,372；平均时长：3.42 秒">16K</td>
        <td>UAR / WAR</td>
      </tr>
      <tr id="dfew-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Jiang et al. <em>DFEW: A Large-Scale Database for Recognizing Dynamic Facial Expressions in the Wild.</em> ACM MM, 2020.
          <p><b>数据集构成：</b>从全球 1,500 多部高清电影中采集 16,372 个动态面部表情视频片段，覆盖不同场景及复杂自然环境。视频平均时长约 3.42 秒，时长主要集中在 2–5 秒；单标签子集的时长分布为 0–2 秒 4,056 个、2–5 秒 5,734 个、5 秒以上 2,269 个。</p>
          <p><b>标注形式：</b>每个视频由 10 名独立标注者标注，提供 Happy、Sad、Neutral、Angry、Surprise、Disgust 和 Fear 七类情绪的投票分布。对获得超过 6 票一致支持的主导情绪进行筛选，得到 12,059 个单标签样本。</p>
          <p><b>模态扩展：</b>原始论文主要使用 RGB 视频进行动态面部表情识别；原始电影视频也可提取音轨。后续 AVERE（ICLR 2026）将 DFEW 用于音视频情绪识别评测，采用 24 FPS 视频和 16 kHz 单声道音频作为联合输入。</p>
          <p><b>评测指标与划分：</b>UAR（Unweighted Average Recall）衡量各情绪类别的平均识别能力，WAR（Weighted Average Recall）衡量整体识别准确率。实验采用 5-fold Cross-Validation：数据分为五个互不重叠的子集，每次用一个子集测试、其余四个子集训练。</p>
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mer2023-citation" title="展开或收起引用">MER 2023 (2023)</button></td>
        <td>多模态情绪识别</td>
        <td>MER-MULTI <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mer2023-emotion-labels" title="展开或收起 MER 2023 的情绪标注">联合预测离散情绪类别与连续情绪效价</button>；MER-NOISE 评估噪声干扰下的模态鲁棒性。平均时长约 3.3 秒。</td>
        <td title="视频片段：78.2K；平均时长：3.3 秒"><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mer2023-size-details" title="展开或收起 MER 2023 子集规模和视频来源">823</button></td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mer2023-performance" title="展开或收起 Qwen2.5-Omni-7B 的 MER 2023 F1w 结果">F1w</button></td>
      </tr>
      <tr id="mer2023-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mer2023-qwen.liquid %}
        </td>
      </tr>
      <tr id="mer2023-size-details" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p><b>MER-MULTI：</b>411 条；<b>MER-NOISE：</b>412 条。</p>
          <p>视频主要来源于中文电影和电视剧中的人物情绪表达片段。</p>
        </td>
      </tr>
      <tr id="mer2023-emotion-labels" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p><b>离散情绪类别：</b>Neutral、Anger、Happiness、Sadness、Worry 和 Surprise 六类。<b>维度情绪：</b>Valence 连续分数，表示情绪从消极到积极的程度。</p>
        </td>
      </tr>
      <tr id="mer2023-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Lian et al. <em>MER 2023: Multi-label Learning, Modality Robustness, and Semi-Supervised Learning.</em> ACM MM, 2023.
          <a href="https://arxiv.org/abs/2304.08981">论文链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mer2024-citation" title="展开或收起引用">MER 2024 (2024)</button></td>
        <td>开放词汇情绪识别</td>
        <td>MER-NOISE 评估音频噪声和图像模糊干扰下的情绪识别鲁棒性；MER-OV 引入开放词汇情绪识别。片段时长 2–16 秒。</td>
        <td title="视频片段：120.6K；MER-OV：332；时长：2–16 秒">1.1K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mer2024-performance" title="展开或收起 Qwen2.5-Omni-7B 的 MER 2024 MER-NOISE 结果">Accuracy / WAF</button></td>
      </tr>
      <tr id="mer2024-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mer2024-noise-qwen.liquid %}
        </td>
      </tr>
      <tr id="mer2024-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Lian et al. <em>MER 2024: Semi-Supervised Learning, Noise Robustness, and Open-Vocabulary Multimodal Emotion Recognition.</em> MRAC @ ACM MM, 2024.
          <a href="https://arxiv.org/abs/2404.17113">论文链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="emer-citation" title="展开或收起引用">EMER (2023)</button></td>
        <td>可解释情绪识别</td>
        <td>基于 MER 2023 的中文影视片段构建，要求模型结合视觉、音频和文本线索生成<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="emer-explanation-details" title="展开或收起 EMER 的情绪解释线索">情绪解释</button>，并识别开放词汇情绪标签。</td>
        <td title="视频片段：332"><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="emer-duration-details" title="展开或收起 EMER 的平均视频时长">332</button></td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="emer-performance" title="展开或收起 Qwen2.5-Omni-7B 的 EMER 结果图"> Set-level F1 </button></td>
      </tr>
      <tr id="emer-explanation-details" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p>情绪解释涵盖面部表情、身体动作、声学特征及文本语义。</p>
        </td>
      </tr>
      <tr id="emer-duration-details" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p>平均视频时长为 3.78 秒。</p>
        </td>
      </tr>
      <tr id="emer-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/emer-qwen.liquid %}
        </td>
      </tr>
      <tr id="emer-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Lian et al. <em>Explainable Multimodal Emotion Recognition.</em> arXiv:2306.15401, 2023（2024 年修订）。
          <a href="https://arxiv.org/abs/2306.15401">论文链接</a>。
        </td>
      </tr>
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ov-merd-citation" title="展开或收起引用">OV-MERD (2025)</button></td>
        <td>开放词汇情绪识别</td>
        <td>与 EMER 和 MER 2024 的 MER-OV 使用相同的视频样本，并进一步提供<button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="ov-merd-merge-details" title="展开或收起 OV-MERD 的语义归并方法">基于 Emotion Wheel 的语义归并方法</button>。</td>
        <td title="视频片段：332；情绪类别：236；时长主要为 1–4 秒">332</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="ov-merd-performance" title="展开或收起 Qwen2.5-Omni-7B 的 OV-MERD 结果图">Set-level F1</button></td>
      </tr>
      <tr id="ov-merd-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/ov-merd-qwen.liquid %}
        </td>
      </tr>
      <tr id="ov-merd-merge-details" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <p>EMER 和 MER-OV 主要使用 GPT 归并相近情绪；OV-MERD 进一步提供基于 Emotion Wheel 的归并方法，降低对 GPT API 的依赖。</p>
        </td>
      </tr>
      <tr id="ov-merd-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <em>OV-MER: Towards Open-Vocabulary Multimodal Emotion Recognition.</em> ICML, 2025.
          <a href="https://arxiv.org/abs/2410.01495">论文链接</a> · <a href="https://github.com/zeroQiaoba/AffectGPT">代码与数据</a>。
        </td>
      </tr>
    </tbody>
  </table>
</div>

<script src="{{ '/assets/js/benchmark-citations.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/benchmark-toc.js' | relative_url }}" defer></script>
<script>
  window.buildLibriSpeechCleanAudioOption = (
    {% include charts/librispeech-test-clean-audio.chart.js %}
  );
  window.buildLibriSpeechOtherAudioOption = (
    {% include charts/librispeech-test-other-audio.chart.js %}
  );
  window.buildAISHELL1AudioOption = (
    {% include charts/aishell1-audio.chart.js %}
  );
  window.buildAISHELL2AudioOption = (
    {% include charts/aishell2-audio.chart.js %}
  );
  window.buildFleursAudioOption = (
    {% include charts/fleurs-audio.chart.js %}
  );
  window.buildDeafTestAudioOption = (
    {% include charts/deaftest-audio.chart.js %}
  );
  window.buildMMAUAudioOption = (
    {% include charts/mmau-audio.chart.js %}
  );
  window.buildMMSUAudioOption = (
    {% include charts/mmsu-audio.chart.js %}
  );
  window.buildOmniBenchAudioOption = (
    {% include charts/omnibench-audio.chart.js %}
  );
  window.buildAVOdysseyAudioOption = (
    {% include charts/av-odyssey-audio.chart.js %}
  );
  window.buildDailyOmniAudioOption = (
    {% include charts/daily-omni-audio.chart.js %}
  );
  window.buildVideoMmeOmniOption = (
    {% include charts/video-mme-omni.chart.js %}
  );
  window.buildVideoHolmesOmniOption = (
    {% include charts/video-holmes-omni.chart.js %}
  );
  window.buildMER2023QwenOption = (
    {% include charts/mer2023-qwen.chart.js %}
  );
  window.buildMER2024NoiseQwenOption = (
    {% include charts/mer2024-noise-qwen.chart.js %}
  );
  window.buildEMERQwenOption = (
    {% include charts/emer-qwen.chart.js %}
  );
  window.buildOVMERDQwenOption = (
    {% include charts/ov-merd-qwen.chart.js %}
  );
</script>
<script src="{{ '/assets/js/benchmark-overlap-chart.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/benchmark-performance.js' | relative_url }}" defer></script>
