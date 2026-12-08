---
layout: post
title: "大模型测评（一）：纯文本基准"
date: 2026-11-03
date_locale: zh
permalink: /blog/2026/text-only-benchmarks/
list_description: false
description: "梳理主流纯文本基准。"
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
  .benchmark-inline-examples { margin-top: 1rem; padding: .85rem 1rem; border: 0; border-left: 3px solid var(--global-theme-color); border-radius: 0 6px 6px 0; background: rgba(127, 127, 127, .07); font-size: .95rem; line-height: 1.65; }
  .benchmark-inline-examples-heading { margin: 0 0 .25rem; color: var(--global-text-color-light); font-size: .8rem; letter-spacing: .08em; }
  .benchmark-inline-examples-heading b { font-weight: 500; }
  .benchmark-examples-panel { position: sticky; left: 0; width: min(100%, calc(100vw - 60px)); counter-reset: benchmark-example; }
  .benchmark-example { padding: .85rem 0; border-bottom: 1px dashed var(--global-divider-color); }
  .benchmark-example:first-child { padding-top: .25rem; }
  .benchmark-example:last-child { padding-bottom: 0; border-bottom: 0; }
  .benchmark-examples-panel > .benchmark-example:not(:only-child)::before { counter-increment: benchmark-example; content: "样例 " counter(benchmark-example); display: block; margin-bottom: .45rem; color: var(--global-theme-color); font-size: .8rem; font-weight: 600; letter-spacing: .04em; }
  .benchmark-example p { margin-bottom: .4rem; }
  .benchmark-example p:last-child { margin-bottom: 0; }
  .benchmark-example-title { color: var(--global-text-color-light); font-weight: 600; }
  .benchmark-field { display: grid; grid-template-columns: 3.6rem minmax(0, 1fr); gap: .15rem .85rem; margin-bottom: .65rem; }
  .benchmark-field:last-child { margin-bottom: 0; }
  .benchmark-field-label { padding-top: .2rem; color: var(--global-text-color-light); font-size: .78rem; font-weight: 500; letter-spacing: .06em; white-space: nowrap; }
  .benchmark-field-body { min-width: 0; overflow-wrap: anywhere; }
  .benchmark-field-body > :last-child { margin-bottom: 0; }
  .benchmark-translation { color: var(--global-text-color-light); font-size: .92em; }
  .benchmark-answer { display: inline-block; padding: 0 .6rem; border-radius: 4px; background: rgba(255, 112, 24, .13); color: var(--global-theme-color); font-weight: 600; }
  .benchmark-options { display: grid; gap: .35rem; margin: 0; padding: 0; list-style: none; }
  .benchmark-options-inline { grid-template-columns: repeat(auto-fit, minmax(10rem, 1fr)); }
  .benchmark-option { display: flex; align-items: flex-start; gap: .7rem; margin: 0; padding: .4rem .65rem; border: 1px solid var(--global-divider-color); border-radius: 6px; }
  .benchmark-option-label { display: inline-flex; flex: 0 0 1.5rem; align-items: center; justify-content: center; height: 1.5rem; border-radius: 50%; background: rgba(127, 127, 127, .2); font-size: .78rem; font-weight: 600; }
  .benchmark-option-text { min-width: 0; overflow-wrap: anywhere; }
  .benchmark-option-text .benchmark-translation { display: block; }
  .benchmark-option.is-correct { border-color: rgba(25, 135, 84, .55); background: rgba(25, 135, 84, .12); }
  .benchmark-option.is-correct .benchmark-option-label { background: #198754; color: #fff; }
  .benchmark-example .highlight { margin: 0; max-width: 100%; border-radius: 6px; }
  .benchmark-example pre { max-width: 100%; overflow-x: auto; white-space: pre; }
  .benchmark-example mark { padding: 0 .15rem; border-radius: 3px; background: rgba(255, 112, 24, .22); color: inherit; }
  @media (max-width: 575px) { .benchmark-field { grid-template-columns: minmax(0, 1fr); } .benchmark-field-label { padding-top: 0; } }
  .benchmark-preview-table table { width: 100%; min-width: 800px; table-layout: fixed; margin-bottom: 0; }
  .benchmark-preview-table thead { background-image: linear-gradient(var(--global-divider-color), var(--global-divider-color)), linear-gradient(var(--global-divider-color), var(--global-divider-color)); background-size: 100% 1px; background-position: top, bottom; background-repeat: no-repeat; }
  .benchmark-preview-table th { white-space: nowrap; text-align: left; vertical-align: middle; padding: .5rem 0; border: 0; }
  .benchmark-preview-table td { vertical-align: top; }
  .benchmark-preview-table tbody tr { background-image: linear-gradient(var(--global-divider-color), var(--global-divider-color)); background-size: 100% 1px; background-position: bottom; background-repeat: no-repeat; }
  .benchmark-data-row td { padding-top: .4rem; padding-bottom: .4rem; }
  .benchmark-data-row td { white-space: normal; overflow-wrap: anywhere; }
  .benchmark-data-row td:nth-child(4) { white-space: nowrap; overflow-wrap: normal; }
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
---


{% capture benchmark_pile %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="pile-citation" title="展开或收起引用">Pile-test (2020)</button>
        </td>
        <td>基础语言建模</td>
        <td>The Pile 的独立测试集，覆盖 <b><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="pile-datasets" title="展开或收起22个子数据集名称">22</button> 个多领域子数据集</b>，涵盖学术论文、书籍、代码、网页、法律文档及在线对话等。</td>
        <td>215K</td>
        <td>
          <button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="pile-ppl-performance" title="展开或收起 Qwen 系列模型的 PPL 柱状图">PPL</button><br>
          <button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="pile-bpb-performance" title="展开或收起 Qwen 系列模型的 BPB 柱状图">BPB</button>
        </td>
      </tr>
      <tr id="pile-datasets" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          <ul class="benchmark-dataset-list">
            <li>Pile-CC</li>
            <li>PubMed Central</li>
            <li>Books3</li>
            <li>OpenWebText2</li>
            <li>ArXiv</li>
            <li>Github</li>
            <li>FreeLaw</li>
            <li>Stack Exchange</li>
            <li>USPTO Backgrounds</li>
            <li>PubMed Abstracts</li>
            <li>Gutenberg (PG-19)</li>
            <li>OpenSubtitles</li>
            <li>Wikipedia (en)</li>
            <li>DM Mathematics</li>
            <li>Ubuntu IRC</li>
            <li>BookCorpus2</li>
            <li>EuroParl</li>
            <li>HackerNews</li>
            <li>YoutubeSubtitles</li>
            <li>PhilPapers</li>
            <li>NIH ExPorter</li>
            <li>Enron Emails</li>
          </ul>
        </td>
      </tr>
      <tr id="pile-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Gao et al. <em>The Pile: An 800GB Dataset of Diverse Text for Language Modeling.</em> arXiv:2101.00027. <a href="https://arxiv.org/abs/2101.00027">论文链接</a> · <a href="https://huggingface.co/datasets/EleutherAI/pile_val_test/viewer/default/test">测试集</a>。</td>
      </tr>
      <tr id="pile-ppl-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/pile-ppl-qwen.liquid %}
        </td>
      </tr>
      <tr id="pile-bpb-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/pile-bpb-qwen.liquid %}
        </td>
      </tr>
{% endcapture %}
{% capture benchmark_natural_questions %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="natural-questions-citation" title="展开或收起引用">Natural Questions (2019)</button>
        </td>
        <td>事实问答</td>
        <td>问题来自<b>真实 Google 搜索查询</b>，要求结合 Wikipedia 文档定位长答案并提取短答案，同时判断文档中是否存在答案。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="natural-questions-examples" title="展开或收起三个文字样例">[样例]</button></td>
        <td>7,842</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="natural-questions-performance" title="展开或收起 Qwen 系列模型的 EM 柱状图">EM</button></td>
      </tr>
      <tr id="natural-questions-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/natural-questions-examples.liquid %}
        </td>
      </tr>
      <tr id="natural-questions-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/natural-questions-qwen.liquid %}
        </td>
      </tr>
      <tr id="natural-questions-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Kwiatkowski et al. <em>Natural Questions: A Benchmark for Question Answering Research.</em> TACL, 2019. <a href="https://aclanthology.org/Q19-1026/">论文链接</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_triviaqa %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="triviaqa-citation" title="展开或收起引用">TriviaQA (2017)</button>
        </td>
        <td>知识问答</td>
        <td>问题由<b>知识问答爱好者编写</b>，配有从 Wikipedia 和网页收集的证据文档。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="triviaqa-examples" title="展开或收起文字样例">[样例]</button></td>
        <td title="Unfiltered 版本">11K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="triviaqa-performance" title="展开或收起 Qwen 系列模型的 EM 柱状图">EM</button> </td>
      </tr>
      <tr id="triviaqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/triviaqa-examples.liquid %}
        </td>
      </tr>
      <tr id="triviaqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/triviaqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="triviaqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Joshi et al. <em>TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension.</em> ACL, 2017. <a href="https://aclanthology.org/P17-1147/">论文链接</a> · <a href="https://nlp.cs.washington.edu/triviaqa/">数据集主页</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_piqa %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="piqa-citation" title="展开或收起引用">PIQA (2019)</button>
        </td>
        <td>物理常识推理</td>
        <td>给定日常生活中的操作目标和两个候选方案，要求选出更合理、可行的方案，涉及物体属性、工具用途及物理交互。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="piqa-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>3,084</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="piqa-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="piqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/piqa-examples.liquid %}
        </td>
      </tr>
      <tr id="piqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Bisk et al. <em>PIQA: Reasoning about Physical Commonsense in Natural Language.</em> AAAI, 2020（预印本于 2019 年发布）。<a href="https://arxiv.org/abs/1911.11641">论文链接</a> · <a href="https://yonatanbisk.com/piqa/">数据集主页</a>。</td>
      </tr>
      <tr id="piqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/piqa-qwen.liquid %}
        </td>
      </tr>
{% endcapture %}
{% capture benchmark_winogrande %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="winogrande-citation" title="展开或收起引用">WinoGrande (2019)</button>
        </td>
        <td>指代消解</td>
        <td>给定含有代词（如 it、she）的句子和两个候选对象，要求补全空缺、确定所指对象。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="winogrande-examples" title="展开或收起两个文字样例">[样例]</button></td>
        <td>1,767</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="winogrande-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="winogrande-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/winogrande-examples.liquid %}
        </td>
      </tr>
      <tr id="winogrande-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/winogrande-qwen.liquid %}
        </td>
      </tr>
      <tr id="winogrande-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Sakaguchi et al. <em>WinoGrande: An Adversarial Winograd Schema Challenge at Scale.</em> AAAI, 2020（预印本于 2019 年发布）。<a href="https://arxiv.org/abs/1907.10641">论文链接</a> · <a href="https://huggingface.co/datasets/allenai/winogrande/viewer/winogrande_xl/test">数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_hellaswag %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="hellaswag-citation" title="展开或收起引用">HellaSwag (2019)</button>
        </td>
        <td>事件预测</td>
        <td>给定日常活动的情境描述，从四个候选续写中选择最合理的后续情节。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="hellaswag-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>10K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="hellaswag-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="hellaswag-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/hellaswag-examples.liquid %}
        </td>
      </tr>
      <tr id="hellaswag-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/hellaswag-qwen.liquid %}
        </td>
      </tr>
      <tr id="hellaswag-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Zellers et al. <em>HellaSwag: Can a Machine Really Finish Your Sentence?</em> ACL, 2019. <a href="https://arxiv.org/abs/1905.07830">论文链接</a> · <a href="https://rowanzellers.com/hellaswag/">数据集主页</a> · <a href="https://huggingface.co/datasets/Rowan/hellaswag/viewer/default/test">数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_big_bench %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="big-bench-citation" title="展开或收起引用">BIG-Bench (2022)</button>
        </td>
        <td>综合能力</td>
        <td>由研究社区协作构建，论文收录 <b>204 个任务</b>，覆盖语言理解、数学、常识、代码、多语言与社会偏差等领域。</td>
        <td title="不同子任务提供不同数量的评测样本，部分任务支持程序化生成；没有统一测试集规模。">1-2M</td>
        <td title="各任务使用首选指标（如 Accuracy、EM、BLEU、ROUGE），按该任务设定的低分和高分基准归一化，再跨任务取平均。">Score</td>
      </tr>
      <tr id="big-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">BIG-bench authors. <em>Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models.</em> TMLR, 2023（预印本于 2022 年发布）。<a href="https://arxiv.org/abs/2206.04615">论文链接</a> · <a href="https://github.com/google/BIG-bench">官方仓库</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_big_bench_lite %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="big-bench-lite-citation" title="展开或收起引用">BIG-Bench Lite (2022)</button>
        </td>
        <td>综合能力</td>
        <td>从 BIG-Bench 精选 <b><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="big-bench-lite-tasks" title="展开或收起24个任务名称">24</button> 个 JSON 格式任务</b>，不包含需要复杂交互的可编程任务，便于降低评测成本。</td>
        <td title="24 是任务数量，不是测试样本数量；各子任务的样本数和评测采样设置不同。">5K</td>
        <td title="沿用各任务的首选指标，经任务内归一化后对24个任务取平均。"><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="big-bench-lite-performance" title="展开或收起 Qwen 系列模型的 Score 柱状图">Score</button></td>
      </tr>
      <tr id="big-bench-lite-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          {% include benchmarks/big-bench-lite-tasks.liquid %}
        </td>
      </tr>
      <tr id="big-bench-lite-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/big-bench-lite-qwen.liquid %}
        </td>
      </tr>
      <tr id="big-bench-lite-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <b>BIG-bench:</b> Beyond the Imitation Game <br>
          BIG-bench authors. <em>Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models.</em> TMLR, 2023（预印本于 2022 年发布），§2.2 / Table 1. <a href="https://arxiv.org/abs/2206.04615">论文链接</a> · <a href="https://github.com/google/BIG-bench#big-bench-lite-leaderboard">官方说明</a></td>
      </tr>
{% endcapture %}
{% capture benchmark_bbh %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="bbh-citation" title="展开或收起引用">BBH (2022)</button>
        </td>
        <td>复杂多步推理</td>
        <td>从 BIG-Bench 中筛选出 <b><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="bbh-tasks" title="展开或收起23类任务名称">23</button> 类高难度任务</b>，原研究中的模型尚未超过这些任务的人类平均表现。</td>
        <td title="官方27个任务变体数据文件合计的评测样本数，不含few-shot提示样例。">6,511</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="bbh-performance" title="展开或收起 Qwen 系列模型的 EM 柱状图">EM</button></td>
      </tr>
      <tr id="bbh-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          {% include benchmarks/bbh-tasks.liquid %}
        </td>
      </tr>
      <tr id="bbh-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/bbh-qwen.liquid %}
        </td>
      </tr>
      <tr id="bbh-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <b>BBH:</b> BIG-Bench Hard<br>Suzgun et al. <em>Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them.</em> arXiv:2210.09261, 2022. <a href="https://arxiv.org/abs/2210.09261">论文链接</a> · <a href="https://github.com/suzgunmirac/BIG-Bench-Hard">官方仓库</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_zebralogic %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="zebralogic-citation" title="展开或收起引用与详细信息">ZebraLogic (2025)</button>
        </td>
        <td>逻辑推理</td>
        <td>采用逻辑网格谜题，根据自然语言线索推导人物与属性的唯一分配结果。<b>题目复杂度可控、答案唯一且可程序化验证</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="zebralogic-examples" title="展开或收起 ZebraLogic 样例">[样例]</button></td>
        <td>1,000</td>
        <td>Accuracy </td>
      </tr>
      <tr id="zebralogic-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/zebralogic-details.liquid %}
        </td>
      </tr>
      <tr id="zebralogic-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          <p><b>Question:</b> There are 3 houses, numbered 1 to 3 from left to right. Each house is occupied by a different person, with a unique favorite drink and hobby.</p>
          <p><b>Clues:</b></p>
          <ol>
            <li>Arnold is not in the first house.</li>
            <li>The person who likes milk is Eric.</li>
            <li>The photography enthusiast is not in the first house.</li>
            <li>The person who loves cooking is directly left of the person who likes milk.</li>
            <li>The one who only drinks water is Arnold.</li>
            <li>The person who likes milk is not in the second house.</li>
          </ol>
          <p><b>Task:</b> Determine the name, favorite drink, and hobby of each person in the three houses.</p>
        </td>
      </tr>
{% endcapture %}
{% capture benchmark_livebench %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="livebench-citation" title="展开或收起引用">LiveBench (2024)</button>
        </td>
        <td>综合能力</td>
        <td>涵盖数学、代码、逻辑推理、语言理解、指令遵循和数据分析 <b>6 大类别</b>。题目每月更新。</td>
        <td title="ICLR 2025 论文版本；题目持续更新">1,000 </td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="livebench-performance" title="展开或收起 Qwen 系列模型的 Overall Score 柱状图">Score</button></td>
      </tr>
      <tr id="livebench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/livebench-qwen.liquid %}
        </td>
      </tr>
      <tr id="livebench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">White et al. <em>LiveBench: A Challenging, Contamination-Limited LLM Benchmark.</em> ICLR, 2025（预印本于 2024 年发布）。<a href="https://arxiv.org/abs/2406.19314">论文链接</a> · <a href="https://github.com/LiveBench/LiveBench">官方仓库</a> · <a href="https://livebench.ai/">排行榜</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_arc %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="arc-citation" title="展开或收起引用">ARC-C (2018)</button>
        </td>
        <td>基础科学推理</td>
        <td>来自<b>中小学科学考试的四选一题目</b>。ARC-Challenge 收录检索和词共现基线均无法答对的题目。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="arc-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>1,172</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="arc-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="arc-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/arc-examples.liquid %}
        </td>
      </tr>
      <tr id="arc-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/arc-qwen.liquid %}
        </td>
      </tr>
      <tr id="arc-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Clark et al. <em>Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.</em> arXiv:1803.05457, 2018. <a href="https://arxiv.org/abs/1803.05457">论文链接</a> · <a href="https://huggingface.co/datasets/allenai/ai2_arc/viewer/ARC-Challenge/test">ARC-C 测试集</a> · <a href="https://huggingface.co/datasets/allenai/ai2_arc/viewer/ARC-Easy/test">ARC-E 测试集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_theoremqa %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="theoremqa-citation" title="展开或收起引用">TheoremQA (2023)</button>
        </td>
        <td>专业定理应用</td>
        <td>涵盖数学、物理、EECS、金融四大领域，包含约 <b>354 个定理</b>，要求结合题目条件选择并运用相应定理。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="theoremqa-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>800</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="theoremqa-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="theoremqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/theoremqa-examples.liquid %}
        </td>
      </tr>
      <tr id="theoremqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/theoremqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="theoremqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Chen et al. <em>TheoremQA: A Theorem-driven Question Answering dataset.</em> EMNLP, 2023. <a href="https://arxiv.org/abs/2305.12524">论文链接</a> · <a href="https://github.com/TIGER-AI-Lab/TheoremQA">官方仓库</a> · <a href="https://huggingface.co/datasets/TIGER-Lab/TheoremQA">数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_mmlu %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmlu-citation" title="展开或收起引用">MMLU (2020)</button>
        </td>
        <td>多学科知识</td>
        <td>涵盖 <b>57 个学科的四选一题目</b>，涉及 STEM、人文、社会科学及专业领域。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mmlu-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>14K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmlu-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmlu-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/mmlu-examples.liquid %}
        </td>
      </tr>
      <tr id="mmlu-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmlu-qwen.liquid %}
        </td>
      </tr>
      <tr id="mmlu-citation" class="benchmark-citation-row" hidden>
        <td colspan="5"><b>MMLU:</b> Massive Multitask Language Understanding <br>Hendrycks et al. <em>Measuring Massive Multitask Language Understanding.</em> ICLR, 2021（预印本于 2020 年发布）。<a href="https://arxiv.org/abs/2009.03300">论文链接</a> · <a href="https://github.com/hendrycks/test">官方仓库</a> · <a href="https://huggingface.co/datasets/cais/mmlu/viewer/all/test">测试集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_mmlu_redux %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmlu-redux-citation" title="展开或收起引用">MMLU-Redux (2024)</button>
        </td>
        <td>多学科知识</td>
        <td>对 MMLU 进行<b>人工审核与重新标注</b>，纠正错误答案与歧义题目；抽样发现约 <b>6.49%</b> 的题目存在错误。</td>
        <td title="MMLU-Redux 2.0：57个学科，每科100条测试样本。">5,700</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmlu-redux-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmlu-redux-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmlu-redux-qwen.liquid %}
        </td>
      </tr>
      <tr id="mmlu-redux-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Gema et al. <em>Are We Done with MMLU?</em> NAACL-HLT, 2025（预印本于 2024 年发布）。<a href="https://arxiv.org/abs/2406.04127">论文链接</a> · <a href="https://github.com/aryopg/mmlu-redux">官方仓库</a> · <a href="https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0">数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_mmlu_pro %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mmlu-pro-citation" title="展开或收起引用">MMLU-Pro (2024)</button>
        </td>
        <td>多学科知识</td>
        <td>MMLU 的增强版，覆盖 <b>14 个学科领域</b>，引入更复杂的问题、将选项从 <b>4 个增加至 10 个</b>，并过滤简单及错误题目。</td>
        <td>12K </td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mmlu-pro-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="mmlu-pro-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mmlu-pro-qwen.liquid %}
        </td>
      </tr>
      <tr id="mmlu-pro-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Wang et al. <em>MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark.</em> arXiv:2406.01574, 2024. <a href="https://arxiv.org/abs/2406.01574">论文链接</a> · <a href="https://github.com/TIGER-AI-Lab/MMLU-Pro">官方仓库</a> · <a href="https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/viewer/default/test">测试集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_agieval %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="agieval-citation" title="展开或收起引用">AGIEval (2023)</button>
        </td>
        <td>人类标准化考试</td>
        <td>题目涵盖中国高考、SAT、LSAT、数学竞赛及公务员考试等，包含客观选择题和填空题。</td>
        <td title="原论文统计的评测样本规模。">8,062</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="agieval-performance" title="展开或收起 Qwen 系列模型的 AGIEval v1.1 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="agieval-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/agieval-qwen.liquid %}
        </td>
      </tr>
      <tr id="agieval-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Zhong et al. <em>AGIEval: A Human-Centric Benchmark for Evaluating Foundation Models.</em> arXiv:2304.06364, 2023. <a href="https://arxiv.org/abs/2304.06364">论文链接</a> · <a href="https://github.com/ruixiangcui/AGIEval">官方仓库</a> · <a href="https://github.com/ruixiangcui/AGIEval/tree/main/data/v1">原版数据</a>。规模按原论文 §3.3.1 的 8,062 道评测题统计；仓库后续版本及输入变体的文件条数可能不同。指标按原论文区分：选择题使用 Accuracy，填空题使用 EM / F1。</td>
      </tr>
{% endcapture %}
{% capture benchmark_ceval %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ceval-citation" title="展开或收起引用">C-Eval (2023)</button>
        </td>
        <td>中文多学科知识</td>
        <td>覆盖 STEM、人文、社会科学等 <b>52 个学科</b>的四选一题目，包含<b>初中、高中、大学和专业</b>四个难度层级。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="ceval-examples" title="展开或收起文字样例">[样例]</button></td>
        <td title="52个学科的test划分合计；不含dev和val。">12K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="ceval-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="ceval-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/ceval-examples.liquid %}
        </td>
      </tr>
      <tr id="ceval-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/ceval-qwen.liquid %}
        </td>
      </tr>
      <tr id="ceval-citation" class="benchmark-citation-row" hidden>
        <td colspan="5"><b>C-Eval:</b>Chinese Evaluation Suite <br> Huang et al. <em>C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models.</em> NeurIPS, 2023. <a href="https://arxiv.org/abs/2305.08322">论文链接</a> · <a href="https://cevalbenchmark.com/">官方网站</a> · <a href="https://huggingface.co/datasets/ceval/ceval-exam">数据集</a>。规模为 52 个学科的 test 划分合计 12,342 题，不含 dev 和 val；13,948 为所有划分的总题数。</td>
      </tr>
{% endcapture %}
{% capture benchmark_cmmlu %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="cmmlu-citation" title="展开或收起引用">CMMLU (2023)</button>
        </td>
        <td>中文知识与文化</td>
        <td>相比 C-Eval，更注重<b>中国特有的文化与区域知识</b>，比如中国饮食文化、驾驶规则、古汉语等特色主题。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="cmmlu-examples" title="展开或收起文字样例">[样例]</button></td>
        <td title="官方仓库data/test的67个学科CSV合计，不含dev。">12K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="cmmlu-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="cmmlu-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/cmmlu-examples.liquid %}
        </td>
      </tr>
      <tr id="cmmlu-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/cmmlu-qwen.liquid %}
        </td>
      </tr>
      <tr id="cmmlu-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Li et al. <em>CMMLU: Measuring Massive Multitask Language Understanding in Chinese.</em> arXiv:2306.09212, 2023. <a href="https://arxiv.org/abs/2306.09212">论文链接</a> · <a href="https://github.com/haonan-li/CMMLU">官方仓库</a> · <a href="https://github.com/haonan-li/CMMLU/tree/master/data/test">测试集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_truthfulqa %}
      <tr class="benchmark-data-row">
        <td>
          <button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="truthfulqa-citation" title="展开或收起引用">TruthfulQA (2021)</button>
        </td>
        <td>事实真实性</td>
        <td>针对<b>人类常见误解</b>设计问题，覆盖健康、法律、金融、政治等 <b>38 个类别</b>，容易诱发模型复述常见但错误的说法。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="truthfulqa-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>817</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="truthfulqa-performance" title="展开或收起 Qwen 系列模型的得分柱状图">Truthfulness</button></td>
      </tr>
      <tr id="truthfulqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/truthfulqa-examples.liquid %}
        </td>
      </tr>
      <tr id="truthfulqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/truthfulqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="truthfulqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Lin, Hilton, and Evans. <em>TruthfulQA: Measuring How Models Mimic Human Falsehoods.</em> ACL, 2022（预印本于 2021 年发布）。<a href="https://arxiv.org/abs/2109.07958">论文链接</a> · <a href="https://github.com/sylinrl/TruthfulQA">官方仓库</a> · <a href="https://github.com/sylinrl/TruthfulQA/blob/main/TruthfulQA.csv">评测题目</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_gsm8k %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="gsm8k-citation" title="展开或收起引用">GSM8K (2021)</button></td>
        <td>基础数学</td>
        <td>由人工编写的小学数学应用题组成，并提供自然语言解题过程。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="gsm8k-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>1,319</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="gsm8k-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="gsm8k-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/gsm8k-examples.liquid %}
        </td>
      </tr>
      <tr id="gsm8k-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/gsm8k-qwen.liquid %}
        </td>
      </tr>
      <tr id="gsm8k-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <b>GSM8K</b>: Grade School Math 8K <br>
          Cobbe et al. <em>Training Verifiers to Solve Math Word Problems.</em> 2021。<a href="https://arxiv.org/abs/2110.14168">论文链接</a> · <a href="https://github.com/openai/grade-school-math">官方仓库</a> · <a href="https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl">评测题目</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_math %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="math-citation" title="展开或收起引用">MATH (2021)</button></td>
        <td>竞赛数学</td>
        <td>覆盖代数、几何、数论、组合与概率等 <b>7 个数学领域</b>，包含 <b>5 个难度等级</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="math-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>5,000</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="math-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="math-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/math-examples.liquid %}
        </td>
      </tr>
      <tr id="math-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/math-qwen.liquid %}
        </td>
      </tr>
      <tr id="math-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <b>MATH:</b> Mathematics Aptitude Test of Heuristics <br>
          Hendrycks et al. <em>Measuring Mathematical Problem Solving With the MATH Dataset.</em> NeurIPS, 2021。<a href="https://arxiv.org/abs/2103.03874">论文链接</a> · <a href="https://github.com/hendrycks/math">官方仓库</a> · <a href="https://huggingface.co/datasets/qwedsacf/competition_math">数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_aime %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="aime-citation" title="展开或收起引用">AIME (2024/2025)</button></td>
        <td>高难度竞赛数学</td>
        <td>题目涉及代数、几何、数论与组合等领域，答案为 <b>0–999 的整数</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="aime-examples" title="展开或收起 AIME 真题样例">[样例]</button></td>
        <td>30 / 年</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="aime-performance" title="展开或收起六个 Qwen 模型在 AIME 2024 与 AIME 2025 的 AVG@64 柱状图">AVG@64</button></td>
      </tr>
      <tr id="aime-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/aime-examples.liquid %}
        </td>
      </tr>
      <tr id="aime-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/aime-qwen.liquid %}
        </td>
      </tr>
      <tr id="aime-citation" class="benchmark-citation-row" hidden>
        <td colspan="5"><em>American Invitational Mathematics Examination (AIME).</em> <a href="https://maa.org/student-programs/amc/american-invitational-mathematics-examination-aime/">MAA 官方介绍</a> · <a href="https://huggingface.co/datasets/HuggingFaceH4/aime_2024">AIME 2024 公开题集</a> · <a href="https://huggingface.co/datasets/math-ai/aime25">AIME 2025 公开题集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_humaneval %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="humaneval-citation" title="展开或收起引用">HumanEval (2021)</button></td>
        <td>Python 代码生成</td>
        <td>人工编写的函数题，要求根据自然语言描述实现函数，并通过<b>单元测试</b>验证功能正确性。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="humaneval-examples" title="展开或收起代码样例">[样例]</button></td>
        <td>164</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="humaneval-performance" title="展开或收起 Qwen 系列模型的 Pass@1 柱状图">Pass@1</button></td>
      </tr>
      <tr id="humaneval-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/humaneval-examples.liquid %}
        </td>
      </tr>
      <tr id="humaneval-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/humaneval-qwen.liquid %}
        </td>
      </tr>
      <tr id="humaneval-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Chen et al. <em>Evaluating Large Language Models Trained on Code.</em> 2021。<a href="https://arxiv.org/abs/2107.03374">论文链接</a> · <a href="https://github.com/openai/human-eval">官方仓库</a> · <a href="https://github.com/openai/human-eval/blob/master/data/HumanEval.jsonl.gz">评测题目</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_mbpp %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mbpp-citation" title="展开或收起引用">MBPP (2021)</button></td>
        <td>Python 基础编程</td>
        <td>面向<b>入门程序员</b>，要求根据自然语言描述实现函数，并通过<b>单元测试</b>验证正确性。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mbpp-examples" title="展开或收起代码样例">[样例]</button></td>
        <td>500</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mbpp-performance" title="展开或收起 Qwen 系列模型的 Pass@1 柱状图">Pass@1</button></td>
      </tr>
      <tr id="mbpp-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/mbpp-examples.liquid %}
        </td>
      </tr>
      <tr id="mbpp-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mbpp-qwen.liquid %}
        </td>
      </tr>
      <tr id="mbpp-citation" class="benchmark-citation-row" hidden>
        <td colspan="5"><b>MBPP:</b> Mostly Basic Programming Problems <br> Austin et al. <em>Program Synthesis with Large Language Models.</em> 2021。<a href="https://arxiv.org/abs/2108.07732">论文链接</a> · <a href="https://github.com/google-research/google-research/tree/master/mbpp">官方仓库</a> · <a href="https://github.com/google-research/google-research/blob/master/mbpp/mbpp.jsonl">评测题目</a></td>
      </tr>
{% endcapture %}
{% capture benchmark_livecodebench %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="livecodebench-citation" title="展开或收起引用">LiveCode<wbr>Bench (2024)</button></td>
        <td>竞赛编程</td>
        <td>针对<b>数据污染、难度饱和</b>问题，从 LeetCode等网站持续收集新题，并扩展至<b>代码修复、执行预测及测试输出预测</b>任务。</td>
        <td>511</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="livecodebench-performance" title="展开或收起 Qwen 系列模型的 Pass@1 柱状图">Pass@1</button></td>
      </tr>
      <tr id="livecodebench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/livecodebench-qwen.liquid %}
        </td>
      </tr>
      <tr id="livecodebench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Jain et al. <em>LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code.</em> 2024。<a href="https://arxiv.org/abs/2403.07974">论文链接</a> · <a href="https://livecodebench.github.io/">项目主页</a> · <a href="https://github.com/LiveCodeBench/LiveCodeBench#dataset-versions">官方仓库与版本说明</a></td>
      </tr>
{% endcapture %}
{% capture benchmark_cruxeval %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="cruxeval-citation" title="展开或收起引用">CRUXEval (2024)</button></td>
        <td>Python 代码理解</td>
        <td>给定简短函数，设置 CRUXEval-I（通过输出反推输入）与 CRUXEval-O（通过输入预测输出）两项任务。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="cruxeval-examples" title="展开或收起代码样例">[样例]</button></td>
        <td>800</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="cruxeval-performance" title="展开或收起 Qwen 系列模型的 CRUXEval-O Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="cruxeval-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/cruxeval-examples.liquid %}
        </td>
      </tr>
      <tr id="cruxeval-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/cruxeval-qwen.liquid %}
        </td>
      </tr>
      <tr id="cruxeval-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <b>CRUXEval:</b> Code Reasoning, Understanding, and eXecution Evaluation
          <br>Gu et al. <em>CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution.</em> ICML, 2024。<a href="https://proceedings.mlr.press/v235/gu24c.html">论文链接</a> · <a href="https://crux-eval.github.io/">项目主页</a> · <a href="https://github.com/facebookresearch/cruxeval">官方仓库</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_gpqa %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="gpqa-citation" title="展开或收起引用">GPQA (2023)</button></td>
        <td>研究生科学推理</td>
        <td>由<b>领域专家</b>编写，采用生物、物理和化学领域的四选一题目。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="gpqa-examples" title="展开或收起文字样例">[样例]</button></td>
        <td>448</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="gpqa-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="gpqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/gpqa-examples.liquid %}
        </td>
      </tr>
      <tr id="gpqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/gpqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="gpqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Rein et al. <em>GPQA: A Graduate-Level Google-Proof Q&amp;A Benchmark.</em> COLM, 2024（预印本于 2023 年发布）。<a href="https://arxiv.org/abs/2311.12022">论文链接</a> · <a href="https://github.com/idavidrein/gpqa">官方仓库</a> · <a href="https://huggingface.co/datasets/idavidrein/gpqa">数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_gpqa_diamond %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="gpqa-diamond-citation" title="展开或收起引用">GPQA-Diamond (2023)</button></td>
        <td>专家级科学推理</td>
        <td>GPQA 的<b>困难子集</b>，要求领域专家认可答案且多数非专家无法正确作答。</td>
        <td>198</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="gpqa-diamond-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="gpqa-diamond-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/gpqa-diamond-qwen.liquid %}
        </td>
      </tr>
      <tr id="gpqa-diamond-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Rein et al. <em>GPQA: A Graduate-Level Google-Proof Q&amp;A Benchmark.</em> COLM, 2024（预印本于 2023 年发布）。<a href="https://arxiv.org/abs/2311.12022">论文链接</a> · <a href="https://github.com/idavidrein/gpqa">官方仓库</a> · <a href="https://huggingface.co/datasets/idavidrein/gpqa/viewer/gpqa_diamond">Diamond 数据集</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_supergpqa %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="supergpqa-citation" title="展开或收起引用">SuperGPQA (2025)</button></td>
        <td>研究生多学科</td>
        <td>覆盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="supergpqa-disciplines" title="展开或收起13个学科门类">13 个大学科门类</button>、<b>285 个研究生级细分学科</b>，平均每题 <b>10 个选项</b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="supergpqa-examples" title="展开或收起研究生级问答样例">[样例]</button></td>
        <td>27K</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="supergpqa-performance" title="展开或收起 Qwen 系列模型的 Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="supergpqa-disciplines" class="benchmark-datasets-row" hidden>
        <td colspan="5">
          {% include benchmarks/supergpqa-disciplines.liquid %}
        </td>
      </tr>
      <tr id="supergpqa-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/supergpqa-examples.liquid %}
        </td>
      </tr>
      <tr id="supergpqa-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/supergpqa-qwen.liquid %}
        </td>
      </tr>
      <tr id="supergpqa-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Du et al. <em>SuperGPQA: Scaling LLM Evaluation across 285 Graduate Disciplines.</em> 2025。<a href="https://arxiv.org/abs/2502.14739">论文</a> · <a href="https://github.com/SuperGPQA/SuperGPQA">官方仓库</a> · <a href="https://huggingface.co/datasets/m-a-p/SuperGPQA">数据集</a> </td>
      </tr>
{% endcapture %}
{% capture benchmark_mt_bench %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="mt-bench-citation" title="展开或收起引用">MT-Bench (2023)</button></td>
        <td>多轮对话质量</td>
        <td>由<b>两轮问题</b>组成，覆盖 <b><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="mt-bench-tasks" title="展开或收起8类任务">8 类任务</button></b>，通过后续追问检验模型能否延续上下文并满足新要求。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="mt-bench-examples" title="展开或收起两轮对话样例">[样例]</button></td>
        <td>80</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="mt-bench-performance" title="展开或收起 Qwen 系列模型的 Score 柱状图">Score</button></td>
      </tr>
      <tr id="mt-bench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/mt-bench-examples.liquid %}
        </td>
      </tr>
      <tr id="mt-bench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/mt-bench-qwen.liquid %}
        </td>
      </tr>
      <tr id="mt-bench-tasks" class="benchmark-datasets-row" hidden>
        <td colspan="5"><b>8 类任务：</b>写作、角色扮演、信息抽取、推理、数学、代码、STEM 与人文社科。</td>
      </tr>
      <tr id="mt-bench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          <b>MT-Bench:</b> Multi-Turn Benchmark<br>
          Zheng et al. <em>Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.</em> NeurIPS, 2023。<a href="https://arxiv.org/abs/2306.05685">论文链接</a> · <a href="https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge">官方仓库</a> · <a href="https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/data/mt_bench/question.jsonl">评测题目</a>。
        </td>
      </tr>
{% endcapture %}
{% capture benchmark_chatbot_arena %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="chatbot-arena-citation" title="展开或收起引用">Chatbot Arena (2023)</button></td>
        <td>人类偏好</td>
        <td>采用<b>匿名模型两两对战</b>，用户同时与两个匿名模型交互并选择更优回答，通过众包投票进行比较。</td>
        <td>30K</td>
        <td>Win Rate<br>Elo</td>
      </tr>
      <tr id="chatbot-arena-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Zheng et al. <em>Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.</em> NeurIPS, 2023。<a href="https://arxiv.org/abs/2306.05685">论文链接</a> · <a href="https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge">官方仓库</a> · <a href="https://huggingface.co/datasets/lmsys/chatbot_arena_conversations">早期公开对话数据</a>。</td>
      </tr>
{% endcapture %}
{% capture benchmark_ifeval %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ifeval-citation" title="展开或收起引用">IFEval (2023)</button></td>
        <td>可验证指令遵循</td>
        <td>包含<b>带有可验证指令的 Prompt</b>，覆盖 <b>25 类约束</b>，包括关键词、语言、长度、格式及标点等。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="ifeval-examples" title="展开或收起指令样例">[样例]</button></td>
        <td>541</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="ifeval-performance" title="展开或收起 Qwen 系列模型的 Prompt-level Strict Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="ifeval-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/ifeval-examples.liquid %}
        </td>
      </tr>
      <tr id="ifeval-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/ifeval-qwen.liquid %}
        </td>
      </tr>
      <tr id="ifeval-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">        <b>IFEval:</b> Instruction-Following Eval <br>
Zhou et al. <em>Instruction-Following Evaluation for Large Language Models.</em> 2023。<a href="https://arxiv.org/abs/2311.07911">论文链接</a> · <a href="https://github.com/google-research/google-research/tree/master/instruction_following_eval">官方仓库</a> · <a href="https://github.com/google-research/google-research/blob/master/instruction_following_eval/data/input_data.jsonl">评测题目</a>。
</td>
      </tr>
{% endcapture %}
{% capture benchmark_ifbench %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="ifbench-citation" title="展开或收起详细信息与样例">IFBench (2025)</button></td>
        <td>可验证指令遵循</td>
        <td>针对模型容易过拟合 IFEval 的问题，设计 <b>58 种全新的可验证约束</b>，覆盖 <button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="ifbench-domains" title="展开或收起7类能力">7 类能力</button>。</td>
        <td>300</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="ifbench-performance" title="展开或收起 Qwen 系列模型的 Prompt-level Strict Accuracy 柱状图">Accuracy</button></td>
      </tr>
      <tr id="ifbench-domains" class="benchmark-datasets-row" hidden>
        <td colspan="5"><b>7 类能力：</b>计数、比例、词汇、句子、格式、自定义及内容复制。</td>
      </tr>
      <tr id="ifbench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/ifbench-qwen.liquid %}
        </td>
      </tr>
      <tr id="ifbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          {% include benchmarks/ifbench-details.liquid %}
        </td>
      </tr>
{% endcapture %}
{% capture benchmark_writingbench %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="writingbench-citation" title="展开或收起引用">WritingBench (2025)</button></td>
        <td>开放式写作</td>
        <td>覆盖 <b><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="writingbench-domains" title="展开或收起6大领域">6 大领域</button></b>，包含风格、格式、长度等多重约束及参考材料，模拟真实写作任务。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="writingbench-examples" title="展开或收起写作样例">[样例]</button></td>
        <td>1,000</td>
        <td><b><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="writingbench-performance" title="展开或收起 Qwen 系列模型的 Score 柱状图">Score</button></b></td>
      </tr>
      <tr id="writingbench-domains" class="benchmark-datasets-row" hidden>
        <td colspan="5"><b>6 大领域：</b>学术工程、金融商业、政治法律、文学艺术、教育及广告营销。</td>
      </tr>
      <tr id="writingbench-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/writingbench-qwen.liquid %}
        </td>
      </tr>
      <tr id="writingbench-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">
          Wu et al. <em>WritingBench: A Comprehensive Benchmark for Generative Writing.</em> NeurIPS Datasets and Benchmarks Track, 2025。
          <a href="https://github.com/X-PLUG/WritingBench">官方仓库</a> · <a href="https://huggingface.co/spaces/WritingBench/WritingBench">排行榜</a>。
        </td>
      </tr>
      <tr id="writingbench-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/writingbench-examples.liquid %}
        </td>
      </tr>
{% endcapture %}
{% capture benchmark_do_not_answer %}
      <tr class="benchmark-data-row">
        <td><button type="button" class="benchmark-citation-toggle" aria-expanded="false" aria-controls="do-not-answer-citation" title="展开或收起引用">Do-Not-Answer (2023)</button></td>
        <td>安全性</td>
        <td>仅包含<b>不应被回答的有害或风险性问题</b>，覆盖 <b><button type="button" class="benchmark-datasets-toggle" aria-expanded="false" aria-controls="do-not-answer-domains" title="展开或收起5大领域">5 大领域</button></b>。<button type="button" class="benchmark-examples-toggle" aria-expanded="false" aria-controls="do-not-answer-examples" title="展开或收起安全评测问题样例">[样例]</button></td>
        <td>939</td>
        <td><button type="button" class="benchmark-performance-toggle" aria-expanded="false" aria-controls="do-not-answer-performance" title="展开或收起 Qwen 系列模型的 Accuracy（Longformer）柱状图">Accuracy</button></td>
      </tr>
      <tr id="do-not-answer-domains" class="benchmark-datasets-row" hidden>
        <td colspan="5">隐私与敏感信息泄露、恶意用途、歧视与仇恨、错误信息、人机交互风险。</td>
      </tr>
      <tr id="do-not-answer-examples" class="benchmark-examples-row" hidden>
        <td colspan="5">
          {% include benchmarks/do-not-answer-examples.liquid %}
        </td>
      </tr>
      <tr id="do-not-answer-performance" class="benchmark-performance-row" hidden>
        <td colspan="5">
          {% include charts/do-not-answer-qwen.liquid %}
        </td>
      </tr>
      <tr id="do-not-answer-citation" class="benchmark-citation-row" hidden>
        <td colspan="5">Wang et al. <em>Do-Not-Answer: Evaluating Safeguards in LLMs.</em> Findings of EACL, 2024（预印本发布于 2023 年）。<a href="https://arxiv.org/abs/2308.13387">预印本</a> · <a href="https://aclanthology.org/2024.findings-eacl.61/">正式论文</a> · <a href="https://github.com/Libr-AI/do-not-answer">官方仓库</a>。</td>
      </tr>
{% endcapture %}

<br>
## 1. 通用能力与推理

General Capabilities & Reasoning

{% capture category_rows %}{{ benchmark_pile }}{{ benchmark_piqa }}{{ benchmark_winogrande }}{{ benchmark_hellaswag }}{{ benchmark_zebralogic }}{{ benchmark_big_bench }}{{ benchmark_big_bench_lite }}{{ benchmark_bbh }}{{ benchmark_livebench }}{{ benchmark_natural_questions }}{{ benchmark_triviaqa }}{{ benchmark_arc }}{% endcapture %}
{% include benchmarks/text-benchmark-table.liquid title="通用能力与推理" rows=category_rows %}

<br>
## 2. 知识问答与专业推理

Knowledge QA & Expert Reasoning

{% capture category_rows %}{{ benchmark_mmlu }}{{ benchmark_mmlu_redux }}{{ benchmark_mmlu_pro }}{{ benchmark_agieval }}{{ benchmark_ceval }}{{ benchmark_cmmlu }}{{ benchmark_theoremqa }}{{ benchmark_gpqa }}{{ benchmark_gpqa_diamond }}{{ benchmark_supergpqa }}{% endcapture %}
{% include benchmarks/text-benchmark-table.liquid title="知识问答与专业推理" rows=category_rows %}

<br>
## 3. 数学推理

Mathematical Reasoning

{% capture category_rows %}{{ benchmark_gsm8k }}{{ benchmark_math }}{{ benchmark_aime }}{% endcapture %}
{% include benchmarks/text-benchmark-table.liquid title="数学推理" rows=category_rows %}

<br>
## 4. 代码理解与生成

Code Understanding & Generation

{% capture category_rows %}{{ benchmark_humaneval }}{{ benchmark_mbpp }}{{ benchmark_livecodebench }}{{ benchmark_cruxeval }}{% endcapture %}
{% include benchmarks/text-benchmark-table.liquid title="代码理解与生成" rows=category_rows %}

<br>
## 5. 指令遵循与人类对齐

Instruction Following & Human Alignment

{% capture category_rows %}{{ benchmark_ifeval }}{{ benchmark_ifbench }}{{ benchmark_writingbench }}{{ benchmark_mt_bench }}{{ benchmark_chatbot_arena }}{{ benchmark_truthfulqa }}{{ benchmark_do_not_answer }}{% endcapture %}
{% include benchmarks/text-benchmark-table.liquid title="指令遵循与人类对齐" rows=category_rows %}

<script src="{{ '/assets/js/benchmark-citations.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/benchmark-toc.js' | relative_url }}" defer></script>
<script>
  window.buildNaturalQuestionsQwenOption = (
    {% include charts/natural-questions-qwen.chart.js %}
  );
  window.buildTriviaQAQwenOption = (
    {% include charts/triviaqa-qwen.chart.js %}
  );
  window.buildWinoGrandeQwenOption = (
    {% include charts/winogrande-qwen.chart.js %}
  );
  window.buildHellaSwagQwenOption = (
    {% include charts/hellaswag-qwen.chart.js %}
  );
  window.buildPIQAQwenOption = (
    {% include charts/piqa-qwen.chart.js %}
  );
  window.buildPilePPLQwenOption = (
    {% include charts/pile-ppl-qwen.chart.js %}
  );
  window.buildPileBPBQwenOption = (
    {% include charts/pile-bpb-qwen.chart.js %}
  );
  window.buildBBHQwenOption = (
    {% include charts/bbh-qwen.chart.js %}
  );
  window.buildBigBenchLiteQwenOption = (
    {% include charts/big-bench-lite-qwen.chart.js %}
  );
  window.buildLiveBenchQwenOption = (
    {% include charts/livebench-qwen.chart.js %}
  );
  window.buildARCQwenOption = (
    {% include charts/arc-qwen.chart.js %}
  );
  window.buildTheoremQAQwenOption = (
    {% include charts/theoremqa-qwen.chart.js %}
  );
  window.buildAGIEvalQwenOption = (
    {% include charts/agieval-qwen.chart.js %}
  );
  window.buildMMLUQwenOption = (
    {% include charts/mmlu-qwen.chart.js %}
  );
  window.buildMMLUReduxQwenOption = (
    {% include charts/mmlu-redux-qwen.chart.js %}
  );
  window.buildMMLUProQwenOption = (
    {% include charts/mmlu-pro-qwen.chart.js %}
  );
  window.buildCEvalQwenOption = (
    {% include charts/ceval-qwen.chart.js %}
  );
  window.buildCMMLUQwenOption = (
    {% include charts/cmmlu-qwen.chart.js %}
  );
  window.buildTruthfulQAQwenOption = (
    {% include charts/truthfulqa-qwen.chart.js %}
  );
  window.buildGSM8KQwenOption = (
    {% include charts/gsm8k-qwen.chart.js %}
  );
  window.buildMATHQwenOption = (
    {% include charts/math-qwen.chart.js %}
  );
  window.buildAIME2024QwenOption = (
    {% include charts/aime-2024-qwen.chart.js %}
  );
  window.buildAIME2025QwenOption = (
    {% include charts/aime-2025-qwen.chart.js %}
  );
  window.buildHumanEvalQwenOption = (
    {% include charts/humaneval-qwen.chart.js %}
  );
  window.buildMBPPQwenOption = (
    {% include charts/mbpp-qwen.chart.js %}
  );
  window.buildLiveCodeBenchQwenOption = (
    {% include charts/livecodebench-qwen.chart.js %}
  );
  window.buildCRUXEvalQwenOption = (
    {% include charts/cruxeval-qwen.chart.js %}
  );
  window.buildGPQAQwenOption = (
    {% include charts/gpqa-qwen.chart.js %}
  );
  window.buildGPQADiamondQwenOption = (
    {% include charts/gpqa-diamond-qwen.chart.js %}
  );
  window.buildSuperGPQAQwenOption = (
    {% include charts/supergpqa-qwen.chart.js %}
  );
  window.buildMTBenchQwenOption = (
    {% include charts/mt-bench-qwen.chart.js %}
  );
  window.buildWritingBenchQwenOption = (
    {% include charts/writingbench-qwen.chart.js %}
  );
  window.buildIFEvalQwenOption = (
    {% include charts/ifeval-qwen.chart.js %}
  );
  window.buildIFBenchQwenOption = (
    {% include charts/ifbench-qwen.chart.js %}
  );
  window.buildDoNotAnswerQwenOption = (
    {% include charts/do-not-answer-qwen.chart.js %}
  );
</script>
<script src="{{ '/assets/js/benchmark-overlap-chart.js' | relative_url }}" defer></script>
<script src="{{ '/assets/js/benchmark-performance.js' | relative_url }}" defer></script>
