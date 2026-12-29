---
name: Chart optimizer constraints
description: Non-obvious limitations when adapting Atta options for deliberate overlap charts.
---

Do not assume user-authored overlap widths and gaps survive Atta optimization. Verify rendered bar geometry, both series' labels, reopening, and theme changes.

**Why:** The grouped-bar optimizer normalizes widths and gaps, turning intended overlapping bars into equal-width neighbors even when the source builder specifies otherwise.

**How to apply:** Keep custom geometry opt-in rather than changing the immutable runtime or all existing charts. When adapting optimized options for native ECharts, restore geometry after optimization and explicitly lay out headers, legends, and footers; Atta's automatic layout is not part of native ECharts.

Treat optimizer-produced nested values as potentially frozen. Replace arrays when adjusting them rather than assigning array entries.

**Why:** Assigning entries of an optimized title array failed silently and left the footer overlapping the title, although other top-level option replacements worked.

**How to apply:** Inspect property descriptors when an apparent option change is ignored, and replace the containing value with a new copy while preserving formatter functions.

Single-series bar output from the optimizer differs from grouped output: it sets `onZero: true` on the category-axis labels and ticks (and omits `inside: false`), which draws model names inside the plot above the x axis when rendered by the native path. Grouped charts did not show this, so a test on one chart type does not cover the other.

**Why:** The C-Eval chart (single series) shipped with model names sitting inside the bars while the grouped BBH/TriviaQA charts looked fine; a passing geometry check plus an unexamined screenshot let it through.

**How to apply:** Force `onZero: false, inside: false` on x-axis labels/ticks in the native adapter, and verify every category label's top is below the zero-line pixel for each chart form, not only bar geometry.

`Atta.render` replaces a single-series bar chart's geometry and some label settings: bars become 60% wide capped at 48 px with square tops, and a builder's label rotation is dropped. Single-color charts that must look like the text-only post's charts therefore have to opt into the native layout (`data-chart-layout="overlap"`); editing the builder alone has no effect.

**Why:** The user noticed that vision and audio charts with the same orange as the text-only post had different bar widths and square tops; the cause was the rendering path, not the builders.

**How to apply:** For a new single-color comparison chart, use the native layout and the text-only builders' `28%` width, `[3, 3, 0, 0]` radius and two-line `Qwen\n…` model labels. Grouped multi-color charts stay on `Atta.render` (the native adapter would lose its automatic layout and font); they get rounded tops from `data-chart-bar-radius`, which redraws the bar paths and keeps doing so after redraws.

`Atta.render` also registers Atta's own font for the whole page. Native-layout charts request that font but otherwise fall back to the browser default, so their typeface can change after any `Atta.render` chart is opened.

**Why:** The native path never loads the font; only `Atta.render` does.

**How to apply:** Never call `Atta.render` in background warm-up or other hidden work, or every native chart on the page changes typeface.

The optimizer hides category labels that overlap, so a chart with many long category names loses labels on a phone (a builder's `rotate`, newline splitting and staggering do not fix it in the native layout).

**Why:** Nine Daily-Omni categories lost two or three names at 360 px wide, and shortening the names only moved which ones disappeared.

**How to apply:** Add `data-chart-narrow-rotate="40"` to the chart container; the overlap adapter then tilts the labels and keeps all of them below 520 px width. Check the phone width, not only desktop.
