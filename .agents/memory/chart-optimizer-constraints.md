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
