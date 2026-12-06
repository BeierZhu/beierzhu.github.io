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
