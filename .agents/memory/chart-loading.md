---
name: Chart loading
description: Why benchmark chart libraries are self-hosted and warmed up in the background, and how to measure chart loading realistically.
---

Serve benchmark chart libraries from this site rather than a public CDN, and keep loading them in the background after the page load event.

**Why:** Readers of this Chinese-language blog may be in mainland China, where public CDNs such as jsDelivr can be slow or unreliable. The user reported that charts were sometimes slow to appear; opening one formerly downloaded the roughly 2 MB chart runtime and then the chart engine, one after the other.

**How to apply:** Add any new chart library locally with its integrity hash. Unless its file name ends in `.min.js` (the minifier copies those unchanged), add it to the jekyll-minifier exclusion list so production bytes keep matching the hash.

The Replit dev preview serves these scripts uncompressed with `no-store`, so every preview visit downloads about 3 MB again; gzip would shrink them to about 1.2 MB.

**Why:** Fast local measurements hide this; the user's experience depends on bandwidth.

**How to apply:** Measure loading changes with throttled Chromium. For a before/after comparison, intercept requests for the loader scripts and serve the committed versions in place of the working copies.
