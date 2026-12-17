---
name: Production build JavaScript syntax
description: The production Jekyll build minifies site JavaScript with a parser that rejects newer syntax such as ?? and ?., aborting the whole build.
---

Site JavaScript that the production build minifies must avoid `??` and `?.`. This covers files under `assets/js` that are neither `.min.js` nor in the jekyll-minifier exclusion list, and inline `<script>` content in pages, including chart builders.

**Why:** With `JEKYLL_ENV=production` (the GitHub Pages deploy workflow sets it), jekyll-minifier compiles this code with Uglifier in harmony mode. Uglifier raises on these operators and the whole build aborts. The dev server never minifies, so the preview hides the failure.

**How to apply:** After editing site JavaScript, compile the changed file with Uglifier (`harmony: true`), or run a production build into a temporary destination with `--disable-disk-cache` and an extra config file that sets `imagemagick.enabled: false` for speed.
